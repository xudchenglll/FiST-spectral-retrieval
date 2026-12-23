"""
eval_adapter.py - 评估 Adapter 域对齐效果

评估内容：
    1. 配对余弦相似度 (Before vs After)
    2. MMD (Before vs After)
    3. 跨域检索 G1/G2/G3
    4. PCA + UMAP 可视化 (Before vs After)

使用方法:
    python eval_adapter.py --cache ${FIST_LEGACY_ROOT}/SpectralVec/spectral_encoder_v3/experiments/ch4_domain_gap/cache/paired_embeddings.npz --adapter-checkpoint ${FIST_LEGACY_ROOT}/SpectralVec/spectral_encoder_v3/experiments/ch4_domain_gap/models/best_adapter_bottleneck.pt --output-dir ${FIST_LEGACY_ROOT}/SpectralVec/spectral_encoder_v3/experiments/ch4_domain_gap/results
"""


import os
import sys
import json
import argparse
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

try:
    import umap
    HAS_UMAP = True
except ImportError:
    HAS_UMAP = False

# Academic style
plt.rcParams.update({
    "font.family":       "Arial",
    "font.size":         10,
    "axes.titlesize":    11,
    "axes.labelsize":    10,
    "xtick.labelsize":   8,
    "ytick.labelsize":   8,
    "legend.fontsize":   8,
    "figure.dpi":        300,
    "savefig.dpi":       300,
    "savefig.bbox":      "tight",
    "axes.linewidth":    0.8,
})

C_REAL = "#3C5488"
C_PRED = "#E64B35"
C_ADAPTED = "#00A087"


# =============================================================================
# Adapter Definitions (same as train_adapter.py)
# =============================================================================

class LinearAdapter(nn.Module):
    def __init__(self, dim=512):
        super().__init__()
        self.linear = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        return self.norm(x + self.linear(x))


class MLPAdapter(nn.Module):
    def __init__(self, dim=512, hidden_dim=1024):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim),
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        return self.norm(x + self.net(x))


class BottleneckAdapter(nn.Module):
    """Bottleneck Adapter with learnable residual scale + L2 norm."""
    def __init__(self, dim=512, bottleneck_dim=64, hidden_dim=128,
                 num_mlp_layers=1, dropout=0.1, scale_init=0.1):
        super().__init__()
        self.dim = dim
        self.input_norm = nn.LayerNorm(dim)
        self.down_proj = nn.Linear(dim, bottleneck_dim)
        self.activation = nn.GELU()
        self.mlp_blocks = nn.ModuleList()
        for _ in range(num_mlp_layers):
            self.mlp_blocks.append(nn.Sequential(
                nn.Linear(bottleneck_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, bottleneck_dim),
            ))
            self.mlp_blocks.append(nn.LayerNorm(bottleneck_dim))
        self.up_proj = nn.Linear(bottleneck_dim, dim)
        self.dropout = nn.Dropout(dropout)
        self.residual_scale = nn.Parameter(
            torch.tensor(scale_init, dtype=torch.float32)
        )

    def forward(self, x):
        residual = x
        h = self.input_norm(x)
        h = self.activation(self.down_proj(h))
        for layer in self.mlp_blocks:
            if isinstance(layer, nn.Sequential):
                h = h + layer(h)
            else:
                h = layer(h)
        h = self.up_proj(h)
        h = self.dropout(h)
        out = self.residual_scale * h + residual
        return nn.functional.normalize(out, p=2, dim=-1)


def load_adapter(checkpoint_path, device):
    ckpt = torch.load(checkpoint_path, map_location=device)
    atype = ckpt["adapter_type"]
    dim = ckpt["dim"]
    if atype == "linear":
        adapter = LinearAdapter(dim)
    elif atype == "bottleneck":
        adapter = BottleneckAdapter(dim)
    else:
        adapter = MLPAdapter(dim)
    adapter.load_state_dict(ckpt["adapter_state_dict"])
    return adapter.to(device).eval(), atype


# =============================================================================
# MMD
# =============================================================================

def compute_mmd(X, Y, n_sub=5000, n_perms=500):
    """
    Compute MMD^2 with RBF kernel + permutation test (GPU accelerated).
    Uses median heuristic for bandwidth.
    与 run_ch4_domain_gap.py 保持完全一致的参数和采样逻辑，但使用 PyTorch GPU 加速。
    """
    # --- 采样逻辑与 run_ch4_domain_gap.py 一致 ---
    n = min(len(X), len(Y), n_sub)
    rng = np.random.RandomState(42)
    if len(X) > n:
        X = X[rng.choice(len(X), n, replace=False)]
    if len(Y) > n:
        Y = Y[rng.choice(len(Y), n, replace=False)]

    # --- sigma: median heuristic (CPU, 小计算量) ---
    combined = np.vstack([X, Y])
    from scipy.spatial.distance import pdist
    dists = pdist(combined[:500])
    sigma = np.median(dists)
    if sigma < 1e-6:
        sigma = 1.0

    # --- 转到 GPU 做核矩阵计算 ---
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_data = torch.from_numpy(np.vstack([X, Y])).float().to(dev)
    nx, ny = len(X), len(Y)

    # 预计算所有点对的全核矩阵 K (nx+ny, nx+ny)，只算一次
    norms_sq = (all_data ** 2).sum(dim=1, keepdim=True)  # (N,1)
    D2 = norms_sq + norms_sq.T - 2 * all_data @ all_data.T  # (N,N)
    K = torch.exp(-D2 / (2 * sigma ** 2))

    # 原始 MMD²
    Kxx = K[:nx, :nx].sum() / (nx * nx)
    Kyy = K[nx:, nx:].sum() / (ny * ny)
    Kxy = K[:nx, nx:].sum() / (nx * ny)
    mmd2 = float((Kxx + Kyy - 2 * Kxy).item())

    # --- 排列检验 (全部在 GPU 上做 index 操作) ---
    count = 0
    for _ in range(n_perms):
        perm = torch.randperm(nx + ny, device=dev)
        idx_x = perm[:nx]
        idx_y = perm[nx:]
        # 从预计算的 K 中按索引取子矩阵
        Kxxp = K[idx_x][:, idx_x].sum() / (nx * nx)
        Kyyp = K[idx_y][:, idx_y].sum() / (ny * ny)
        Kxyp = K[idx_x][:, idx_y].sum() / (nx * ny)
        mmd2_perm = (Kxxp + Kyyp - 2 * Kxyp).item()
        if mmd2_perm >= mmd2:
            count += 1
    p_value = count / n_perms

    # 释放 GPU 显存
    del K, D2, norms_sq, all_data
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    return float(mmd2), float(p_value)


# =============================================================================
# Cross-Domain Retrieval (Optimized)
# =============================================================================

def cross_domain_retrieval(query_emb, gallery_emb, query_smiles, gallery_smiles,
                           ks=(1, 5, 10, 20), chunk_size=2000):
    """
    Compute Recall@K and MRR for cross-domain retrieval.
    Match criterion: same SMILES.

    Optimized: pre-indexed SMILES lookup + chunked sim matrix.
    """
    from tqdm import tqdm

    max_k = max(ks)
    n_query = len(query_emb)
    n_gallery = len(gallery_emb)

    # Pre-build gallery SMILES → indices mapping (O(1) lookup)
    gallery_index = defaultdict(set)
    for j, s in enumerate(gallery_smiles):
        gallery_index[s].add(j)

    recalls = {k: 0 for k in ks}
    mrr_sum = 0.0
    valid = 0

    # Process in chunks to avoid 47K×47K memory explosion
    for start in tqdm(range(0, n_query, chunk_size), desc="    Retrieval"):
        end = min(start + chunk_size, n_query)
        # Chunk similarity: (chunk, n_gallery)
        sim_chunk = query_emb[start:end] @ gallery_emb.T

        for local_i in range(end - start):
            global_i = start + local_i
            q_smi = query_smiles[global_i]
            positives = gallery_index.get(q_smi, set())
            if not positives:
                continue

            valid += 1
            sims = sim_chunk[local_i]

            # Use argpartition for fast top-K (avoid full sort)
            # Get top max_k+1 indices (adding 1 buffer for self-match)
            n_top = min(max_k + 1, n_gallery)
            top_idx = np.argpartition(-sims, n_top)[:n_top]
            top_idx = top_idx[np.argsort(-sims[top_idx])]

            # Find first positive rank
            first_rank = None
            for rank, idx in enumerate(top_idx):
                if idx in positives:
                    first_rank = rank + 1
                    break

            if first_rank is not None:
                mrr_sum += 1.0 / first_rank
                for k in ks:
                    if first_rank <= k:
                        recalls[k] += 1
            else:
                # Positive exists but not in top-K, do full sort
                ranked = np.argsort(-sims)
                for rank, idx in enumerate(ranked):
                    if idx in positives:
                        mrr_sum += 1.0 / (rank + 1)
                        # won't hit any recall@K since rank > max_k
                        break

    if valid == 0:
        return {}, 0.0, 0

    recall_rates = {k: v / valid for k, v in recalls.items()}
    mrr = mrr_sum / valid
    return recall_rates, mrr, valid


# =============================================================================
# Main Evaluation
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Evaluate Domain Adapter")
    parser.add_argument("--cache", type=str, required=True)
    parser.add_argument("--adapter-checkpoint", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default="./eva/ch4_adapter/results")
    parser.add_argument("--max-viz", type=int, default=5000,
                        help="Max points for visualization")
    args = parser.parse_args()

    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Load data
    print("[1] Loading cached embeddings ...")
    data = np.load(args.cache, allow_pickle=True)
    real_emb = data["real_emb"]
    pred_emb = data["pred_emb"]
    splits = data["splits"]
    smiles_arr = data["smiles"]

    test_mask = splits == "test"
    print(f"  Total: {len(real_emb):,}, Test: {test_mask.sum():,}")

    # Load adapter
    print("[2] Loading adapter ...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    adapter, adapter_type = load_adapter(args.adapter_checkpoint, device)
    print(f"  Type: {adapter_type}")

    # Apply adapter to ALL predicted embeddings
    with torch.no_grad():
        pred_tensor = torch.from_numpy(pred_emb).float().to(device)
        adapted_emb = adapter(pred_tensor).cpu().numpy()
    # L2 normalize
    adapted_emb = adapted_emb / (np.linalg.norm(adapted_emb, axis=1, keepdims=True) + 1e-8)

    # =========================================================================
    # Evaluation on TEST set
    # =========================================================================
    real_test = real_emb[test_mask]
    pred_test = pred_emb[test_mask]
    adapted_test = adapted_emb[test_mask]
    smiles_test = smiles_arr[test_mask]

    print(f"\n[3] Evaluating on test set ({len(real_test):,} samples) ...")

    # --- Paired cosine similarity ---
    cos_before = np.sum(real_test * pred_test, axis=1)
    cos_after = np.sum(real_test * adapted_test, axis=1)
    print(f"  Paired cosine (before): mean={cos_before.mean():.4f}, std={cos_before.std():.4f}")
    print(f"  Paired cosine (after):  mean={cos_after.mean():.4f}, std={cos_after.std():.4f}")

    # --- MMD (同 run_ch4_domain_gap.py 参数: n_sub=5000, median heuristic) ---
    print("  Computing MMD (n_sub=5000, consistent with 4.1 evaluation) ...")
    mmd_before, p_before = compute_mmd(real_test, pred_test)
    mmd_after, p_after = compute_mmd(real_test, adapted_test)
    print(f"  MMD (before): {mmd_before:.6f} (p={p_before:.4f})")
    print(f"  MMD (after):  {mmd_after:.6f} (p={p_after:.4f})")
    if mmd_before > 0:
        print(f"  Reduction:    {(1 - mmd_after / mmd_before) * 100:.1f}%")

    # --- Cross-domain retrieval ---
    print("\n  Cross-domain retrieval ...")

    # G1: real query → pred gallery (no adapter)
    r1, mrr1, n1 = cross_domain_retrieval(real_test, pred_test, smiles_test, smiles_test)
    print(f"  G1 (no adapter):  R@1={r1.get(1,0):.4f}, R@5={r1.get(5,0):.4f}, "
          f"R@10={r1.get(10,0):.4f}, R@20={r1.get(20,0):.4f}, MRR={mrr1:.4f} (n={n1})")

    # G2: real query → adapted gallery
    r2, mrr2, n2 = cross_domain_retrieval(real_test, adapted_test, smiles_test, smiles_test)
    print(f"  G2 (with adapter): R@1={r2.get(1,0):.4f}, R@5={r2.get(5,0):.4f}, "
          f"R@10={r2.get(10,0):.4f}, R@20={r2.get(20,0):.4f}, MRR={mrr2:.4f} (n={n2})")

    # G3: real query → real gallery (upper bound)
    r3, mrr3, n3 = cross_domain_retrieval(real_test, real_test, smiles_test, smiles_test)
    print(f"  G3 (upper bound):  R@1={r3.get(1,0):.4f}, R@5={r3.get(5,0):.4f}, "
          f"R@10={r3.get(10,0):.4f}, R@20={r3.get(20,0):.4f}, MRR={mrr3:.4f} (n={n3})")

    # Save results
    results = {
        "adapter_type": adapter_type,
        "test_samples": int(test_mask.sum()),
        "paired_cosine": {
            "before_mean": float(cos_before.mean()),
            "before_std": float(cos_before.std()),
            "after_mean": float(cos_after.mean()),
            "after_std": float(cos_after.std()),
        },
        "mmd": {
            "before": float(mmd_before),
            "before_p_value": float(p_before),
            "after": float(mmd_after),
            "after_p_value": float(p_after),
            "reduction_pct": float((1 - mmd_after / mmd_before) * 100) if mmd_before > 0 else 0,
            "n_sub": 5000,
        },
        "retrieval": {
            "G1_no_adapter": {"recall": {str(k): float(v) for k, v in r1.items()}, "mrr": float(mrr1)},
            "G2_with_adapter": {"recall": {str(k): float(v) for k, v in r2.items()}, "mrr": float(mrr2)},
            "G3_upper_bound": {"recall": {str(k): float(v) for k, v in r3.items()}, "mrr": float(mrr3)},
        },
    }
    with open(output_path / "adapter_evaluation.json", "w") as f:
        json.dump(results, f, indent=2)

    # =========================================================================
    # Visualization: Before vs After
    # =========================================================================
    print(f"\n[4] Generating visualizations ...")

    # Subsample for viz
    n_viz = min(args.max_viz, len(real_test))
    rng = np.random.RandomState(42)
    viz_idx = rng.choice(len(real_test), n_viz, replace=False) if len(real_test) > n_viz else np.arange(len(real_test))

    r_viz = real_test[viz_idx]
    p_viz = pred_test[viz_idx]
    a_viz = adapted_test[viz_idx]

    # ---- Joint PCA + UMAP: Real vs Predicted vs Adapted ----
    # L2-normalize ALL embeddings for visualization (consistent with e2)
    def l2_norm(x):
        return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)

    r_viz_n = l2_norm(r_viz)
    p_viz_n = l2_norm(p_viz)
    a_viz_n = l2_norm(a_viz)

    # Strategy: fit on Real+Predicted → transform Adapted
    # This ensures Real/Predicted layout matches the e2 plot exactly
    base = np.vstack([r_viz_n, p_viz_n])  # same as e2

    print("  Running PCA (fit on Real+Predicted, transform Adapted) ...")
    pca = PCA(n_components=2, random_state=42)
    pca_base = pca.fit_transform(base)          # fit on Real+Pred
    pca_adapted = pca.transform(a_viz_n)        # transform Adapted

    plots = {"PCA": (pca_base[:n_viz], pca_base[n_viz:], pca_adapted)}

    if HAS_UMAP:
        print("  Running UMAP (fit on Real+Predicted, transform Adapted) ...")
        umap_model = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1,
                               random_state=42)
        umap_base = umap_model.fit_transform(base)
        umap_adapted = umap_model.transform(a_viz_n)
        plots["UMAP"] = (umap_base[:n_viz], umap_base[n_viz:], umap_adapted)

    n_methods = len(plots)
    fig, axes = plt.subplots(1, n_methods, figsize=(6 * n_methods, 5.5))
    if n_methods == 1:
        axes = [axes]

    for ax, (method, (r_c, p_c, a_c)) in zip(axes, plots.items()):
        # Draw order: Predicted first (bottom), then Adapted, then Real on top
        ax.scatter(p_c[:, 0], p_c[:, 1],
                   c=C_PRED, s=6, alpha=0.35,
                   label="Predicted (Before)", edgecolors="none")
        ax.scatter(a_c[:, 0], a_c[:, 1],
                   c=C_ADAPTED, s=6, alpha=0.35,
                   label="Adapted (After)", edgecolors="none")
        ax.scatter(r_c[:, 0], r_c[:, 1],
                   c=C_REAL, s=6, alpha=0.35,
                   label="Real", edgecolors="none")

        ax.set_xlabel(f"{method} 1")
        ax.set_ylabel(f"{method} 2")
        ax.set_title(f"Domain Alignment — {method}")
        ax.legend(markerscale=3, frameon=True, framealpha=0.95, loc="best")
        ax.grid(True, alpha=0.15)
        ax.set_axisbelow(True)

    plt.suptitle("PiST Embedding Space: Real vs Predicted vs Adapted",
                 fontsize=12, y=1.02)
    plt.tight_layout()
    plt.savefig(output_path / "adapter_before_after.png", bbox_inches="tight")
    plt.close()

    # ---- Cosine similarity distribution histogram ----
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(cos_before, bins=40, alpha=0.6, color=C_PRED, edgecolor="white",
            linewidth=0.3, label=f"Before (mean={cos_before.mean():.3f})")
    ax.hist(cos_after, bins=40, alpha=0.6, color=C_ADAPTED, edgecolor="white",
            linewidth=0.3, label=f"After (mean={cos_after.mean():.3f})")
    ax.set_xlabel("Paired Cosine Similarity (Real ↔ Predicted)")
    ax.set_ylabel("Count")
    ax.set_title("Paired Cosine Similarity: Before vs After Adapter")
    ax.legend(frameon=True)
    ax.grid(True, alpha=0.15)
    plt.tight_layout()
    plt.savefig(output_path / "adapter_cosine_distribution.png", bbox_inches="tight")
    plt.close()

    # ---- Training curve (if history exists) ----
    history_candidates = [
        Path(args.adapter_checkpoint).parent / f"history_{adapter_type}.json",
    ]
    for hp in history_candidates:
        if hp.exists():
            with open(hp) as f:
                history = json.load(f)
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
            epochs = list(range(1, len(history["train_loss"]) + 1))

            ax1.plot(epochs, history["train_loss"], color=C_PRED, lw=1.2, label="Train")
            ax1.plot(epochs, history["val_loss"], color=C_REAL, lw=1.2, label="Val")
            ax1.set_xlabel("Epoch")
            ax1.set_ylabel("Loss")
            ax1.set_title("Training Loss Curve")
            ax1.legend()
            ax1.grid(True, alpha=0.15)

            ax2.plot(epochs, history["val_cosine"], color=C_ADAPTED, lw=1.2)
            ax2.set_xlabel("Epoch")
            ax2.set_ylabel("Cosine Similarity")
            ax2.set_title("Validation Cosine Similarity")
            ax2.grid(True, alpha=0.15)

            plt.tight_layout()
            plt.savefig(output_path / "adapter_training_curve.png", bbox_inches="tight")
            plt.close()
            break

    print(f"\n[DONE] Results saved to: {output_path}")


if __name__ == "__main__":
    main()
