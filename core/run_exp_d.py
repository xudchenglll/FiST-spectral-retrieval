"""
run_exp_d.py - Exp-D: 潜空间特征的降维可视化

功能:
    1. D1: CE 不变性可视化 (PCA + UMAP)
    2. D2: 同分异构体区分可视化 (PCA + UMAP)
    3. D3: 消融变体雷达图 (Radar Chart)

使用方法:
    python run_exp_d.py --checkpoint ${FIST_LEGACY_ROOT}/SpectralVec/spectral_encoder_v3/experiments/pist_v2/best.pt --hdf5 ${FIST_LEGACY_ROOT}/SpectralVec/spectral_encoder_v3/data/nist20_processed.hdf5 --labels ${FIST_LEGACY_ROOT}/SpectralVec/spectral_encoder_v3/data/labels_with_split.tsv --output-dir ${FIST_LEGACY_ROOT}/SpectralVec/spectral_encoder_v3/experiments/exp_d

    # 含消融变体
    python run_exp_d.py \
        --checkpoint /path/to/best.pt \
        --hdf5 /path/to/nist20_processed.hdf5 \
        --labels /path/to/labels_with_split.tsv \
        --output-dir ./eva/d \
        --ablation-checkpoints A1=/path/to/A1/best.pt,A2=/path/to/A2/best.pt,A3=/path/to/A3/best.pt

    # 如果已有提取好的 embeddings
    python run_exp_d.py \
        --embeddings-npz ./eva/d/embeddings_full.npz \
        --output-dir ./eva/d
"""

import os
import sys
import argparse
import json
import logging
import warnings
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import h5py
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.decomposition import PCA

try:
    import umap
    HAS_UMAP = True
except ImportError:
    HAS_UMAP = False
    print("[WARNING] umap-learn not installed. Run: pip install umap-learn")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# ---- Academic style (Arial, 300 DPI) ----------------------------------------
plt.rcParams.update({
    "font.family":       "Arial",
    "font.size":         10,
    "axes.titlesize":    11,
    "axes.labelsize":    10,
    "xtick.labelsize":   8,
    "ytick.labelsize":   8,
    "legend.fontsize":   7.5,
    "figure.dpi":        300,
    "savefig.dpi":       300,
    "savefig.bbox":      "tight",
    "axes.linewidth":    0.8,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
})
warnings.filterwarnings("ignore", category=FutureWarning)

sys.path.insert(0, str(Path(__file__).parent))
from config import get_default_config, DataConfig
from models import create_model
from pist_dataset import PiSTDataset, pist_collate_fn

# =============================================================================
# Constants & palettes
# =============================================================================

# Nature-style color-blind friendly palette
PALETTE = [
    "#E64B35", "#4DBBD5", "#00A087", "#3C5488",
    "#F39B7F", "#8491B4", "#91D1C2", "#DC9FB4",
    "#7E6148", "#B09C85",
]

CE_MARKERS = {
    "CE < 20":  ("o", 32),
    "CE 20-40": ("s", 28),
    "CE 40-60": ("^", 32),
    "CE > 60":  ("D", 26),
}

BINNED_MIN_MZ = 0.0
BINNED_MAX_MZ = 1500.0
BINNED_RESOLUTION = 0.1


def get_ce_cat(ce: float) -> str:
    if ce < 20:   return "CE < 20"
    elif ce < 40: return "CE 20-40"
    elif ce < 60: return "CE 40-60"
    else:         return "CE > 60"


def safe_torch_load(path, map_location=None):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


# =============================================================================
# 1. Data loading helpers
# =============================================================================

def build_binned_vectors(
    hdf5_path: str,
    labels_path: str,
    split: str,
    max_peaks: int = 60,
) -> Tuple[np.ndarray, List[str], List[str], List[float]]:
    """Build Binned Cosine vectors (raw features) for given split."""
    print(f"Building Binned vectors for split={split} ...")
    n_bins = int((BINNED_MAX_MZ - BINNED_MIN_MZ) / BINNED_RESOLUTION)

    labels_df = pd.read_csv(labels_path, sep="\t")
    valid_ids = set(labels_df[labels_df["split"] == split]["spec_id"].tolist())

    h5 = h5py.File(hdf5_path, "r")
    meta = h5["metadata"]
    samples = h5["samples"]

    spec_ids = [s.decode() if isinstance(s, bytes) else s for s in meta["spec_ids"][:]]
    inchikeys = [s.decode() if isinstance(s, bytes) else s for s in meta["inchikeys"][:]]
    formulas = [s.decode() if isinstance(s, bytes) else s for s in meta["formulas"][:]]
    collision_energies = meta["collision_energies"][:]

    indices = [i for i, sid in enumerate(spec_ids) if sid in valid_ids]
    print(f"  {len(indices)} spectra in split '{split}'")

    binned_list = []
    out_ik, out_fm, out_ce = [], [], []

    for idx in tqdm(indices, desc="  Binning spectra"):
        grp = samples[f"sample_{idx}"]
        mzs = grp["mzs"][:]
        ints = grp["intensities"][:]

        # keep top max_peaks
        if len(mzs) > max_peaks:
            top = np.argsort(ints)[-max_peaks:]
            mzs, ints = mzs[top], ints[top]

        # bin
        vec = np.zeros(n_bins, dtype=np.float32)
        for mz, intensity in zip(mzs, ints):
            b = int((mz - BINNED_MIN_MZ) / BINNED_RESOLUTION)
            if 0 <= b < n_bins:
                vec[b] = max(vec[b], intensity)

        # L2 normalize
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm
        binned_list.append(vec)

        out_ik.append(inchikeys[idx])
        out_fm.append(formulas[idx])
        out_ce.append(float(collision_energies[idx]))

    h5.close()
    return np.array(binned_list), out_ik, out_fm, out_ce


@torch.no_grad()
def extract_pist_embeddings(
    checkpoint_path: str,
    hdf5_path: str,
    labels_path: str,
    split: str = "test",
    batch_size: int = 256,
    num_workers: int = 4,
) -> Tuple[np.ndarray, List[str], List[str], List[float]]:
    """Extract PiST embeddings."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = safe_torch_load(checkpoint_path, map_location=device)

    config = get_default_config()
    if "config" in checkpoint:
        config.model.embed_dim = checkpoint["config"].get("model_embed_dim", 512)
        config.model.num_layers = checkpoint["config"].get("model_num_layers", 6)

    model = create_model(config.model)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device).eval()

    data_config = DataConfig()
    data_config.max_peaks = 60
    dataset = PiSTDataset(
        hdf5_path=hdf5_path, labels_path=labels_path,
        split=split, config=data_config,
        cache_fingerprints=False, augment=False,
    )
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False,
        collate_fn=pist_collate_fn, num_workers=num_workers,
    )

    all_emb, all_ik, all_fm, all_ce = [], [], [], []
    for batch in tqdm(loader, desc="Extracting PiST embeddings"):
        dev = {k: v.to(device) if isinstance(v, torch.Tensor) else v
               for k, v in batch.items()}
        emb = model.encode(
            mzs=dev["mzs"], log_intensities=dev["log_intensities"],
            neutral_losses=dev["neutral_losses"], ranks=dev["ranks"],
            masks=dev["masks"], collision_energies=dev["collision_energies"],
            precursor_mzs=dev["precursor_mzs"],
            adduct_types=dev["adduct_types"], instruments=dev["instruments"],
        )
        all_emb.append(emb.cpu().numpy())
        all_ik.extend(batch["inchikeys"])
        all_fm.extend(batch["formulas"])
        ce_vals = batch["collision_energies"]
        if isinstance(ce_vals, torch.Tensor):
            all_ce.extend(ce_vals.tolist())
        else:
            all_ce.extend(ce_vals)

    dataset.close()
    embeddings = np.concatenate(all_emb, axis=0)
    embeddings = embeddings / (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-8)
    return embeddings, all_ik, all_fm, [float(c) for c in all_ce]


# =============================================================================
# 2. Reduction
# =============================================================================

def run_reductions(embeddings: np.ndarray, label: str = "") -> Dict[str, np.ndarray]:
    results = {}
    n = len(embeddings)

    print(f"  PCA ({label}, n={n}) ...")
    pca = PCA(n_components=2, random_state=42)
    results["PCA"] = pca.fit_transform(embeddings)

    if HAS_UMAP:
        print(f"  UMAP ({label}, n={n}) ...")
        nn = min(15, n // 2)
        if nn < 2:
            nn = 2
        reducer = umap.UMAP(n_components=2, n_neighbors=nn,
                            min_dist=0.1, random_state=42)
        results["UMAP"] = reducer.fit_transform(embeddings)

    return results


# =============================================================================
# 3. D1 – CE invariance: Raw vs PiST (2x2)
# =============================================================================

def plot_d1_ce_invariance(
    raw_emb: np.ndarray, pist_emb: np.ndarray,
    inchikeys: List[str], collision_energies: List[float],
    output_path: Path, n_compounds: int = 8, min_spectra: int = 6,
):
    print("\n" + "=" * 60)
    print("[D1] CE Invariance: Raw Binned vs PiST Embedding")
    print("=" * 60)

    ik_to_idx = defaultdict(list)
    for i, ik in enumerate(inchikeys):
        ik_to_idx[ik].append(i)

    # select compounds with widest CE range
    candidates = []
    for ik, idxs in ik_to_idx.items():
        if len(idxs) >= min_spectra:
            ces = [collision_energies[i] for i in idxs]
            candidates.append((ik, idxs, max(ces) - min(ces)))
    candidates.sort(key=lambda x: -x[2])
    selected = candidates[:n_compounds]

    if not selected:
        print("  No suitable compounds.")
        return

    sel_idx, sel_ik, sel_ce = [], [], []
    for ik, idxs, _ in selected:
        for i in idxs:
            sel_idx.append(i)
            sel_ik.append(ik)
            sel_ce.append(collision_energies[i])

    unique_iks = [s[0] for s in selected]
    ik_color = {ik: PALETTE[i % len(PALETTE)] for i, ik in enumerate(unique_iks)}

    # reductions for both
    raw_sel = raw_emb[sel_idx]
    pist_sel = pist_emb[sel_idx]
    raw_red = run_reductions(raw_sel, "Raw")
    pist_red = run_reductions(pist_sel, "PiST")

    methods = sorted(set(raw_red.keys()) & set(pist_red.keys()))

    # 2 x N layout: top = Raw, bottom = PiST
    n_methods = len(methods)
    fig, axes = plt.subplots(2, n_methods, figsize=(5 * n_methods, 9))
    if n_methods == 1:
        axes = axes.reshape(2, 1)

    row_labels = ["Raw Binned Features", "PiST Embedding"]
    data_pairs = [raw_red, pist_red]

    for row in range(2):
        for col, method in enumerate(methods):
            ax = axes[row, col]
            coords = data_pairs[row][method]

            for i in range(len(sel_idx)):
                ik = sel_ik[i]
                ce_cat = get_ce_cat(sel_ce[i])
                marker, ms = CE_MARKERS[ce_cat]
                ax.scatter(
                    coords[i, 0], coords[i, 1],
                    c=ik_color[ik], marker=marker, s=ms,
                    alpha=0.85, edgecolors="white", linewidths=0.3, zorder=3,
                )

            ax.set_xlabel(f"{method} 1")
            ax.set_ylabel(f"{method} 2")
            ax.grid(True, alpha=0.15, linewidth=0.5)
            ax.set_axisbelow(True)

            # sub-figure label (a), (b), (c), (d)
            label_char = chr(ord('a') + row * n_methods + col)
            ax.set_title(f"({label_char}) {row_labels[row]} — {method}", fontsize=10)

    # legends
    cpd_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=ik_color[ik],
               markersize=6, label=f"Compound {i+1}")
        for i, ik in enumerate(unique_iks)
    ]
    ce_handles = [
        Line2D([0], [0], marker=m, color="w", markerfacecolor="#555555",
               markersize=5.5, label=lbl)
        for lbl, (m, _) in CE_MARKERS.items()
    ]
    fig.legend(
        handles=cpd_handles + ce_handles,
        loc="center left", bbox_to_anchor=(1.0, 0.5),
        frameon=True, framealpha=0.95, edgecolor="#cccccc",
        title="Legend", title_fontsize=9,
    )

    plt.suptitle(
        "CE Invariance Comparison\n"
        "Top: Raw binned spectral vectors  |  Bottom: PiST learned embeddings\n"
        "(Color = Compound, Shape = Collision Energy Range)",
        fontsize=11, y=1.03,
    )
    plt.tight_layout()
    out = output_path / "d1_ce_invariance.png"
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")


# =============================================================================
# 4. D2 – Isomer discrimination: Raw vs PiST (2x2)
# =============================================================================

def plot_d2_isomer_discrimination(
    raw_emb: np.ndarray, pist_emb: np.ndarray,
    inchikeys: List[str], formulas: List[str],
    collision_energies: List[float],
    output_path: Path, n_formulas: int = 5, min_isomers: int = 3,
):
    print("\n" + "=" * 60)
    print("[D2] Isomer Discrimination: Raw Binned vs PiST Embedding")
    print("=" * 60)

    formula_struct = defaultdict(lambda: defaultdict(list))
    for i, (fm, ik) in enumerate(zip(formulas, inchikeys)):
        formula_struct[fm][ik].append(i)

    iso_formulas = [
        (fm, len(iso), iso) for fm, iso in formula_struct.items()
        if len(iso) >= min_isomers
    ]
    iso_formulas.sort(key=lambda x: -x[1])
    selected = iso_formulas[:n_formulas]

    if not selected:
        print("  No formulas with enough isomers.")
        return

    print(f"  Selected {len(selected)} formulas:")
    for fm, n, _ in selected:
        print(f"    {fm}: {n} isomers")

    # -- Combined plot --
    sel_idx, sel_ik, sel_ce = [], [], []
    for fm, _, isomers in selected:
        for ik, idxs in isomers.items():
            for i in idxs:
                sel_idx.append(i)
                sel_ik.append(ik)
                sel_ce.append(collision_energies[i])

    unique_iks = list(dict.fromkeys(sel_ik))
    if len(unique_iks) <= len(PALETTE):
        ik_color = {ik: PALETTE[i] for i, ik in enumerate(unique_iks)}
    else:
        cmap = plt.cm.get_cmap("tab20", len(unique_iks))
        ik_color = {ik: cmap(i) for i, ik in enumerate(unique_iks)}

    raw_sel = raw_emb[sel_idx]
    pist_sel = pist_emb[sel_idx]
    raw_red = run_reductions(raw_sel, "Raw")
    pist_red = run_reductions(pist_sel, "PiST")

    methods = sorted(set(raw_red.keys()) & set(pist_red.keys()))
    n_methods = len(methods)
    fig, axes = plt.subplots(2, n_methods, figsize=(5 * n_methods, 9))
    if n_methods == 1:
        axes = axes.reshape(2, 1)

    row_labels = ["Raw Binned Features", "PiST Embedding"]
    data_pairs = [raw_red, pist_red]

    for row in range(2):
        for col, method in enumerate(methods):
            ax = axes[row, col]
            coords = data_pairs[row][method]

            for i in range(len(sel_idx)):
                ik = sel_ik[i]
                ce_cat = get_ce_cat(sel_ce[i])
                marker, ms = CE_MARKERS[ce_cat]
                ax.scatter(
                    coords[i, 0], coords[i, 1],
                    c=[ik_color[ik]], marker=marker, s=ms,
                    alpha=0.8, edgecolors="white", linewidths=0.3, zorder=3,
                )

            ax.set_xlabel(f"{method} 1")
            ax.set_ylabel(f"{method} 2")
            ax.grid(True, alpha=0.15, linewidth=0.5)
            ax.set_axisbelow(True)
            label_char = chr(ord('a') + row * n_methods + col)
            ax.set_title(f"({label_char}) {row_labels[row]} — {method}", fontsize=10)

    ce_handles = [
        Line2D([0], [0], marker=m, color="w", markerfacecolor="#555555",
               markersize=5.5, label=lbl)
        for lbl, (m, _) in CE_MARKERS.items()
    ]
    fig.legend(
        handles=ce_handles,
        loc="lower center", bbox_to_anchor=(0.5, -0.04),
        ncol=4, frameon=True, framealpha=0.95, edgecolor="#cccccc",
    )

    plt.suptitle(
        "Isomer Discrimination Comparison\n"
        "Top: Raw binned spectral vectors  |  Bottom: PiST learned embeddings\n"
        "(Color = InChIKey, Shape = Collision Energy Range)",
        fontsize=11, y=1.03,
    )
    plt.tight_layout()
    out = output_path / "d2_isomer_combined.png"
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")

    # -- Per-formula detail: top 3 --
    for fm, n_iso, isomers in selected[:3]:
        f_idx, f_ik, f_ce = [], [], []
        for ik, idxs in isomers.items():
            for i in idxs:
                f_idx.append(i)
                f_ik.append(ik)
                f_ce.append(collision_energies[i])
        if len(f_idx) < 10:
            continue

        f_unique_iks = list(dict.fromkeys(f_ik))
        f_ik_color = {ik: PALETTE[i % len(PALETTE)] for i, ik in enumerate(f_unique_iks)}

        f_raw = raw_emb[f_idx]
        f_pist = pist_emb[f_idx]
        f_raw_red = run_reductions(f_raw, f"Raw-{fm[:10]}")
        f_pist_red = run_reductions(f_pist, f"PiST-{fm[:10]}")

        f_methods = sorted(set(f_raw_red.keys()) & set(f_pist_red.keys()))
        n_m = len(f_methods)
        fig2, axes2 = plt.subplots(2, n_m, figsize=(5 * n_m, 9))
        if n_m == 1:
            axes2 = axes2.reshape(2, 1)

        f_data = [f_raw_red, f_pist_red]
        for row in range(2):
            for col, method in enumerate(f_methods):
                ax = axes2[row, col]
                coords = f_data[row][method]
                for i in range(len(f_idx)):
                    ik = f_ik[i]
                    ce_cat = get_ce_cat(f_ce[i])
                    marker, ms = CE_MARKERS[ce_cat]
                    ax.scatter(
                        coords[i, 0], coords[i, 1],
                        c=[f_ik_color[ik]], marker=marker, s=55,
                        alpha=0.85, edgecolors="black", linewidths=0.4, zorder=3,
                    )
                ax.set_xlabel(f"{method} 1")
                ax.set_ylabel(f"{method} 2")
                ax.grid(True, alpha=0.15, linewidth=0.5)
                ax.set_axisbelow(True)
                label_char = chr(ord('a') + row * n_m + col)
                ax.set_title(f"({label_char}) {row_labels[row]} — {method}", fontsize=10)

        ik_handles = [
            Line2D([0], [0], marker="o", color="w", markerfacecolor=f_ik_color[ik],
                   markersize=6.5, label=f"{ik[:14]}...")
            for ik in f_unique_iks[:10]
        ]
        fig2.legend(
            handles=ik_handles + ce_handles,
            loc="center left", bbox_to_anchor=(1.0, 0.5),
            frameon=True, framealpha=0.95, edgecolor="#cccccc",
            title="Legend", title_fontsize=9,
        )
        plt.suptitle(
            f"Isomers of {fm} ({n_iso} isomers, {len(f_idx)} spectra)\n"
            f"Top: Raw  |  Bottom: PiST",
            fontsize=11, y=1.03,
        )
        plt.tight_layout()
        safe_fm = fm.replace("/", "_").replace("\\", "_")[:25]
        out = output_path / f"d2_isomer_{safe_fm}.png"
        plt.savefig(out, bbox_inches="tight")
        plt.close()
        print(f"  Saved: {out}")


# =============================================================================
# 5. D3 – Ablation radar chart
# =============================================================================

def plot_d3_radar(exp_b_path: str, exp_c_path: str, output_path: Path):
    print("\n" + "=" * 60)
    print("[D3] Ablation Radar Chart")
    print("=" * 60)

    if not os.path.exists(exp_b_path) or not os.path.exists(exp_c_path):
        print("  [SKIP] exp_b or exp_c results not found.")
        return

    with open(exp_b_path) as f:
        exp_b = json.load(f)
    with open(exp_c_path) as f:
        exp_c = json.load(f)

    # rename A4 -> A3 if needed
    for d in [exp_b, exp_c]:
        if "A4" in d and "A3" not in d:
            d["A3"] = d.pop("A4")

    metrics_def = [
        ("Recall@1",              "b", "recall@1",                    1),
        ("Alignment\n(inverted)", "c", "alignment",                  -1),
        ("Uniformity\n(inverted)","c", "uniformity",                 -1),
        ("CE Invariance\n(inverted)", "c", "ce_invariance_avg_distance", -1),
        ("Isomer\nDiscrimination","c", "isomer_discrimination_ratio",  1),
    ]

    variants = [v for v in ["Full", "A1", "A2", "A3"] if v in exp_b and v in exp_c]
    vlabels = {"Full": "Full PiST", "A1": "w/o MDB",
               "A2": "w/o Cond. Emb.", "A3": "w/o Isomer Samp."}
    vcolors = {"Full": "#E64B35", "A1": "#4DBBD5",
               "A2": "#00A087", "A3": "#3C5488"}

    raw = {v: [] for v in variants}
    labels = []
    for name, src, key, direction in metrics_def:
        labels.append(name)
        for v in variants:
            data = exp_b if src == "b" else exp_c
            raw[v].append(data[v].get(key, 0) * direction)

    all_v = np.array([raw[v] for v in variants])
    mins, maxs = all_v.min(0), all_v.max(0)
    rngs = maxs - mins
    rngs[rngs == 0] = 1.0
    norm = {v: (np.array(raw[v]) - mins) / rngs for v in variants}

    n = len(labels)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))
    for v in variants:
        vals = norm[v].tolist() + [norm[v][0]]
        ax.plot(angles, vals, linewidth=1.5, color=vcolors[v], label=vlabels[v])
        ax.fill(angles, vals, alpha=0.08, color=vcolors[v])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0.25", "0.50", "0.75", "1.00"], fontsize=7, color="#666666")
    ax.grid(True, alpha=0.25, linewidth=0.5)

    ax.legend(loc="upper right", bbox_to_anchor=(1.28, 1.12),
              frameon=True, framealpha=0.95, edgecolor="#cccccc")
    plt.title("Ablation: Normalized Multi-Metric Comparison", fontsize=11, pad=20)

    out = output_path / "d3_ablation_radar.png"
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Exp-D: Latent Space Visualization")

    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--hdf5", type=str, default=None)
    parser.add_argument("--labels", type=str, default=None)
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=4)

    parser.add_argument("--embeddings-npz", type=str, default=None,
                        help="Pre-extracted PiST embeddings (.npz)")

    parser.add_argument("--exp-b-json", type=str, default=None)
    parser.add_argument("--exp-c-json", type=str, default=None)

    parser.add_argument("--output-dir", type=str, default="./eva/d")
    parser.add_argument("--n-compounds-ce", type=int, default=8)
    parser.add_argument("--n-formulas-isomer", type=int, default=5)
    parser.add_argument("--skip-d1", action="store_true")
    parser.add_argument("--skip-d2", action="store_true")
    parser.add_argument("--skip-d3", action="store_true")

    args = parser.parse_args()
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")

    # ---- HDF5 + labels are always needed for Binned vectors ----
    need_raw = not args.skip_d1 or not args.skip_d2
    if need_raw and (not args.hdf5 or not args.labels):
        print("ERROR: --hdf5 and --labels are required for D1/D2 (raw feature extraction).")
        sys.exit(1)

    # ---- PiST embeddings ----
    if args.embeddings_npz and os.path.exists(args.embeddings_npz):
        print(f"Loading PiST embeddings from {args.embeddings_npz} ...")
        data = np.load(args.embeddings_npz, allow_pickle=True)
        pist_emb = data["embeddings"]
        inchikeys = data["inchikeys"].tolist()
        formulas = data["formulas"].tolist()
        collision_energies = data["collision_energies"].tolist()
    elif args.checkpoint and args.hdf5 and args.labels:
        pist_emb, inchikeys, formulas, collision_energies = extract_pist_embeddings(
            args.checkpoint, args.hdf5, args.labels,
            args.split, args.batch_size, args.num_workers,
        )
        npz_path = output_path / "embeddings_full.npz"
        np.savez_compressed(
            npz_path, embeddings=pist_emb,
            inchikeys=np.array(inchikeys, dtype=object),
            formulas=np.array(formulas, dtype=object),
            collision_energies=np.array(collision_energies),
        )
        print(f"PiST embeddings saved to {npz_path}")
    else:
        print("ERROR: Provide --embeddings-npz or (--checkpoint + --hdf5 + --labels)")
        sys.exit(1)

    # ---- Raw Binned vectors (same split, same order) ----
    if need_raw:
        raw_emb, raw_ik, raw_fm, raw_ce = build_binned_vectors(
            args.hdf5, args.labels, args.split,
        )
        # verify same order
        if len(raw_ik) != len(inchikeys):
            print(f"WARNING: Raw ({len(raw_ik)}) vs PiST ({len(inchikeys)}) size mismatch!")
            # use min
            n = min(len(raw_ik), len(inchikeys))
            raw_emb = raw_emb[:n]
            pist_emb = pist_emb[:n]
            inchikeys = inchikeys[:n]
            formulas = formulas[:n]
            collision_energies = collision_energies[:n]

    print(f"\nDataset: {len(inchikeys)} spectra, "
          f"{len(set(inchikeys))} compounds, "
          f"PiST dim={pist_emb.shape[1]}, Raw dim={raw_emb.shape[1]}")

    # ---- D1 ----
    if not args.skip_d1:
        plot_d1_ce_invariance(
            raw_emb, pist_emb, inchikeys, collision_energies,
            output_path, n_compounds=args.n_compounds_ce,
        )

    # ---- D2 ----
    if not args.skip_d2:
        plot_d2_isomer_discrimination(
            raw_emb, pist_emb, inchikeys, formulas,
            collision_energies, output_path,
            n_formulas=args.n_formulas_isomer,
        )

    # ---- D3 ----
    if not args.skip_d3:
        b_path = args.exp_b_json or str(Path(__file__).parent / "eva/b/exp_b_results.json")
        c_path = args.exp_c_json or str(Path(__file__).parent / "eva/c/exp_c_results.json")
        plot_d3_radar(b_path, c_path, output_path)

    print(f"\n[DONE] All outputs saved to: {output_path}")


if __name__ == "__main__":
    main()
