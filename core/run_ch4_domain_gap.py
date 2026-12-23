"""
run_ch4_domain_gap.py - Chapter 4.1: 虚拟与真实谱图的域差异分析

功能:
    1. 加载 ICEBERG 预测谱图 (preds.hdf5) 和对应真实谱图 (JSONL)
    2. E1: 谱图层面 cosine similarity 分布 + mirror plot
    3. E2: PiST 嵌入空间 PCA + UMAP 可视化 (Real vs Predicted)
    4. E3: MMD 量化评估

使用方法:
    python run_ch4_domain_gap.py \
        --pist-checkpoint /path/to/best.pt \
        --real-jsonl /path/to/cleaned_filtered.jsonl \
        --split-indices /path/to/data_split_indices_threshold3.json \
        --predicted-hdf5 /path/to/test/preds.hdf5 \
        --output-dir ./eva/ch4_domain_gap

    # 合并多个 predicted HDF5 (train+val+test 全部):
    python run_ch4_domain_gap.py --pist-checkpoint ${FIST_LEGACY_ROOT}/SpectralVec/spectral_encoder_v3/experiments/pist_v2/best.pt --real-jsonl ${FIST_LEGACY_ROOT}/SpectralVec_v2/data/cleaned/cleaned_filtered.jsonl --split-indices ${FIST_LEGACY_ROOT}/SpectralVec_v2/data/data_analysis/data_split_indices_threshold3.json --predicted-hdf5 ${FIST_LEGACY_ROOT}/SpectralVec/spectral_encoder_v2/predicted_spectra/train/preds.hdf5 ${FIST_LEGACY_ROOT}/SpectralVec/spectral_encoder_v2/predicted_spectra/val/preds.hdf5 ${FIST_LEGACY_ROOT}/SpectralVec/spectral_encoder_v2/predicted_spectra/test/preds.hdf5 --output-dir ${FIST_LEGACY_ROOT}/SpectralVec/spectral_encoder_v3/experiments/ch4_domain_gap
"""

"""
run_ch4_domain_gap.py - Chapter 4.1: 虚拟与真实谱图的域差异分析

功能:
    1. 加载 ICEBERG 预测谱图 (preds.hdf5) 和对应真实谱图 (JSONL)
    2. E1: 谱图层面 cosine similarity 分布 + mirror plot
    3. E2: PiST 嵌入空间 PCA + UMAP 可视化 (Real vs Predicted)
    4. E3: MMD 量化评估

使用方法:
    python run_ch4_domain_gap.py \
        --pist-checkpoint /path/to/best.pt \
        --real-jsonl /path/to/cleaned_filtered.jsonl \
        --split-indices /path/to/data_split_indices_threshold3.json \
        --predicted-hdf5 /path/to/test/preds.hdf5 \
        --output-dir ./eva/ch4_domain_gap

    # 合并多个 predicted HDF5 (train+val+test 全部):
    python run_ch4_domain_gap.py --pist-checkpoint ${FIST_LEGACY_ROOT}/SpectralVec/spectral_encoder_v3/experiments/pist_v2/best.pt --real-jsonl ${FIST_LEGACY_ROOT}/SpectralVec_v2/data/cleaned/cleaned_filtered.jsonl --split-indices ${FIST_LEGACY_ROOT}/SpectralVec_v2/data/data_analysis/data_split_indices_threshold3.json --predicted-hdf5 ${FIST_LEGACY_ROOT}/SpectralVec/spectral_encoder_v2/predicted_spectra/train/preds.hdf5 ${FIST_LEGACY_ROOT}/SpectralVec/spectral_encoder_v2/predicted_spectra/val/preds.hdf5 ${FIST_LEGACY_ROOT}/SpectralVec/spectral_encoder_v2/predicted_spectra/test/preds.hdf5  --cache-npz ${FIST_LEGACY_ROOT}/SpectralVec/spectral_encoder_v3/experiments/ch4_domain_gap/cache/paired_embeddings.npz --output-dir ${FIST_LEGACY_ROOT}/SpectralVec/spectral_encoder_v3/experiments/ch4_domain_gap
"""

import os
import sys
import json
import argparse
import warnings
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Tuple, Optional

import numpy as np
import h5py
from tqdm import tqdm

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.decomposition import PCA

try:
    import umap
    HAS_UMAP = True
except ImportError:
    HAS_UMAP = False

import torch
from torch.utils.data import DataLoader

warnings.filterwarnings("ignore", category=FutureWarning)

# ---- Academic style --------------------------------------------------------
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

sys.path.insert(0, str(Path(__file__).parent))
from config import get_default_config, DataConfig
from models import create_model
from pist_dataset import PiSTDataset, pist_collate_fn

# Colors
C_REAL = "#3C5488"      # navy
C_PRED = "#E64B35"      # red
C_REAL_LIGHT = "#8491B4" # slate
C_PRED_LIGHT = "#F39B7F" # salmon


def safe_torch_load(path, map_location=None):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


# =============================================================================
# 1. Data Loading
# =============================================================================

def load_real_spectra(jsonl_path: str, split_path: str) -> Dict[str, List[dict]]:
    """Load real spectra from JSONL, keyed by SMILES."""
    print("[1] Loading real spectra ...")

    with open(split_path) as f:
        splits = json.load(f)
    all_indices = set()
    for key in ["train_indices", "val_indices", "test_indices"]:
        if key in splits:
            all_indices.update(splits[key])
    print(f"  Total indices across all splits: {len(all_indices):,}")

    real = defaultdict(list)
    loaded = 0
    with open(jsonl_path) as f:
        for idx, line in enumerate(tqdm(f, desc="  Reading JSONL")):
            if idx not in all_indices:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue

            smiles = entry.get("smiles", "")
            if not smiles or smiles.lower() in ["none", "null", "nan", ""]:
                continue

            mz = np.array(entry.get("mz", []), dtype=np.float32)
            intensity_log = np.array(entry.get("intensity_log", []), dtype=np.float32)
            mask = np.array(entry.get("mask", []), dtype=bool)

            if len(mask) > 0 and len(mz) == len(mask):
                mz = mz[mask]
                intensity_log = intensity_log[mask]

            valid = (mz > 0) & ~np.isnan(mz) & ~np.isnan(intensity_log)
            mz, intensity_log = mz[valid], intensity_log[valid]
            if len(mz) < 3:
                continue

            intensity = np.expm1(intensity_log)
            if intensity.max() > 0:
                intensity = intensity / intensity.max() * 100

            ce = entry.get("collision_energy", 35)
            try:
                ce = float(ce)
            except:
                ce = 35.0

            precursor_mz = entry.get("precursor_mz", None)
            if precursor_mz is None:
                precursor_mz = entry.get("precursor_mz_raw", 300.0)
            try:
                precursor_mz = float(precursor_mz)
            except:
                precursor_mz = 300.0

            real[smiles].append({
                "mz": mz, "intensity": intensity,
                "smiles": smiles,
                "collision_energy": ce,
                "precursor_mz": precursor_mz,
                "adduct": entry.get("adduct_standardized", ""),
            })
            loaded += 1

    print(f"  Loaded {loaded:,} spectra, {len(real):,} compounds")
    return dict(real)


def load_predicted_spectra(hdf5_paths: List[str]) -> Dict[str, Dict[float, dict]]:
    """Load ICEBERG predicted spectra from one or more HDF5 files."""
    print(f"[2] Loading predicted spectra from {len(hdf5_paths)} file(s) ...")

    predicted = defaultdict(dict)
    loaded = 0

    for hpath in hdf5_paths:
        print(f"  File: {hpath}")
        with h5py.File(hpath, "r") as f:
            for top_key in tqdm(list(f.keys()), desc="    Processing"):
                grp = f[top_key]
                if not isinstance(grp, h5py.Group):
                    continue
                for ikey_name in grp.keys():
                    igrp = grp[ikey_name]
                    if not isinstance(igrp, h5py.Group):
                        continue
                    for ce_name in igrp.keys():
                        cgrp = igrp[ce_name]
                        if not isinstance(cgrp, h5py.Group) or "spec" not in cgrp:
                            continue
                        try:
                            spec = np.array(cgrp["spec"])
                            if spec.ndim != 2 or spec.shape[1] != 2:
                                continue
                            mz = spec[:, 0]
                            intensity = spec[:, 1]
                            valid = (mz > 0) & (intensity > 0) & ~np.isnan(mz) & ~np.isnan(intensity)
                            mz, intensity = mz[valid], intensity[valid]
                            if len(mz) < 3:
                                continue
                            if intensity.max() > 0:
                                intensity = intensity / intensity.max() * 100

                            smiles = cgrp.attrs.get("smiles", b"")
                            if isinstance(smiles, bytes):
                                smiles = smiles.decode()
                            if not smiles:
                                continue

                            ce_val = 35.0
                            if ce_name.startswith("collision "):
                                try:
                                    ce_val = float(ce_name.split()[-1])
                                except:
                                    pass

                            predicted[smiles][ce_val] = {
                                "mz": mz.astype(np.float32),
                                "intensity": intensity.astype(np.float32),
                                "smiles": smiles,
                                "collision_energy": ce_val,
                            }
                            loaded += 1
                        except Exception:
                            continue

    print(f"  Loaded {loaded:,} spectra, {len(predicted):,} compounds")
    return dict(predicted)


def match_pairs(real: dict, predicted: dict) -> List[dict]:
    """Match real-predicted pairs by SMILES + closest CE."""
    matched = set(real.keys()) & set(predicted.keys())
    print(f"[3] Matched compounds: {len(matched):,}")

    pairs = []
    for smi in matched:
        for rspec in real[smi]:
            rce = rspec["collision_energy"]
            avail_ces = list(predicted[smi].keys())
            if not avail_ces:
                continue
            best_ce = min(avail_ces, key=lambda c: abs(c - rce))
            pspec = predicted[smi][best_ce]
            pairs.append({"real": rspec, "pred": pspec, "smiles": smi})
    print(f"  Total matched pairs: {len(pairs):,}")
    return pairs


# =============================================================================
# 2. Spectral-level analysis
# =============================================================================

def bin_spectrum(mz, intensity, bin_size=0.1, mz_max=1500.0):
    n_bins = int(mz_max / bin_size)
    vec = np.zeros(n_bins, dtype=np.float32)
    for m, i in zip(mz, intensity):
        b = int(m / bin_size)
        if 0 <= b < n_bins:
            vec[b] = max(vec[b], i)
    return vec


def cosine_sim(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def run_spectral_analysis(pairs: list, output_path: Path):
    """E1: cosine similarity distribution + mirror plots."""
    print("\n[E1] Spectral-level domain gap analysis ...")

    sims = []
    for p in tqdm(pairs, desc="  Computing cosine sims"):
        rv = bin_spectrum(p["real"]["mz"], p["real"]["intensity"])
        pv = bin_spectrum(p["pred"]["mz"], p["pred"]["intensity"])
        s = cosine_sim(rv, pv)
        p["cosine_sim"] = s
        sims.append(s)

    sims = np.array(sims)
    stats = {
        "n_pairs": len(sims),
        "mean": float(np.mean(sims)),
        "std": float(np.std(sims)),
        "median": float(np.median(sims)),
        "min": float(np.min(sims)),
        "max": float(np.max(sims)),
        "pct_below_0.3": float(np.mean(sims < 0.3)),
        "pct_0.3_0.6": float(np.mean((sims >= 0.3) & (sims < 0.6))),
        "pct_0.6_0.8": float(np.mean((sims >= 0.6) & (sims < 0.8))),
        "pct_above_0.8": float(np.mean(sims >= 0.8)),
    }
    print(f"  Cosine similarity: mean={stats['mean']:.4f}, "
          f"median={stats['median']:.4f}, std={stats['std']:.4f}")

    with open(output_path / "spectral_similarity_stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    # ---- Histogram ----
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.hist(sims, bins=30, color=C_REAL, edgecolor="white", alpha=0.85, linewidth=0.5)
    ax.axvline(np.mean(sims), color=C_PRED, ls="--", lw=1.5,
               label=f"Mean = {np.mean(sims):.3f}")
    ax.axvline(np.median(sims), color="#00A087", ls=":", lw=1.5,
               label=f"Median = {np.median(sims):.3f}")
    ax.set_xlabel("Binned Cosine Similarity")
    ax.set_ylabel("Count")
    ax.set_title("Real vs ICEBERG Predicted: Spectral Similarity Distribution")
    ax.legend(frameon=True, framealpha=0.9)
    ax.grid(True, alpha=0.15)
    plt.tight_layout()
    plt.savefig(output_path / "e1_cosine_distribution.png", bbox_inches="tight")
    plt.close()

    # ---- Mirror plots: best + worst + mid-range ----
    sorted_pairs = sorted(pairs, key=lambda x: x.get("cosine_sim", 0))
    worst = sorted_pairs[0]
    best = sorted_pairs[-1]

    # Find representative pairs at specific similarity ranges
    def find_pair_in_range(sorted_list, lo, hi):
        """Find pair closest to midpoint of [lo, hi]."""
        target = (lo + hi) / 2
        candidates = [p for p in sorted_list if lo <= p.get("cosine_sim", 0) < hi]
        if not candidates:
            return None
        return min(candidates, key=lambda p: abs(p["cosine_sim"] - target))

    mid_high = find_pair_in_range(sorted_pairs, 0.6, 0.7)   # moderate-high
    mid_low = find_pair_in_range(sorted_pairs, 0.3, 0.4)     # moderate-low

    # Build mirror plot list
    mirror_items = [
        (best, "High Similarity"),
        (worst, "Low Similarity"),
    ]
    if mid_high is not None:
        mirror_items.append((mid_high, "Moderate-High (0.6–0.7)"))
    if mid_low is not None:
        mirror_items.append((mid_low, "Moderate-Low (0.3–0.4)"))

    n_plots = len(mirror_items)
    fig, axes = plt.subplots(n_plots, 1, figsize=(8, 3.5 * n_plots))
    if n_plots == 1:
        axes = [axes]

    for ax, (pair, label) in zip(axes, mirror_items):
        rmz, rint = pair["real"]["mz"], pair["real"]["intensity"]
        pmz, pint = pair["pred"]["mz"], pair["pred"]["intensity"]
        cs = pair.get("cosine_sim", 0)

        ax.vlines(rmz, 0, rint, color=C_REAL, alpha=0.8, lw=1.0, label="Experimental")
        ax.vlines(pmz, 0, -pint, color=C_PRED, alpha=0.8, lw=1.0, label="ICEBERG Predicted")
        ax.axhline(0, color="black", lw=0.5)
        ax.set_xlabel("m/z")
        ax.set_ylabel("Relative Intensity (%)")
        max_mz = max(rmz.max() if len(rmz) else 0, pmz.max() if len(pmz) else 0) + 30
        ax.set_xlim(0, min(1500, max_mz))
        ax.set_ylim(-110, 110)
        ax.legend(loc="upper right", fontsize=7)
        ax.grid(True, alpha=0.15)
        ax.set_title(f"{label}  (Cosine = {cs:.4f})", fontsize=10)

    plt.suptitle("Mirror Plot: Experimental vs ICEBERG Predicted Spectra", fontsize=11, y=1.01)
    plt.tight_layout()
    plt.savefig(output_path / "e1_mirror_plots.png", bbox_inches="tight")
    plt.close()
    print(f"  Saved: e1_cosine_distribution.png, e1_mirror_plots.png")

    return sims


# =============================================================================
# 3. PiST Embedding Extraction
# =============================================================================

def spectra_to_pist_input(mz, intensity, max_peaks=60, precursor_mz=300.0, ce=35.0):
    """Convert raw mz/intensity to PiST model input tensors."""
    # sort by intensity descending, keep top max_peaks
    if len(mz) > max_peaks:
        top = np.argsort(intensity)[-max_peaks:]
        top = np.sort(top)
        mz = mz[top]
        intensity = intensity[top]

    n = len(mz)
    # normalize intensity to [0, 1]
    if intensity.max() > 0:
        intensity_norm = intensity / intensity.max()
    else:
        intensity_norm = intensity

    log_int = np.log1p(intensity_norm).astype(np.float32)
    neutral_losses = np.maximum(precursor_mz - mz, 0).astype(np.float32)
    ranks = np.arange(1, n + 1, dtype=np.int64)

    return {
        "mzs": mz.astype(np.float32),
        "log_intensities": log_int,
        "neutral_losses": neutral_losses,
        "ranks": ranks,
        "n_peaks": n,
        "precursor_mz": float(precursor_mz),
        "collision_energy": float(ce),
        "adduct_type": 0,
        "instrument": 0,
    }


def collate_raw_spectra(batch):
    """Collate function for raw spectra dicts."""
    max_n = max(b["n_peaks"] for b in batch)
    bs = len(batch)

    mzs = torch.zeros(bs, max_n)
    log_int = torch.zeros(bs, max_n)
    nls = torch.zeros(bs, max_n)
    ranks = torch.zeros(bs, max_n, dtype=torch.long)
    masks = torch.zeros(bs, max_n, dtype=torch.bool)
    ces = torch.zeros(bs)
    pmzs = torch.zeros(bs)
    adducts = torch.zeros(bs, dtype=torch.long)
    instruments = torch.zeros(bs, dtype=torch.long)

    for i, b in enumerate(batch):
        n = b["n_peaks"]
        mzs[i, :n] = torch.from_numpy(b["mzs"])
        log_int[i, :n] = torch.from_numpy(b["log_intensities"])
        nls[i, :n] = torch.from_numpy(b["neutral_losses"])
        ranks[i, :n] = torch.from_numpy(b["ranks"])
        masks[i, :n] = True
        ces[i] = b["collision_energy"]
        pmzs[i] = b["precursor_mz"]
        adducts[i] = b["adduct_type"]
        instruments[i] = b["instrument"]

    return {
        "mzs": mzs, "log_intensities": log_int,
        "neutral_losses": nls, "ranks": ranks, "masks": masks,
        "collision_energies": ces, "precursor_mzs": pmzs,
        "adduct_types": adducts, "instruments": instruments,
    }


@torch.no_grad()
def extract_embeddings_from_raw(model, spectra_list, device, batch_size=256):
    """Extract PiST embeddings from raw spectra dicts."""
    # Prepare data
    inputs = []
    for sp in spectra_list:
        pmz = sp.get("precursor_mz", 300.0)
        if pmz is None or pmz <= 0:
            pmz = 300.0
        inp = spectra_to_pist_input(
            sp["mz"], sp["intensity"],
            precursor_mz=pmz,
            ce=sp.get("collision_energy", 35.0),
        )
        inputs.append(inp)

    all_emb = []
    for start in range(0, len(inputs), batch_size):
        batch = inputs[start : start + batch_size]
        collated = collate_raw_spectra(batch)
        dev = {k: v.to(device) if isinstance(v, torch.Tensor) else v
               for k, v in collated.items()}
        emb = model.encode(
            mzs=dev["mzs"], log_intensities=dev["log_intensities"],
            neutral_losses=dev["neutral_losses"], ranks=dev["ranks"],
            masks=dev["masks"], collision_energies=dev["collision_energies"],
            precursor_mzs=dev["precursor_mzs"],
            adduct_types=dev["adduct_types"], instruments=dev["instruments"],
        )
        all_emb.append(emb.cpu().numpy())

    embeddings = np.concatenate(all_emb, axis=0)
    embeddings = embeddings / (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-8)
    return embeddings


def load_pist_model(checkpoint_path, device):
    """Load PiST model from checkpoint."""
    checkpoint = safe_torch_load(checkpoint_path, map_location=device)
    config = get_default_config()
    if "config" in checkpoint:
        config.model.embed_dim = checkpoint["config"].get("model_embed_dim", 512)
        config.model.num_layers = checkpoint["config"].get("model_num_layers", 6)
    model = create_model(config.model)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(device).eval()


# =============================================================================
# 4. E2: Embedding space visualization
# =============================================================================

def run_embedding_analysis(pairs, checkpoint_path, output_path, max_pairs=5000,
                           cache_npz=None):
    """E2: PCA + UMAP of Real vs Predicted in PiST embedding space."""
    print(f"\n[E2] Embedding space domain gap visualization ...")

    if cache_npz and Path(cache_npz).exists():
        # ---- 从离线缓存加载嵌入 (与 cache_embeddings.py 完全一致) ----
        print(f"  Loading cached embeddings from: {cache_npz}")
        data = np.load(cache_npz, allow_pickle=True)
        all_real_emb = data["real_emb"]
        all_pred_emb = data["pred_emb"]
        # 子采样
        n_total = len(all_real_emb)
        if n_total > max_pairs:
            rng = np.random.RandomState(42)
            idx = rng.choice(n_total, max_pairs, replace=False)
            real_emb = all_real_emb[idx]
            pred_emb = all_pred_emb[idx]
        else:
            real_emb = all_real_emb
            pred_emb = all_pred_emb
        n = len(real_emb)
        print(f"  Using {n} pairs from cache (total={n_total})")
    else:
        # ---- 在线提取嵌入 ----
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = load_pist_model(checkpoint_path, device)

        # Subsample if too many
        if len(pairs) > max_pairs:
            rng = np.random.RandomState(42)
            idx = rng.choice(len(pairs), max_pairs, replace=False)
            pairs_sub = [pairs[i] for i in idx]
        else:
            pairs_sub = pairs

        n = len(pairs_sub)
        print(f"  Processing {n} pairs ...")

        real_specs = [p["real"] for p in pairs_sub]
        pred_specs = [p["pred"] for p in pairs_sub]

        print("  Extracting real embeddings ...")
        real_emb = extract_embeddings_from_raw(model, real_specs, device)
        print("  Extracting predicted embeddings ...")
        pred_emb = extract_embeddings_from_raw(model, pred_specs, device)

    # Save embeddings
    np.savez_compressed(
        output_path / "domain_embeddings.npz",
        real=real_emb, predicted=pred_emb,
    )

    # Combine for joint reduction
    combined = np.vstack([real_emb, pred_emb])
    labels = np.array(["Real"] * n + ["Predicted"] * n)

    # ---- PCA ----
    print("  Running PCA ...")
    pca = PCA(n_components=2, random_state=42)
    pca_coords = pca.fit_transform(combined)

    # ---- UMAP ----
    methods = {"PCA": pca_coords}
    if HAS_UMAP:
        print("  Running UMAP ...")
        reducer = umap.UMAP(n_components=2, n_neighbors=15,
                            min_dist=0.1, random_state=42)
        methods["UMAP"] = reducer.fit_transform(combined)

    # ---- Plot ----
    n_methods = len(methods)
    fig, axes = plt.subplots(1, n_methods, figsize=(5.5 * n_methods, 5))
    if n_methods == 1:
        axes = [axes]

    for ax, (method, coords) in zip(axes, methods.items()):
        real_c = coords[:n]
        pred_c = coords[n:]

        ax.scatter(pred_c[:, 0], pred_c[:, 1],
                   c=C_PRED, s=8, alpha=0.35, label="ICEBERG Predicted",
                   edgecolors="none", zorder=2)
        ax.scatter(real_c[:, 0], real_c[:, 1],
                   c=C_REAL, s=8, alpha=0.35, label="Experimental (Real)",
                   edgecolors="none", zorder=3)

        ax.set_xlabel(f"{method} 1")
        ax.set_ylabel(f"{method} 2")
        ax.set_title(f"{method}")
        ax.grid(True, alpha=0.15, linewidth=0.5)
        ax.set_axisbelow(True)
        ax.legend(markerscale=3, frameon=True, framealpha=0.95, loc="best")

    plt.suptitle(
        "Domain Gap in PiST Embedding Space\n"
        "Experimental Spectra vs ICEBERG Predicted Spectra",
        fontsize=11, y=1.02,
    )
    plt.tight_layout()
    plt.savefig(output_path / "e2_embedding_domain_gap.png", bbox_inches="tight")
    plt.close()
    print(f"  Saved: e2_embedding_domain_gap.png")

    # ---- MMD ----
    print("  Computing MMD ...")
    mmd_val, mmd_p = compute_mmd(real_emb, pred_emb)
    print(f"  MMD = {mmd_val:.6f}, p-value = {mmd_p:.6f}")

    # Same-domain baseline: split real in half
    half = n // 2
    mmd_same, _ = compute_mmd(real_emb[:half], real_emb[half:])
    print(f"  Same-domain MMD (real vs real) = {mmd_same:.6f}")

    mmd_results = {
        "cross_domain_mmd": float(mmd_val),
        "cross_domain_p_value": float(mmd_p),
        "same_domain_mmd": float(mmd_same),
        "n_real": int(n),
        "n_predicted": int(n),
    }
    with open(output_path / "mmd_results.json", "w") as f:
        json.dump(mmd_results, f, indent=2)
    print(f"  Saved: mmd_results.json")

    return real_emb, pred_emb


# =============================================================================
# 5. MMD Computation
# =============================================================================

def rbf_kernel(X, Y, sigma):
    """RBF kernel between two sets of vectors."""
    XX = np.sum(X ** 2, axis=1, keepdims=True)
    YY = np.sum(Y ** 2, axis=1, keepdims=True)
    D2 = XX + YY.T - 2 * X @ Y.T
    return np.exp(-D2 / (2 * sigma ** 2))


def compute_mmd(X, Y, n_perms=500):
    """
    Compute MMD^2 with RBF kernel + permutation test.
    Uses median heuristic for bandwidth.
    """
    n = min(len(X), len(Y), 2000)  # subsample for speed
    rng = np.random.RandomState(42)
    if len(X) > n:
        X = X[rng.choice(len(X), n, replace=False)]
    if len(Y) > n:
        Y = Y[rng.choice(len(Y), n, replace=False)]

    combined = np.vstack([X, Y])
    # median heuristic
    from scipy.spatial.distance import pdist
    dists = pdist(combined[:500])
    sigma = np.median(dists)
    if sigma < 1e-6:
        sigma = 1.0

    Kxx = rbf_kernel(X, X, sigma)
    Kyy = rbf_kernel(Y, Y, sigma)
    Kxy = rbf_kernel(X, Y, sigma)

    nx, ny = len(X), len(Y)
    mmd2 = (Kxx.sum() / (nx * nx) + Kyy.sum() / (ny * ny)
            - 2 * Kxy.sum() / (nx * ny))

    # permutation test
    all_data = np.vstack([X, Y])
    count = 0
    for _ in range(n_perms):
        perm = rng.permutation(nx + ny)
        Xp = all_data[perm[:nx]]
        Yp = all_data[perm[nx:]]
        Kxxp = rbf_kernel(Xp, Xp, sigma)
        Kyyp = rbf_kernel(Yp, Yp, sigma)
        Kxyp = rbf_kernel(Xp, Yp, sigma)
        mmd2_perm = (Kxxp.sum() / (nx * nx) + Kyyp.sum() / (ny * ny)
                     - 2 * Kxyp.sum() / (nx * ny))
        if mmd2_perm >= mmd2:
            count += 1
    p_value = count / n_perms

    return float(mmd2), float(p_value)


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Ch4.1: Domain Gap Analysis")

    parser.add_argument("--real-jsonl", type=str, required=True,
                        help="Path to cleaned_filtered.jsonl")
    parser.add_argument("--split-indices", type=str, required=True,
                        help="Path to data_split_indices_threshold3.json")
    parser.add_argument("--predicted-hdf5", type=str, nargs="+", required=True,
                        help="Path(s) to ICEBERG preds.hdf5 files")
    parser.add_argument("--pist-checkpoint", type=str, default=None,
                        help="PiST checkpoint for embedding extraction")
    parser.add_argument("--cache-npz", type=str, default=None,
                        help="Path to cached paired_embeddings.npz (from cache_embeddings.py). "
                             "If provided, skip online encoding and load from cache for consistent results.")
    parser.add_argument("--output-dir", type=str, default="./eva/ch4_domain_gap")
    parser.add_argument("--max-pairs", type=int, default=5000,
                        help="Max pairs for embedding visualization")

    args = parser.parse_args()
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # ---- Load data ----
    real = load_real_spectra(args.real_jsonl, args.split_indices)
    predicted = load_predicted_spectra(args.predicted_hdf5)
    pairs = match_pairs(real, predicted)

    if len(pairs) == 0:
        print("[ERROR] No matched pairs. Check SMILES consistency.")
        sys.exit(1)

    # ---- E1: Spectral similarity ----
    sims = run_spectral_analysis(pairs, output_path)

    # ---- E2+E3: Embedding + MMD ----
    if args.cache_npz or args.pist_checkpoint:
        run_embedding_analysis(pairs, args.pist_checkpoint, output_path,
                               max_pairs=args.max_pairs,
                               cache_npz=args.cache_npz)
    else:
        print("\n[SKIP] No --pist-checkpoint or --cache-npz provided, skipping E2/E3.")

    print(f"\n[DONE] Results saved to: {output_path}")


if __name__ == "__main__":
    main()
