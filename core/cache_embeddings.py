"""
cache_embeddings.py - 离线提取 PiST 嵌入并缓存

将真实谱图和 ICEBERG 预测谱图通过冻结的 PiST 编码器提取 512D 嵌入，
按 SMILES 配对后保存为 .npz 文件，供 Adapter 训练/评估使用。

使用方法:
    python cache_embeddings.py --pist-checkpoint ${FIST_LEGACY_ROOT}/SpectralVec/spectral_encoder_v3/experiments/pist_v2/best.pt --real-jsonl ${FIST_LEGACY_ROOT}/SpectralVec_v2/data/cleaned/cleaned_filtered.jsonl --split-indices ${FIST_LEGACY_ROOT}/SpectralVec_v2/data/data_analysis/data_split_indices_threshold3.json --predicted-hdf5 ${FIST_LEGACY_ROOT}/SpectralVec/spectral_encoder_v2/predicted_spectra/train/preds.hdf5 ${FIST_LEGACY_ROOT}/SpectralVec/spectral_encoder_v2/predicted_spectra/val/preds.hdf5 ${FIST_LEGACY_ROOT}/SpectralVec/spectral_encoder_v2/predicted_spectra/test/preds.hdf5 --output-dir ${FIST_LEGACY_ROOT}/SpectralVec/spectral_encoder_v3/experiments/ch4_domain_gap/cache
"""

import os
import sys
import json
import argparse
import warnings
from pathlib import Path
from collections import defaultdict

import numpy as np
import h5py
import torch
from tqdm import tqdm

warnings.filterwarnings("ignore", category=FutureWarning)

sys.path.insert(0, str(Path(__file__).parent))
from config import get_default_config
from models import create_model


def safe_torch_load(path, map_location=None):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


# =============================================================================
# Data Loading (reused from run_ch4_domain_gap.py)
# =============================================================================

def load_real_spectra(jsonl_path, split_path):
    """Load real spectra, keyed by SMILES, with split label."""
    print("[1] Loading real spectra ...")
    with open(split_path) as f:
        splits = json.load(f)

    idx_to_split = {}
    for sname, key in [("train", "train_indices"), ("val", "val_indices"), ("test", "test_indices")]:
        for i in splits.get(key, []):
            idx_to_split[i] = sname

    real = defaultdict(list)
    loaded = 0
    with open(jsonl_path) as f:
        for idx, line in enumerate(tqdm(f, desc="  Reading JSONL")):
            if idx not in idx_to_split:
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
                mz, intensity_log = mz[mask], intensity_log[mask]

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
                "split": idx_to_split[idx],
            })
            loaded += 1

    print(f"  Loaded {loaded:,} spectra, {len(real):,} compounds")
    return dict(real)


def load_predicted_spectra(hdf5_paths):
    """Load ICEBERG predicted spectra, keyed by SMILES → CE."""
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
                            mz, intensity = spec[:, 0], spec[:, 1]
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

                            inchikey = cgrp.attrs.get("ikey", b"")
                            if isinstance(inchikey, bytes):
                                inchikey = inchikey.decode()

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
                                "inchikey": inchikey,
                            }
                            loaded += 1
                        except Exception:
                            continue

    print(f"  Loaded {loaded:,} spectra, {len(predicted):,} compounds")
    return dict(predicted)


# =============================================================================
# PiST Embedding Extraction
# =============================================================================

def spectra_to_pist_input(mz, intensity, max_peaks=60, precursor_mz=300.0, ce=35.0):
    if len(mz) > max_peaks:
        top = np.argsort(intensity)[-max_peaks:]
        top = np.sort(top)
        mz, intensity = mz[top], intensity[top]

    n = len(mz)
    intensity_norm = intensity / intensity.max() if intensity.max() > 0 else intensity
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
    max_n = max(b["n_peaks"] for b in batch)
    bs = len(batch)
    out = {
        "mzs": torch.zeros(bs, max_n),
        "log_intensities": torch.zeros(bs, max_n),
        "neutral_losses": torch.zeros(bs, max_n),
        "ranks": torch.zeros(bs, max_n, dtype=torch.long),
        "masks": torch.zeros(bs, max_n, dtype=torch.bool),
        "collision_energies": torch.zeros(bs),
        "precursor_mzs": torch.zeros(bs),
        "adduct_types": torch.zeros(bs, dtype=torch.long),
        "instruments": torch.zeros(bs, dtype=torch.long),
    }
    for i, b in enumerate(batch):
        n = b["n_peaks"]
        out["mzs"][i, :n] = torch.from_numpy(b["mzs"])
        out["log_intensities"][i, :n] = torch.from_numpy(b["log_intensities"])
        out["neutral_losses"][i, :n] = torch.from_numpy(b["neutral_losses"])
        out["ranks"][i, :n] = torch.from_numpy(b["ranks"])
        out["masks"][i, :n] = True
        out["collision_energies"][i] = b["collision_energy"]
        out["precursor_mzs"][i] = b["precursor_mz"]
    return out


@torch.no_grad()
def extract_embeddings(model, spectra_list, device, batch_size=256):
    inputs = [spectra_to_pist_input(
        sp["mz"], sp["intensity"],
        precursor_mz=sp.get("precursor_mz", 300.0) or 300.0,
        ce=sp.get("collision_energy", 35.0),
    ) for sp in spectra_list]

    all_emb = []
    for start in range(0, len(inputs), batch_size):
        batch = inputs[start:start + batch_size]
        collated = collate_raw_spectra(batch)
        dev = {k: v.to(device) for k, v in collated.items()}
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
    checkpoint = safe_torch_load(checkpoint_path, map_location=device)
    config = get_default_config()
    if "config" in checkpoint:
        config.model.embed_dim = checkpoint["config"].get("model_embed_dim", 512)
        config.model.num_layers = checkpoint["config"].get("model_num_layers", 6)
    model = create_model(config.model)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(device).eval()


# =============================================================================
# Main: Match pairs and extract embeddings
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Cache PiST embeddings for Adapter training")
    parser.add_argument("--pist-checkpoint", type=str, required=True)
    parser.add_argument("--real-jsonl", type=str, required=True)
    parser.add_argument("--split-indices", type=str, required=True)
    parser.add_argument("--predicted-hdf5", type=str, nargs="+", required=True)
    parser.add_argument("--output-dir", type=str, default="./eva/ch4_adapter/cache")
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()

    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Load data
    real = load_real_spectra(args.real_jsonl, args.split_indices)
    predicted = load_predicted_spectra(args.predicted_hdf5)

    matched_smiles = set(real.keys()) & set(predicted.keys())
    print(f"\n[3] Matched compounds: {len(matched_smiles):,}")

    # Build paired samples with split info
    pairs = []
    for smi in matched_smiles:
        for rspec in real[smi]:
            rce = rspec["collision_energy"]
            avail_ces = list(predicted[smi].keys())
            if not avail_ces:
                continue
            best_ce = min(avail_ces, key=lambda c: abs(c - rce))
            pspec = predicted[smi][best_ce]
            pairs.append({
                "real": rspec,
                "pred": pspec,
                "smiles": smi,
                "split": rspec.get("split", "train"),
            })

    print(f"  Total paired spectra: {len(pairs):,}")

    # Split counts
    split_counts = defaultdict(int)
    for p in pairs:
        split_counts[p["split"]] += 1
    for s, c in sorted(split_counts.items()):
        print(f"    {s}: {c:,}")

    # Extract embeddings
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_pist_model(args.pist_checkpoint, device)

    real_specs = [p["real"] for p in pairs]
    pred_specs = [p["pred"] for p in pairs]

    print(f"\n[4] Extracting real embeddings ({len(real_specs):,} spectra) ...")
    real_emb = extract_embeddings(model, real_specs, device, args.batch_size)

    print(f"[5] Extracting predicted embeddings ({len(pred_specs):,} spectra) ...")
    pred_emb = extract_embeddings(model, pred_specs, device, args.batch_size)

    # Build split masks
    splits = np.array([p["split"] for p in pairs])
    smiles_arr = np.array([p["smiles"] for p in pairs])

    # Save
    save_path = output_path / "paired_embeddings.npz"
    np.savez_compressed(
        save_path,
        real_emb=real_emb,
        pred_emb=pred_emb,
        splits=splits,
        smiles=smiles_arr,
    )
    print(f"\n[DONE] Saved to {save_path}")
    print(f"  Shape: real={real_emb.shape}, pred={pred_emb.shape}")
    print(f"  Splits: {dict(split_counts)}")

    # Quick sanity check: mean cosine similarity
    cos_sims = np.sum(real_emb * pred_emb, axis=1)
    print(f"  Mean cosine sim (real, pred): {cos_sims.mean():.4f}")
    for s in ["train", "val", "test"]:
        mask = splits == s
        if mask.sum() > 0:
            print(f"    {s}: mean={cos_sims[mask].mean():.4f}, n={mask.sum()}")


if __name__ == "__main__":
    main()
