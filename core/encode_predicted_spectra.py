import os
import sys
import json
import gc
import argparse
import logging
from pathlib import Path
from typing import List, Dict, Optional, Iterable, Any

import numpy as np
import pandas as pd
import h5py
import torch
from torch.utils.data import IterableDataset, DataLoader, get_worker_info
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
from config import get_default_config
from models import create_model
from train_adapter import BottleneckAdapter, MLPAdapter, LinearAdapter
from pist_dataset import PiSTDataset, pist_collate_fn

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)


def safe_torch_load(path, map_location=None):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def _decode_attr(x: Any) -> str:
    if isinstance(x, bytes):
        return x.decode(errors="ignore")
    if x is None:
        return ""
    return str(x)


def _to_float(x, default=np.nan):
    try:
        return float(x)
    except Exception:
        return float(default)


def build_label_lookup(label_paths: List[str]) -> Dict[str, Dict]:
    """
    支持两类表头:
    1) nist labels: dataset,spec,name,formula,ionization,smiles,inchikey,precursor,...
    2) hmdb labels: spec,name,formula,ionization,smiles,inchikey,precursor,...,hmdb_id
    """
    lookup = {}
    ik14_to_precursor = {}

    for p in label_paths:
        if not p:
            continue
        if not os.path.exists(p):
            logging.warning(f"Label file not found, skip: {p}")
            continue

        logging.info(f"Loading labels: {p}")
        df = pd.read_csv(p, sep="\t")

        if "spec" not in df.columns:
            logging.warning(f"Label file missing 'spec' column: {p}")
            continue

        for _, row in df.iterrows():
            spec = str(row.get("spec", "")).strip()
            if not spec:
                continue

            rec = {
                "spec": spec,
                "formula": str(row.get("formula", "")).strip(),
                "adduct": str(row.get("ionization", "")).strip(),
                "smiles": str(row.get("smiles", "")).strip(),
                "inchikey": str(row.get("inchikey", "")).strip(),
                "precursor_mz": _to_float(row.get("precursor", np.nan), np.nan),
            }

            # 主键: spec
            lookup[spec] = rec

            # 冗余主键: 如果存在 pred_ 前缀形式也存一份
            lookup[f"pred_{spec}"] = rec

            ik = rec["inchikey"]
            pmz = rec["precursor_mz"]
            if ik and np.isfinite(pmz):
                ik14 = ik[:14]
                # 同 ik14 可能多个值，这里保留最后一个；如果你想更稳可改为中位数
                ik14_to_precursor[ik14] = pmz

    logging.info(f"Label lookup entries: {len(lookup):,}")
    logging.info(f"InChIKey14->precursor entries: {len(ik14_to_precursor):,}")
    return {"spec_lookup": lookup, "ik14_lookup": ik14_to_precursor}


def build_ik14_lookup_from_hdf5(nist_hdf5_path: str) -> Dict[str, float]:
    """
    从 nist20_processed.hdf5 构建 ik14 -> precursor_mz 中位数查表（用于兜底）
    """
    if not nist_hdf5_path or (not os.path.exists(nist_hdf5_path)):
        return {}

    logging.info(f"Building fallback ik14->precursor map from: {nist_hdf5_path}")
    from collections import defaultdict

    buckets = defaultdict(list)
    with h5py.File(nist_hdf5_path, "r") as f:
        meta = f["metadata"]
        inchikeys = [s.decode() if isinstance(s, bytes) else s for s in meta["inchikeys"][:]]
        precursor = meta["precursor_mzs"][:]

    for ik, mz in zip(inchikeys, precursor):
        if ik:
            buckets[ik[:14]].append(float(mz))

    out = {}
    for ik14, vals in buckets.items():
        out[ik14] = float(np.median(vals))
    logging.info(f"Fallback map size: {len(out):,}")
    return out


def _parse_single_iceberg_spectrum(
    spec: np.ndarray,
    ce_grp: h5py.Group,
    top_key: str,
    ikey_name: str,
    ce_name: str,
    max_peaks: int,
    intensity_threshold: float,
    label_rec: Optional[Dict],
    ik14_fallback_lookup: Optional[Dict[str, float]],
) -> Optional[Dict]:
    if spec.ndim != 2 or spec.shape[1] != 2:
        return None

    mzs = spec[:, 0].astype(np.float32, copy=False)
    intensities = spec[:, 1].astype(np.float32, copy=False)

    valid = (mzs > 0) & (intensities > 0) & ~np.isnan(mzs) & ~np.isnan(intensities)
    if not np.any(valid):
        return None
    mzs = mzs[valid]
    intensities = intensities[valid]

    if mzs.size < 2:
        return None

    max_int = float(intensities.max())
    if max_int <= 0:
        return None
    rel_int = intensities / max_int

    keep = rel_int >= intensity_threshold
    if not np.any(keep):
        return None
    mzs = mzs[keep]
    rel_int = rel_int[keep]

    if mzs.size < 2:
        return None

    if mzs.size > max_peaks:
        idx = np.argpartition(rel_int, -max_peaks)[-max_peaks:]
        mzs = mzs[idx]
        rel_int = rel_int[idx]

    order = np.argsort(mzs)
    mzs = mzs[order]
    rel_int = rel_int[order]

    # attrs
    attr_smiles = _decode_attr(ce_grp.attrs.get("smiles", ""))
    attr_inchikey = _decode_attr(ce_grp.attrs.get("ikey", ""))
    if not attr_inchikey and ikey_name.startswith("ikey "):
        attr_inchikey = ikey_name[5:]

    attr_precursor = _to_float(ce_grp.attrs.get("precursor_mz", np.nan), np.nan)

    ce_val = 35.0
    if ce_name.startswith("collision "):
        try:
            ce_val = float(ce_name.split()[-1])
        except Exception:
            pass

    # label
    lb_smiles = label_rec.get("smiles", "") if label_rec else ""
    lb_inchikey = label_rec.get("inchikey", "") if label_rec else ""
    lb_formula = label_rec.get("formula", "") if label_rec else ""
    lb_adduct = label_rec.get("adduct", "") if label_rec else ""
    lb_precursor = _to_float(label_rec.get("precursor_mz", np.nan), np.nan) if label_rec else np.nan

    inchikey = lb_inchikey if lb_inchikey else attr_inchikey
    smiles = lb_smiles if lb_smiles else attr_smiles

    # precursor 优先级: label > attr > ik14_lookup > 300.0
    precursor_mz = np.nan
    if np.isfinite(lb_precursor):
        precursor_mz = lb_precursor
    elif np.isfinite(attr_precursor) and attr_precursor > 0:
        precursor_mz = attr_precursor
    else:
        if inchikey and ik14_fallback_lookup:
            precursor_mz = ik14_fallback_lookup.get(inchikey[:14], np.nan)

    if not np.isfinite(precursor_mz) or precursor_mz <= 0:
        precursor_mz = 300.0

    log_int = np.log1p(rel_int).astype(np.float32, copy=False)
    neutral_losses = np.maximum(precursor_mz - mzs, 0.0).astype(np.float32, copy=False)
    ranks = np.arange(1, mzs.size + 1, dtype=np.int64)

    return {
        "identifier": f"{top_key}/{ikey_name}/{ce_name}",
        "smiles": smiles,
        "inchikey": inchikey,
        "formula": lb_formula,
        "adduct": lb_adduct,
        "precursor_mz": float(precursor_mz),
        "collision_energy": float(ce_val),
        "mzs": mzs.astype(np.float32, copy=False),
        "log_intensities": log_int,
        "neutral_losses": neutral_losses,
        "ranks": ranks,
        "n_peaks": int(mzs.size),
    }


class ICEBERGPredictedStreamDataset(IterableDataset):
    def __init__(
        self,
        hdf5_paths: List[str],
        max_peaks: int = 60,
        intensity_threshold: float = 0.001,
        spec_label_lookup: Optional[Dict[str, Dict]] = None,
        ik14_fallback_lookup: Optional[Dict[str, float]] = None,
    ):
        super().__init__()
        self.hdf5_paths = list(hdf5_paths)
        self.max_peaks = max_peaks
        self.intensity_threshold = intensity_threshold
        self.spec_label_lookup = spec_label_lookup or {}
        self.ik14_fallback_lookup = ik14_fallback_lookup or {}

    def _iter_single_file(self, hdf5_path: str):
        with h5py.File(hdf5_path, "r") as f:
            for top_key in f.keys():
                top_grp = f[top_key]
                if not isinstance(top_grp, h5py.Group):
                    continue

                # pred_nist_xxx -> nist_xxx
                spec_name = top_key[5:] if top_key.startswith("pred_") else top_key
                label_rec = self.spec_label_lookup.get(spec_name, self.spec_label_lookup.get(top_key))

                for ikey_name in top_grp.keys():
                    ikey_grp = top_grp[ikey_name]
                    if not isinstance(ikey_grp, h5py.Group):
                        continue

                    for ce_name in ikey_grp.keys():
                        ce_grp = ikey_grp[ce_name]
                        if not isinstance(ce_grp, h5py.Group) or ("spec" not in ce_grp):
                            continue

                        dset = ce_grp["spec"]
                        if getattr(dset, "ndim", 0) != 2 or dset.shape[1] != 2:
                            continue

                        try:
                            spec = dset[()]
                        except Exception:
                            continue

                        rec = _parse_single_iceberg_spectrum(
                            spec=spec,
                            ce_grp=ce_grp,
                            top_key=top_key,
                            ikey_name=ikey_name,
                            ce_name=ce_name,
                            max_peaks=self.max_peaks,
                            intensity_threshold=self.intensity_threshold,
                            label_rec=label_rec,
                            ik14_fallback_lookup=self.ik14_fallback_lookup,
                        )
                        if rec is None:
                            continue
                        rec["source_file"] = hdf5_path
                        yield rec

    def __iter__(self):
        worker = get_worker_info()
        if worker is None:
            paths = self.hdf5_paths
        else:
            # 按文件分片，避免多 worker 重复读取
            wid = worker.id
            wnum = worker.num_workers
            paths = [p for i, p in enumerate(self.hdf5_paths) if i % wnum == wid]

        for p in paths:
            if not os.path.exists(p):
                logging.warning(f"Input HDF5 not found, skip: {p}")
                continue
            logging.info(f"Streaming ICEBERG file: {p}")
            yield from self._iter_single_file(p)


class NIST20RealStreamDataset(IterableDataset):
    """
    仅用于 mode=nist20，直接复用 PiSTDataset 的 split 逻辑，
    然后转成与 predicted_collate_fn 一致字段。
    """
    def __init__(self, hdf5_path: str, labels_path: str, split: str):
        super().__init__()
        data_cfg = type("obj", (), {"max_peaks": 60})()
        self.ds = PiSTDataset(
            hdf5_path=hdf5_path,
            labels_path=labels_path,
            split=split,
            config=data_cfg,
            cache_fingerprints=False,
            augment=False,
        )

    def __iter__(self):
        for i in range(len(self.ds)):
            s = self.ds[i]
            yield {
                "identifier": s["spec_id"],
                "source_file": "nist20_real",
                "smiles": s["smiles"],
                "inchikey": s["inchikey"],
                "formula": s.get("formula", ""),
                "adduct": "",
                "precursor_mz": float(s["precursor_mz"]),
                "collision_energy": float(s["collision_energy"]),
                "mzs": s["mzs"],
                "log_intensities": s["log_intensities"],
                "neutral_losses": s["neutral_losses"],
                "ranks": s["ranks"],
                "n_peaks": int(s["n_peaks"]),
            }

    def close(self):
        self.ds.close()


def predicted_collate_fn(batch):
    bs = len(batch)
    max_n = max(s["n_peaks"] for s in batch)

    mzs = torch.zeros(bs, max_n, dtype=torch.float32)
    log_int = torch.zeros(bs, max_n, dtype=torch.float32)
    nls = torch.zeros(bs, max_n, dtype=torch.float32)
    ranks = torch.zeros(bs, max_n, dtype=torch.long)
    masks = torch.zeros(bs, max_n, dtype=torch.bool)

    ces = torch.zeros(bs, dtype=torch.float32)
    pmzs = torch.zeros(bs, dtype=torch.float32)
    adducts = torch.zeros(bs, dtype=torch.long)
    instruments = torch.zeros(bs, dtype=torch.long)

    for i, s in enumerate(batch):
        n = s["n_peaks"]
        mzs[i, :n] = torch.from_numpy(s["mzs"])
        log_int[i, :n] = torch.from_numpy(s["log_intensities"])
        nls[i, :n] = torch.from_numpy(s["neutral_losses"])
        ranks[i, :n] = torch.from_numpy(s["ranks"])
        masks[i, :n] = True
        ces[i] = float(s["collision_energy"])
        pmzs[i] = float(s["precursor_mz"])

    return {
        "mzs": mzs,
        "log_intensities": log_int,
        "neutral_losses": nls,
        "ranks": ranks,
        "masks": masks,
        "collision_energies": ces,
        "precursor_mzs": pmzs,
        "adduct_types": adducts,
        "instruments": instruments,
        "identifiers": [s["identifier"] for s in batch],
        "source_files": [s["source_file"] for s in batch],
        "smiles_list": [s["smiles"] for s in batch],
        "inchikeys": [s["inchikey"] for s in batch],
        "formulas": [s.get("formula", "") for s in batch],
        "adduct_strs": [s.get("adduct", "") for s in batch],
    }


def load_pist_model(checkpoint_path, device):
    logging.info(f"Loading PiST model: {checkpoint_path}")
    checkpoint = safe_torch_load(checkpoint_path, map_location="cpu")

    config = get_default_config()
    if "config" in checkpoint:
        config.model.embed_dim = checkpoint["config"].get("model_embed_dim", 512)
        config.model.num_layers = checkpoint["config"].get("model_num_layers", 6)

    model = create_model(config.model)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device).eval()

    del checkpoint
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return model


def load_adapter(adapter_path, device):
    ckpt = safe_torch_load(adapter_path, map_location="cpu")
    adapter_type = ckpt.get("adapter_type", "bottleneck")
    dim = ckpt.get("dim", 512)

    if adapter_type == "linear":
        adapter = LinearAdapter(dim)
    elif adapter_type == "mlp":
        adapter = MLPAdapter(dim)
    elif adapter_type == "bottleneck":
        adapter = BottleneckAdapter(dim)
    else:
        raise ValueError(f"Unknown adapter type: {adapter_type}")

    adapter.load_state_dict(ckpt["adapter_state_dict"])
    adapter = adapter.to(device).eval()
    return adapter


@torch.no_grad()
def extract_embeddings(model, adapter, dataloader, device, output_prefix):
    all_raw = []
    all_adapted = []
    meta = []

    for batch in tqdm(dataloader, desc="Encoding"):
        dev = {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v
               for k, v in batch.items()}

        emb = model.encode(
            mzs=dev["mzs"],
            log_intensities=dev["log_intensities"],
            neutral_losses=dev["neutral_losses"],
            ranks=dev["ranks"],
            masks=dev["masks"],
            collision_energies=dev["collision_energies"],
            precursor_mzs=dev["precursor_mzs"],
            adduct_types=dev["adduct_types"],
            instruments=dev["instruments"],
        )

        raw_np = emb.cpu().numpy()
        all_raw.append(raw_np)

        if adapter is not None:
            all_adapted.append(adapter(emb).cpu().numpy())

        bs = len(batch["identifiers"])
        for i in range(bs):
            meta.append({
                "identifier": batch["identifiers"][i],
                "source_file": batch["source_files"][i],
                "inchikey": batch["inchikeys"][i],
                "smiles": batch["smiles_list"][i],
                "formula": batch["formulas"][i],
                "adduct": batch["adduct_strs"][i],
                "precursor_mz": float(batch["precursor_mzs"][i]),
                "collision_energy": float(batch["collision_energies"][i]),
            })

    if not all_raw:
        raise RuntimeError("No valid spectra encoded.")

    raw = np.vstack(all_raw).astype(np.float32)
    raw /= np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1e-8)

    os.makedirs(os.path.dirname(output_prefix) or ".", exist_ok=True)
    np.save(f"{output_prefix}.npy", raw)
    with open(f"{output_prefix}_meta.json", "w") as f:
        json.dump(meta, f)
    logging.info(f"Saved: {output_prefix}.npy, {output_prefix}_meta.json")

    if adapter is not None and all_adapted:
        ad = np.vstack(all_adapted).astype(np.float32)
        ad /= np.maximum(np.linalg.norm(ad, axis=1, keepdims=True), 1e-8)
        np.save(f"{output_prefix}_adapted.npy", ad)
        with open(f"{output_prefix}_adapted_meta.json", "w") as f:
            json.dump(meta, f)
        logging.info(f"Saved: {output_prefix}_adapted.npy, {output_prefix}_adapted_meta.json")


def parse_device(device_str: str):
    if device_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, default="iceberg", choices=["iceberg", "nist20"])
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--adapter-path", type=str, default=None)
    parser.add_argument("--input-hdf5", type=str, nargs="+", required=True)
    parser.add_argument("--output-prefix", type=str, required=True)

    # nist20 mode
    parser.add_argument("--labels", type=str, default=None)
    parser.add_argument("--split", type=str, default=None)

    # iceberg mode labels (可传多个：train/val/test/hmdb)
    parser.add_argument("--label-files", type=str, nargs="*", default=None)
    parser.add_argument("--mz-lookup-hdf5", type=str, default=None)

    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--max-peaks", type=int, default=60)
    parser.add_argument("--intensity-threshold", type=float, default=0.001)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()

    for p in args.input_hdf5:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Input HDF5 not found: {p}")
    if not os.path.exists(args.model_path):
        raise FileNotFoundError(f"Model checkpoint not found: {args.model_path}")
    if args.adapter_path and (not os.path.exists(args.adapter_path)):
        raise FileNotFoundError(f"Adapter checkpoint not found: {args.adapter_path}")

    device = parse_device(args.device)
    logging.info(f"Device: {device}")
    logging.info(f"Mode: {args.mode}")

    if args.mode == "iceberg":
        label_bundle = build_label_lookup(args.label_files or [])
        ik14_fallback = build_ik14_lookup_from_hdf5(args.mz_lookup_hdf5) if args.mz_lookup_hdf5 else {}

        dataset = ICEBERGPredictedStreamDataset(
            hdf5_paths=args.input_hdf5,
            max_peaks=args.max_peaks,
            intensity_threshold=args.intensity_threshold,
            spec_label_lookup=label_bundle["spec_lookup"],
            ik14_fallback_lookup={**ik14_fallback, **label_bundle["ik14_lookup"]},
        )
    else:
        if not args.labels or not args.split:
            raise ValueError("mode=nist20 requires --labels and --split")
        if len(args.input_hdf5) != 1:
            raise ValueError("mode=nist20 expects exactly one --input-hdf5")
        dataset = NIST20RealStreamDataset(
            hdf5_path=args.input_hdf5[0],
            labels_path=args.labels,
            split=args.split,
        )

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=predicted_collate_fn,
        persistent_workers=(args.num_workers > 0),
    )

    model = load_pist_model(args.model_path, device)
    adapter = load_adapter(args.adapter_path, device) if args.adapter_path else None

    extract_embeddings(model, adapter, dataloader, device, args.output_prefix)

    if args.mode == "nist20":
        dataset.close()

    logging.info("Done.")


if __name__ == "__main__":
    main()