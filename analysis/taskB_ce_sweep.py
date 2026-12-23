import fist_paths as _fp
"""任务B：GNPS 在不同碰撞能量（20/35/50）下重编码，评估胃癌检索。"""
import json
import pickle
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, _fp.REPRO_ROOT + '/03_Code')
from config import ADDUCT_MAPPING, INSTRUMENT_MAPPING
from cache_embeddings import spectra_to_pist_input, collate_raw_spectra, load_pist_model

B = _fp.REPRO_ROOT + '/bench'
G = _fp.ZXF_ROOT + '/realms_test/gastric'
GL = _fp.ZXF_ROOT + '/realms_test/gnps_lib'
dev = "cuda"
PPM = 10.0

data = pickle.load(open(f"{G}/gastric_parsed.pkl", "rb"))
cache = json.load(open(f"{G}/panel_structure_cache.json"))
mz_pos, n_pos = np.array(data["mz_pos"]), data["n_pos"]
mz_neg, n_neg = np.array(data["mz_neg"]), data["n_neg"]
truth_pos = [(cache.get(n, {}).get("ik") or "")[:14] or None for n in n_pos]
truth_neg = [(cache.get(n, {}).get("ik") or "")[:14] or None for n in n_neg]

E_tr = np.load(f"{B}/train_real_emb.npy")
ik_tr = np.load(f"{B}/train_real_ik.npy", allow_pickle=True).astype(str)
meta_a = pd.read_parquet(f"{B}/meta_a.parquet")
prec_tr = meta_a.precursor_mz.values.astype(np.float64)

rows = json.load(open(f"{B}/gnps_rows.json"))
print("GNPS 谱", len(rows), flush=True)
model = load_pist_model(_fp.REPRO_ROOT + '/weights/pist_v2_best.pt', dev)
a_id = ADDUCT_MAPPING.get("[M+H]+", 0)
i_id = INSTRUMENT_MAPPING.get("HCD", 0)


def encode_gnps(ce):
    outs, buf = [], []
    t0 = time.time()
    for k, r in enumerate(rows):
        buf.append(spectra_to_pist_input(np.asarray(r["mz"], np.float64),
                                         np.asarray(r["int"], np.float64),
                                         max_peaks=60, precursor_mz=float(r["prec"]), ce=ce))
        if len(buf) == 512:
            col = collate_raw_spectra(buf)
            col["adduct_types"] = torch.tensor([a_id] * len(buf))
            col["instruments"] = torch.tensor([i_id] * len(buf))
            d = {kk: v.to(dev) for kk, v in col.items()}
            with torch.no_grad():
                outs.append(model.encode(mzs=d["mzs"], log_intensities=d["log_intensities"],
                                         neutral_losses=d["neutral_losses"], ranks=d["ranks"],
                                         masks=d["masks"], collision_energies=d["collision_energies"],
                                         precursor_mzs=d["precursor_mzs"], adduct_types=d["adduct_types"],
                                         instruments=d["instruments"]).cpu().numpy().astype(np.float32))
            buf = []
    if buf:
        col = collate_raw_spectra(buf)
        col["adduct_types"] = torch.tensor([a_id] * len(buf))
        col["instruments"] = torch.tensor([i_id] * len(buf))
        d = {kk: v.to(dev) for kk, v in col.items()}
        with torch.no_grad():
            outs.append(model.encode(mzs=d["mzs"], log_intensities=d["log_intensities"],
                                     neutral_losses=d["neutral_losses"], ranks=d["ranks"],
                                     masks=d["masks"], collision_energies=d["collision_energies"],
                                     precursor_mzs=d["precursor_mzs"], adduct_types=d["adduct_types"],
                                     instruments=d["instruments"]).cpu().numpy().astype(np.float32))
    E = np.concatenate(outs)
    E /= (np.linalg.norm(E, axis=1, keepdims=True) + 1e-8)
    print(f"  GNPS CE={ce} 编码完成 {E.shape} {time.time()-t0:.0f}s", flush=True)
    return E


def evaluate(E_g, tag):
    ik_g = np.array([r["key"] for r in rows])
    prec_g = np.array([r["prec"] for r in rows], dtype=np.float64)
    E_lib = np.concatenate([E_tr, E_g], 0).astype(np.float32)
    ik_lib = np.concatenate([ik_tr, ik_g])
    prec_lib = np.concatenate([prec_tr, prec_g])
    o = np.argsort(prec_lib)
    E_lib, ik_lib, prec_lib = E_lib[o], ik_lib[o], prec_lib[o]
    out = []
    for pol in ("POS", "NEG"):
        pref = mz_pos if pol == "POS" else mz_neg
        truth = truth_pos if pol == "POS" else truth_neg
        for cell in ("GSE", "AGS", "HGC"):
            d = np.load(f"{G}/emb_{pol}_{cell}.npz", allow_pickle=True)
            E, tgt = d["E"], d["tgt"]
            top1 = top5 = 0; n = 0
            for i in range(len(E)):
                q = float(pref[tgt[i]]); w = q * PPM * 1e-6
                lo, hi = np.searchsorted(prec_lib, q - w), np.searchsorted(prec_lib, q + w)
                n += 1
                if hi <= lo:
                    continue
                idx = np.arange(lo, hi)
                s = E_lib[idx] @ E[i]
                order = np.argsort(-s)[:20]
                hits = np.where(ik_lib[idx][order] == truth[tgt[i]])[0]
                if len(hits):
                    rk = int(hits[0]) + 1
                    top1 += rk == 1
                    top5 += rk <= 5
            r = {"gnps_ce": tag, "pol": pol, "cell": cell, "n": n,
                 "R@1": top1 / n, "R@5": top5 / n}
            out.append(r); print(json.dumps(r), flush=True)
    return out


allres = []
for ce in (20.0, 50.0):
    E_g = encode_gnps(ce)
    allres += evaluate(E_g, ce)
json.dump(allres, open(f"{G}/ce_sweep.json", "w"), indent=1)
print("B-DONE", flush=True)
