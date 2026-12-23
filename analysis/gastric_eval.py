import fist_paths as _fp
"""胃癌三细胞系：FiST 编码 + 统一索引检索，按面板真值评价。"""
import csv
import json
import os
import pickle
import sys
import time

import numpy as np
import torch

sys.path.insert(0, _fp.REPRO_ROOT + '/03_Code')
from config import ADDUCT_MAPPING, INSTRUMENT_MAPPING
from cache_embeddings import spectra_to_pist_input, collate_raw_spectra, load_pist_model

IDX = _fp.ZXF_ROOT + '/NIST20_MSMS_Retrieval_Repro/05_Predicted_Spectra_and_Index/Unified_Vector_Index'
B = _fp.REPRO_ROOT + '/bench'
G = _fp.ZXF_ROOT + '/realms_test/gastric'
dev = "cuda"
PPM = 10.0
MIN_PEAKS = 5

data = pickle.load(open(f"{G}/gastric_parsed.pkl", "rb"))
store, panel = data["store"], data["panel"]
cache = json.load(open(f"{G}/panel_structure_cache.json"))
print("细胞系文件:", {k: len(v) for k, v in store.items()}, flush=True)

# 面板真值
mz_pos, n_pos = np.array(data["mz_pos"]), data["n_pos"]
mz_neg, n_neg = np.array(data["mz_neg"]), data["n_neg"]


def truth_ik(name):
    v = cache.get(name, {})
    ik = v.get("ik")
    return ik[:14] if ik else None


truth_pos = [truth_ik(n) for n in n_pos]
truth_neg = [truth_ik(n) for n in n_neg]

model = load_pist_model(_fp.REPRO_ROOT + '/weights/pist_v2_best.pt', dev)

def encode(recs, pol, pref_mz):
    inputs = []
    for r in recs:
        inputs.append(spectra_to_pist_input(r["mz"].astype(np.float64),
                                            r["int"].astype(np.float64),
                                            max_peaks=60, precursor_mz=float(pref_mz[r["target"]]),
                                            ce=50.0))
    outs = []
    adt = "[M+H]+" if pol == "POS" else "[M-H]-"
    a_id = ADDUCT_MAPPING.get(adt, 0)
    i_id = INSTRUMENT_MAPPING.get("HCD", 0)
    for s0 in range(0, len(inputs), 512):
        ch = inputs[s0:s0 + 512]
        col = collate_raw_spectra(ch)
        col["adduct_types"] = torch.tensor([a_id] * len(ch))
        col["instruments"] = torch.tensor([i_id] * len(ch))
        d = {k: v.to(dev) for k, v in col.items()}
        with torch.no_grad():
            outs.append(model.encode(mzs=d["mzs"], log_intensities=d["log_intensities"],
                                     neutral_losses=d["neutral_losses"], ranks=d["ranks"],
                                     masks=d["masks"],
                                     collision_energies=d["collision_energies"],
                                     precursor_mzs=d["precursor_mzs"],
                                     adduct_types=d["adduct_types"],
                                     instruments=d["instruments"]).cpu().numpy().astype(np.float32))
    E = np.concatenate(outs)
    return E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-8)


# 库
md = pickle.load(open(f"{IDX}/metadata.pkl", "rb"))
src = np.array([m["source"] for m in md])
prec = np.array([m["precursor_mz"] for m in md], dtype=np.float64)
ik = np.array([m["inchikey"][:14] for m in md])
emb = np.load(f"{IDX}/embeddings.npy", mmap_mode="r")
E_cal = np.load(f"{B}/hmdb_E_cal.npy", mmap_mode="r")
hmdb_rows = np.load(f"{B}/hmdb_rows.npy")
row2cal = {int(r): k for k, r in enumerate(hmdb_rows)}
order = np.argsort(prec)
ps = prec[order]
real_only = np.where(src == "nist20")[0]
o_real = np.argsort(prec[real_only])
rows_real = real_only[o_real]
prec_real = prec[rows_real]


def evaluate(pol, cell, mode):
    recs = store[f"{pol}_{cell}"]
    pref = data["mz_pos"] if pol == "POS" else data["mz_neg"]
    truth = truth_pos if pol == "POS" else truth_neg
    keep = [r for r in recs if len(r["mz"]) >= MIN_PEAKS and truth[r["target"]]]
    if not keep:
        return None
    E = encode(keep, pol, pref)
    top1 = top5 = top10 = 0
    rr = 0.0
    n = 0
    for i, r in enumerate(keep):
        q = float(pref[r["target"]])
        w = q * PPM * 1e-6
        if mode == "A":
            lo, hi = np.searchsorted(prec_real, q - w), np.searchsorted(prec_real, q + w)
            if hi <= lo:
                n += 1
                continue
            rws = rows_real[lo:hi]
        else:
            lo, hi = np.searchsorted(ps, q - w), np.searchsorted(ps, q + w)
            if hi <= lo:
                n += 1
                continue
            rws = order[lo:hi]
        V = np.asarray(emb[rws], dtype=np.float32)
        V /= (np.linalg.norm(V, axis=1, keepdims=True) + 1e-8)
        if mode == "C":
            hc = np.array([row2cal.get(int(x), -1) for x in rws])
            m = hc >= 0
            if m.any():
                V[m] = E_cal[hc[m]].astype(np.float32)
                V[m] /= (np.linalg.norm(V[m], axis=1, keepdims=True) + 1e-8)
        s = V @ E[i]
        o = np.argsort(-s)
        hit = np.where(ik[rws][o] == truth[r["target"]])[0]
        if len(hit):
            rk = int(hit[0]) + 1
            rr += 1.0 / rk
            top1 += rk == 1
            top5 += rk <= 5
            top10 += rk <= 10
        n += 1
    return {"pol": pol, "cell": cell, "mode": mode, "n": n,
            "R@1": top1 / n, "R@5": top5 / n, "R@10": top10 / n, "MRR": rr / n}


res = []
for pol in ("POS", "NEG"):
    for cell in ("GSE", "AGS", "HGC"):
        for mode in ("A", "C"):
            t0 = time.time()
            r = evaluate(pol, cell, mode)
            if r:
                res.append(r)
                print(json.dumps(r), f"({time.time()-t0:.0f}s)", flush=True)

json.dump(res, open(f"{G}/gastric_results.json", "w"), indent=1, ensure_ascii=False)
print("DONE", flush=True)
