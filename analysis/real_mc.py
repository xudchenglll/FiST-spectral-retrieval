import fist_paths as _fp
"""补充：Modified Cosine 基线（对真实库）与 B/C 配对比较。"""
import json, pickle, sys
import numpy as np
import pandas as pd
import torch
import h5py

sys.path.insert(0, _fp.REPRO_ROOT + '/03_Code')
from config import ADDUCT_MAPPING, INSTRUMENT_MAPPING
from cache_embeddings import spectra_to_pist_input, collate_raw_spectra, load_pist_model

IDX = _fp.ZXF_ROOT + '/NIST20_MSMS_Retrieval_Repro/05_Predicted_Spectra_and_Index/Unified_Vector_Index'
H5 = _fp.REPRO_ROOT + '/data/nist20_processed.hdf5'
B = _fp.REPRO_ROOT + '/bench'
dev = "cuda"
PPM = 10.0

ref = json.load(open(_fp.ZXF_ROOT + '/realms_test/ms2_refined.json'))
md = pickle.load(open(f"{IDX}/metadata.pkl", "rb"))
src = np.array([m["source"] for m in md])
prec = np.array([m["precursor_mz"] for m in md], dtype=np.float64)

real_rows = np.where(src == "nist20")[0]
order_r = np.argsort(prec[real_rows])
rows_r = real_rows[order_r]; prec_r = prec[rows_r]

qprec = np.array([r["pep_refined"] for r in ref])

# 候选（真实库，±10 ppm）
cands = []
for q in qprec:
    w = q * PPM * 1e-6
    lo = np.searchsorted(prec_r, q - w); hi = np.searchsorted(prec_r, q + w)
    cands.append(rows_r[lo:hi])
need = np.unique(np.concatenate([c for c in cands if len(c)]))
print("需读取的真实库谱数:", len(need), flush=True)

with h5py.File(H5, "r") as f:
    sids = [x.decode() if isinstance(x, bytes) else x for x in f["metadata"]["spec_ids"][:]]
    sid2i = {s: i for i, s in enumerate(sids)}
    lib = {}
    for r in need:
        sid = md[int(r)]["spec_id"]
        i = sid2i.get(sid)
        if i is None:
            continue
        g = f[f"samples/sample_{i}"]
        lib[int(r)] = (g["mzs"][:].astype(np.float64), g["intensities"][:].astype(np.float64))
print("读入谱:", len(lib), flush=True)


def modcos(mz1, it1, mz2, it2, delta, tol=0.01):
    a = np.sqrt(it1); b = np.sqrt(it2)
    nb = np.linalg.norm(a) * np.linalg.norm(b)
    if nb == 0:
        return 0.0
    best = 0.0
    for shift in (0.0, delta):
        m2 = mz2 + shift
        p = np.searchsorted(m2, mz1)
        s = 0.0
        for k in range(len(mz1)):
            for c in (p[k] - 1, p[k], p[k] + 1):
                if 0 <= c < len(m2) and abs(mz1[k] - m2[c]) <= tol:
                    s += a[k] * b[c]
        best = max(best, s / nb)
    return best


mc = np.full(len(ref), np.nan)
for i, c in enumerate(cands):
    if not len(c):
        continue
    pk = np.asarray(ref[i]["pk"], float)
    mz1, it1 = pk[:, 0], pk[:, 1]
    best = 0.0
    for r in c:
        s = lib.get(int(r))
        if s is None:
            continue
        delta = md[int(r)]["precursor_mz"] - qprec[i]
        best = max(best, modcos(mz1, it1, s[0], s[1], delta))
    mc[i] = best

res = json.load(open(f"{B}/real_final_results.json"))
res["modcos_A"] = {"coverage": float(np.isfinite(mc).mean()),
                   "cos_mean": float(np.nanmean(mc)),
                   "cos_median": float(np.nanmedian(mc)),
                   "frac_ge_08": float(np.nanmean(np.where(np.isnan(mc), 0, mc >= 0.8)))}
json.dump(res, open(f"{B}/real_final_results.json", "w"), indent=2, ensure_ascii=False)
print(json.dumps(res["modcos_A"], indent=2, ensure_ascii=False), flush=True)
print("DONE", flush=True)
