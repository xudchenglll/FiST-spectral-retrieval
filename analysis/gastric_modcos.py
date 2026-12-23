import fist_paths as _fp
"""胃癌传统基线：Modified Cosine（实验库）vs FiST，同一批查询子集。"""
import csv
import json
import pickle
import sys

import h5py
import numpy as np

sys.path.insert(0, _fp.REPRO_ROOT + '/03_Code')

IDX = _fp.ZXF_ROOT + '/NIST20_MSMS_Retrieval_Repro/05_Predicted_Spectra_and_Index/Unified_Vector_Index'
H5 = _fp.REPRO_ROOT + '/data/nist20_processed.hdf5'
B = _fp.REPRO_ROOT + '/bench'
G = _fp.ZXF_ROOT + '/realms_test/gastric'
PPM = 10.0
P = 1.007276466
NSUB = 3000

data = pickle.load(open(f"{G}/gastric_parsed.pkl", "rb"))
store = data["store"]
cache = json.load(open(f"{G}/panel_structure_cache.json"))
mz_pos, n_pos = np.array(data["mz_pos"]), data["n_pos"]
mz_neg, n_neg = np.array(data["mz_neg"]), data["n_neg"]
truth_pos = [(cache.get(n, {}).get("ik") or "")[:14] or None for n in n_pos]
truth_neg = [(cache.get(n, {}).get("ik") or "")[:14] or None for n in n_neg]

md = pickle.load(open(f"{IDX}/metadata.pkl", "rb"))
src = np.array([m["source"] for m in md])
prec = np.array([m["precursor_mz"] for m in md], dtype=np.float64)
ik = np.array([m["inchikey"][:14] for m in md])
real_rows = np.where(src == "nist20")[0]
o = np.argsort(prec[real_rows])
rows_real = real_rows[o]
prec_real = prec[rows_real]

def binvec(mz, it, lo=0.0, hi=1000.0, tol=0.05):
    n = int((hi - lo) / tol)
    v = np.zeros(n, np.float32)
    b = ((np.asarray(mz) - lo) / tol).astype(int)
    ok = (b >= 0) & (b < n)
    np.maximum.at(v, b[ok], np.asarray(it, np.float32)[ok])
    return v

def modcos(v1, v2, tol_bins=1):
    """分箱向量上的近似 modified cosine（含 ±1 bin 容差）。"""
    a = np.sqrt(v1); b = np.sqrt(v2)
    s = float(a @ b)
    s += float(a[1:] @ b[:-1])
    s += float(a[:-1] @ b[1:])
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return s / (na * nb) if na > 0 and nb > 0 else 0.0

rng = np.random.RandomState(0)
out = []
with h5py.File(H5, "r") as f:
    sids = [x.decode() if isinstance(x, bytes) else x for x in f["metadata"]["spec_ids"][:]]
    sid2i = {s: i for i, s in enumerate(sids)}
    lib_cache = {}
    def lib_vec(row):
        if row in lib_cache:
            return lib_cache[row]
        sid = md[int(row)]["spec_id"]
        i = sid2i.get(sid)
        if i is None:
            lib_cache[row] = None
            return None
        g = f[f"samples/sample_{i}"]
        mz = g["mzs"][:].astype(np.float64); it = g["intensities"][:].astype(np.float64)
        v = binvec(mz, it)
        lib_cache[row] = v
        return v

    for pol in ("POS", "NEG"):
        pref = mz_pos if pol == "POS" else mz_neg
        truth = truth_pos if pol == "POS" else truth_neg
        for cell in ("GSE", "AGS", "HGC"):
            key = f"{pol}_{cell}"
            recs = [r for r in store[key] if len(r["mz"]) >= 5 and truth[r["target"]]]
            idx = rng.choice(len(recs), min(NSUB, len(recs)), replace=False)
            top1 = top5 = 0; n = 0
            for j in idx:
                r = recs[j]
                q = float(pref[r["target"]]); w = q * PPM * 1e-6
                lo, hi = np.searchsorted(prec_real, q - w), np.searchsorted(prec_real, q + w)
                if hi <= lo:
                    n += 1; continue
                cand = rows_real[lo:hi]
                vq = binvec(r["mz"].astype(np.float64), r["int"].astype(np.float64))
                best = []
                for c in cand:
                    vl = lib_vec(c)
                    if vl is None:
                        continue
                    best.append((modcos(vq, vl), c))
                n += 1
                if not best:
                    continue
                best.sort(reverse=True)
                iks = [ik[c] for _, c in best]
                if truth[r["target"]] in iks:
                    rk = iks.index(truth[r["target"]]) + 1
                    top1 += rk == 1
                    top5 += rk <= 5
            r = {"key": key, "method": "ModCos", "n": n,
                 "R@1": top1 / n, "R@5": top5 / n}
            out.append(r)
            print(json.dumps(r), flush=True)
json.dump(out, open(f"{G}/gastric_modcos.json", "w"), indent=1)
print("DONE", flush=True)
