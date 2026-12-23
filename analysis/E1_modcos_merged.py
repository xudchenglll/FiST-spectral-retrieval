import fist_paths as _fp
"""E1：ModCos 在合并库（NIST20+GNPS）上的胃癌检索（含真实峰表）。"""
import json
import pickle

import h5py
import numpy as np
import pandas as pd

IDX = _fp.ZXF_ROOT + '/NIST20_MSMS_Retrieval_Repro/05_Predicted_Spectra_and_Index/Unified_Vector_Index'
H5 = _fp.REPRO_ROOT + '/data/nist20_processed.hdf5'
B = _fp.REPRO_ROOT + '/bench'
G = _fp.ZXF_ROOT + '/realms_test/gastric'
PPM = 10.0
NSUB = 300

data = pickle.load(open(f"{G}/gastric_parsed.pkl", "rb"))
store = data["store"]
cache = json.load(open(f"{G}/panel_structure_cache.json"))
mz_pos, n_pos = np.array(data["mz_pos"]), data["n_pos"]
mz_neg, n_neg = np.array(data["mz_neg"]), data["n_neg"]
truth_pos = [(cache.get(n, {}).get("ik") or "")[:14] or None for n in n_pos]
truth_neg = [(cache.get(n, {}).get("ik") or "")[:14] or None for n in n_neg]

rows = json.load(open(f"{B}/gnps_rows.json"))
print("GNPS 谱", len(rows), flush=True)
gnps_keys = np.array([r["key"] for r in rows])
gnps_prec = np.array([r["prec"] for r in rows], dtype=np.float64)

meta_a = pd.read_parquet(f"{B}/meta_a.parquet")
ik_tr = np.load(f"{B}/train_real_ik.npy", allow_pickle=True).astype(str)
prec_tr = meta_a.precursor_mz.values.astype(np.float64)

ik_lib = np.concatenate([ik_tr, gnps_keys])
prec_lib = np.concatenate([prec_tr, gnps_prec])
o = np.argsort(prec_lib)
ik_lib = ik_lib[o]; prec_lib = prec_lib[o]
is_gnps = np.concatenate([np.zeros(len(ik_tr), bool), np.ones(len(gnps_keys), bool)])[o]
print("合并库", len(ik_lib), flush=True)


def binvec(mz, it, lo=0.0, hi=1000.0, tol=0.05):
    n = int((hi - lo) / tol)
    v = np.zeros(n, np.float32)
    b = ((np.asarray(mz) - lo) / tol).astype(int)
    ok = (b >= 0) & (b < n)
    np.maximum.at(v, b[ok], np.asarray(it, np.float32)[ok])
    return v


def modcos(v1, v2):
    a = np.sqrt(v1); b = np.sqrt(v2)
    s = float(a @ b) + float(a[1:] @ b[:-1]) + float(a[:-1] @ b[1:])
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return s / (na * nb) if na > 0 and nb > 0 else 0.0


rng = np.random.RandomState(0)
out = []
with h5py.File(H5, "r") as f:
    sids = [x.decode() if isinstance(x, bytes) else x for x in f["metadata"]["spec_ids"][:]]
    sid2i = {s: i for i, s in enumerate(sids)}
    nist_cache = {}

    def nist_vec(global_k):
        """global_k 是排序后的库下标；返回其分箱向量或 None。"""
        if global_k in nist_cache:
            return nist_cache[global_k]
        j = int(o[global_k])
        i = sid2i.get(meta_a.identifier.values[j])
        if i is None:
            nist_cache[global_k] = None
            return None
        g = f[f"samples/sample_{i}"]
        v = binvec(g["mzs"][:].astype(np.float64), g["intensities"][:].astype(np.float64))
        nist_cache[global_k] = v
        return v

    for pol in ("POS", "NEG"):
        pref = mz_pos if pol == "POS" else mz_neg
        truth = truth_pos if pol == "POS" else truth_neg
        for cell in ("GSE", "AGS", "HGC"):
            key = f"{pol}_{cell}"
            recs = [r for r in store[key] if len(r["mz"]) >= 5 and truth[r["target"]]]
            sel = rng.choice(len(recs), min(NSUB, len(recs)), replace=False)
            top1 = top5 = 0
            n = 0
            for j in sel:
                r = recs[j]
                q = float(pref[r["target"]]); w = q * PPM * 1e-6
                lo, hi = np.searchsorted(prec_lib, q - w), np.searchsorted(prec_lib, q + w)
                n += 1
                if hi <= lo:
                    continue
                vq = binvec(np.asarray(r["mz"], np.float64), np.asarray(r["int"], np.float64))
                scored = []
                for gk in range(lo, min(hi, lo + 60)):
                    if is_gnps[gk]:
                        gi = int(o[gk]) - len(ik_tr)
                        v = binvec(np.asarray(rows[gi]["mz"], np.float64),
                                   np.asarray(rows[gi]["int"], np.float64))
                    else:
                        v = nist_vec(gk)
                        if v is None:
                            continue
                    scored.append((modcos(vq, v), ik_lib[gk]))
                if not scored:
                    continue
                scored.sort(reverse=True)
                iks = [x[1] for x in scored]
                if truth[r["target"]] in iks:
                    rk = iks.index(truth[r["target"]]) + 1
                    top1 += rk == 1
                    top5 += rk <= 5
            res = {"key": key, "method": "ModCos_merged", "n": n,
                   "R@1": top1 / n, "R@5": top5 / n}
            out.append(res)
            print(json.dumps(res), flush=True)
json.dump(out, open(f"{G}/E1_modcos_merged.json", "w"), indent=1)
print("DONE", flush=True)
