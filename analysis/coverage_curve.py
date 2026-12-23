import fist_paths as _fp
"""C：覆盖率–精度曲线（逐步加入 GNPS，观察胃癌 R@1 与面板覆盖率）。"""
import json
import pickle

import numpy as np
import pandas as pd

IDX = _fp.ZXF_ROOT + '/NIST20_MSMS_Retrieval_Repro/05_Predicted_Spectra_and_Index/Unified_Vector_Index'
B = _fp.REPRO_ROOT + '/bench'
G = _fp.ZXF_ROOT + '/realms_test/gastric'
GL = _fp.ZXF_ROOT + '/realms_test/gnps_lib'
PPM = 10.0
NQ = 20000
FRACS = [0.0, 0.25, 0.5, 0.75, 1.0]

# 查询（子采样）
data = pickle.load(open(f"{G}/gastric_parsed.pkl", "rb"))
cache = json.load(open(f"{G}/panel_structure_cache.json"))
mz_pos, n_pos = np.array(data["mz_pos"]), data["n_pos"]
mz_neg, n_neg = np.array(data["mz_neg"]), data["n_neg"]
truth_pos = [(cache.get(n, {}).get("ik") or "")[:14] or None for n in n_pos]
truth_neg = [(cache.get(n, {}).get("ik") or "")[:14] or None for n in n_neg]
rng = np.random.RandomState(0)
Q = {}
for pol in ("POS", "NEG"):
    pref = mz_pos if pol == "POS" else mz_neg
    truth = truth_pos if pol == "POS" else truth_neg
    for cell in ("GSE", "AGS", "HGC"):
        d = np.load(f"{G}/emb_{pol}_{cell}.npz", allow_pickle=True)
        E, tgt = d["E"], d["tgt"]
        sel = rng.choice(len(E), min(NQ, len(E)), replace=False)
        Q[f"{pol}_{cell}"] = (E[sel], tgt[sel], pref, truth)
print("查询子集就绪", flush=True)

# 库
E_tr = np.load(f"{B}/train_real_emb.npy")
ik_tr = np.load(f"{B}/train_real_ik.npy", allow_pickle=True).astype(str)
meta_a = pd.read_parquet(f"{B}/meta_a.parquet")
prec_tr = meta_a.precursor_mz.values.astype(np.float64)
zg = np.load(f"{GL}/gnps_emb.npz", allow_pickle=True)
E_g, ik_g, prec_g = zg["E"], zg["keys"].astype(str), zg["prec"].astype(np.float64)

gnps_comps = np.array(sorted(set(ik_g)))
res = []
for frac in FRACS:
    if frac == 0:
        keep = np.zeros(len(E_g), bool)
    elif frac == 1:
        keep = np.ones(len(E_g), bool)
    else:
        sub = set(rng.choice(gnps_comps, int(len(gnps_comps) * frac), replace=False))
        keep = np.isin(ik_g, list(sub))
    E = np.concatenate([E_tr, E_g[keep]], 0).astype(np.float32)
    ik = np.concatenate([ik_tr, ik_g[keep]])
    prec = np.concatenate([prec_tr, prec_g[keep]])
    o = np.argsort(prec)
    E, ik, prec = E[o], ik[o], prec[o]
    ncomp = len(set(ik))
    lib_keys = set(ik)
    row = {"frac": frac, "lib_compounds": ncomp}
    for pol in ("POS", "NEG"):
        names = n_pos if pol == "POS" else n_neg
        truth = truth_pos if pol == "POS" else truth_neg
        valid = [i for i, t in enumerate(truth) if t]
        cov = sum(1 for i in valid if truth[i] in lib_keys) / len(valid)
        row[f"cov_{pol}"] = cov
        tot1 = tot5 = totn = 0
        for cell in ("GSE", "AGS", "HGC"):
            Eq, tgt, pref, tr = Q[f"{pol}_{cell}"]
            for i in range(len(Eq)):
                q = float(pref[tgt[i]]); w = q * PPM * 1e-6
                lo, hi = np.searchsorted(prec, q - w), np.searchsorted(prec, q + w)
                totn += 1
                if hi <= lo:
                    continue
                idx = np.arange(lo, hi)
                s = E[idx] @ Eq[i]
                order = np.argsort(-s)[:10]
                hits = np.where(ik[idx][order] == tr[tgt[i]])[0]
                if len(hits):
                    rk = int(hits[0]) + 1
                    tot1 += rk == 1
                    tot5 += rk <= 5
        row[f"R@1_{pol}"] = tot1 / totn
        row[f"R@5_{pol}"] = tot5 / totn
    res.append(row)
    print(json.dumps(row), flush=True)

json.dump(res, open(f"{G}/coverage_curve.json", "w"), indent=1)
print("DONE", flush=True)
