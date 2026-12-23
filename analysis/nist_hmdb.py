import fist_paths as _fp
"""补一个点：NIST20 + HMDB 校准预测谱（不含 GNPS）的胃癌 R@1 与面板覆盖。"""
import json
import pickle

import numpy as np
import pandas as pd

IDX = _fp.ZXF_ROOT + '/NIST20_MSMS_Retrieval_Repro/05_Predicted_Spectra_and_Index/Unified_Vector_Index'
B = _fp.REPRO_ROOT + '/bench'
G = _fp.ZXF_ROOT + '/realms_test/gastric'
PPM = 10.0

data = pickle.load(open(f"{G}/gastric_parsed.pkl", "rb"))
cache = json.load(open(f"{G}/panel_structure_cache.json"))
mz_pos, n_pos = np.array(data["mz_pos"]), data["n_pos"]
mz_neg, n_neg = np.array(data["mz_neg"]), data["n_neg"]
truth_pos = [(cache.get(n, {}).get("ik") or "")[:14] or None for n in n_pos]
truth_neg = [(cache.get(n, {}).get("ik") or "")[:14] or None for n in n_neg]

# 库：NIST20 实验 + HMDB 校准
E_tr = np.load(f"{B}/train_real_emb.npy")
ik_tr = np.load(f"{B}/train_real_ik.npy", allow_pickle=True).astype(str)
meta_a = pd.read_parquet(f"{B}/meta_a.parquet")
prec_tr = meta_a.precursor_mz.values.astype(np.float64)

md = pickle.load(open(f"{IDX}/metadata.pkl", "rb"))
ik_all = np.array([m["inchikey"][:14] for m in md])
prec_all = np.array([m["precursor_mz"] for m in md], dtype=np.float64)
hmdb_rows = np.load(f"{B}/hmdb_rows.npy")
E_cal = np.load(f"{B}/hmdb_E_cal.npy", allow_pickle=True).astype(np.float32)
ik_p = ik_all[hmdb_rows]; prec_p = prec_all[hmdb_rows]

E = np.concatenate([E_tr, E_cal], 0)
ik = np.concatenate([ik_tr, ik_p])
prec = np.concatenate([prec_tr, prec_p])
o = np.argsort(prec)
E, ik, prec = E[o], ik[o], prec[o]
print("库:", E.shape, "化合物", len(set(ik)), flush=True)

out = {}
for pol in ("POS", "NEG"):
    pref = mz_pos if pol == "POS" else mz_neg
    truth = truth_pos if pol == "POS" else truth_neg
    # 覆盖率
    libset = set(ik)
    valid = [i for i, t in enumerate(truth) if t]
    cov = sum(1 for i in valid if truth[i] in libset) / len(valid)
    tot1 = tot5 = totn = 0
    for cell in ("GSE", "AGS", "HGC"):
        d = np.load(f"{G}/emb_{pol}_{cell}.npz", allow_pickle=True)
        Eq, tgt = d["E"], d["tgt"]
        for i in range(len(Eq)):
            q = float(pref[tgt[i]]); w = q * PPM * 1e-6
            lo, hi = np.searchsorted(prec, q - w), np.searchsorted(prec, q + w)
            totn += 1
            if hi <= lo:
                continue
            idx = np.arange(lo, hi)
            s = E[idx] @ Eq[i]
            order = np.argsort(-s)[:10]
            hits = np.where(ik[idx][order] == truth[tgt[i]])[0]
            if len(hits):
                rk = int(hits[0]) + 1
                tot1 += rk == 1
                tot5 += rk <= 5
    out[pol] = {"coverage": cov, "R@1": tot1 / totn, "R@5": tot5 / totn, "n": totn}
    print(pol, json.dumps(out[pol]), flush=True)

json.dump(out, open(f"{G}/NIST_HMDB.json", "w"), indent=1)
print("DONE", flush=True)
