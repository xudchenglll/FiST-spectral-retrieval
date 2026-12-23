import fist_paths as _fp
"""合并库（NIST20 + GNPS + MassBank）上的胃癌与 NIST20 测试集评估。"""
import json
import pickle
import sys

import numpy as np
import pandas as pd

IDX = _fp.ZXF_ROOT + '/NIST20_MSMS_Retrieval_Repro/05_Predicted_Spectra_and_Index/Unified_Vector_Index'
B = _fp.REPRO_ROOT + '/bench'
G = _fp.ZXF_ROOT + '/realms_test/gastric'
GL = _fp.ZXF_ROOT + '/realms_test/gnps_lib'
MB = _fp.ZXF_ROOT + '/realms_test/massbank'
PPM = 10.0
P = 1.007276466
D = {"[M+H]+": P, "[M-H]-": -P, "[M+Na]+": 22.989218, "[M+K]+": 38.963158,
     "[M+NH4]+": 18.033823, "[M+H3N+H]+": 18.033823, "[M+H2O+H]+": 19.018390,
     "[M-H2O+H]+": -18.010565 + P, "[M-H2O-H]-": -18.010565 - P,
     "[M-H-CO2]-": -44.997655 - P, "[M-H4O2+H]+": -36.021130 + P,
     "[M+Cl]-": 34.969402, "[M+FA-H]-": 44.998201, "[M+HCOO]-": 44.998201}

# ---- 库：NIST20 ----
E_tr = np.load(f"{B}/train_real_emb.npy")
ik_tr = np.load(f"{B}/train_real_ik.npy", allow_pickle=True).astype(str)
meta_a = pd.read_parquet(f"{B}/meta_a.parquet")
prec_tr = meta_a.precursor_mz.values.astype(np.float64)
# ---- 库：GNPS ----
zg = np.load(f"{GL}/gnps_emb.npz", allow_pickle=True)
E_g, ik_g, prec_g = zg["E"], zg["keys"].astype(str), zg["prec"].astype(np.float64)
# ---- 库：MassBank ----
zm = np.load(f"{MB}/massbank_emb.npz", allow_pickle=True)
E_m, ik_m, prec_m = zm["E"], zm["keys"].astype(str), zm["prec"].astype(np.float64)

E_lib = np.concatenate([E_tr, E_g, E_m], 0).astype(np.float32)
ik_lib = np.concatenate([ik_tr, ik_g, ik_m])
prec_lib = np.concatenate([prec_tr, prec_g, prec_m])
o = np.argsort(prec_lib)
E_lib, ik_lib, prec_lib = E_lib[o], ik_lib[o], prec_lib[o]
print(f"合并库 {E_lib.shape} | 化合物 {len(set(ik_lib)):,}", flush=True)

# ---- 胃癌查询 ----
data = pickle.load(open(f"{G}/gastric_parsed.pkl", "rb"))
cache = json.load(open(f"{G}/panel_structure_cache.json"))
mz_pos, n_pos = np.array(data["mz_pos"]), data["n_pos"]
mz_neg, n_neg = np.array(data["mz_neg"]), data["n_neg"]
truth_pos = [(cache.get(n, {}).get("ik") or "")[:14] or None for n in n_pos]
truth_neg = [(cache.get(n, {}).get("ik") or "")[:14] or None for n in n_neg]

res = []
for pol in ("POS", "NEG"):
    pref = mz_pos if pol == "POS" else mz_neg
    truth = truth_pos if pol == "POS" else truth_neg
    for cell in ("GSE", "AGS", "HGC"):
        d = np.load(f"{G}/emb_{pol}_{cell}.npz", allow_pickle=True)
        E, tgt = d["E"], d["tgt"]
        top1 = top5 = 0; rr = 0.0; n = 0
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
                rr += 1.0 / rk
                top1 += rk == 1
                top5 += rk <= 5
        r = {"dataset": "gastric", "pol": pol, "cell": cell, "n": n,
             "R@1": top1 / n, "R@5": top5 / n, "MRR": rr / n}
        res.append(r); print(json.dumps(r), flush=True)

json.dump(res, open(f"{G}/gastric_with_massbank.json", "w"), indent=1)
print("DONE", flush=True)
