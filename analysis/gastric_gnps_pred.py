import fist_paths as _fp
"""胃癌：在 NIST20+GNPS 实验层之上再叠加校准预测谱（是否引入预校准预测谱的对照）。"""
import json
import pickle

import numpy as np
import pandas as pd

IDX = _fp.ZXF_ROOT + '/NIST20_MSMS_Retrieval_Repro/05_Predicted_Spectra_and_Index/Unified_Vector_Index'
B = _fp.REPRO_ROOT + '/bench'
G = _fp.ZXF_ROOT + '/realms_test/gastric'
GL = _fp.ZXF_ROOT + '/realms_test/gnps_lib'
PPM = 10.0

data = pickle.load(open(f"{G}/gastric_parsed.pkl", "rb"))
cache = json.load(open(f"{G}/panel_structure_cache.json"))
mz_pos, n_pos = np.array(data["mz_pos"]), data["n_pos"]
mz_neg, n_neg = np.array(data["mz_neg"]), data["n_neg"]
truth_pos = [(cache.get(n, {}).get("ik") or "")[:14] or None for n in n_pos]
truth_neg = [(cache.get(n, {}).get("ik") or "")[:14] or None for n in n_neg]

# 实验层
E_tr = np.load(f"{B}/train_real_emb.npy")
ik_tr = np.load(f"{B}/train_real_ik.npy", allow_pickle=True).astype(str)
meta_a = pd.read_parquet(f"{B}/meta_a.parquet")
prec_tr = meta_a.precursor_mz.values.astype(np.float64)
z = np.load(f"{GL}/gnps_emb.npz", allow_pickle=True)
E_g, ik_g, prec_g = z["E"], z["keys"].astype(str), z["prec"].astype(np.float64)

# 预测层（HMDB 校准）
md = pickle.load(open(f"{IDX}/metadata.pkl", "rb"))
src = np.array([m["source"] for m in md])
prec_all = np.array([m["precursor_mz"] for m in md], dtype=np.float64)
ik_all = np.array([m["inchikey"][:14] for m in md])
E_cal = np.load(f"{B}/hmdb_E_cal.npy", allow_pickle=True)
hmdb_rows = np.load(f"{B}/hmdb_rows.npy")
E_p = E_cal.astype(np.float32)
ik_p = ik_all[hmdb_rows]
prec_p = prec_all[hmdb_rows]

E_lib = np.concatenate([E_tr, E_g, E_p], 0).astype(np.float32)
ik_lib = np.concatenate([ik_tr, ik_g, ik_p])
prec_lib = np.concatenate([prec_tr, prec_g, prec_p])
o = np.argsort(prec_lib)
E_lib = E_lib[o]; ik_lib = ik_lib[o]; prec_lib = prec_lib[o]
print(f"合并库 {E_lib.shape} | 实验层化合物 {len(set(np.concatenate([ik_tr, ik_g])))} | "
      f"预测层 {len(set(ik_p))}", flush=True)

out = []
for pol in ("POS", "NEG"):
    pref = mz_pos if pol == "POS" else mz_neg
    truth = truth_pos if pol == "POS" else truth_neg
    for cell in ("GSE", "AGS", "HGC"):
        key = f"{pol}_{cell}"
        d = np.load(f"{G}/emb_{key}.npz", allow_pickle=True)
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
        r = {"key": key, "n": n, "R@1": top1 / n, "R@5": top5 / n, "MRR": rr / n}
        out.append(r)
        print(json.dumps(r), flush=True)
json.dump(out, open(f"{G}/gastric_gnps_plus_pred.json", "w"), indent=1)
print("DONE", flush=True)
