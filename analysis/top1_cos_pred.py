import fist_paths as _fp
"""单独计算 +predicted 配置下的 Top-1 余弦（降低峰值内存）。"""
import json
import pickle

import numpy as np
import pandas as pd

B = _fp.REPRO_ROOT + '/bench'
MB = _fp.ZXF_ROOT + '/realms_test/massbank'
GL = _fp.ZXF_ROOT + '/realms_test/gnps_lib'
G = _fp.ZXF_ROOT + '/realms_test/gastric'
IDX = _fp.ZXF_ROOT + '/NIST20_MSMS_Retrieval_Repro/05_Predicted_Spectra_and_Index/Unified_Vector_Index'
PPM = 10.0
NSUB = 20000

data = pickle.load(open(f"{G}/gastric_parsed.pkl", "rb"))
mz_pos = np.array(data["mz_pos"])
rng = np.random.RandomState(0)
E_list, T_list = [], []
for cell in ("GSE", "AGS", "HGC"):
    d = np.load(f"{G}/emb_POS_{cell}.npz", allow_pickle=True)
    E, tgt = d["E"], d["tgt"]
    sel = rng.choice(len(E), min(NSUB // 3, len(E)), replace=False)
    E_list.append(E[sel]); T_list.append(tgt[sel])
E_q = np.concatenate(E_list); tgt_q = np.concatenate(T_list)

parts = []
for src in ("tr", "g", "m", "p"):
    pass

E_tr = np.load(f"{B}/train_real_emb.npy").astype(np.float32)
meta_a = pd.read_parquet(f"{B}/meta_a.parquet")
prec_tr = meta_a.precursor_mz.values.astype(np.float64)
zg = np.load(f"{GL}/gnps_emb.npz", allow_pickle=True)
E_g, prec_g = zg["E"].astype(np.float32), zg["prec"].astype(np.float64)
zm = np.load(f"{MB}/massbank_emb3.npz", allow_pickle=True)
E_m, prec_m = zm["E"].astype(np.float32), zm["prec"].astype(np.float64)
md = pickle.load(open(f"{IDX}/metadata.pkl", "rb"))
prec_all = np.array([m["precursor_mz"] for m in md], dtype=np.float64)
hr = np.load(f"{B}/hmdb_rows.npy")
E_p = np.load(f"{B}/hmdb_E_cal.npy", allow_pickle=True).astype(np.float32)
prec_p = prec_all[hr]

prec_lib = np.concatenate([prec_tr, prec_g, prec_m, prec_p])
o = np.argsort(prec_lib)
p_s = prec_lib[o]
# 预先把排序索引按段切分，避免整体复制
sizes = [len(prec_tr), len(prec_g), len(prec_m), len(prec_p)]
E_parts = [E_tr, E_g, E_m, E_p]
offset = np.cumsum([0] + sizes)
del E_tr, E_g, E_m, E_p

sims = np.zeros(len(E_q), dtype=np.float32)
for i in range(len(E_q)):
    q = float(mz_pos[tgt_q[i]])
    w = q * PPM * 1e-6
    lo, hi = np.searchsorted(p_s, q - w), np.searchsorted(p_s, q + w)
    if hi <= lo:
        continue
    best = -1.0
    for k in range(4):
        a, b = offset[k], offset[k + 1]
        sel = o[lo:hi]
        sel = sel[(sel >= a) & (sel < b)]
        if len(sel) == 0:
            continue
        V = E_parts[k][sel - a]
        best = max(best, float(np.max(V @ E_q[i])))
    sims[i] = best

out = {"+predicted": sims}
np.savez_compressed(f"{G}/top1_cosine_pred.npz", **out)
json.dump({"+predicted": {"mean": float(sims.mean()), "median": float(np.median(sims)),
                          "p10": float(np.percentile(sims, 10)), "n": int(len(sims))}},
          open(f"{G}/top1_cosine_pred.json", "w"), indent=1)
print("mean %.3f median %.3f p10 %.3f" % (sims.mean(), np.median(sims), np.percentile(sims, 10)))
print("DONE", flush=True)
