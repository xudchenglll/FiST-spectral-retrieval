import fist_paths as _fp
"""仅计算 GNPS 查询集在 NIST20+MassBank+HMDB 库上的 R@1（单独进程，降低峰值内存）。"""
import json
import pickle

import numpy as np
import pandas as pd

B = _fp.REPRO_ROOT + '/bench'
MB = _fp.ZXF_ROOT + '/realms_test/massbank'
IDX = _fp.ZXF_ROOT + '/NIST20_MSMS_Retrieval_Repro/05_Predicted_Spectra_and_Index/Unified_Vector_Index'
PPM = 10.0

rows = json.load(open(f"{B}/gnps_rows.json"))
truth = np.array([r["key"] for r in rows])
qprec = np.array([r["prec"] for r in rows], dtype=np.float64)
E_q = np.load(f"{B}/gnps_E_q.npy")

E_tr = np.load(f"{B}/train_real_emb.npy").astype(np.float32)
ik_tr = np.load(f"{B}/train_real_ik.npy", allow_pickle=True).astype(str)
meta_a = pd.read_parquet(f"{B}/meta_a.parquet")
prec_tr = meta_a.precursor_mz.values.astype(np.float64)

zm = np.load(f"{MB}/massbank_emb3.npz", allow_pickle=True)
E_m = zm["E"].astype(np.float32)
ik_m = zm["keys"].astype(str)
prec_m = zm["prec"].astype(np.float64)

md = pickle.load(open(f"{IDX}/metadata.pkl", "rb"))
ik_all = np.array([m["inchikey"][:14] for m in md])
prec_all = np.array([m["precursor_mz"] for m in md], dtype=np.float64)
hr = np.load(f"{B}/hmdb_rows.npy")
E_p = np.load(f"{B}/hmdb_E_cal.npy", allow_pickle=True).astype(np.float32)
ik_p, prec_p = ik_all[hr], prec_all[hr]

E_lib = np.concatenate([E_tr, E_m, E_p], 0)
ik_lib = np.concatenate([ik_tr, ik_m, ik_p])
prec_lib = np.concatenate([prec_tr, prec_m, prec_p])
del E_tr, E_m, E_p
o = np.argsort(prec_lib)
E_s, ik_s, p_s = E_lib[o], ik_lib[o], prec_lib[o]
del E_lib, ik_lib, prec_lib
print("库:", E_s.shape, flush=True)

top1 = top5 = 0
n = 0
for i in range(len(E_q)):
    q = qprec[i]
    if not np.isfinite(q) or q <= 0:
        continue
    w = q * PPM * 1e-6
    lo, hi = np.searchsorted(p_s, q - w), np.searchsorted(p_s, q + w)
    n += 1
    if hi <= lo:
        continue
    idx = np.arange(lo, hi)
    s = E_s[idx] @ E_q[i]
    order = np.argsort(-s)[:20]
    hits = np.where(ik_s[idx][order] == truth[i])[0]
    if len(hits):
        top1 += hits[0] == 0
        top5 += hits[0] < 5
    if i % 50000 == 0:
        print(i, flush=True)

r = {"lib": "+HMDB", "n": n, "R@1": top1 / n, "R@5": top5 / n}
print(json.dumps(r), flush=True)
json.dump([r], open(_fp.ZXF_ROOT + '/realms_test/gastric/gnps_hmdb_only.json', "w"), indent=1)
print("DONE", flush=True)
