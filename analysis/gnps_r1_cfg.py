import fist_paths as _fp
"""GNPS 查询集（库中不含 GNPS）在 NIST20 与 +MassBank 两配置下的 R@1。"""
import json

import numpy as np
import pandas as pd

B = _fp.REPRO_ROOT + '/bench'
MB = _fp.ZXF_ROOT + '/realms_test/massbank'
PPM = 10.0

rows = json.load(open(f"{B}/gnps_rows.json"))
truth = np.array([r["key"] for r in rows])
qprec = np.array([r["prec"] for r in rows], dtype=np.float64)
E_q = np.load(f"{B}/gnps_E_q.npy")
print("查询", E_q.shape, flush=True)

E_tr = np.load(f"{B}/train_real_emb.npy")
ik_tr = np.load(f"{B}/train_real_ik.npy", allow_pickle=True).astype(str)
meta_a = pd.read_parquet(f"{B}/meta_a.parquet")
prec_tr = meta_a.precursor_mz.values.astype(np.float64)

zm = np.load(f"{MB}/massbank_emb3.npz", allow_pickle=True)
E_m, ik_m, prec_m = zm["E"], zm["keys"].astype(str), zm["prec"].astype(np.float64)

import pickle
IDX = _fp.ZXF_ROOT + '/NIST20_MSMS_Retrieval_Repro/05_Predicted_Spectra_and_Index/Unified_Vector_Index'
md = pickle.load(open(f"{IDX}/metadata.pkl", "rb"))
ik_all = np.array([m["inchikey"][:14] for m in md])
prec_all = np.array([m["precursor_mz"] for m in md], dtype=np.float64)
hr = np.load(f"{B}/hmdb_rows.npy")
E_p = np.load(f"{B}/hmdb_E_cal.npy", allow_pickle=True).astype(np.float32)
ik_p = ik_all[hr]
prec_p = prec_all[hr]

out = []
for name, E_lib, ik_lib, prec_lib in (
        ("NIST20", E_tr, ik_tr, prec_tr),
        ("+MassBank", np.concatenate([E_tr, E_m], 0), np.concatenate([ik_tr, ik_m]),
         np.concatenate([prec_tr, prec_m])),
        ("+HMDB", np.concatenate([E_tr, E_m, E_p], 0),
         np.concatenate([ik_tr, ik_m, ik_p]), np.concatenate([prec_tr, prec_m, prec_p]))):
    o = np.argsort(prec_lib)
    E_s, ik_s, p_s = E_lib[o].astype(np.float32), ik_lib[o], prec_lib[o]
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
    r = {"lib": name, "n": n, "R@1": top1 / n, "R@5": top5 / n}
    out.append(r)
    print(json.dumps(r), flush=True)

json.dump(out, open(_fp.ZXF_ROOT + '/realms_test/gastric/gnps_three_cfg.json', "w"), indent=1)
print("DONE", flush=True)
