import fist_paths as _fp
"""胃癌查询在四种库配置下的 Top-1 余弦分布（20k 子集）。"""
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

# 汇总 POS 三细胞系子集
E_list, T_list = [], []
for cell in ("GSE", "AGS", "HGC"):
    d = np.load(f"{G}/emb_POS_{cell}.npz", allow_pickle=True)
    E, tgt = d["E"], d["tgt"]
    sel = rng.choice(len(E), min(NSUB // 3, len(E)), replace=False)
    E_list.append(E[sel]); T_list.append(tgt[sel])
E_q = np.concatenate(E_list); tgt_q = np.concatenate(T_list)
print("查询:", E_q.shape, flush=True)

E_tr = np.load(f"{B}/train_real_emb.npy")
ik_tr = np.load(f"{B}/train_real_ik.npy", allow_pickle=True).astype(str)
meta_a = pd.read_parquet(f"{B}/meta_a.parquet")
prec_tr = meta_a.precursor_mz.values.astype(np.float64)

zg = np.load(f"{GL}/gnps_emb.npz", allow_pickle=True)
E_g, ik_g, prec_g = zg["E"], zg["keys"].astype(str), zg["prec"].astype(np.float64)

zm = np.load(f"{MB}/massbank_emb3.npz", allow_pickle=True)
E_m, ik_m, prec_m = zm["E"], zm["keys"].astype(str), zm["prec"].astype(np.float64)

md = pickle.load(open(f"{IDX}/metadata.pkl", "rb"))
ik_all = np.array([m["inchikey"][:14] for m in md])
prec_all = np.array([m["precursor_mz"] for m in md], dtype=np.float64)
hr = np.load(f"{B}/hmdb_rows.npy")
E_p = np.load(f"{B}/hmdb_E_cal.npy", allow_pickle=True).astype(np.float32)
ik_p, prec_p = ik_all[hr], prec_all[hr]

CFG = {
    "NIST20": (E_tr, ik_tr, prec_tr),
    "+GNPS": (np.concatenate([E_tr, E_g]), np.concatenate([ik_tr, ik_g]),
              np.concatenate([prec_tr, prec_g])),
    "+MassBank": (np.concatenate([E_tr, E_g, E_m]), np.concatenate([ik_tr, ik_g, ik_m]),
                  np.concatenate([prec_tr, prec_g, prec_m])),
}

out = {}
for name, (E_lib, ik_lib, prec_lib) in CFG.items():
    o = np.argsort(prec_lib)
    E_s = E_lib[o].astype(np.float32)
    ik_s, p_s = ik_lib[o], prec_lib[o]
    sims = np.zeros(len(E_q), dtype=np.float32)
    for i in range(len(E_q)):
        q = float(mz_pos[tgt_q[i]])
        w = q * PPM * 1e-6
        lo, hi = np.searchsorted(p_s, q - w), np.searchsorted(p_s, q + w)
        if hi <= lo:
            sims[i] = 0.0
            continue
        idx = np.arange(lo, hi)
        sims[i] = float(np.max(E_s[idx] @ E_q[i]))
    out[name] = sims
    print(name, "top1-cos mean %.3f median %.3f p10 %.3f" % (
        sims.mean(), np.median(sims), np.percentile(sims, 10)), flush=True)
    del E_s

np.savez_compressed(f"{G}/top1_cosine_base.npz", **out)
json.dump({k: {"mean": float(v.mean()), "median": float(np.median(v)),
               "p10": float(np.percentile(v, 10)), "p25": float(np.percentile(v, 25)),
               "p75": float(np.percentile(v, 75)), "n": int(len(v))} for k, v in out.items()},
          open(f"{G}/top1_cosine.json", "w"), indent=1)
print("DONE", flush=True)
