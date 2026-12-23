import fist_paths as _fp
"""加入 MoNA 后的检索评估：胃癌（POS/NEG）与 NIST20 测试集（逐源候选搜索，避开整体拼接的内存峰值）。"""
import json
import pickle
import time

import numpy as np
import pandas as pd

B = _fp.REPRO_ROOT + '/bench'
MB = _fp.ZXF_ROOT + '/realms_test/massbank'
GL = _fp.ZXF_ROOT + '/realms_test/gnps_lib'
G = _fp.ZXF_ROOT + '/realms_test/gastric'
IDX = _fp.ZXF_ROOT + '/NIST20_MSMS_Retrieval_Repro/05_Predicted_Spectra_and_Index/Unified_Vector_Index'
PPM = 10.0
P = 1.007276466
D = {"[M+H]+": P, "[M-H]-": -P, "[M+Na]+": 22.989218, "[M+K]+": 38.963158,
     "[M+NH4]+": 18.033823, "[M+H3N+H]+": 18.033823, "[M+H2O+H]+": 19.018390,
     "[M-H2O+H]+": -18.010565 + P, "[M-H2O-H]-": -18.010565 - P,
     "[M-H-CO2]-": -44.997655 - P, "[M-H4O2+H]+": -36.021130 + P,
     "[M+Cl]-": 34.969402, "[M+FA-H]-": 44.998201, "[M+HCOO]-": 44.998201}

# 源：实验层 + MoNA
meta_a = pd.read_parquet(f"{B}/meta_a.parquet")
E1 = np.load(f"{B}/train_real_emb.npy").astype(np.float32)
ik1 = np.load(f"{B}/train_real_ik.npy", allow_pickle=True).astype(str)
p1 = meta_a.precursor_mz.values.astype(np.float64)

zg = np.load(f"{GL}/gnps_emb.npz", allow_pickle=True)
E2, ik2, p2 = zg["E"].astype(np.float32), zg["keys"].astype(str), zg["prec"].astype(np.float64)
zm = np.load(f"{MB}/massbank_emb3.npz", allow_pickle=True)
E3, ik3, p3 = zm["E"].astype(np.float32), zm["keys"].astype(str), zm["prec"].astype(np.float64)
zmo = np.load(_fp.ZXF_ROOT + '/realms_test/mona/mona_emb.npz', allow_pickle=True)
E4, ik4, p4 = zmo["E"].astype(np.float32), zmo["keys"].astype(str), zmo["prec"].astype(np.float64)

SOURCES = []
for E, ik, pr in ((E1, ik1, p1), (E2, ik2, p2), (E3, ik3, p3), (E4, ik4, p4)):
    o = np.argsort(pr)
    SOURCES.append((E[o], ik[o], pr[o]))
print("库:", sum(len(s[1]) for s in SOURCES), "| 化合物:", len(set(np.concatenate([s[1] for s in SOURCES]))), flush=True)


def search(V, q, E_q, topk=20):
    """返回所有源中 ±10ppm 候选的 (sims, iks)。"""
    sims_list, ik_list = [], []
    w = q * PPM * 1e-6
    for Es, iks, ps in SOURCES:
        lo, hi = np.searchsorted(ps, q - w), np.searchsorted(ps, q + w)
        if hi <= lo:
            continue
        V2 = Es[lo:hi]
        sims_list.append(V2 @ V)
        ik_list.append(iks[lo:hi])
    if not sims_list:
        return None, None
    s = np.concatenate(sims_list); k = np.concatenate(ik_list)
    idx = np.argsort(-s)[:topk]
    return s[idx], k[idx]


# ---- 胃癌 ----
data = pickle.load(open(f"{G}/gastric_parsed.pkl", "rb"))
mz_pos, mz_neg = np.array(data["mz_pos"]), np.array(data["mz_neg"])
cache = json.load(open(f"{G}/panel_structure_cache.json"))
tp = np.array([(cache.get(n, {}).get("ik") or "")[:14] or None for n in data["n_pos"]], dtype=object)
tn = np.array([(cache.get(n, {}).get("ik") or "")[:14] or None for n in data["n_neg"]], dtype=object)

out = []
for pol, pref, truth in (("POS", mz_pos, tp), ("NEG", mz_neg, tn)):
    for cell in ("GSE", "AGS", "HGC"):
        d = np.load(f"{G}/emb_{pol}_{cell}.npz", allow_pickle=True)
        E, tgt = d["E"], d["tgt"]
        top1 = top5 = 0
        n = 0
        t0 = time.time()
        for i in range(len(E)):
            q = float(pref[tgt[i]])
            s, k = search(E[i], q, E[i])
            n += 1
            if s is None:
                continue
            hits = np.where(k == truth[tgt[i]])[0]
            if len(hits):
                top1 += hits[0] == 0
                top5 += hits[0] < 5
        r = {"pol": pol, "cell": cell, "n": n, "R@1": top1 / n, "R@5": top5 / n}
        out.append(r)
        print(json.dumps(r), f"{time.time()-t0:.0f}s", flush=True)

# ---- NIST20 测试集 ----
qn = np.load(f"{B}/E_q_meta.npz", allow_pickle=True)
E_q = np.load(f"{B}/E_q_test.npy")
truth = qn["truth"].astype(str)
prec = qn["prec"].astype(np.float64)
adt = qn["adduct"].astype(str)
nq = prec - np.array([D.get(a, P) for a in adt])
top1 = top5 = 0
n = 0
t0 = time.time()
for i in range(len(E_q)):
    s, k = search(E_q[i], prec[i], E_q[i])
    n += 1
    if s is None:
        continue
    hits = np.where(k == truth[i])[0]
    if len(hits):
        top1 += hits[0] == 0
        top5 += hits[0] < 5
r = {"dataset": "NIST20_test", "n": n, "R@1": top1 / n, "R@5": top5 / n}
out.append(r)
print(json.dumps(r), f"{time.time()-t0:.0f}s", flush=True)

json.dump(out, open(f"{G}/mona_eval.json", "w"), indent=1)
print("DONE", flush=True)
