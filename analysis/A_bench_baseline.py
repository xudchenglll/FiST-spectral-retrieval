import fist_paths as _fp
"""以 bench 嵌入为统一口径，重算「仅 NIST20」基线（胃癌全量查询）。"""
import json
import pickle

import numpy as np
import pandas as pd

B = _fp.REPRO_ROOT + '/bench'
G = _fp.ZXF_ROOT + '/realms_test/gastric'
PPM = 10.0

data = pickle.load(open(f"{G}/gastric_parsed.pkl", "rb"))
cache = json.load(open(f"{G}/panel_structure_cache.json"))
mz_pos, n_pos = np.array(data["mz_pos"]), data["n_pos"]
mz_neg, n_neg = np.array(data["mz_neg"]), data["n_neg"]
truth_pos = [(cache.get(n, {}).get("ik") or "")[:14] or None for n in n_pos]
truth_neg = [(cache.get(n, {}).get("ik") or "")[:14] or None for n in n_neg]

E_tr = np.load(f"{B}/train_real_emb.npy")
ik_tr = np.load(f"{B}/train_real_ik.npy", allow_pickle=True).astype(str)
meta_a = pd.read_parquet(f"{B}/meta_a.parquet")
prec = meta_a.precursor_mz.values.astype(np.float64)
o = np.argsort(prec)
E_lib = E_tr[o]; ik_lib = ik_tr[o]; prec = prec[o]
print("库:", E_lib.shape, flush=True)

out = []
for pol in ("POS", "NEG"):
    pref = mz_pos if pol == "POS" else mz_neg
    truth = truth_pos if pol == "POS" else truth_neg
    for cell in ("GSE", "AGS", "HGC"):
        d = np.load(f"{G}/emb_{pol}_{cell}.npz", allow_pickle=True)
        E, tgt = d["E"], d["tgt"]
        top1 = top5 = 0; rr = 0.0; n = 0
        for i in range(len(E)):
            q = float(pref[tgt[i]]); w = q * PPM * 1e-6
            lo, hi = np.searchsorted(prec, q - w), np.searchsorted(prec, q + w)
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
        r = {"pol": pol, "cell": cell, "n": n, "R@1": top1 / n,
             "R@5": top5 / n, "MRR": rr / n}
        out.append(r)
        print(json.dumps(r), flush=True)
json.dump(out, open(f"{G}/A_bench_baseline.json", "w"), indent=1)
print("DONE", flush=True)
