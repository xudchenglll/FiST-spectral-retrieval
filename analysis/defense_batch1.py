import fist_paths as _fp
"""第一批防守实验：质量窗随机对照、质量容差敏感性、峰数分层、bootstrap CI。

库：NIST20 + GNPS + MassBank（三源实验层），bench 嵌入。
"""
import json
import pickle

import numpy as np
import pandas as pd

B = _fp.REPRO_ROOT + '/bench'
G = _fp.ZXF_ROOT + '/realms_test/gastric'
GL = _fp.ZXF_ROOT + '/realms_test/gnps_lib'
MB = _fp.ZXF_ROOT + '/realms_test/massbank'
PPM_LIST = [5.0, 10.0, 20.0]
PK_BINS = [(5, 10), (10, 20), (20, 50), (50, 10**9)]

data = pickle.load(open(f"{G}/gastric_parsed.pkl", "rb"))
store = data["store"]
cache = json.load(open(f"{G}/panel_structure_cache.json"))
mz_pos, n_pos = np.array(data["mz_pos"]), data["n_pos"]
mz_neg, n_neg = np.array(data["mz_neg"]), data["n_neg"]
truth_pos = [(cache.get(n, {}).get("ik") or "")[:14] or None for n in n_pos]
truth_neg = [(cache.get(n, {}).get("ik") or "")[:14] or None for n in n_neg]

E_tr = np.load(f"{B}/train_real_emb.npy")
ik_tr = np.load(f"{B}/train_real_ik.npy", allow_pickle=True).astype(str)
meta_a = pd.read_parquet(f"{B}/meta_a.parquet")
prec_tr = meta_a.precursor_mz.values.astype(np.float64)
zg = np.load(f"{GL}/gnps_emb.npz", allow_pickle=True)
E_g, ik_g, prec_g = zg["E"], zg["keys"].astype(str), zg["prec"].astype(np.float64)
zm = np.load(f"{MB}/massbank_emb3.npz", allow_pickle=True)
E_m, ik_m, prec_m = zm["E"], zm["keys"].astype(str), zm["prec"].astype(np.float64)

E_lib = np.concatenate([E_tr, E_g, E_m], 0).astype(np.float32)
ik_lib = np.concatenate([ik_tr, ik_g, ik_m])
prec_lib = np.concatenate([prec_tr, prec_g, prec_m])
o = np.argsort(prec_lib)
E_lib, ik_lib, prec_lib = E_lib[o], ik_lib[o], prec_lib[o]
print("库:", E_lib.shape, "化合物", len(set(ik_lib)), flush=True)

res = {}
for pol in ("POS", "NEG"):
    pref = mz_pos if pol == "POS" else mz_neg
    truth = truth_pos if pol == "POS" else truth_neg
    for cell in ("GSE", "AGS", "HGC"):
        key = f"{pol}_{cell}"
        recs = [r for r in store[key] if len(r["mz"]) >= 5 and truth[r["target"]]]
        d = np.load(f"{G}/emb_{key}.npz", allow_pickle=True)
        E, tgt = d["E"], d["tgt"]
        assert len(E) == len(recs), (len(E), len(recs))
        npk = np.array([len(r["mz"]) for r in recs])
        hit10 = np.zeros(len(E), bool)
        rand10 = np.zeros(len(E))
        hit_by_ppm = {p: np.zeros(len(E), bool) for p in PPM_LIST}
        for i in range(len(E)):
            q = float(pref[tgt[i]]); t = truth[tgt[i]]
            for p in PPM_LIST:
                w = q * p * 1e-6
                lo, hi = np.searchsorted(prec_lib, q - w), np.searchsorted(prec_lib, q + w)
                if hi <= lo:
                    continue
                idx = np.arange(lo, hi)
                s = E_lib[idx] @ E[i]
                if t in set(ik_lib[idx]):
                    if p == 10.0:
                        rand10[i] = 1.0 / len(idx)
                order = np.argsort(-s)[:20]
                hits = np.where(ik_lib[idx][order] == t)[0]
                if len(hits) and hits[0] == 0:
                    hit_by_ppm[p][i] = True
                    if p == 10.0:
                        hit10[i] = True
        res[key] = {"n": len(E), "peaks": npk, "hit10": hit10, "rand10": rand10,
                    "hit5": hit_by_ppm[5.0], "hit20": hit_by_ppm[20.0]}
        print(key, "n=", len(E), "R@1(10ppm)=", round(float(hit10.mean()), 4),
              "random@10ppm=", round(float(rand10.mean()), 4), flush=True)

out = {"summary": [], "peak_bins": [], "bootstrap": {}}
for key, r in res.items():
    n = r["n"]
    out["summary"].append({
        "key": key, "n": n,
        "R@1_5ppm": float(r["hit5"].mean()),
        "R@1_10ppm": float(r["hit10"].mean()),
        "R@1_20ppm": float(r["hit20"].mean()),
        "random_10ppm": float(r["rand10"].mean()),
    })

for lo, hi in PK_BINS:
    row = {"bin": f"{lo}-{'inf' if hi > 10**8 else hi}"}
    for key, r in res.items():
        m = (r["peaks"] >= lo) & (r["peaks"] < hi)
        if m.sum() >= 100:
            row[key] = (float(r["hit10"][m].mean()), int(m.sum()))
    out["peak_bins"].append(row)

rng = np.random.RandomState(0)
import collections
agg = collections.defaultdict(list)
for key, r in res.items():
    pol = key.split("_")[0]
    agg[pol].append(r["hit10"])
for pol, arrs in agg.items():
    h = np.concatenate(arrs).astype(np.float32)
    bs = [float(rng.choice(h, len(h), replace=True).mean()) for _ in range(1000)]
    out["bootstrap"][pol] = {"mean": float(h.mean()),
                             "ci_low": float(np.percentile(bs, 2.5)),
                             "ci_high": float(np.percentile(bs, 97.5)),
                             "n": int(len(h))}

json.dump(out, open(f"{G}/defense_batch1.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(out["summary"], ensure_ascii=False, indent=1), flush=True)
print(json.dumps(out["peak_bins"], ensure_ascii=False, indent=1), flush=True)
print(json.dumps(out["bootstrap"], ensure_ascii=False, indent=1), flush=True)
print("DONE", flush=True)
