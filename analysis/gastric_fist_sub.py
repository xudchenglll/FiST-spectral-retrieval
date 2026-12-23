import fist_paths as _fp
"""在 ModCos 使用的同一 3,000 条子集上评估 FiST（真实库，公平对比）。"""
import json
import pickle
import sys

import numpy as np

IDX = _fp.ZXF_ROOT + '/NIST20_MSMS_Retrieval_Repro/05_Predicted_Spectra_and_Index/Unified_Vector_Index'
B = _fp.REPRO_ROOT + '/bench'
G = _fp.ZXF_ROOT + '/realms_test/gastric'
PPM = 10.0
NSUB = 3000

data = pickle.load(open(f"{G}/gastric_parsed.pkl", "rb"))
store = data["store"]
cache = json.load(open(f"{G}/panel_structure_cache.json"))
mz_pos, n_pos = np.array(data["mz_pos"]), data["n_pos"]
mz_neg, n_neg = np.array(data["mz_neg"]), data["n_neg"]
truth_pos = [(cache.get(n, {}).get("ik") or "")[:14] or None for n in n_pos]
truth_neg = [(cache.get(n, {}).get("ik") or "")[:14] or None for n in n_neg]

md = pickle.load(open(f"{IDX}/metadata.pkl", "rb"))
src = np.array([m["source"] for m in md])
prec = np.array([m["precursor_mz"] for m in md], dtype=np.float64)
ik = np.array([m["inchikey"][:14] for m in md])
real_rows = np.where(src == "nist20")[0]
o = np.argsort(prec[real_rows])
rows_real = real_rows[o]
prec_real = prec[rows_real]
emb = np.load(f"{IDX}/embeddings.npy", mmap_mode="r")

rng = np.random.RandomState(0)
out = []
for pol in ("POS", "NEG"):
    pref = mz_pos if pol == "POS" else mz_neg
    truth = truth_pos if pol == "POS" else truth_neg
    for cell in ("GSE", "AGS", "HGC"):
        key = f"{pol}_{cell}"
        recs = [r for r in store[key] if len(r["mz"]) >= 5 and truth[r["target"]]]
        sel = rng.choice(len(recs), min(NSUB, len(recs)), replace=False)
        d = np.load(f"{G}/emb_{key}.npz", allow_pickle=True)
        E, tgt = d["E"], d["tgt"]
        top1 = top5 = 0; n = 0
        for j in sel:
            t = recs[j]["target"]
            # 找到该谱在缓存中的位置（按顺序对齐：recs 与 emb 的过滤条件相同）
            q = float(pref[t]); w = q * PPM * 1e-6
            lo, hi = np.searchsorted(prec_real, q - w), np.searchsorted(prec_real, q + w)
            if hi <= lo:
                n += 1; continue
            rws = rows_real[lo:hi]
            V = np.asarray(emb[rws], dtype=np.float32)
            V /= (np.linalg.norm(V, axis=1, keepdims=True) + 1e-8)
            s = V @ E[j]
            order = np.argsort(-s)
            hit = np.where(ik[rws][order] == truth[t])[0]
            n += 1
            if len(hit):
                rk = int(hit[0]) + 1
                top1 += rk == 1
                top5 += rk <= 5
        r = {"key": key, "method": "FiST", "n": n, "R@1": top1 / n, "R@5": top5 / n}
        out.append(r)
        print(json.dumps(r), flush=True)
json.dump(out, open(f"{G}/gastric_fist_sub.json", "w"), indent=1)
print("DONE", flush=True)
