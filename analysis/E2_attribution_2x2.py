import fist_paths as _fp
"""2x2 归因：FiST vs Modified Cosine × 三种库配置（同一批 300/系查询，±10 ppm 窗内全部候选）。

- 查询：与 E1_modcos_merged.py 相同（同一 RandomState(0)、同一循环顺序、同一批 sel）
- 候选：±10 ppm 窗内全部候选（不截断）
- 两种打分使用完全相同的候选集
输出：${FIST_ZXF_ROOT}/realms_test/gastric/E2_attribution_2x2.json
"""
import json
import pickle
import time

import h5py
import numpy as np
import pandas as pd

H5 = _fp.REPRO_ROOT + '/data/nist20_processed.hdf5'
B = _fp.REPRO_ROOT + '/bench'
G = _fp.ZXF_ROOT + '/realms_test/gastric'
MB = _fp.ZXF_ROOT + '/realms_test/massbank'
GL = _fp.ZXF_ROOT + '/realms_test/gnps_lib'
PPM = 10.0
NSUB = 300
NBIN = 20000
TOL = 0.05
t0 = time.time()

data = pickle.load(open(f"{G}/gastric_parsed.pkl", "rb"))
store = data["store"]
cache = json.load(open(f"{G}/panel_structure_cache.json"))
mz_pos, n_pos = np.array(data["mz_pos"]), data["n_pos"]
mz_neg, n_neg = np.array(data["mz_neg"]), data["n_neg"]
truth_pos = [(cache.get(n, {}).get("ik") or "")[:14] or None for n in n_pos]
truth_neg = [(cache.get(n, {}).get("ik") or "")[:14] or None for n in n_neg]

meta_a = pd.read_parquet(f"{B}/meta_a.parquet")
E1 = np.load(f"{B}/train_real_emb.npy").astype(np.float32)
ik1 = np.load(f"{B}/train_real_ik.npy", allow_pickle=True).astype(str)
p1 = meta_a.precursor_mz.values.astype(np.float64)

zg = np.load(f"{GL}/gnps_emb.npz", allow_pickle=True)
E2, ik2, p2 = zg["E"].astype(np.float32), zg["keys"].astype(str), zg["prec"].astype(np.float64)
gnps_rows = json.load(open(f"{B}/gnps_rows.json"))

zm = np.load(f"{MB}/massbank_emb3.npz", allow_pickle=True)
E3, ik3, p3 = zm["E"].astype(np.float32), zm["keys"].astype(str), zm["prec"].astype(np.float64)
mb_rows = json.load(open(f"{MB}/massbank_parsed3.json"))

o1 = np.argsort(p1, kind="stable")
o2 = np.argsort(p2, kind="stable")
o3 = np.argsort(p3, kind="stable")
SRC = [
    (E1[o1], ik1[o1], p1[o1]),
    (E2[o2], ik2[o2], p2[o2]),
    (E3[o3], ik3[o3], p3[o3]),
]
print("sources ready", [len(s[1]) for s in SRC], f"{time.time()-t0:.0f}s", flush=True)
CFGS = ["NIST20", "NIST20+GNPS", "NIST20+GNPS+MB"]


def binvec(mz, it, lo=0.0, hi=1000.0, tol=TOL):
    n = int((hi - lo) / tol)
    v = np.zeros(n, np.float32)
    b = ((np.asarray(mz, float) - lo) / tol).astype(int)
    ok = (b >= 0) & (b < n)
    np.maximum.at(v, b[ok], np.asarray(it, np.float32)[ok])
    return v


def sparse_cvec(v):
    idx = np.nonzero(v)[0].astype(np.int32)
    return idx, np.sqrt(v[idx]).astype(np.float32)


def modcos_sparse(qa, cidx, cval, nq):
    if len(cidx) == 0:
        return 0.0
    s = float(np.dot(qa[cidx], cval))
    m = cidx + 1 < NBIN
    s += float(np.dot(qa[cidx[m] + 1], cval[m]))
    m2 = cidx > 0
    s += float(np.dot(qa[cidx[m2] - 1], cval[m2]))
    nc = float(np.sqrt(np.sum(cval.astype(np.float64) ** 2)))
    return s / (nq * nc) if nq > 0 and nc > 0 else 0.0


rng = np.random.RandomState(0)
out = []
with h5py.File(H5, "r") as f:
    sids = [x.decode() if isinstance(x, bytes) else x for x in f["metadata"]["spec_ids"][:]]
    sid2i = {s: i for i, s in enumerate(sids)}
    sp_cache = [{}, {}, {}]

    def get_sp(si, kk):
        c = sp_cache[si]
        if kk in c:
            return c[kk]
        if si == 0:
            j = int(o1[kk])
            sid = meta_a.identifier.values[j]
            i = sid2i.get(sid)
            if i is None:
                v = (np.array([], np.int32), np.array([], np.float32))
            else:
                g = f[f"samples/sample_{i}"]
                v = sparse_cvec(binvec(g["mzs"][:].astype(np.float64), g["intensities"][:].astype(np.float64)))
        elif si == 1:
            r = gnps_rows[int(o2[kk])]
            v = sparse_cvec(binvec(np.asarray(r["mz"], float), np.asarray(r["int"], float)))
        else:
            r = mb_rows[int(o3[kk])]
            v = sparse_cvec(binvec(np.asarray(r["mz"], float), np.asarray(r["int"], float)))
        c[kk] = v
        return v

    for pol in ("POS", "NEG"):
        pref = mz_pos if pol == "POS" else mz_neg
        truth = truth_pos if pol == "POS" else truth_neg
        for cell in ("GSE", "AGS", "HGC"):
            key = f"{pol}_{cell}"
            recs = [r for r in store[key] if len(r["mz"]) >= 5 and truth[r["target"]]]
            sel = rng.choice(len(recs), min(NSUB, len(recs)), replace=False)
            d = np.load(f"{G}/emb_{pol}_{cell}.npz", allow_pickle=True)
            Eq = d["E"]
            res = {m: {c: {"top1": 0, "top5": 0, "n": 0} for c in CFGS} for m in ("FiST", "ModCos")}

            for cnt, j in enumerate(sel):
                r = recs[j]
                q = float(pref[r["target"]]); w = q * PPM * 1e-6
                vq = binvec(np.asarray(r["mz"], float), np.asarray(r["int"], float))
                qa = np.sqrt(vq); nq = float(np.linalg.norm(qa))
                sf_parts, sm_parts, k_parts, s_parts = [], [], [], []
                for si, (sE, sK, sP) in enumerate(SRC):
                    lo, hi = np.searchsorted(sP, q - w), np.searchsorted(sP, q + w)
                    if hi <= lo:
                        continue
                    sf_parts.append(sE[lo:hi] @ Eq[j])
                    sm = np.empty(hi - lo, dtype=np.float32)
                    for t in range(hi - lo):
                        cidx, cval = get_sp(si, lo + t)
                        sm[t] = modcos_sparse(qa, cidx, cval, nq)
                    sm_parts.append(sm)
                    k_parts.append(sK[lo:hi])
                    s_parts.append(np.full(hi - lo, si, dtype=np.int8))
                if not k_parts:
                    for name in ("FiST", "ModCos"):
                        for cfg in CFGS:
                            res[name][cfg]["n"] += 1
                    continue
                SF = np.concatenate(sf_parts); SM = np.concatenate(sm_parts)
                KK = np.concatenate(k_parts); SS = np.concatenate(s_parts)
                tq = truth[r["target"]]
                for ci, cfg in enumerate(CFGS):
                    mask = SS <= ci
                    for name, sc in (("FiST", SF[mask]), ("ModCos", SM[mask])):
                        res[name][cfg]["n"] += 1
                        if len(sc) == 0:
                            continue
                        sub = KK[mask]
                        if sub[int(np.argmax(sc))] == tq:
                            res[name][cfg]["top1"] += 1
                        order = np.argsort(-sc)
                        hits = np.where(sub[order] == tq)[0]
                        if len(hits) and hits[0] < 5:
                            res[name][cfg]["top5"] += 1
                if cnt % 25 == 0:
                    print(key, cnt, f"{time.time()-t0:.0f}s", flush=True)

            for name in ("FiST", "ModCos"):
                for cfg in CFGS:
                    rr = dict(res[name][cfg]); n = max(rr["n"], 1)
                    out.append({"key": key, "method": name, "config": cfg, "n": rr["n"],
                                "R@1": rr["top1"] / n, "R@5": rr["top5"] / n})
                    print(json.dumps(out[-1]), flush=True)

json.dump(out, open(f"{G}/E2_attribution_2x2.json", "w"), indent=1)
print("DONE", f"{time.time()-t0:.0f}s", flush=True)
