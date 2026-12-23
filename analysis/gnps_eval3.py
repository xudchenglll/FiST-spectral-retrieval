import fist_paths as _fp
"""GNPS 外部验证评估（用预计算的校准嵌入，快速查表）。"""
import json, pickle, sys
import numpy as np

IDX = _fp.ZXF_ROOT + '/NIST20_MSMS_Retrieval_Repro/05_Predicted_Spectra_and_Index/Unified_Vector_Index'
B = _fp.REPRO_ROOT + '/bench'
PPM = 10.0

rows_meta = json.load(open(f"{B}/gnps_rows.json"))
E_q = np.load(f"{B}/gnps_E_q.npy")
qp = np.array([r["prec"] for r in rows_meta])
keys = np.array([r["key"] for r in rows_meta])
print("查询:", E_q.shape, flush=True)

md = pickle.load(open(f"{IDX}/metadata.pkl", "rb"))
src = np.array([m["source"] for m in md])
prec = np.array([m["precursor_mz"] for m in md], dtype=np.float64)
ik = np.array([m["inchikey"][:14] for m in md])
emb = np.load(f"{IDX}/embeddings.npy", mmap_mode="r")
E_cal = np.load(f"{B}/hmdb_E_cal.npy", mmap_mode="r")
hmdb_rows = np.load(f"{B}/hmdb_rows.npy")
row2cal = {int(r): k for k, r in enumerate(hmdb_rows)}
order = np.argsort(prec); ps = prec[order]
ik_tr = set(np.load(f"{B}/train_real_ik.npy", allow_pickle=True).astype(str))
in_train = np.isin(keys, np.array(list(ik_tr)))


def eval_subset(idx, pool, tag):
    """pool: 'all' (real+hmdb) 或 'real'."""
    top1 = top5 = top10 = 0; rr = 0.0; empty = 0
    for i in idx:
        q = qp[i]; w = q * PPM * 1e-6
        lo, hi = np.searchsorted(ps, q - w), np.searchsorted(ps, q + w)
        if hi <= lo:
            empty += 1
            continue
        rws = order[lo:hi]
        if pool == "real":
            rws = rws[src[rws] == "nist20"]
            if not len(rws):
                empty += 1
                continue
        V = np.asarray(emb[rws], dtype=np.float32)
        V /= (np.linalg.norm(V, axis=1, keepdims=True) + 1e-8)
        hcol = np.array([row2cal.get(int(r), -1) for r in rws])
        m = hcol >= 0
        if m.any():
            V[m] = E_cal[hcol[m]].astype(np.float32)
            V[m] /= (np.linalg.norm(V[m], axis=1, keepdims=True) + 1e-8)
        s = V @ E_q[i]
        o = np.argsort(-s)
        hit = np.where(ik[rws][o] == keys[i])[0]
        if len(hit):
            rk = int(hit[0]) + 1
            rr += 1.0 / rk
            top1 += rk == 1
            top5 += rk <= 5
            top10 += rk <= 10
    n = len(idx)
    r = {"tag": tag, "n": int(n), "empty": int(empty),
         "R@1": top1 / n, "R@5": top5 / n, "R@10": top10 / n, "MRR": rr / n}
    print(json.dumps(r, ensure_ascii=False), flush=True)
    return r


res = {}
# 子集：全部 GNPS 谱
allidx = np.arange(len(keys))
res["gnps_all_A"] = eval_subset(allidx, "real", "gnps_all_A")
res["gnps_all_C"] = eval_subset(allidx, "all", "gnps_all_C")
# 子集：化合物不在 NIST20 训练集（开集）
openidx = np.where(~in_train)[0]
res["gnps_open_A"] = eval_subset(openidx, "real", "gnps_open_A")
res["gnps_open_C"] = eval_subset(openidx, "all", "gnps_open_C")

json.dump(res, open(f"{B}/gnps_results.json", "w"), indent=2)
print("DONE", flush=True)
