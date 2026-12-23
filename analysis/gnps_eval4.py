import fist_paths as _fp
"""细化：只在“正确条目确实存在于库中”的子集上评估。"""
import json, pickle, sys
import numpy as np

IDX = _fp.ZXF_ROOT + '/NIST20_MSMS_Retrieval_Repro/05_Predicted_Spectra_and_Index/Unified_Vector_Index'
B = _fp.REPRO_ROOT + '/bench'
PPM = 10.0

rows_meta = json.load(open(f"{B}/gnps_rows.json"))
E_q = np.load(f"{B}/gnps_E_q.npy")
qp = np.array([r["prec"] for r in rows_meta])
keys = np.array([r["key"] for r in rows_meta])

md = pickle.load(open(f"{IDX}/metadata.pkl", "rb"))
src = np.array([m["source"] for m in md])
prec = np.array([m["precursor_mz"] for m in md], dtype=np.float64)
ik = np.array([m["inchikey"][:14] for m in md])
emb = np.load(f"{IDX}/embeddings.npy", mmap_mode="r")
E_cal = np.load(f"{B}/hmdb_E_cal.npy", mmap_mode="r")
hmdb_rows = np.load(f"{B}/hmdb_rows.npy")
row2cal = {int(r): k for k, r in enumerate(hmdb_rows)}
order = np.argsort(prec); ps = prec[order]

ik_real = set(ik[src == "nist20"])
ik_hmdb = set(ik[src == "hmdb"])
print("库中化合物: real", len(ik_real), "hmdb", len(ik_hmdb), flush=True)


def eval_idx(idx, tag):
    top1 = top5 = 0; rr = 0.0
    for i in idx:
        q = qp[i]; w = q * PPM * 1e-6
        lo, hi = np.searchsorted(ps, q - w), np.searchsorted(ps, q + w)
        if hi <= lo:
            continue
        rws = order[lo:hi]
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
    n = len(idx)
    r = {"tag": tag, "n": int(n), "R@1": top1 / n, "R@5": top5 / n, "MRR": rr / n}
    print(json.dumps(r, ensure_ascii=False), flush=True)
    return r


res = {}
# (1) 数据库中存在的（real 或 hmdb），用完整索引 + 校准
present = np.array([i for i in range(len(keys)) if keys[i] in ik_real or keys[i] in ik_hmdb])
res["present_all"] = eval_idx(present, "present_all")
# (2) 仅 HMDB 覆盖的（real 库中没有）
only_hmdb = np.array([i for i in present if keys[i] not in ik_real])
res["present_hmdb_only"] = eval_idx(only_hmdb, "present_hmdb_only")
json.dump(res, open(f"{B}/gnps_results_refined.json", "w"), indent=2)
print("DONE", flush=True)
