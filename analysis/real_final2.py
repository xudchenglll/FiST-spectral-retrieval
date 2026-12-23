import fist_paths as _fp
"""真实数据最终实验：A(实验库) / B(实验+未校准预测) / C(实验+校准预测) + Modified Cosine + McNemar。"""
import json, pickle, sys
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, _fp.REPRO_ROOT + '/03_Code')
from config import ADDUCT_MAPPING, INSTRUMENT_MAPPING
from cache_embeddings import spectra_to_pist_input, collate_raw_spectra, load_pist_model
from train_adapter import BottleneckAdapter

IDX = _fp.ZXF_ROOT + '/NIST20_MSMS_Retrieval_Repro/05_Predicted_Spectra_and_Index/Unified_Vector_Index'
B = _fp.REPRO_ROOT + '/bench'
dev = "cuda"
PPM = 10.0

ref = json.load(open(_fp.ZXF_ROOT + '/realms_test/ms2_refined.json'))
print("查询谱:", len(ref), flush=True)

# ---------- 查询编码 ----------
model = load_pist_model(_fp.REPRO_ROOT + '/weights/pist_v2_best.pt', dev)
inputs = []
for r in ref:
    pk = np.asarray(r["pk"], dtype=np.float64)
    inputs.append(spectra_to_pist_input(pk[:, 0], pk[:, 1], max_peaks=60,
                                        precursor_mz=r["pep_refined"], ce=35.0))
outs = []
for s0 in range(0, len(inputs), 512):
    ch = inputs[s0:s0 + 512]
    col = collate_raw_spectra(ch)
    col["adduct_types"] = torch.tensor([ADDUCT_MAPPING.get("[M+H]+", 0)] * len(ch))
    col["instruments"] = torch.tensor([INSTRUMENT_MAPPING.get("HCD", 0)] * len(ch))
    d = {k: v.to(dev) for k, v in col.items()}
    with torch.no_grad():
        e = model.encode(mzs=d["mzs"], log_intensities=d["log_intensities"],
                         neutral_losses=d["neutral_losses"], ranks=d["ranks"], masks=d["masks"],
                         collision_energies=d["collision_energies"], precursor_mzs=d["precursor_mzs"],
                         adduct_types=d["adduct_types"], instruments=d["instruments"])
    outs.append(e.cpu().numpy().astype(np.float32))
E_q = np.concatenate(outs); E_q /= (np.linalg.norm(E_q, axis=1, keepdims=True) + 1e-8)
qprec = np.array([r["pep_refined"] for r in ref])
print("编码完成", E_q.shape, flush=True)

# ---------- 库 ----------
md = pickle.load(open(f"{IDX}/metadata.pkl", "rb"))
src = np.array([m["source"] for m in md])
prec = np.array([m["precursor_mz"] for m in md], dtype=np.float64)
ik = np.array([m["inchikey"][:14] for m in md])
emb = np.load(f"{IDX}/embeddings.npy", mmap_mode="r")
print("库:", emb.shape, "real:", int((src == "nist20").sum()), "hmdb:", int((src == "hmdb").sum()), flush=True)

order = np.argsort(prec)
prec_sorted = prec[order]
real_mask = src == "nist20"
order_real = np.argsort(prec[real_mask])
rows_real = np.where(real_mask)[0][order_real]
prec_real = prec[rows_real]

adapter = BottleneckAdapter(dim=512, bottleneck_dim=64).to(dev)
adapter.load_state_dict(torch.load(f"{B}/adapter_full_fixed.pt", map_location=dev)); adapter.eval()


def cand_idx(q, rows, ps):
    w = q * PPM * 1e-6
    lo = np.searchsorted(ps, q - w); hi = np.searchsorted(ps, q + w)
    return rows[lo:hi]


# 1) 收集候选
candA = [cand_idx(q, rows_real, prec_real) for q in qprec]
candAll = [cand_idx(q, order, prec_sorted) for q in qprec]
uniq = np.unique(np.concatenate([c for c in candAll if len(c)])) if candAll else np.array([], int)
print("唯一候选行数:", len(uniq), flush=True)

# 2) 取嵌入 + 对 hmdb 行走 adapter
row2emb = {}
for s0 in range(0, len(uniq), 20000):
    chunk = uniq[s0:s0 + 20000]
    E = np.asarray(emb[chunk], dtype=np.float32)
    row2emb.update({int(r): E[k] for k, r in enumerate(chunk)})
    print("  载入", s0 + len(chunk), flush=True)

hmdb_rows = np.array([r for r in uniq if src[r] == "hmdb"], dtype=int)
E_cal = {}
for s0 in range(0, len(hmdb_rows), 20000):
    chunk = hmdb_rows[s0:s0 + 20000]
    X = torch.from_numpy(np.stack([row2emb[int(r)] for r in chunk])).to(dev)
    with torch.no_grad():
        Y = adapter(X).cpu().numpy().astype(np.float32)
    Y /= (np.linalg.norm(Y, axis=1, keepdims=True) + 1e-8)
    for k, r in enumerate(chunk):
        E_cal[int(r)] = Y[k]
print("校准候选:", len(E_cal), flush=True)


def top1(cands, calibrated):
    cos = np.full(len(E_q), np.nan)
    hit = np.zeros(len(E_q), bool)
    ids = np.empty(len(E_q), dtype=object)
    for i, c in enumerate(cands):
        if not len(c):
            continue
        V = []
        for r in c:
            r = int(r)
            if calibrated and r in E_cal:
                V.append(E_cal[r])
            else:
                V.append(row2emb[r])
        V = np.stack(V)
        s = V @ E_q[i]
        j = int(np.argmax(s))
        cos[i] = s[j]; hit[i] = True; ids[i] = ik[c[j]]
    return cos, hit, ids


cosA, hitA, idA = top1(candA, False)
cosB, hitB, idB = top1(candAll, False)
cosC, hitC, idC = top1(candAll, True)


def pack(cos, hit, ids, tag):
    return {"tag": tag, "coverage": float(hit.mean()), "n": int(hit.sum()),
            "cos_mean": float(np.nanmean(cos)), "cos_median": float(np.nanmedian(cos)),
            "frac_ge_08": float(np.nanmean(np.where(np.isnan(cos), 0, cos >= 0.8))),
            "unique_top1": int(pd.Series([x for x in ids if x]).nunique())}


res = {"n": len(ref), "ppm": PPM,
       "A": pack(cosA, hitA, idA, "A_exp_only"),
       "B": pack(cosB, hitB, idB, "B_uncal"),
       "C": pack(cosC, hitC, idC, "C_cal")}
print(json.dumps(res, indent=2, ensure_ascii=False), flush=True)

# 3) McNemar A vs C
from scipy.stats import binomtest
onlyC = int((hitC & ~hitA).sum()); onlyA = int((hitA & ~hitC).sum())
p = binomtest(min(onlyA, onlyC), onlyA + onlyC, 0.5).pvalue if (onlyA + onlyC) else 1.0
res["mcnemar"] = {"only_C": onlyC, "only_A": onlyA, "p": float(p)}
print("McNemar:", res["mcnemar"], flush=True)

# 4) 案例：C 命中且余弦最高的前 20 条，供作图
order_q = np.argsort(-np.nan_to_num(cosC))[:20]
cases = []
for i in order_q:
    r = ref[i]
    cand = candAll[i]
    if not len(cand):
        continue
    V = np.stack([E_cal[int(c)] if int(c) in E_cal else row2emb[int(c)] for c in cand])
    s = V @ E_q[i]
    j = int(np.argmax(s))
    g = int(cand[j])
    cases.append({"q_idx": int(i), "group": r["group"], "q_prec": float(r["pep_refined"]),
                  "cos": float(s[j]), "lib_spec": md[g]["spec_id"], "lib_source": md[g]["source"],
                  "lib_ik": md[g]["inchikey"], "lib_prec": float(md[g]["precursor_mz"]),
                  "q_peaks": np.asarray(r["pk"], float).tolist()})
res["cases"] = cases[:5]

json.dump(res, open(f"{B}/real_final_results.json", "w"), indent=2, ensure_ascii=False)
print("DONE", flush=True)
