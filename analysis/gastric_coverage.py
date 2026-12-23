import fist_paths as _fp
"""胃癌面板在统一索引中的覆盖率：实验库 vs 完整索引。"""
import json
import pickle

import numpy as np

IDX = _fp.ZXF_ROOT + '/NIST20_MSMS_Retrieval_Repro/05_Predicted_Spectra_and_Index/Unified_Vector_Index'
G = _fp.ZXF_ROOT + '/realms_test/gastric'
PPM = 10.0
P = 1.007276466

data = pickle.load(open(f"{G}/gastric_parsed.pkl", "rb"))
cache = json.load(open(f"{G}/panel_structure_cache.json"))
mz_pos, n_pos = np.array(data["mz_pos"]), data["n_pos"]
mz_neg, n_neg = np.array(data["mz_neg"]), data["n_neg"]

md = pickle.load(open(f"{IDX}/metadata.pkl", "rb"))
src = np.array([m["source"] for m in md])
prec = np.array([m["precursor_mz"] for m in md], dtype=np.float64)
ik = np.array([m["inchikey"][:14] for m in md])
order = np.argsort(prec)
ps = prec[order]
is_real = src[order] == "nist20"

for pol, names, mzs in (("POS", n_pos, mz_pos), ("NEG", n_neg, mz_neg)):
    truth = [(cache.get(n, {}).get("ik") or "")[:14] or None for n in names]
    n_tot = n_val = n_real = n_full = 0
    only_pred = []
    for t, name in enumerate(names):
        if truth[t] is None:
            continue
        n_tot += 1
        q = float(mzs[t]); w = q * PPM * 1e-6
        lo, hi = np.searchsorted(ps, q - w), np.searchsorted(ps, q + w)
        if hi <= lo:
            continue
        rws = order[lo:hi]
        hit_real = bool((ik[rws][is_real[lo:hi]] == truth[t]).any())
        hit_full = bool((ik[rws] == truth[t]).any())
        n_real += hit_real
        n_full += hit_full
        if hit_full and not hit_real:
            only_pred.append(name)
    print(f"{pol}: 可解析靶标 {n_tot}")
    print(f"  实验库覆盖 {n_real} ({n_real/n_tot*100:.1f}%)")
    print(f"  完整索引覆盖 {n_full} ({n_full/n_tot*100:.1f}%)")
    print(f"  仅预测谱覆盖 {len(only_pred)} ({len(only_pred)/n_tot*100:.1f}%)")
    print("  仅预测谱覆盖示例:", "; ".join(only_pred[:8]))
