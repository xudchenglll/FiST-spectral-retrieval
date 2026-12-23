import fist_paths as _fp
"""GNPS 能带来多少实验谱覆盖增量（相对 NIST20 训练集与 HMDB）。"""
import json
import pickle

import numpy as np

IDX = _fp.ZXF_ROOT + '/NIST20_MSMS_Retrieval_Repro/05_Predicted_Spectra_and_Index/Unified_Vector_Index'
B = _fp.REPRO_ROOT + '/bench'
G = _fp.ZXF_ROOT + '/realms_test/gnps'

rows = json.load(open(f"{B}/gnps_rows.json"))
keys = {r["key"] for r in rows if r.get("key")}
print(f"GNPS 可用谱 {len(rows):,} | 唯一 InChIKey14 {len(keys):,}")

ick_tr = set(np.load(f"{B}/train_real_ik.npy", allow_pickle=True).astype(str))
md = pickle.load(open(f"{IDX}/metadata.pkl", "rb"))
src = np.array([m["source"] for m in md])
ik = np.array([m["inchikey"][:14] for m in md])
ik_real_all = set(ik[src == "nist20"])
ik_hmdb = set(ik[src == "hmdb"])
print(f"NIST20 实验库化合物 {len(ik_real_all):,} | HMDB 预测化合物 {len(ik_hmdb):,}")

new_vs_nist = keys - ik_real_all
new_vs_all = keys - ik_real_all - ik_hmdb
print(f"GNPS 中不在 NIST20 实验库的化合物: {len(new_vs_nist):,} ({len(new_vs_nist)/len(keys)*100:.1f}%)")
print(f"GNPS 中不在任何现有库的化合物: {len(new_vs_all):,} ({len(new_vs_all)/len(keys)*100:.1f}%)")
print(f"若加入 GNPS，实验谱化合物覆盖: {len(ik_real_all):,} -> {len(ik_real_all | keys):,}"
      f"（+{len(new_vs_nist):,}，{(len(ik_real_all | keys)/len(ik_real_all)-1)*100:.0f}%）")
