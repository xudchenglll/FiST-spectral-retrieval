import fist_paths as _fp
"""MoNA 对胃癌面板与 NIST20 测试集的覆盖增量。"""
import json
import pickle

import numpy as np
import pandas as pd

B = _fp.REPRO_ROOT + '/bench'
MB = _fp.ZXF_ROOT + '/realms_test/massbank'
GL = _fp.ZXF_ROOT + '/realms_test/gnps_lib'
G = _fp.ZXF_ROOT + '/realms_test/gastric'

z = np.load(_fp.ZXF_ROOT + '/realms_test/mona/mona_emb.npz', allow_pickle=True)
ik_mo = set(z["keys"].astype(str))
print("MoNA 化合物:", len(ik_mo))

ik_tr = set(np.load(f"{B}/train_real_ik.npy", allow_pickle=True).astype(str))
ik_g = set(np.load(f"{GL}/gnps_emb.npz", allow_pickle=True)["keys"].astype(str))
ik_m = set(np.load(f"{MB}/massbank_emb3.npz", allow_pickle=True)["keys"].astype(str))
base = ik_tr | ik_g | ik_m

# 查询集
qn = np.load(f"{B}/E_q_meta.npz", allow_pickle=True)
q_nist = set(qn["truth"].astype(str).tolist())
cache = json.load(open(f"{G}/panel_structure_cache.json"))
data = pickle.load(open(f"{G}/gastric_parsed.pkl", "rb"))
q_pos = {cache[n]["ik"][:14] for n in data["n_pos"] if cache.get(n, {}).get("ik")}
q_neg = {cache[n]["ik"][:14] for n in data["n_neg"] if cache.get(n, {}).get("ik")}

for name, q in (("NIST20 test", q_nist), ("Gastric POS", q_pos), ("Gastric NEG", q_neg)):
    c0 = len(q & base) / len(q)
    c1 = len(q & (base | ik_mo)) / len(q)
    print(f"{name}: 现覆盖 {c0*100:.1f}% → +MoNA {(c1)*100:.1f}% (Δ{(c1-c0)*100:+.1f} pp, n={len(q)})")
