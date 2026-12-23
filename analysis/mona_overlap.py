import fist_paths as _fp
"""MoNA 与现有实验层的重叠与增量。"""
import json
import pickle

import numpy as np

B = _fp.REPRO_ROOT + '/bench'
MB = _fp.ZXF_ROOT + '/realms_test/massbank'
GL = _fp.ZXF_ROOT + '/realms_test/gnps_lib'
G = _fp.ZXF_ROOT + '/realms_test/gastric'

z = np.load(_fp.ZXF_ROOT + '/realms_test/mona/mona_ms2.npz', allow_pickle=True)
keys = z["key"].astype(str)
print("MoNA MS2 谱:", len(keys), "| 化合物:", len(set(keys)))
print("CE 缺失比例:", float(np.isnan(z["ce"]).mean()))
print("前体类型:", sorted(set(z["ptype"].astype(str).tolist()))[:12])
print("模式:", {m: int((z["mode"].astype(str) == m).sum()) for m in sorted(set(z["mode"].astype(str).tolist()))})

ik_tr = set(np.load(f"{B}/train_real_ik.npy", allow_pickle=True).astype(str))
zg = np.load(f"{GL}/gnps_emb.npz", allow_pickle=True)
ik_g = set(zg["keys"].astype(str))
zm = np.load(f"{MB}/massbank_emb3.npz", allow_pickle=True)
ik_m = set(zm["keys"].astype(str))
mo = set(keys)

print("\n与 NIST20 重叠化合物:", len(mo & ik_tr))
print("与 GNPS 重叠化合物:", len(mo & ik_g))
print("与 MassBank 重叠化合物:", len(mo & ik_m))
print("现有并集 NIST20+GNPS+MB:", len(ik_tr | ik_g | ik_m))
print("新增化合物:", len(mo - (ik_tr | ik_g | ik_m)))
print("合并后实验层化合物:", len(mo | ik_tr | ik_g | ik_m))
