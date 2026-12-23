import fist_paths as _fp
"""B：NIST20 测试集在三源实验库（NIST20+GNPS+MassBank）上的评估。"""
import json
import pickle

import numpy as np
import pandas as pd

IDX = _fp.ZXF_ROOT + '/NIST20_MSMS_Retrieval_Repro/05_Predicted_Spectra_and_Index/Unified_Vector_Index'
B = _fp.REPRO_ROOT + '/bench'
GL = _fp.ZXF_ROOT + '/realms_test/gnps_lib'
MB = _fp.ZXF_ROOT + '/realms_test/massbank'
PPM = 10.0
P = 1.007276466
D = {"[M+H]+": P, "[M-H]-": -P, "[M+Na]+": 22.989218, "[M+K]+": 38.963158,
     "[M+NH4]+": 18.033823, "[M+H3N+H]+": 18.033823, "[M+H2O+H]+": 19.018390,
     "[M-H2O+H]+": -18.010565 + P, "[M-H2O-H]-": -18.010565 - P,
     "[M-H-CO2]-": -44.997655 - P, "[M-H4O2+H]+": -36.021130 + P,
     "[M+Cl]-": 34.969402, "[M+FA-H]-": 44.998201, "[M+HCOO]-": 44.998201}

E_q = np.load(f"{B}/E_q_test.npy")
z = np.load(f"{B}/E_q_meta.npz", allow_pickle=True)
truth = z["truth"].astype(str)
adduct = z["adduct"].astype(str)
qn = np.array([z["prec"][i] - D.get(adduct[i], P) for i in range(len(truth))])

E_tr = np.load(f"{B}/train_real_emb.npy")
ik_tr = np.load(f"{B}/train_real_ik.npy", allow_pickle=True).astype(str)
ik2mass = json.load(open(f"{B}/ik_mass.json"))
meta_a = pd.read_parquet(f"{B}/meta_a.parquet")
m_tr = np.array([ik2mass.get(k, np.nan) for k in ik_tr], dtype=np.float64)
f = np.isnan(m_tr)
m_tr[f] = meta_a.precursor_mz.values[f] - P

zg = np.load(f"{GL}/gnps_emb.npz", allow_pickle=True)
E_g, ik_g = zg["E"], zg["keys"].astype(str)
rows = json.load(open(f"{B}/gnps_rows.json"))
smi = {}
for r in rows:
    smi.setdefault(r["key"], r["smi"])
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
RDLogger.DisableLog("rdApp.*")
m_g = np.full(len(ik_g), np.nan)
for i, k in enumerate(ik_g):
    s = smi.get(k)
    if s:
        mol = Chem.MolFromSmiles(s)
        if mol is not None:
            m_g[i] = Descriptors.ExactMolWt(mol)

zm = np.load(f"{MB}/massbank_emb3.npz", allow_pickle=True)
E_m, ik_m, m_m = zm["E"], zm["keys"].astype(str), zm["mass"].astype(np.float64)

E = np.concatenate([E_tr, E_g, E_m], 0).astype(np.float32)
ik = np.concatenate([ik_tr, ik_g, ik_m])
m = np.concatenate([m_tr, m_g, m_m])
ok = np.isfinite(m)
E, ik, m = E[ok], ik[ok], m[ok]
o = np.argsort(m)
E, ik, m = E[o], ik[o], m[o]
print("三源库", E.shape, "化合物", len(set(ik)), flush=True)

top1 = top5 = 0; rr = 0.0; n = 0
for i in range(len(E_q)):
    q = qn[i]; w = q * PPM * 1e-6
    lo, hi = np.searchsorted(m, q - w), np.searchsorted(m, q + w)
    n += 1
    if hi <= lo:
        continue
    idx = np.arange(lo, hi)
    s = E[idx] @ E_q[i]
    order = np.argsort(-s)[:10]
    hits = np.where(ik[idx][order] == truth[i])[0]
    if len(hits):
        rk = int(hits[0]) + 1
        rr += 1.0 / rk
        top1 += rk == 1
        top5 += rk <= 5
out = {"config": "NIST20+GNPS+MassBank", "n": n, "R@1": top1 / n,
       "R@5": top5 / n, "MRR": rr / n}
print(json.dumps(out), flush=True)
json.dump([out], open(_fp.ZXF_ROOT + '/realms_test/gastric/B_nist_3src.json', "w"), indent=1)
