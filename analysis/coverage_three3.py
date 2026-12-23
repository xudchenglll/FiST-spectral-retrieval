import fist_paths as _fp
"""B1（最终口径）：以"±10 ppm 中性质量窗口内存在正确化合物条目"定义覆盖率。"""
import json
import pickle

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

RDLogger.DisableLog("rdApp.*")

IDX = _fp.ZXF_ROOT + '/NIST20_MSMS_Retrieval_Repro/05_Predicted_Spectra_and_Index/Unified_Vector_Index'
B = _fp.REPRO_ROOT + '/bench'
MB = _fp.ZXF_ROOT + '/realms_test/massbank'
GL = _fp.ZXF_ROOT + '/realms_test/gnps_lib'
G = _fp.ZXF_ROOT + '/realms_test/gastric'
PPM = 10.0
P = 1.007276466
D = {"[M+H]+": P, "[M-H]-": -P, "[M+Na]+": 22.989218, "[M+K]+": 38.963158,
     "[M+NH4]+": 18.033823, "[M+H3N+H]+": 18.033823, "[M+H2O+H]+": 19.018390,
     "[M-H2O+H]+": -18.010565 + P, "[M-H2O-H]-": -18.010565 - P,
     "[M-H-CO2]-": -44.997655 - P, "[M-H4O2+H]+": -36.021130 + P,
     "[M+Cl]-": 34.969402, "[M+FA-H]-": 44.998201, "[M+HCOO]-": 44.998201}


def smi_mass(s):
    if not s:
        return np.nan
    m = Chem.MolFromSmiles(s)
    return Descriptors.ExactMolWt(m) if m is not None else np.nan


# ---- 库的中性质量（按化合物） ----
meta_a = pd.read_parquet(f"{B}/meta_a.parquet")
ik_tr = np.load(f"{B}/train_real_ik.npy", allow_pickle=True).astype(str)
m_tr = np.array([smi_mass(s) for s in meta_a.smiles.values], dtype=np.float64)
f = np.isnan(m_tr)
m_tr[f] = meta_a.precursor_mz.values[f] - P

zg = np.load(f"{GL}/gnps_emb.npz", allow_pickle=True)
ik_g = zg["keys"].astype(str)
rows = json.load(open(f"{B}/gnps_rows.json"))
smi_g = {}
for r in rows:
    smi_g.setdefault(r["key"], r["smi"])
m_g = np.array([smi_mass(smi_g.get(k, "")) for k in ik_g], dtype=np.float64)

zm = np.load(f"{MB}/massbank_emb3.npz", allow_pickle=True)
ik_m = zm["keys"].astype(str)
m_m = zm["mass"].astype(np.float64)

md = pickle.load(open(f"{IDX}/metadata.pkl", "rb"))
ik_all = np.array([m["inchikey"][:14] for m in md])
prec_all = np.array([m["precursor_mz"] for m in md], dtype=np.float64)
hmdb_rows = np.load(f"{B}/hmdb_rows.npy")
ik_p = ik_all[hmdb_rows]
m_p = prec_all[hmdb_rows] - P

SRC = {
    "NIST20": (ik_tr, m_tr),
    "+GNPS": (np.concatenate([ik_tr, ik_g]), np.concatenate([m_tr, m_g])),
    "+MassBank": (np.concatenate([ik_tr, ik_g, ik_m]), np.concatenate([m_tr, m_g, m_m])),
    "+HMDB": (np.concatenate([ik_tr, ik_g, ik_m, ik_p]),
              np.concatenate([m_tr, m_g, m_m, m_p])),
}
SRC_NO_GNPS = {
    "NIST20": (ik_tr, m_tr),
    "+MassBank": (np.concatenate([ik_tr, ik_m]), np.concatenate([m_tr, m_m])),
    "+HMDB": (np.concatenate([ik_tr, ik_m, ik_p]), np.concatenate([m_tr, m_m, m_p])),
}


def cov(ik_l, m_l, queries):
    """queries: list of (key, neutral_mass)"""
    ok = np.isfinite(m_l)
    iks, ms = ik_l[ok], m_l[ok]
    order = np.argsort(ms)
    iks, ms = iks[order], ms[order]
    hit = 0
    for k, q in queries:
        w = q * PPM * 1e-6
        lo, hi = np.searchsorted(ms, q - w), np.searchsorted(ms, q + w)
        if hi > lo and (iks[lo:hi] == k).any():
            hit += 1
    return hit / len(queries)


res = {}
# NIST20 测试集
z = np.load(f"{B}/E_q_meta.npz", allow_pickle=True)
truth = z["truth"].astype(str)
prec = z["prec"].astype(np.float64)
adt = z["adduct"].astype(str)
qn = prec - np.array([D.get(a, P) for a in adt])
q_nist = list(zip(truth, qn))
for name, (ikl, ml) in SRC.items():
    res.setdefault("NIST20_test", {})[name] = cov(ikl, ml, q_nist)
print("NIST20_test", {k: round(v, 4) for k, v in res["NIST20_test"].items()}, flush=True)

# GNPS（库不含 GNPS）
uniq = {}
for r in rows:
    uniq.setdefault(r["key"], smi_mass(r["smi"]))
q_gnps = [(k, v) for k, v in uniq.items() if np.isfinite(v)]
for name, (ikl, ml) in SRC_NO_GNPS.items():
    res.setdefault("GNPS", {})[name] = cov(ikl, ml, q_gnps)
print("GNPS", {k: round(v, 4) for k, v in res["GNPS"].items()}, flush=True)

# 胃癌面板
cache = json.load(open(f"{G}/panel_structure_cache.json"))
data = pickle.load(open(f"{G}/gastric_parsed.pkl", "rb"))
for pol, names, mzs in (("POS", data["n_pos"], np.array(data["mz_pos"])),
                        ("NEG", data["n_neg"], np.array(data["mz_neg"]))):
    adt = "[M+H]+" if pol == "POS" else "[M-H]-"
    qs = []
    for i, nm in enumerate(names):
        ik = (cache.get(nm, {}).get("ik") or "")[:14]
        if ik:
            qs.append((ik, float(mzs[i]) - D[adt]))
    for name, (ikl, ml) in SRC.items():
        res.setdefault(f"Gastric_{pol}", {})[name] = cov(ikl, ml, qs)
    print(f"Gastric_{pol}", {k: round(v, 4) for k, v in res[f"Gastric_{pol}"].items()}, flush=True)

json.dump(res, open(f"{G}/coverage_three_sets.json", "w"), indent=1, ensure_ascii=False)
print("saved")
