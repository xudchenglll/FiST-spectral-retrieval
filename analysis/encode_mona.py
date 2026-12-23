import fist_paths as _fp
"""编码 MoNA：1.36M 条 MS2 用 FiST 编码。"""
import json
import sys
import time

import numpy as np
import torch

sys.path.insert(0, _fp.REPRO_ROOT + '/03_Code')
from config import ADDUCT_MAPPING, INSTRUMENT_MAPPING
from cache_embeddings import spectra_to_pist_input, collate_raw_spectra, load_pist_model

IN = _fp.ZXF_ROOT + '/realms_test/mona/mona_ms2.npz'
OUT = _fp.ZXF_ROOT + '/realms_test/mona/mona_emb.npz'
dev = "cuda"

z = np.load(IN, allow_pickle=True)
mz, inten = z["mz"], z["inten"]
off = z["offset"]
prec = z["prec"].astype(np.float64)
ce_raw = z["ce"]
keys = z["key"].astype(str)
ptype = z["ptype"].astype(str)
mode = z["mode"].astype(str)

n = len(keys)
print("谱:", n, flush=True)

P = 1.007276466
AD = {"[M+H]+": "M+H", "[M-H]-": "M-H", "[M+Na]+": "M+Na", "[M+K]+": "M+K",
      "[M+NH4]+": "M+NH4", "[M+H-H2O]+": "M+H-H2O", "[M+Cl]-": "M+Cl"}
# 前体类型字符串映射
def adduct_id(pt, md):
    pt = (pt or "").strip()
    if pt in ADDUCT_MAPPING:
        return ADDUCT_MAPPING[pt]
    u = pt.upper().replace(" ", "")
    mp = {
        "M+H": "[M+H]+", "(M+H)+": "[M+H]+", "M-H": "[M-H]-", "DEPROTONATEDMOLECULE": "[M-H]-",
        "M+NA": "[M+Na]+", "M+K": "[M+K]+", "M+NH4": "[M+NH4]+", "M+H-H2O": "[M+H-H2O]+",
        "M+CL": "[M+Cl]-", "M+": "[M]+", "M+2NA": "[M+2Na]2+",
    }
    key = mp.get(u)
    if key and key in ADDUCT_MAPPING:
        return ADDUCT_MAPPING[key]
    return ADDUCT_MAPPING.get("[M+H]+" if md == "P" else "[M-H]-", 0)

I_ID = INSTRUMENT_MAPPING.get("HCD", 0)
model = load_pist_model(_fp.REPRO_ROOT + '/weights/pist_v2_best.pt', dev)
B = 1024
outs = []
t0 = time.time()
for s in range(0, n, B):
    e = min(s + B, n)
    buf = []
    for i in range(s, e):
        a, b = int(off[i]), int(off[i + 1])
        c = ce_raw[i]
        c = float(c) if np.isfinite(c) else 35.0
        c = min(max(c, 0.0), 80.0)
        buf.append(spectra_to_pist_input(mz[a:b].astype(np.float64),
                                         inten[a:b].astype(np.float64),
                                         max_peaks=60, precursor_mz=float(prec[i]), ce=c))
    col = collate_raw_spectra(buf)
    adt = [adduct_id(ptype[i], mode[i]) for i in range(s, e)]
    col["adduct_types"] = torch.tensor(adt, dtype=torch.long)
    col["instruments"] = torch.tensor([I_ID] * len(buf))
    d = {kk: v.to(dev) for kk, v in col.items()}
    with torch.no_grad():
        E = model.encode(mzs=d["mzs"], log_intensities=d["log_intensities"],
                         neutral_losses=d["neutral_losses"], ranks=d["ranks"], masks=d["masks"],
                         collision_energies=d["collision_energies"], precursor_mzs=d["precursor_mzs"],
                         adduct_types=d["adduct_types"], instruments=d["instruments"])
    outs.append(E.cpu().numpy().astype(np.float32))
    if (s // B) % 100 == 0:
        print(f"  {e:,}/{n:,} {time.time()-t0:.0f}s", flush=True)

E = np.concatenate(outs)
E /= (np.linalg.norm(E, axis=1, keepdims=True) + 1e-8)
np.savez_compressed(OUT, E=E, keys=keys, prec=prec.astype(np.float32))
print("saved", OUT, E.shape, f"{time.time()-t0:.0f}s", flush=True)
