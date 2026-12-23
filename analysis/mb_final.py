import fist_paths as _fp
"""MassBank 最终解析（MS2 + ExactMass）并编码。"""
import json
import re
import sys
import time

import numpy as np
import torch

sys.path.insert(0, _fp.REPRO_ROOT + '/03_Code')
from config import ADDUCT_MAPPING, INSTRUMENT_MAPPING
from cache_embeddings import spectra_to_pist_input, collate_raw_spectra, load_pist_model

MSP = _fp.ZXF_ROOT + '/realms_test/massbank/MassBank_NISTformat.msp'
MB = _fp.ZXF_ROOT + '/realms_test/massbank'
dev = "cuda"

recs, cur, peaks = [], {}, []
with open(MSP, errors="ignore") as f:
    for line in f:
        line = line.rstrip("\n")
        if line.startswith("Name:"):
            if cur and peaks:
                cur["mz"] = [p[0] for p in peaks]; cur["int"] = [p[1] for p in peaks]
                recs.append(cur)
            cur = {"name": line.split(":", 1)[1].strip()}; peaks = []
        elif line.strip() == "" or line.startswith("-----"):
            if cur and peaks:
                cur["mz"] = [p[0] for p in peaks]; cur["int"] = [p[1] for p in peaks]
                recs.append(cur); cur, peaks = {}, []
        elif ":" in line and not re.match(r"^\d", line):
            k, v = line.split(":", 1)
            cur[k.strip().lower()] = v.strip()
        else:
            p = line.split()
            if len(p) >= 2:
                try:
                    peaks.append((float(p[0]), float(p[1])))
                except ValueError:
                    pass
if cur and peaks:
    cur["mz"] = [p[0] for p in peaks]; cur["int"] = [p[1] for p in peaks]
    recs.append(cur)

good = []
for r in recs:
    st = r.get("spectrum_type", "MS2").upper()
    if st not in ("MS2", "MS/MS"):
        continue
    ik = r.get("inchikey", "")
    if not ik or len(ik) < 14:
        continue
    if len(r.get("mz", [])) < 5:
        continue
    try:
        prec = float(r.get("precursormz", "nan"))
        em = float(r.get("exactmass", "nan"))
    except ValueError:
        continue
    if not (np.isfinite(prec) and np.isfinite(em)):
        continue
    good.append({"key": ik[:14], "prec": prec, "exactmass": em,
                 "mode": r.get("ion_mode", "").upper(), "name": r.get("name", ""),
                 "ce": r.get("collision_energy", ""), "mz": r["mz"], "int": r["int"]})
print("最终可用:", len(good), "| 化合物", len({g['key'] for g in good}), flush=True)
json.dump(good, open(f"{MB}/massbank_parsed3.json", "w"))

model = load_pist_model(_fp.REPRO_ROOT + '/weights/pist_v2_best.pt', dev)
A_POS = ADDUCT_MAPPING.get("[M+H]+", 0); A_NEG = ADDUCT_MAPPING.get("[M-H]-", 0)
I_ID = INSTRUMENT_MAPPING.get("HCD", 0)

outs, buf, meta = [], [], []
t0 = time.time()
def do_flush(buf, meta):
    col = collate_raw_spectra(buf)
    col["adduct_types"] = torch.tensor([A_POS if m == "POSITIVE" else A_NEG for m in meta])
    col["instruments"] = torch.tensor([I_ID] * len(buf))
    d = {k: v.to(dev) for k, v in col.items()}
    with torch.no_grad():
        return model.encode(mzs=d["mzs"], log_intensities=d["log_intensities"],
                            neutral_losses=d["neutral_losses"], ranks=d["ranks"], masks=d["masks"],
                            collision_energies=d["collision_energies"], precursor_mzs=d["precursor_mzs"],
                            adduct_types=d["adduct_types"],
                            instruments=d["instruments"]).cpu().numpy().astype(np.float32)

for k, r in enumerate(good):
    ce = 35.0
    try:
        s = str(r.get("ce", ""))
        num = float("".join(c for c in s.split("(")[0] if c.isdigit() or c == "."))
        ce = min(max(num, 0.0), 80.0)
    except Exception:
        pass
    buf.append(spectra_to_pist_input(np.asarray(r["mz"], np.float64),
                                     np.asarray(r["int"], np.float64),
                                     max_peaks=60, precursor_mz=float(r["prec"]), ce=ce))
    meta.append(r.get("mode", "POSITIVE"))
    if len(buf) == 512:
        outs.append(do_flush(buf, meta)); buf, meta = [], []
if buf:
    outs.append(do_flush(buf, meta))
E = np.concatenate(outs)
E /= (np.linalg.norm(E, axis=1, keepdims=True) + 1e-8)
np.savez_compressed(f"{MB}/massbank_emb3.npz", E=E,
                    keys=np.array([r["key"] for r in good]),
                    prec=np.array([r["prec"] for r in good], dtype=np.float64),
                    mass=np.array([r["exactmass"] for r in good], dtype=np.float64))
print("saved", E.shape, f"{time.time()-t0:.0f}s", flush=True)
