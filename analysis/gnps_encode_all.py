import fist_paths as _fp
"""编码 GNPS 实验谱（作为实验层加入索引）。"""
import json
import sys
import time

import numpy as np
import torch

sys.path.insert(0, _fp.REPRO_ROOT + '/03_Code')
from config import ADDUCT_MAPPING, INSTRUMENT_MAPPING
from cache_embeddings import spectra_to_pist_input, collate_raw_spectra, load_pist_model

B = _fp.REPRO_ROOT + '/bench'
G = _fp.ZXF_ROOT + '/realms_test/gnps_lib'
dev = "cuda"

rows = json.load(open(f"{B}/gnps_rows.json"))
print("GNPS 谱数:", len(rows), flush=True)
model = load_pist_model(_fp.REPRO_ROOT + '/weights/pist_v2_best.pt', dev)
a_id = ADDUCT_MAPPING.get("[M+H]+", 0)
i_id = INSTRUMENT_MAPPING.get("HCD", 0)


def parse_mgf_peaks(r):
    mz = np.asarray(r["mz"], np.float64)
    it = np.asarray(r["int"], np.float64)
    return mz, it


outs = []
buf = []
t0 = time.time()
for k, r in enumerate(rows):
    mz, it = parse_mgf_peaks(r)
    buf.append(spectra_to_pist_input(mz, it, max_peaks=60, precursor_mz=float(r["prec"]), ce=35.0))
    if len(buf) == 512:
        col = collate_raw_spectra(buf)
        col["adduct_types"] = torch.tensor([a_id] * len(buf))
        col["instruments"] = torch.tensor([i_id] * len(buf))
        d = {kk: v.to(dev) for kk, v in col.items()}
        with torch.no_grad():
            outs.append(model.encode(mzs=d["mzs"], log_intensities=d["log_intensities"],
                                     neutral_losses=d["neutral_losses"], ranks=d["ranks"],
                                     masks=d["masks"], collision_energies=d["collision_energies"],
                                     precursor_mzs=d["precursor_mzs"], adduct_types=d["adduct_types"],
                                     instruments=d["instruments"]).cpu().numpy().astype(np.float32))
        buf = []
        if (k // 512) % 100 == 0:
            print(f"  {k+512:,}/{len(rows):,}  {time.time()-t0:.0f}s", flush=True)
if buf:
    col = collate_raw_spectra(buf)
    col["adduct_types"] = torch.tensor([a_id] * len(buf))
    col["instruments"] = torch.tensor([i_id] * len(buf))
    d = {kk: v.to(dev) for kk, v in col.items()}
    with torch.no_grad():
        outs.append(model.encode(mzs=d["mzs"], log_intensities=d["log_intensities"],
                                 neutral_losses=d["neutral_losses"], ranks=d["ranks"],
                                 masks=d["masks"], collision_energies=d["collision_energies"],
                                 precursor_mzs=d["precursor_mzs"], adduct_types=d["adduct_types"],
                                 instruments=d["instruments"]).cpu().numpy().astype(np.float32))
E = np.concatenate(outs)
E /= (np.linalg.norm(E, axis=1, keepdims=True) + 1e-8)
np.savez_compressed(f"{G}/gnps_emb.npz", E=E,
                    keys=np.array([r["key"] for r in rows]),
                    prec=np.array([r["prec"] for r in rows], dtype=np.float64))
print("saved", E.shape, f"{time.time()-t0:.0f}s", flush=True)
