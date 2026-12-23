import fist_paths as _fp
"""编码 MassBank 实验谱。"""
import json
import sys
import time

import numpy as np
import torch

sys.path.insert(0, _fp.REPRO_ROOT + '/03_Code')
from config import ADDUCT_MAPPING, INSTRUMENT_MAPPING
from cache_embeddings import spectra_to_pist_input, collate_raw_spectra, load_pist_model

MB = _fp.ZXF_ROOT + '/realms_test/massbank'
dev = "cuda"

rows = json.load(open(f"{MB}/massbank_parsed.json"))
print("MassBank 记录:", len(rows), flush=True)
model = load_pist_model(_fp.REPRO_ROOT + '/weights/pist_v2_best.pt', dev)
A_POS = ADDUCT_MAPPING.get("[M+H]+", 0)
A_NEG = ADDUCT_MAPPING.get("[M-H]-", 0)
I_ID = INSTRUMENT_MAPPING.get("HCD", 0)


def flush(buf):
    col = collate_raw_spectra(buf)
    adt = [A_POS if m == "POSITIVE" else A_NEG for m in buf_meta]
    col["adduct_types"] = torch.tensor(adt)
    col["instruments"] = torch.tensor([I_ID] * len(buf))
    d = {k: v.to(dev) for k, v in col.items()}
    with torch.no_grad():
        return model.encode(mzs=d["mzs"], log_intensities=d["log_intensities"],
                            neutral_losses=d["neutral_losses"], ranks=d["ranks"],
                            masks=d["masks"], collision_energies=d["collision_energies"],
                            precursor_mzs=d["precursor_mzs"], adduct_types=d["adduct_types"],
                            instruments=d["instruments"]).cpu().numpy().astype(np.float32)


outs, buf, buf_meta = [], [], []
t0 = time.time()
for k, r in enumerate(rows):
    ce = 35.0
    try:
        s = str(r.get("ce", ""))
        num = float("".join(ch for ch in s.split("(")[0] if ch.isdigit() or ch == "."))
        ce = min(max(num, 0.0), 80.0)
    except Exception:
        pass
    buf.append(spectra_to_pist_input(np.asarray(r["mz"], np.float64),
                                     np.asarray(r["int"], np.float64),
                                     max_peaks=60, precursor_mz=float(r["prec"]), ce=ce))
    buf_meta.append(r.get("mode", "POSITIVE"))
    if len(buf) == 512:
        outs.append(flush(buf)); buf, buf_meta = [], []
        if (k // 512) % 40 == 0:
            print(f"  {k+512:,}/{len(rows):,} {time.time()-t0:.0f}s", flush=True)
if buf:
    outs.append(flush(buf))

E = np.concatenate(outs)
E /= (np.linalg.norm(E, axis=1, keepdims=True) + 1e-8)
np.savez_compressed(f"{MB}/massbank_emb.npz", E=E,
                    keys=np.array([r["key"] for r in rows]),
                    prec=np.array([r["prec"] for r in rows], dtype=np.float64))
print("saved", E.shape, f"{time.time()-t0:.0f}s", flush=True)
