import fist_paths as _fp
"""卵巢癌：A（仅实验库）vs C（+校准预测谱）覆盖率与 Top-1。"""
import json
import os
import pickle
import sys

import numpy as np
import torch

sys.path.insert(0, _fp.REPRO_ROOT + '/03_Code')
from config import ADDUCT_MAPPING, INSTRUMENT_MAPPING
from cache_embeddings import spectra_to_pist_input, collate_raw_spectra, load_pist_model

IDX = _fp.ZXF_ROOT + '/NIST20_MSMS_Retrieval_Repro/05_Predicted_Spectra_and_Index/Unified_Vector_Index'
B = _fp.REPRO_ROOT + '/bench'
G = _fp.ZXF_ROOT + '/realms_test'
dev = "cuda"
PPM = 10.0

md = pickle.load(open(f"{IDX}/metadata.pkl", "rb"))
src = np.array([m["source"] for m in md])
prec = np.array([m["precursor_mz"] for m in md], dtype=np.float64)
ik = np.array([m["inchikey"][:14] for m in md])
emb = np.load(f"{IDX}/embeddings.npy", mmap_mode="r")
E_cal = np.load(f"{B}/hmdb_E_cal.npy", mmap_mode="r")
hmdb_rows = np.load(f"{B}/hmdb_rows.npy")
row2cal = {int(r): k for k, r in enumerate(hmdb_rows)}
order = np.argsort(prec); ps = prec[order]
real_rows = np.where(src == "nist20")[0]
o = np.argsort(prec[real_rows]); rows_real = real_rows[o]; prec_real = prec[rows_real]

model = load_pist_model(_fp.REPRO_ROOT + '/weights/pist_v2_best.pt', dev)
a_id = ADDUCT_MAPPING.get("[M+H]+", 0); i_id = INSTRUMENT_MAPPING.get("HCD", 0)

START = {
    "DDP-6Cell-1Ctrl-1Cell": [2.51, 14.33, 16.76, 24.5, 30.6, 32.7, 37.0],
    "SKOV3-11Cell-1Ctrl-1Cell": [8.6, 11.1, 13.0, 15.3, 18.0, 20.5, 22.6, 24.8, 28.9, 31.6, 34.1, 38.7],
    "DDP-4Ctrl-5Cell": [31.3, 33.6, 42.8, 45.2, 47.4],
}
OV = f"{G}/ovarian/mgf"
out = []
for fp in sorted(p for p in os.listdir(OV) if p.endswith(".mgf")):
    base = fp[:-4]
    starts = np.array(START.get(base, [])) * 60.0
    recs = []
    cur = None
    for line in open(os.path.join(OV, fp), errors="ignore"):
        line = line.rstrip("\n")
        if line == "BEGIN IONS":
            cur = {"mz": [], "int": [], "prec": None, "rt": None}
        elif line == "END IONS":
            if cur and cur["prec"] and len(cur["mz"]) >= 5 and len(starts):
                k = np.searchsorted(starts, cur["rt"]) - 1
                if k >= 0 and cur["rt"] - starts[k] < 200:
                    recs.append(cur)
            cur = None
        elif cur is not None:
            if line.startswith("PEPMASS="):
                try: cur["prec"] = float(line.split("=")[1].split()[0])
                except Exception: pass
            elif line.startswith("RTINSECONDS="):
                try: cur["rt"] = float(line.split("=")[1])
                except Exception: pass
            else:
                p = line.split()
                if len(p) >= 2 and p[0][0].isdigit():
                    try: cur["mz"].append(float(p[0])); cur["int"].append(float(p[1]))
                    except ValueError: pass
    if not recs:
        continue
    buf, outs = [], []
    for r in recs:
        buf.append(spectra_to_pist_input(np.asarray(r["mz"], np.float64),
                                         np.asarray(r["int"], np.float64),
                                         max_peaks=60, precursor_mz=r["prec"], ce=35.0))
        if len(buf) == 512:
            col = collate_raw_spectra(buf)
            col["adduct_types"] = torch.tensor([a_id] * len(buf))
            col["instruments"] = torch.tensor([i_id] * len(buf))
            d = {k: v.to(dev) for k, v in col.items()}
            with torch.no_grad():
                outs.append(model.encode(mzs=d["mzs"], log_intensities=d["log_intensities"],
                                         neutral_losses=d["neutral_losses"], ranks=d["ranks"],
                                         masks=d["masks"], collision_energies=d["collision_energies"],
                                         precursor_mzs=d["precursor_mzs"], adduct_types=d["adduct_types"],
                                         instruments=d["instruments"]).cpu().numpy().astype(np.float32))
            buf = []
    if buf:
        col = collate_raw_spectra(buf)
        col["adduct_types"] = torch.tensor([a_id] * len(buf))
        col["instruments"] = torch.tensor([i_id] * len(buf))
        d = {k: v.to(dev) for k, v in col.items()}
        with torch.no_grad():
            outs.append(model.encode(mzs=d["mzs"], log_intensities=d["log_intensities"],
                                     neutral_losses=d["neutral_losses"], ranks=d["ranks"],
                                     masks=d["masks"], collision_energies=d["collision_energies"],
                                     precursor_mzs=d["precursor_mzs"], adduct_types=d["adduct_types"],
                                     instruments=d["instruments"]).cpu().numpy().astype(np.float32))
    E = np.concatenate(outs)
    E /= (np.linalg.norm(E, axis=1, keepdims=True) + 1e-8)

    for mode in ("A", "C"):
        cov = 0; n = 0
        for i, r in enumerate(recs):
            q = float(r["prec"]); w = q * PPM * 1e-6
            if mode == "A":
                lo, hi = np.searchsorted(prec_real, q - w), np.searchsorted(prec_real, q + w)
                if hi <= lo:
                    n += 1; continue
                rws = rows_real[lo:hi]
                V = np.asarray(emb[rws], dtype=np.float32)
                V /= (np.linalg.norm(V, axis=1, keepdims=True) + 1e-8)
            else:
                lo, hi = np.searchsorted(ps, q - w), np.searchsorted(ps, q + w)
                if hi <= lo:
                    n += 1; continue
                rws = order[lo:hi]
                V = np.asarray(emb[rws], dtype=np.float32)
                V /= (np.linalg.norm(V, axis=1, keepdims=True) + 1e-8)
                hc = np.array([row2cal.get(int(x), -1) for x in rws])
                m = hc >= 0
                if m.any():
                    V[m] = E_cal[hc[m]].astype(np.float32)
                    V[m] /= (np.linalg.norm(V[m], axis=1, keepdims=True) + 1e-8)
            cov += 1
            n += 1
        r = {"dataset": base, "mode": mode, "n": n, "coverage": cov / n}
        out.append(r)
        print(json.dumps(r), flush=True)

json.dump(out, open(f"{G}/ovarian_AC.json", "w"), indent=1)
print("DONE", flush=True)
