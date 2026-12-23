import fist_paths as _fp
"""卵巢癌 + 膀胱癌：无真值场景下的覆盖率与方法一致性对比（FiST vs ModCos）。"""
import json
import os
import pickle
import re
import sys

import h5py
import numpy as np
import torch

sys.path.insert(0, _fp.REPRO_ROOT + '/03_Code')
from config import ADDUCT_MAPPING, INSTRUMENT_MAPPING
from cache_embeddings import spectra_to_pist_input, collate_raw_spectra, load_pist_model

IDX = _fp.ZXF_ROOT + '/NIST20_MSMS_Retrieval_Repro/05_Predicted_Spectra_and_Index/Unified_Vector_Index'
H5 = _fp.REPRO_ROOT + '/data/nist20_processed.hdf5'
G = _fp.ZXF_ROOT + '/realms_test'
dev = "cuda"
PPM = 10.0
SUBSET = 1200

md = pickle.load(open(f"{IDX}/metadata.pkl", "rb"))
src = np.array([m["source"] for m in md])
prec = np.array([m["precursor_mz"] for m in md], dtype=np.float64)
ik = np.array([m["inchikey"][:14] for m in md])
real_rows = np.where(src == "nist20")[0]
o = np.argsort(prec[real_rows]); rows_real = real_rows[o]; prec_real = prec[rows_real]
emb = np.load(f"{IDX}/embeddings.npy", mmap_mode="r")
model = load_pist_model(_fp.REPRO_ROOT + '/weights/pist_v2_best.pt', dev)


def binvec(mz, it, lo=0.0, hi=1000.0, tol=0.05):
    n = int((hi - lo) / tol)
    v = np.zeros(n, np.float32)
    b = ((np.asarray(mz) - lo) / tol).astype(int)
    ok = (b >= 0) & (b < n)
    np.maximum.at(v, b[ok], np.asarray(it, np.float32)[ok])
    return v


def modcos(v1, v2):
    a = np.sqrt(v1); b = np.sqrt(v2)
    s = float(a @ b) + float(a[1:] @ b[:-1]) + float(a[:-1] @ b[1:])
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return s / (na * nb) if na > 0 and nb > 0 else 0.0


def encode(recs, pol):
    adt = "[M+H]+" if pol == "POS" else "[M-H]-"
    a_id = ADDUCT_MAPPING.get(adt, 0); i_id = INSTRUMENT_MAPPING.get("HCD", 0)
    outs, buf = [], []
    for r in recs:
        buf.append(spectra_to_pist_input(np.asarray(r["mz"], np.float64),
                                         np.asarray(r["int"], np.float64),
                                         max_peaks=60, precursor_mz=float(r["prec"]), ce=35.0))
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
    return E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-8)


def evaluate(name, recs, pol):
    if not recs:
        return None
    E = encode(recs, pol)
    cov = agree = n = 0
    with h5py.File(H5, "r") as f:
        sids = [x.decode() if isinstance(x, bytes) else x for x in f["metadata"]["spec_ids"][:]]
        sid2i = {s: i for i, s in enumerate(sids)}
        cache = {}
        for i in range(len(recs)):
            q = float(recs[i]["prec"]); w = q * PPM * 1e-6
            lo, hi = np.searchsorted(prec_real, q - w), np.searchsorted(prec_real, q + w)
            n += 1
            if hi <= lo:
                continue
            cov += 1
            rws = rows_real[lo:hi]
            V = np.asarray(emb[rws], dtype=np.float32)
            V /= (np.linalg.norm(V, axis=1, keepdims=True) + 1e-8)
            s = V @ E[i]
            j = int(np.argmax(s))
            fist_top = ik[rws[j]]
            # ModCos
            vq = binvec(np.asarray(recs[i]["mz"], np.float64), np.asarray(recs[i]["int"], np.float64))
            best, best_ik = -1.0, None
            for r in rws[:40]:
                sid = md[int(r)]["spec_id"]
                ji = sid2i.get(sid)
                if ji is None:
                    continue
                if int(r) not in cache:
                    g = f[f"samples/sample_{ji}"]
                    cache[int(r)] = binvec(g["mzs"][:].astype(np.float64), g["intensities"][:].astype(np.float64))
                v = modcos(vq, cache[int(r)])
                if v > best:
                    best, best_ik = v, ik[r]
            if best_ik is not None and best_ik == fist_top:
                agree += 1
    return {"dataset": name, "n": n, "coverage": cov / n, "agree": agree / max(cov, 1)}


# ---------- 卵巢癌 ----------
OV = f"{G}/ovarian/mgf"
START = {
    "DDP-6Cell-1Ctrl-1Cell": [2.51, 14.33, 16.76, 24.5, 30.6, 32.7, 37.0],
    "SKOV3-11Cell-1Ctrl-1Cell": [8.6, 11.1, 13.0, 15.3, 18.0, 20.5, 22.6, 24.8, 28.9, 31.6, 34.1, 38.7],
    "DDP-4Ctrl-5Cell": [31.3, 33.6, 42.8, 45.2, 47.4],
}
out = []
for fp in sorted([p for p in os.listdir(OV) if p.endswith(".mgf")]):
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
                # 归属到最近的 Cell 起始时间之后
                k = np.searchsorted(starts, cur["rt"]) - 1
                if k >= 0 and cur["rt"] - starts[k] < 200:
                    recs.append({"mz": np.asarray(cur["mz"], np.float32),
                                 "int": np.asarray(cur["int"], np.float32),
                                 "prec": cur["prec"], "rt": cur["rt"]})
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
    rng = np.random.RandomState(0)
    idx = rng.choice(len(recs), min(SUBSET, len(recs)), replace=False)
    sub = [recs[i] for i in idx]
    r = evaluate(f"ovarian:{base}", sub, "POS")
    print(json.dumps(r), flush=True)
    out.append(r)

json.dump(out, open(f"{G}/ovarian_compare.json", "w"), indent=1)
print("DONE", flush=True)
