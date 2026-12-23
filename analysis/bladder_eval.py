import fist_paths as _fp
"""膀胱癌：FiST vs ModCos 一致性（复用已细化谱）。"""
import json
import pickle
import sys

import h5py
import numpy as np
import torch

sys.path.insert(0, _fp.REPRO_ROOT + '/03_Code')
from config import ADDUCT_MAPPING, INSTRUMENT_MAPPING
from cache_embeddings import spectra_to_pist_input, collate_raw_spectra, load_pist_model

IDX = _fp.ZXF_ROOT + '/NIST20_MSMS_Retrieval_Repro/05_Predicted_Spectra_and_Index/Unified_Vector_Index'
H5 = _fp.REPRO_ROOT + '/data/nist20_processed.hdf5'
B = _fp.REPRO_ROOT + '/bench'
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

ref = json.load(open(_fp.ZXF_ROOT + '/realms_test/ms2_refined.json'))
print("细化谱:", len(ref), flush=True)
rng = np.random.RandomState(0)
idx = rng.choice(len(ref), min(SUBSET, len(ref)), replace=False)
recs = [ref[i] for i in idx]

model = load_pist_model(_fp.REPRO_ROOT + '/weights/pist_v2_best.pt', dev)
a_id = ADDUCT_MAPPING.get("[M+H]+", 0); i_id = INSTRUMENT_MAPPING.get("HCD", 0)
buf, outs = [], []
for r in recs:
    pk = np.asarray(r["pk"], np.float64)
    buf.append(spectra_to_pist_input(pk[:, 0], pk[:, 1], max_peaks=60,
                                     precursor_mz=float(r["pep_refined"]), ce=35.0))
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

cov = agree = n = 0
with h5py.File(H5, "r") as f:
    sids = [x.decode() if isinstance(x, bytes) else x for x in f["metadata"]["spec_ids"][:]]
    sid2i = {s: i for i, s in enumerate(sids)}
    cache = {}
    for i, r in enumerate(recs):
        q = float(r["pep_refined"]); w = q * PPM * 1e-6
        lo, hi = np.searchsorted(prec_real, q - w), np.searchsorted(prec_real, q + w)
        n += 1
        if hi <= lo:
            continue
        cov += 1
        rws = rows_real[lo:hi]
        V = np.asarray(emb[rws], dtype=np.float32)
        V /= (np.linalg.norm(V, axis=1, keepdims=True) + 1e-8)
        j = int(np.argmax(V @ E[i]))
        fist_top = ik[rws[j]]
        pk = np.asarray(r["pk"], np.float64)
        vq = binvec(pk[:, 0], pk[:, 1])
        best, best_ik = -1.0, None
        for rr in rws[:40]:
            if int(rr) not in cache:
                ji = sid2i.get(md[int(rr)]["spec_id"])
                if ji is None:
                    cache[int(rr)] = None
                    continue
                g = f[f"samples/sample_{ji}"]
                cache[int(rr)] = binvec(g["mzs"][:].astype(np.float64), g["intensities"][:].astype(np.float64))
            v = cache[int(rr)]
            if v is None:
                continue
            s = modcos(vq, v)
            if s > best:
                best, best_ik = s, ik[rr]
        if best_ik is not None and best_ik == fist_top:
            agree += 1

res = {"dataset": "bladder", "n": n, "coverage": cov / n, "agree": agree / max(cov, 1)}
print(json.dumps(res), flush=True)
json.dump([res], open(_fp.ZXF_ROOT + '/realms_test/bladder_compare.json', "w"), indent=1)
print("DONE", flush=True)
