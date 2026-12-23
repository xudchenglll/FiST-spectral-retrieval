import fist_paths as _fp
"""膀胱 + 卵巢：三方法（FiST / ModCos / BinnedCos）在真实数据上的对比（无真值代理指标）。"""
import json
import os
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
G = _fp.ZXF_ROOT + '/realms_test'
dev = "cuda"
PPM = 10.0
NSUB = 600

md = pickle.load(open(f"{IDX}/metadata.pkl", "rb"))
src = np.array([m["source"] for m in md])
prec = np.array([m["precursor_mz"] for m in md], dtype=np.float64)
ik = np.array([m["inchikey"][:14] for m in md])
emb = np.load(f"{IDX}/embeddings.npy", mmap_mode="r")
real_rows = np.where(src == "nist20")[0]
o = np.argsort(prec[real_rows]); rows_real = real_rows[o]; prec_real = prec[rows_real]

model = load_pist_model(_fp.REPRO_ROOT + '/weights/pist_v2_best.pt', dev)
a_id = ADDUCT_MAPPING.get("[M+H]+", 0); i_id = INSTRUMENT_MAPPING.get("HCD", 0)


def binvec(mz, it, lo=0.0, hi=1000.0, tol=0.05):
    n = int((hi - lo) / tol)
    v = np.zeros(n, np.float32)
    b = ((np.asarray(mz) - lo) / tol).astype(int)
    ok = (b >= 0) & (b < n)
    np.maximum.at(v, b[ok], np.asarray(it, np.float32)[ok])
    return v


def cos01(v1, v2):
    a = np.sqrt(v1); b = np.sqrt(v2)
    s = float(a @ b) + float(a[1:] @ b[:-1]) + float(a[:-1] @ b[1:])
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return s / (na * nb) if na > 0 and nb > 0 else 0.0


def bincos(v1, v2):
    a = np.sqrt(v1); b = np.sqrt(v2)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b) / (na * nb) if na > 0 and nb > 0 else 0.0


def encode(recs, pol, ce=35.0):
    adt = "[M+H]+" if pol == "POS" else "[M-H]-"
    A = ADDUCT_MAPPING.get(adt, 0); I = INSTRUMENT_MAPPING.get("HCD", 0)
    buf, outs = [], []
    for r in recs:
        buf.append(spectra_to_pist_input(np.asarray(r["mz"], np.float64),
                                         np.asarray(r["int"], np.float64),
                                         max_peaks=60, precursor_mz=float(r["prec"]), ce=ce))
        if len(buf) == 512:
            col = collate_raw_spectra(buf)
            col["adduct_types"] = torch.tensor([A] * len(buf))
            col["instruments"] = torch.tensor([I] * len(buf))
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
        col["adduct_types"] = torch.tensor([A] * len(buf))
        col["instruments"] = torch.tensor([I] * len(buf))
        d = {k: v.to(dev) for k, v in col.items()}
        with torch.no_grad():
            outs.append(model.encode(mzs=d["mzs"], log_intensities=d["log_intensities"],
                                     neutral_losses=d["neutral_losses"], ranks=d["ranks"],
                                     masks=d["masks"], collision_energies=d["collision_energies"],
                                     precursor_mzs=d["precursor_mzs"], adduct_types=d["adduct_types"],
                                     instruments=d["instruments"]).cpu().numpy().astype(np.float32))
    E = np.concatenate(outs)
    return E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-8)


def compare(name, recs, pol, ce=35.0):
    E = encode(recs, pol, ce)
    stats = {m: {"score_modcos": [], "score_bincos": [], "top1": []} for m in ("FiST", "ModCos", "BinnedCos")}
    with h5py.File(H5, "r") as f:
        sids = [x.decode() if isinstance(x, bytes) else x for x in f["metadata"]["spec_ids"][:]]
        sid2i = {s: i for i, s in enumerate(sids)}
        pcache = {}
        for i, r in enumerate(recs):
            q = float(r["prec"]); w = q * PPM * 1e-6
            lo, hi = np.searchsorted(prec_real, q - w), np.searchsorted(prec_real, q + w)
            if hi <= lo:
                continue
            rws = rows_real[lo:hi]
            # library vectors
            libs = []
            for rr in rws[:40]:
                if int(rr) not in pcache:
                    ji = sid2i.get(md[int(rr)]["spec_id"])
                    pcache[int(rr)] = None if ji is None else binvec(
                        f[f"samples/sample_{ji}"]["mzs"][:].astype(np.float64),
                        f[f"samples/sample_{ji}"]["intensities"][:].astype(np.float64))
                libs.append(pcache[int(rr)])
            keep = [(k, int(rws[k])) for k, v in enumerate(libs) if v is not None]
            if not keep:
                continue
            idxs = [k for k, _ in keep]
            rrsel = [row for _, row in keep]
            Vemb = np.asarray(emb[[int(x) for x in rrsel]], dtype=np.float32)
            Vemb /= (np.linalg.norm(Vemb, axis=1, keepdims=True) + 1e-8)
            vq = binvec(np.asarray(r["mz"], np.float64), np.asarray(r["int"], np.float64))
            s_fist = Vemb @ E[i]
            s_mod = np.array([cos01(vq, libs[k]) for k in idxs])
            s_bin = np.array([bincos(vq, libs[k]) for k in idxs])
            top = {"FiST": int(np.argmax(s_fist)), "ModCos": int(np.argmax(s_mod)), "BinnedCos": int(np.argmax(s_bin))}
            for m, t in top.items():
                stats[m]["score_modcos"].append(float(s_mod[t]))
                stats[m]["score_bincos"].append(float(s_bin[t]))
                stats[m]["top1"].append(int(rrsel[t]))
    out = {"dataset": name, "n": len(stats["FiST"]["top1"])}
    for m in ("FiST", "ModCos", "BinnedCos"):
        sm = np.array(stats[m]["score_modcos"]); sb = np.array(stats[m]["score_bincos"])
        out[m] = {"modcos_mean": float(sm.mean()), "modcos_median": float(np.median(sm)),
                  "frac_modcos_ge07": float((sm >= 0.7).mean()),
                  "bincos_mean": float(sb.mean())}
    # 三方共识：某方法 top1 是否被至少另一方法选中
    t1 = {m: np.array(stats[m]["top1"]) for m in stats}
    for m in ("FiST", "ModCos", "BinnedCos"):
        others = [t1[x] for x in t1 if x != m]
        out[m]["consensus"] = float(np.mean([any(t1[m][i] == od[i] for od in others)
                                             for i in range(len(t1[m]))]))
    print(json.dumps(out, ensure_ascii=False), flush=True)
    return out


results = []
# 卵巢
OV = f"{G}/ovarian/mgf"
START = {
    "DDP-6Cell-1Ctrl-1Cell": [2.51, 14.33, 16.76, 24.5, 30.6, 32.7, 37.0],
    "SKOV3-11Cell-1Ctrl-1Cell": [8.6, 11.1, 13.0, 15.3, 18.0, 20.5, 22.6, 24.8, 28.9, 31.6, 34.1, 38.7],
    "DDP-4Ctrl-5Cell": [31.3, 33.6, 42.8, 45.2, 47.4],
}
rng = np.random.RandomState(0)
for fp in sorted(p for p in os.listdir(OV) if p.endswith(".mgf")):
    base = fp[:-4]
    starts = np.array(START.get(base, [])) * 60.0
    recs, cur = [], None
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
    if recs:
        sub = [recs[i] for i in rng.choice(len(recs), min(NSUB, len(recs)), replace=False)]
        results.append(compare(f"ovarian:{base}", sub, "POS"))

# 膀胱
ref = json.load(open(f"{G}/ms2_refined.json"))
sel = [ref[i] for i in rng.choice(len(ref), min(NSUB, len(ref)), replace=False)]
bl = [{"mz": np.array([p[0] for p in r["pk"]], np.float32),
       "int": np.array([p[1] for p in r["pk"]], np.float32),
       "prec": r["pep_refined"]} for r in sel]
results.append(compare("bladder", bl, "POS"))

json.dump(results, open(f"{G}/three_method_compare.json", "w"), indent=1, ensure_ascii=False)
print("DONE", flush=True)
