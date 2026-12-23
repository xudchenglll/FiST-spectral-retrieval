import fist_paths as _fp
"""外部验证：GNPS MassBank/LIBRARY（独立实验谱库）在统一索引上的检索精度。"""
import json, pickle, re, sys
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, _fp.REPRO_ROOT + '/03_Code')
from config import ADDUCT_MAPPING, INSTRUMENT_MAPPING
from cache_embeddings import spectra_to_pist_input, collate_raw_spectra, load_pist_model
from train_adapter import BottleneckAdapter

IDX = _fp.ZXF_ROOT + '/NIST20_MSMS_Retrieval_Repro/05_Predicted_Spectra_and_Index/Unified_Vector_Index'
LIB = _fp.ZXF_ROOT + '/realms_test/gnps'
B = _fp.REPRO_ROOT + '/bench'
dev = "cuda"
PPM = 10.0


def parse_mgf(fp):
    out = []
    cur = None
    for line in open(fp, errors="ignore"):
        line = line.rstrip("\n")
        if line == "BEGIN IONS":
            cur = {"mz": [], "int": [], "meta": {}}
        elif line == "END IONS":
            if cur and len(cur["mz"]) >= 5:
                out.append(cur)
            cur = None
        elif cur is not None:
            m = re.match(r"^([\d.]+)\s+([\d.]+)$", line)
            if m:
                cur["mz"].append(float(m.group(1)))
                cur["int"].append(float(m.group(2)))
                continue
            if "=" in line:
                k, v = line.split("=", 1)
                cur["meta"][k.strip().upper()] = v.strip()
    return out


recs = []
for name in ("MASSBANK.mgf", "GNPS-LIBRARY.mgf"):
    import os
    fp = os.path.join(LIB, name)
    if not os.path.exists(fp):
        print("缺少", name, flush=True)
        continue
    r = parse_mgf(fp)
    for x in r:
        x["src"] = name
    recs.extend(r)
    print(name, "谱数:", len(r), flush=True)

def getkey(m):
    for k in ("INCHIKEY", "INCHIKEY_SMILES", "INCHI_AUX"):
        v = m.get(k)
        if v and len(v) >= 14:
            return v[:14]
    return None

def getprec(m):
    for k in ("PEPMASS", "PRECURSOR_MZ", "PARENT"):
        v = m.get(k)
        if v:
            try:
                return float(v.split()[0])
            except Exception:
                pass
    return None

recs = [r for r in recs if getkey(r["meta"]) and getprec(r["meta"])]
print("带结构与前体的谱:", len(recs), flush=True)
keys = [getkey(r["meta"]) for r in recs]
uniq = len(set(keys))
print("唯一 InChIKey(14):", uniq, flush=True)

# NIST20 训练集化合物
ik_tr = set(np.load(f"{B}/train_real_ik.npy", allow_pickle=True).astype(str))
in_train = np.array([k in ik_tr for k in keys])
print(f"其中属于 NIST20 训练化合物的: {in_train.sum()} / {len(keys)}", flush=True)

model = load_pist_model(_fp.REPRO_ROOT + '/weights/pist_v2_best.pt', dev)
inputs = []
for r in recs:
    mz = np.asarray(r["mz"], np.float64); it = np.asarray(r["int"], np.float64)
    inputs.append(spectra_to_pist_input(mz, it, max_peaks=60, precursor_mz=getprec(r["meta"]), ce=35.0))
outs = []
for s0 in range(0, len(inputs), 512):
    ch = inputs[s0:s0 + 512]
    col = collate_raw_spectra(ch)
    col["adduct_types"] = torch.tensor([ADDUCT_MAPPING.get("[M+H]+", 0)] * len(ch))
    col["instruments"] = torch.tensor([INSTRUMENT_MAPPING.get("HCD", 0)] * len(ch))
    d = {k2: v.to(dev) for k2, v in col.items()}
    with torch.no_grad():
        outs.append(model.encode(mzs=d["mzs"], log_intensities=d["log_intensities"],
                                 neutral_losses=d["neutral_losses"], ranks=d["ranks"], masks=d["masks"],
                                 collision_energies=d["collision_energies"], precursor_mzs=d["precursor_mzs"],
                                 adduct_types=d["adduct_types"],
                                 instruments=d["instruments"]).cpu().numpy().astype(np.float32))
E_q = np.concatenate(outs); E_q /= (np.linalg.norm(E_q, axis=1, keepdims=True) + 1e-8)
qp = np.array([getprec(r["meta"]) for r in recs])
np.save(f"{B}/gnps_E_q.npy", E_q)
json.dump([{"key": k, "prec": float(p), "src": r["src"], "mz": r["mz"], "int": r["int"]}
           for k, p, r in zip(keys, qp, recs)],
          open(f"{B}/gnps_meta.json", "w"))
print("编码完成", E_q.shape, flush=True)

md = pickle.load(open(f"{IDX}/metadata.pkl", "rb"))
src = np.array([m["source"] for m in md])
prec = np.array([m["precursor_mz"] for m in md], dtype=np.float64)
ik = np.array([m["inchikey"][:14] for m in md])
emb = np.load(f"{IDX}/embeddings.npy", mmap_mode="r")
order = np.argsort(prec); ps = prec[order]

adapter = BottleneckAdapter(dim=512, bottleneck_dim=64).to(dev)
adapter.load_state_dict(torch.load(f"{B}/adapter_full_fixed.pt", map_location=dev)); adapter.eval()


def run(mode):
    top1 = 0; top5 = 0; rr = 0.0; n = 0
    for i, q in enumerate(qp):
        w = q * PPM * 1e-6
        lo, hi = np.searchsorted(ps, q - w), np.searchsorted(ps, q + w)
        if hi <= lo:
            n += 1
            continue
        rows = order[lo:hi]
        V = np.asarray(emb[rows], dtype=np.float32)
        V /= (np.linalg.norm(V, axis=1, keepdims=True) + 1e-8)
        if mode == "C":
            hm = src[rows] == "hmdb"
            if hm.any():
                with torch.no_grad():
                    Vc = adapter(torch.from_numpy(V[hm]).to(dev)).cpu().numpy().astype(np.float32)
                Vc /= (np.linalg.norm(Vc, axis=1, keepdims=True) + 1e-8)
                V[hm] = Vc
        s = V @ E_q[i]
        r = int(np.argmax(s))
        if ik[rows[r]] == keys[i]:
            top1 += 1
            rr += 1.0
        else:
            hit = np.where(ik[rows] == keys[i])[0]
            if len(hit):
                best = int(np.argmax(s[hit]))
                if best < 5:
                    top5 += 1
                rr += 1.0 / (np.argsort(-s).tolist().index(int(np.where(rows == rows[hit[best]])[0][0])) + 1)
        n += 1
    return {"mode": mode, "n": n, "R@1": top1 / n, "R@5": (top1 + top5) / n, "MRR": rr / n}


for subset, mask in (("all", np.ones(len(keys), bool)), ("not_in_nist", ~in_train)):
    idx = np.where(mask)[0]
    sub_qp = qp[idx]; sub_keys = [keys[i] for i in idx]; sub_E = E_q[idx]
    print(f"--- {subset}: n={len(idx)} ---", flush=True)
    for mode in ("B", "C"):
        top1 = top5 = 0; rr = 0.0
        for j, i in enumerate(idx):
            q = qp[i]; w = q * PPM * 1e-6
            lo, hi = np.searchsorted(ps, q - w), np.searchsorted(ps, q + w)
            if hi <= lo:
                continue
            rows = order[lo:hi]
            V = np.asarray(emb[rows], dtype=np.float32)
            V /= (np.linalg.norm(V, axis=1, keepdims=True) + 1e-8)
            if mode == "C":
                hm = src[rows] == "hmdb"
                if hm.any():
                    with torch.no_grad():
                        Vc = adapter(torch.from_numpy(V[hm]).to(dev)).cpu().numpy().astype(np.float32)
                    Vc /= (np.linalg.norm(Vc, axis=1, keepdims=True) + 1e-8)
                    V[hm] = Vc
            s = V @ sub_E[j]
            order_s = np.argsort(-s)
            ranks = np.where(ik[rows][order_s] == keys[i])[0]
            if len(ranks):
                rk = int(ranks[0]) + 1
                rr += 1.0 / rk
                if rk == 1:
                    top1 += 1
                if rk <= 5:
                    top5 += 1
        m = len(idx)
        print(f"  {mode}: R@1={top1/m:.4f} R@5={top5/m:.4f} MRR={rr/m:.4f}", flush=True)
print("GNPS_EVAL_DONE", flush=True)
