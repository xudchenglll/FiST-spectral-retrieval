import fist_paths as _fp
"""外部验证：GNPS 公共实验谱库（ALL_GNPS.mgf）在统一索引上的检索精度。"""
import json, os, pickle, re, sys
import numpy as np
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import inchi

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, _fp.REPRO_ROOT + '/03_Code')
from config import ADDUCT_MAPPING, INSTRUMENT_MAPPING
from cache_embeddings import spectra_to_pist_input, collate_raw_spectra, load_pist_model
from train_adapter import BottleneckAdapter

IDX = _fp.ZXF_ROOT + '/NIST20_MSMS_Retrieval_Repro/05_Predicted_Spectra_and_Index/Unified_Vector_Index'
MGF = _fp.IHD_ROOT + '/wjo/second_experimnet/data/ALL_GNPS.mgf'
B = _fp.REPRO_ROOT + '/bench'
dev = "cuda"
PPM = 10.0

# ---------- 解析 ----------
recs = []
cur = None
with open(MGF, errors="ignore") as f:
    for line in f:
        line = line.rstrip("\n")
        if line == "BEGIN IONS":
            cur = {"mz": [], "int": [], "meta": {}}
        elif line == "END IONS":
            if cur and len(cur["mz"]) >= 5:
                recs.append(cur)
            cur = None
        elif cur is not None:
            if "=" in line and not line[0].isdigit():
                k, v = line.split("=", 1)
                cur["meta"][k.strip().upper()] = v.strip()
            else:
                p = line.split()
                if len(p) >= 2:
                    try:
                        cur["mz"].append(float(p[0])); cur["int"].append(float(p[1]))
                    except ValueError:
                        pass
print("总谱数(≥5峰):", len(recs), flush=True)

def prec_of(m):
    v = m.get("PEPMASS")
    if not v:
        return None
    try:
        return float(v.split()[0])
    except Exception:
        return None

rows = []
cache = {}
n_nosmi = n_badkey = 0
for r in recs:
    m = r["meta"]
    if m.get("MSLEVEL", "2") != "2":
        continue
    p = prec_of(m)
    smi = m.get("SMILES", "")
    if not p or not smi or smi.upper() == "N/A":
        n_nosmi += 1
        continue
    if smi in cache:
        k = cache[smi]
    else:
        k = None
        try:
            mol = Chem.MolFromSmiles(smi)
            if mol is not None:
                ik = inchi.MolToInchiKey(mol)
                if ik and len(ik) >= 14:
                    k = ik[:14]
        except Exception:
            k = None
        cache[smi] = k
    if k is None:
        n_badkey += 1
        continue
    rows.append({"key": k, "prec": p, "mz": r["mz"], "int": r["int"],
                 "name": m.get("NAME", ""), "lib": m.get("ORGANISM", ""),
                 "smi": smi, "quality": m.get("LIBRARYQUALITY", "")})
print(f"可用谱: {len(rows)}  无SMILES: {n_nosmi}  结构解析失败: {n_badkey}", flush=True)
print("唯一 InChIKey(14):", len({r['key'] for r in rows}), flush=True)

json.dump(rows, open(f"{B}/gnps_rows.json", "w"))
print("SAVED_META", flush=True)

# ---------- 编码 ----------
model = load_pist_model(_fp.REPRO_ROOT + '/weights/pist_v2_best.pt', dev)
inputs = []
for r in rows:
    inputs.append(spectra_to_pist_input(np.asarray(r["mz"], np.float64),
                                        np.asarray(r["int"], np.float64),
                                        max_peaks=60, precursor_mz=r["prec"], ce=35.0))
outs = []
for s0 in range(0, len(inputs), 512):
    ch = inputs[s0:s0 + 512]
    col = collate_raw_spectra(ch)
    col["adduct_types"] = torch.tensor([ADDUCT_MAPPING.get("[M+H]+", 0)] * len(ch))
    col["instruments"] = torch.tensor([INSTRUMENT_MAPPING.get("HCD", 0)] * len(ch))
    d = {k: v.to(dev) for k, v in col.items()}
    with torch.no_grad():
        outs.append(model.encode(mzs=d["mzs"], log_intensities=d["log_intensities"],
                                 neutral_losses=d["neutral_losses"], ranks=d["ranks"], masks=d["masks"],
                                 collision_energies=d["collision_energies"], precursor_mzs=d["precursor_mzs"],
                                 adduct_types=d["adduct_types"],
                                 instruments=d["instruments"]).cpu().numpy().astype(np.float32))
    if (s0 // 512) % 20 == 0:
        print("  编码", s0 + len(ch), flush=True)
E_q = np.concatenate(outs); E_q /= (np.linalg.norm(E_q, axis=1, keepdims=True) + 1e-8)
np.save(f"{B}/gnps_E_q.npy", E_q)
print("编码完成", E_q.shape, flush=True)

# ---------- 索引与评估 ----------
md = pickle.load(open(f"{IDX}/metadata.pkl", "rb"))
src = np.array([m["source"] for m in md])
prec = np.array([m["precursor_mz"] for m in md], dtype=np.float64)
ik = np.array([m["inchikey"][:14] for m in md])
emb = np.load(f"{IDX}/embeddings.npy", mmap_mode="r")
order = np.argsort(prec); ps = prec[order]

adapter = BottleneckAdapter(dim=512, bottleneck_dim=64).to(dev)
adapter.load_state_dict(torch.load(f"{B}/adapter_full_fixed.pt", map_location=dev)); adapter.eval()
ik_tr = set(np.load(f"{B}/train_real_ik.npy", allow_pickle=True).astype(str))
qp = np.array([r["prec"] for r in rows]); keys = np.array([r["key"] for r in rows])

results = {}
for subset, mask in (("all", np.ones(len(rows), bool)),
                     ("open_set", ~np.isin(keys, list(ik_tr)))):
    idx = np.where(mask)[0]
    for mode in ("B", "C"):
        top1 = top5 = top10 = 0; rr = 0.0; n = len(idx)
        for i in idx:
            q = qp[i]; w = q * PPM * 1e-6
            lo, hi = np.searchsorted(ps, q - w), np.searchsorted(ps, q + w)
            if hi <= lo:
                continue
            rws = order[lo:hi]
            V = np.asarray(emb[rws], dtype=np.float32)
            V /= (np.linalg.norm(V, axis=1, keepdims=True) + 1e-8)
            if mode == "C":
                hm = src[rws] == "hmdb"
                if hm.any():
                    with torch.no_grad():
                        Vc = adapter(torch.from_numpy(V[hm]).to(dev)).cpu().numpy().astype(np.float32)
                    Vc /= (np.linalg.norm(Vc, axis=1, keepdims=True) + 1e-8)
                    V[hm] = Vc
            s = V @ E_q[i]
            o = np.argsort(-s)
            hit = np.where(ik[rws][o] == keys[i])[0]
            if len(hit):
                rk = int(hit[0]) + 1
                rr += 1.0 / rk
                if rk == 1: top1 += 1
                if rk <= 5: top5 += 1
                if rk <= 10: top10 += 1
        results[f"{subset}_{mode}"] = {"n": int(n), "R@1": top1 / n, "R@5": top5 / n,
                                       "R@10": top10 / n, "MRR": rr / n}
        print(subset, mode, results[f"{subset}_{mode}"], flush=True)

json.dump(results, open(f"{B}/gnps_results.json", "w"), indent=2)
print("GNPS_EVAL_DONE", flush=True)
