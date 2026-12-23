import fist_paths as _fp
"""诊断：校准在真实数据上为何没有增益。"""
import json, pickle, sys
import numpy as np
import torch

sys.path.insert(0, _fp.REPRO_ROOT + '/03_Code')
from cache_embeddings import load_pist_model
from train_adapter import BottleneckAdapter
from config import ADDUCT_MAPPING, INSTRUMENT_MAPPING
from cache_embeddings import spectra_to_pist_input, collate_raw_spectra

IDX = _fp.ZXF_ROOT + '/NIST20_MSMS_Retrieval_Repro/05_Predicted_Spectra_and_Index/Unified_Vector_Index'
B = _fp.REPRO_ROOT + '/bench'
dev = "cuda"
PPM = 10.0

ref = json.load(open(_fp.ZXF_ROOT + '/realms_test/ms2_refined.json'))
md = pickle.load(open(f"{IDX}/metadata.pkl", "rb"))
src = np.array([m["source"] for m in md])
prec = np.array([m["precursor_mz"] for m in md], dtype=np.float64)
emb = np.load(f"{IDX}/embeddings.npy", mmap_mode="r")
qprec = np.array([r["pep_refined"] for r in ref])

order = np.argsort(prec)
ps = prec[order]
cand = []
for q in qprec:
    w = q * PPM * 1e-6
    lo, hi = np.searchsorted(ps, q - w), np.searchsorted(ps, q + w)
    cand.append(order[lo:hi])
uniq = np.unique(np.concatenate([c for c in cand if len(c)]))
hmdb = np.array([r for r in uniq if src[r] == "hmdb"], dtype=int)
print("候选总数", len(uniq), "其中 HMDB", len(hmdb))

adapter = BottleneckAdapter(dim=512, bottleneck_dim=64).to(dev)
adapter.load_state_dict(torch.load(f"{B}/adapter_full_fixed.pt", map_location=dev)); adapter.eval()

E_raw = np.asarray(emb[hmdb], dtype=np.float32)
E_raw_n = E_raw / (np.linalg.norm(E_raw, axis=1, keepdims=True) + 1e-8)
with torch.no_grad():
    E_cal = adapter(torch.from_numpy(E_raw).to(dev)).cpu().numpy().astype(np.float32)
E_cal_n = E_cal / (np.linalg.norm(E_cal, axis=1, keepdims=True) + 1e-8)

shift = (E_raw_n * E_cal_n).sum(1)
print(f"HMDB 候选嵌入: 校准前后余弦 均值 {shift.mean():.4f} 中位 {np.median(shift):.4f} "
      f"p5 {np.percentile(shift,5):.4f}")
print(f"  余弦<0.99 的比例 {(shift<0.99).mean()*100:.1f}%  <0.95 {(shift<0.95).mean()*100:.1f}%")

# 查询编码
model = load_pist_model(_fp.REPRO_ROOT + '/weights/pist_v2_best.pt', dev)
inputs = []
for r in ref:
    pk = np.asarray(r["pk"], float)
    inputs.append(spectra_to_pist_input(pk[:, 0], pk[:, 1], max_peaks=60,
                                        precursor_mz=r["pep_refined"], ce=35.0))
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
E_q = np.concatenate(outs); E_q /= (np.linalg.norm(E_q, axis=1, keepdims=True) + 1e-8)

row2raw = {int(r): E_raw_n[k] for k, r in enumerate(hmdb)}
row2cal = {int(r): E_cal_n[k] for k, r in enumerate(hmdb)}
agree = 0; tot = 0; delta = []
for i, c in enumerate(cand):
    if not len(c):
        continue
    rows = [int(r) for r in c]
    Vb = np.stack([row2raw.get(r, (np.asarray(emb[r], np.float32) /
                                   (np.linalg.norm(emb[r]) + 1e-8))) for r in rows])
    Vc = np.stack([row2cal.get(r, (np.asarray(emb[r], np.float32) /
                                   (np.linalg.norm(emb[r]) + 1e-8))) for r in rows])
    sb = Vb @ E_q[i]; sc = Vc @ E_q[i]
    if int(np.argmax(sb)) == int(np.argmax(sc)):
        agree += 1
    tot += 1
    delta.append(float(sc.max() - sb.max()))
print(f"B 与 C 的 Top-1 一致率: {agree}/{tot} = {agree/tot*100:.1f}%")
print(f"Top-1 余弦差(C-B): 均值 {np.mean(delta):+.4f} 中位 {np.median(delta):+.4f}")
