import fist_paths as _fp
"""在修正 precursor 缺陷后，重算域差距：MMD、配对余弦、Adapter 效果。"""
import json, sys
import numpy as np
import pandas as pd
import h5py
import torch
import torch.nn.functional as F

sys.path.insert(0, _fp.REPRO_ROOT + '/03_Code')
from config import ADDUCT_MAPPING, INSTRUMENT_MAPPING
from cache_embeddings import spectra_to_pist_input, collate_raw_spectra, load_pist_model
from train_adapter import BottleneckAdapter
from run_ch4_domain_gap import compute_mmd

B = _fp.REPRO_ROOT + '/bench'
H5 = _fp.REPRO_ROOT + '/data/nist20_processed.hdf5'
dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(42); np.random.seed(42)

model = load_pist_model(_fp.REPRO_ROOT + '/weights/pist_v2_best.pt', dev)

def encode(items):
    inputs, adts, insts = [], [], []
    for r in items:
        inputs.append(spectra_to_pist_input(
            np.asarray(r["mz"], np.float32), np.asarray(r["intensity"], np.float32),
            max_peaks=60, precursor_mz=r["precursor"], ce=r["ce"]))
        adts.append(ADDUCT_MAPPING.get(r["adduct"], 0))
        insts.append(INSTRUMENT_MAPPING.get(r["inst"], 0))
    out = []
    with torch.no_grad():
        for s in range(0, len(inputs), 256):
            col = collate_raw_spectra(inputs[s:s+256])
            col["adduct_types"] = torch.tensor(adts[s:s+256], dtype=torch.long)
            col["instruments"] = torch.tensor(insts[s:s+256], dtype=torch.long)
            d = {k: v.to(dev) for k, v in col.items()}
            e = model.encode(mzs=d["mzs"], log_intensities=d["log_intensities"],
                             neutral_losses=d["neutral_losses"], ranks=d["ranks"], masks=d["masks"],
                             collision_energies=d["collision_energies"], precursor_mzs=d["precursor_mzs"],
                             adduct_types=d["adduct_types"], instruments=d["instruments"])
            out.append(e.detach().cpu().numpy())
    E = np.concatenate(out).astype(np.float32)
    return E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-8)

pairs = pd.read_csv(f"{B}/nist300_pairs.csv").rename(columns={"_spec_ids": "spec_ids", "_ce": "ce_val"})
want = {}
for r in pairs.itertuples(index=False):
    for sid in str(r.spec_ids).split(","):
        want[sid] = (r.name, r.ionization, r.ce_val)

real_items = []
with h5py.File(H5, "r") as f:
    md = f["metadata"]
    sids = [x.decode() if isinstance(x, bytes) else x for x in md["spec_ids"][:]]
    prec = md["precursor_mzs"][:]
    ads = [x.decode() if isinstance(x, bytes) else x for x in md["adduct_strs"][:]]
    ins = [x.decode() if isinstance(x, bytes) else x for x in md["instrument_strs"][:]]
    ces = md["collision_energies"][:]
    for i, sid in enumerate(sids):
        if sid in want:
            g = f[f"samples/sample_{i}"]
            real_items.append(dict(mz=g["mzs"][:], intensity=g["intensities"][:],
                                   precursor=float(prec[i]), adduct=ads[i], inst=ins[i],
                                   ce=float(ces[i]), name=want[sid][0]))

lab = pd.read_csv(f"{B}/labels_nist300.tsv", sep="\t")
spec2prec = dict(zip(lab.spec.astype(str), lab.precursor.astype(float)))
spec2name = dict(zip(lab.spec.astype(str), lab.name.astype(str)))
pred_items = []
with h5py.File(f"{B}/pred_nist300/preds.hdf5", "r") as f:
    for top in sorted(f.keys()):
        spec = top[5:] if top.startswith("pred_") else top
        p = spec2prec.get(spec, 300.0)
        cname = spec2name.get(spec, spec)
        for ik in f[top].keys():
            for cename in f[top][ik].keys():
                g = f[top][ik][cename]
                if "spec" not in g:
                    continue
                sp = g["spec"][()]
                mz, it = sp[:, 0], sp[:, 1]
                v = (mz > 0) & (it > 0)
                if v.sum() < 3:
                    continue
                it = it / it.max() * 100
                pred_items.append(dict(mz=mz[v], intensity=it[v], precursor=p,
                                       ce=35.0, adduct="", inst="QTOF", name=cname))

print(f"实验谱 {len(real_items)} | 预测谱 {len(pred_items)}")
E_real = encode(real_items)
E_pc = encode(pred_items)
E_p300 = encode([dict(x, precursor=300.0) for x in pred_items])

print("计算 MMD ...")
mmd_correct, _ = compute_mmd(E_real, E_pc)
mmd_bug, _ = compute_mmd(E_real, E_p300)
half = len(E_real) // 2
mmd_same, _ = compute_mmd(E_real[:half], E_real[half:])
print(f"  MMD 正确 precursor : {mmd_correct:.6f}")
print(f"  MMD bug(precursor=300): {mmd_bug:.6f}")
print(f"  MMD 同域基线        : {mmd_same:.6f}")

# 配对（按化合物，预测 vs 实验均值）
k2r = {}
for i, r in enumerate(real_items):
    k2r.setdefault(r["name"], []).append(i)
keys, X, Y = [], [], []
for k, p in enumerate(pred_items):
    idxs = k2r.get(p["name"])
    if not idxs:
        continue
    keys.append(p["name"]); X.append(E_pc[k]); Y.append(E_real[idxs].mean(0))
X = np.stack(X); Y = np.stack(Y); keys = np.array(keys)
cos_before = float((X * Y).sum(1).mean())
print(f"  配对余弦（校准前）: {cos_before:.4f}  n={len(X)}")

# Adapter
uniq = np.array(sorted(set(keys))); np.random.RandomState(42).shuffle(uniq)
n_tr = int(len(uniq) * 0.8)
train_ik = set(uniq[:n_tr])
tr = np.array([k in train_ik for k in keys])
adapter = BottleneckAdapter(dim=512, bottleneck_dim=64).to(dev)
opt = torch.optim.Adam(adapter.parameters(), lr=1e-3, weight_decay=1e-5)
Xt = torch.from_numpy(X[tr]).to(dev); Yt = torch.from_numpy(Y[tr]).to(dev)
dl = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(Xt, Yt), batch_size=256, shuffle=True)
for ep in range(100):
    adapter.train()
    for xb, yb in dl:
        out = adapter(xb)
        loss = F.mse_loss(out, yb) + (1 - F.cosine_similarity(out, yb).mean())
        opt.zero_grad(); loss.backward(); opt.step()

adapter.eval()
with torch.no_grad():
    Xa = adapter(torch.from_numpy(X).to(dev)).cpu().numpy()
    Xa /= (np.linalg.norm(Xa, axis=1, keepdims=True) + 1e-8)
    cos_after = float((Xa * Y).sum(1).mean())
    vm = ~tr
    cos_val_before = float((X[vm] * Y[vm]).sum(1).mean())
    cos_val_after = float((Xa[vm] * Y[vm]).sum(1).mean())

with torch.no_grad():
    E_pc_cal = adapter(torch.from_numpy(E_pc).to(dev)).cpu().numpy()
    E_pc_cal /= (np.linalg.norm(E_pc_cal, axis=1, keepdims=True) + 1e-8)
mmd_after, _ = compute_mmd(E_real, E_pc_cal)

res = dict(n_pairs=len(X), n_real=len(E_real), n_pred=len(E_pc),
           mmd_correct=float(mmd_correct), mmd_bug=float(mmd_bug), mmd_same=float(mmd_same),
           cos_before=cos_before, cos_after=cos_after,
           cos_val_before=cos_val_before, cos_val_after=cos_val_after,
           mmd_after=float(mmd_after))
json.dump(res, open(f"{B}/gap_corrected.json", "w"), indent=2, ensure_ascii=False)
print()
print("=== 修正后重算结果（300 化合物子集）===")
for k, v in res.items():
    print(f"  {k:18s}: {v}")
print("GAP_RECOMPUTE_DONE")
