import fist_paths as _fp
"""在正确嵌入上重训 Adapter，检验"校准是否提升留出化合物的检索"。"""
import json, sys
import numpy as np
import pandas as pd
import h5py
import torch
import torch.nn.functional as F
import faiss

sys.path.insert(0, _fp.REPRO_ROOT + '/03_Code')
from config import ADDUCT_MAPPING, INSTRUMENT_MAPPING
from cache_embeddings import spectra_to_pist_input, collate_raw_spectra, load_pist_model
from train_adapter import BottleneckAdapter

B = _fp.REPRO_ROOT + '/bench'
H5 = _fp.REPRO_ROOT + '/data/nist20_processed.hdf5'
dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(42); np.random.seed(42)
model = load_pist_model(_fp.REPRO_ROOT + '/weights/pist_v2_best.pt', dev)

def encode(items):
    inputs, adts, insts = [], [], []
    for r in items:
        inputs.append(spectra_to_pist_input(np.asarray(r["mz"], np.float32),
                                            np.asarray(r["intensity"], np.float32),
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

# ---- 实验谱（300 化合物的 1,828 条）----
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
E_real = encode(real_items)

lab = pd.read_csv(f"{B}/labels_nist300.tsv", sep="\t")
spec2prec = dict(zip(lab.spec.astype(str), lab.precursor.astype(float)))
spec2name = dict(zip(lab.spec.astype(str), lab.name.astype(str)))
pred_items = []
with h5py.File(f"{B}/pred_nist300/preds.hdf5", "r") as f:
    for top in sorted(f.keys()):
        spec = top[5:] if top.startswith("pred_") else top
        p = spec2prec.get(spec, 300.0); cname = spec2name.get(spec, spec)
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
E_pred = encode(pred_items)
print(f"实验谱 {E_real.shape} | 预测谱 {E_pred.shape}")

# ---- 配对并训练 Adapter ----
k2r = {}
for i, r in enumerate(real_items):
    k2r.setdefault(r["name"], []).append(i)
keys, X, Y = [], [], []
for k, p in enumerate(pred_items):
    idxs = k2r.get(p["name"])
    if not idxs:
        continue
    keys.append(p["name"]); X.append(E_pred[k]); Y.append(E_real[idxs].mean(0))
X = np.stack(X); Y = np.stack(Y); keys = np.array(keys)

uniq = np.array(sorted(set(keys))); np.random.RandomState(42).shuffle(uniq)
n_tr = int(len(uniq) * 0.8)
train_ik = set(uniq[:n_tr]); val_ik = set(uniq[n_tr:])
tr = np.array([k in train_ik for k in keys])
print(f"训练化合物 {len(train_ik)} / 留出 {len(val_ik)}")

adapter = BottleneckAdapter(dim=512, bottleneck_dim=64).to(dev)
opt = torch.optim.Adam(adapter.parameters(), lr=1e-3, weight_decay=1e-5)
Xt = torch.from_numpy(X[tr]).to(dev); Yt = torch.from_numpy(Y[tr]).to(dev)
dl = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(Xt, Yt), batch_size=128, shuffle=True)
for ep in range(150):
    adapter.train()
    for xb, yb in dl:
        out = adapter(xb)
        loss = F.mse_loss(out, yb) + (1 - F.cosine_similarity(out, yb).mean())
        opt.zero_grad(); loss.backward(); opt.step()
adapter.eval()
with torch.no_grad():
    E_pred_cal = adapter(torch.from_numpy(E_pred).to(dev)).cpu().numpy()
E_pred_cal /= (np.linalg.norm(E_pred_cal, axis=1, keepdims=True) + 1e-8)
torch.save(adapter.state_dict(), f"{B}/adapter_correct.pt")

# ---- 建索引 A / B / C 并检索 ----
A = np.load(f"{B}/emb_a.npy").astype(np.float32)
ameta = pd.read_parquet(f"{B}/meta_a.parquet")

def build_and_eval(E_add, tag):
    E = np.concatenate([A, E_add], 0)
    faiss.normalize_L2(E)
    idx = faiss.IndexFlatIP(512); idx.add(E)
    D, I = idx.search(E_real, 10)
    lib_ik = np.concatenate([ameta.ik14.values, keys])
    truth = np.array([r["name"] for r in real_items])
    r1 = (lib_ik[I[:, 0]] == truth)
    r5 = np.array([t in lib_ik[I[i, :5]] for i, t in enumerate(truth)])
    vm = np.array([k in val_ik for k in truth])
    return dict(tag=tag, r1=float(r1.mean()), r5=float(r5.mean()),
                r1_val=float(r1[vm].mean()), r5_val=float(r5[vm].mean()),
                n=int(len(truth)), n_val=int(vm.sum()))

resB = build_and_eval(E_pred, "B_uncalibrated")
resC = build_and_eval(E_pred_cal, "C_calibrated")
json.dump(dict(B=resB, C=resC), open(f"{B}/retrieval_calib_test.json", "w"), indent=2, ensure_ascii=False)
print()
for r in (resB, resC):
    print(f"{r['tag']:16s} R@1={r['r1']:.4f} R@5={r['r5']:.4f} | 留出 R@1={r['r1_val']:.4f} R@5={r['r5_val']:.4f} (n={r['n']}, 留出 {r['n_val']})")
print("RETRIEVAL_TEST_DONE")
