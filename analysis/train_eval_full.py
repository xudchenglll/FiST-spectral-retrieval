import fist_paths as _fp
"""全量复刻：21k train 化合物训练 Adapter，在 27,003 条 test 查询上评测。"""
import json, sys, time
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
INSTR = {"Orbitrap": "HCD", "QTOF": "QTOF", "HCD": "HCD"}
model = load_pist_model(_fp.REPRO_ROOT + '/weights/pist_v2_best.pt', dev)

lab = pd.read_csv(f"{B}/labels_full.tsv", sep="\t")
spec2ad = dict(zip(lab.spec.astype(str), lab.ionization.astype(str)))
spec2pr = dict(zip(lab.spec.astype(str), lab.precursor.astype(float)))
spec2nm = dict(zip(lab.spec.astype(str), lab.name.astype(str)))
spec2in = dict(zip(lab.spec.astype(str), lab.instrument.astype(str)))
spec2ds = dict(zip(lab.spec.astype(str), lab.dataset.astype(str)))

def encode(items):
    inputs, adts, insts = [], [], []
    for r in items:
        inputs.append(spectra_to_pist_input(np.asarray(r["mz"], np.float32),
                                            np.asarray(r["intensity"], np.float32),
                                            max_peaks=60, precursor_mz=r["precursor"], ce=r["ce"]))
        adts.append(ADDUCT_MAPPING.get(r["adduct"], 0))
        insts.append(INSTRUMENT_MAPPING.get(INSTR[r["inst"]], 0))
    out = []
    with torch.no_grad():
        for s in range(0, len(inputs), 512):
            col = collate_raw_spectra(inputs[s:s+512])
            col["adduct_types"] = torch.tensor(adts[s:s+512], dtype=torch.long)
            col["instruments"] = torch.tensor(insts[s:s+512], dtype=torch.long)
            d = {k: v.to(dev) for k, v in col.items()}
            e = model.encode(mzs=d["mzs"], log_intensities=d["log_intensities"],
                             neutral_losses=d["neutral_losses"], ranks=d["ranks"], masks=d["masks"],
                             collision_energies=d["collision_energies"], precursor_mzs=d["precursor_mzs"],
                             adduct_types=d["adduct_types"], instruments=d["instruments"])
            out.append(e.detach().cpu().numpy())
    E = np.concatenate(out).astype(np.float32)
    return E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-8)

# ---- 载入全部预测谱 ----
print("[1] 载入预测谱 ...", flush=True)
items = []
with h5py.File(f"{B}/pred_full/preds.hdf5", "r") as f:
    for top in sorted(f.keys()):
        spec = top[5:] if top.startswith("pred_") else top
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
                items.append(dict(mz=mz[v], intensity=it[v] / it[v].max() * 100,
                                  precursor=spec2pr.get(spec, 300.0),
                                  adduct=spec2ad.get(spec, "[M+H]+"),
                                  inst=spec2in.get(spec, "QTOF"), ce=35.0,
                                  name=spec2nm.get(spec, spec), ds=spec2ds.get(spec, "")))
print(f"  预测谱 {len(items):,}", flush=True)
E_pred = encode(items)
names = np.array([x["name"] for x in items])
ds = np.array([x["ds"] for x in items])

# ---- train 侧真实嵌入（复用 emb_a）----
A = np.load(f"{B}/emb_a.npy").astype(np.float32)
ameta = pd.read_parquet(f"{B}/meta_a.parquet")
ik2rows = {}
for i, ik in enumerate(ameta.ik14.values):
    ik2rows.setdefault(ik, []).append(i)

tr_mask = ds == "nist20_train"
tr_pred_idx = np.where(tr_mask)[0]
X, Y = [], []
for j in tr_pred_idx:
    rows = ik2rows.get(names[j])
    if not rows:
        continue
    X.append(E_pred[j]); Y.append(A[rows].mean(0))
X = np.stack(X); Y = np.stack(Y)
print(f"[2] 训练配对 {len(X):,}（{len(set(names[tr_pred_idx])):,} 化合物）", flush=True)

adapter = BottleneckAdapter(dim=512, bottleneck_dim=64).to(dev)
opt = torch.optim.Adam(adapter.parameters(), lr=1e-3, weight_decay=1e-5)
Xt = torch.from_numpy(X).to(dev); Yt = torch.from_numpy(Y).to(dev)
dl = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(Xt, Yt), batch_size=512, shuffle=True)
t0 = time.time()
for ep in range(120):
    adapter.train()
    for xb, yb in dl:
        out = adapter(xb)
        loss = F.mse_loss(out, yb) + (1 - F.cosine_similarity(out, yb).mean())
        opt.zero_grad(); loss.backward(); opt.step()
    if (ep + 1) % 30 == 0:
        print(f"  epoch {ep+1} ({time.time()-t0:.0f}s)", flush=True)
adapter.eval()
torch.save(adapter.state_dict(), f"{B}/adapter_full.pt")

# ---- test 侧 ----
print("[3] 编码 test 查询 ...", flush=True)
te_mask = ameta_split = None
lab_split = pd.read_csv(_fp.REPRO_ROOT + '/data/labels_with_split.tsv', sep="\t")
te_ids = set(lab_split.loc[lab_split.split == "test", "spec_id"].astype(str))
recs = []
with h5py.File(H5, "r") as f:
    md = f["metadata"]
    sids = [x.decode() if isinstance(x, bytes) else x for x in md["spec_ids"][:]]
    prec = md["precursor_mzs"][:]; ads = [x.decode() if isinstance(x, bytes) else x for x in md["adduct_strs"][:]]
    ins = [x.decode() if isinstance(x, bytes) else x for x in md["instrument_strs"][:]]
    ces = md["collision_energies"][:]
    iks = [x.decode() if isinstance(x, bytes) else x for x in md["inchikeys"][:]]
    for i, sid in enumerate(sids):
        if sid in te_ids:
            g = f[f"samples/sample_{i}"]
            recs.append(dict(mz=g["mzs"][:], intensity=g["intensities"][:], precursor=float(prec[i]),
                             adduct=ads[i], inst=ins[i], ce=float(ces[i]), name=iks[i][:14]))
E_q = encode(recs)
truth = np.array([r["name"] for r in recs])
print(f"  test 查询 {len(E_q):,} 条 / {len(set(truth)):,} 化合物", flush=True)

te_pred_idx = np.where(ds == "nist20_test")[0]
E_pte = E_pred[te_pred_idx]
nm_te = names[te_pred_idx]
with torch.no_grad():
    E_pte_cal = adapter(torch.from_numpy(E_pte).to(dev)).cpu().numpy()
E_pte_cal /= (np.linalg.norm(E_pte_cal, axis=1, keepdims=True) + 1e-8)

def evaluate(E_add, tag):
    E = np.concatenate([A, E_add], 0)
    faiss.normalize_L2(E)
    idx = faiss.IndexFlatIP(512); idx.add(E)
    D, I = idx.search(E_q, 10)
    lib_ik = np.concatenate([ameta.ik14.values, nm_te])
    r1 = (lib_ik[I[:, 0]] == truth)
    r5 = np.array([t in lib_ik[I[i, :5]] for i, t in enumerate(truth)])
    cov = np.isin(truth, lib_ik).mean()
    return dict(tag=tag, r1=float(r1.mean()), r5=float(r5.mean()), coverage=float(cov), n=int(len(truth)))

rb = evaluate(E_pte, "B_uncal")
rc = evaluate(E_pte_cal, "C_cal")
res = dict(train_pairs=int(len(X)), train_compounds=int(len(set(names[tr_pred_idx]))),
           test_queries=int(len(E_q)), test_compounds=int(len(set(truth))), B=rb, C=rc)
json.dump(res, open(f"{B}/full_replication.json", "w"), indent=2, ensure_ascii=False)
print()
print("=== 全量复刻结果（21k 训练化合物 / 27,003 条 test 查询）===")
for r in (rb, rc):
    print(f"  {r['tag']:10s} 覆盖率={r['coverage']*100:.2f}%  R@1={r['r1']*100:.2f}%  R@5={r['r5']*100:.2f}%  (n={r['n']})")
print("FULL_REPLICATION_DONE")
