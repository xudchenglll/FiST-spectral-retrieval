import fist_paths as _fp
"""用 2,000 个 train 化合物训练 Adapter，在 300 个 test 化合物上无泄漏评测。"""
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

INSTR = {"Orbitrap": "HCD", "QTOF": "QTOF", "HCD": "HCD"}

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

def load_side(tag):
    """返回 real_items, pred_items（同化合物名、正确 adduct/precursor）"""
    pairs = pd.read_csv(f"{B}/{tag}_pairs.csv").rename(columns={"_spec_ids": "spec_ids", "_ce": "ce_val"})
    lab = pd.read_csv(f"{B}/labels_{tag}.tsv", sep="\t")
    spec2ad = dict(zip(lab.spec.astype(str), lab.ionization.astype(str)))
    spec2pr = dict(zip(lab.spec.astype(str), lab.precursor.astype(float)))
    spec2nm = dict(zip(lab.spec.astype(str), lab.name.astype(str)))
    spec2in = dict(zip(lab.spec.astype(str), lab.instrument.astype(str)))
    want = {}
    for r in pairs.itertuples(index=False):
        for sid in str(r.spec_ids).split(","):
            want[sid] = r.name

    real_items = []
    with h5py.File(H5, "r") as f:
        md = f["metadata"]
        sids = [x.decode() if isinstance(x, bytes) else x for x in md["spec_ids"][:]]
        prec = md["precursor_mzs"][:]; ads = [x.decode() if isinstance(x, bytes) else x for x in md["adduct_strs"][:]]
        ins = [x.decode() if isinstance(x, bytes) else x for x in md["instrument_strs"][:]]
        ces = md["collision_energies"][:]
        for i, sid in enumerate(sids):
            if sid in want:
                g = f[f"samples/sample_{i}"]
                real_items.append(dict(mz=g["mzs"][:], intensity=g["intensities"][:], precursor=float(prec[i]),
                                       adduct=ads[i], inst=ins[i], ce=float(ces[i]), name=want[sid]))

    pred_items = []
    with h5py.File(f"{B}/pred_{tag}/preds.hdf5", "r") as f:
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
                    pred_items.append(dict(mz=mz[v], intensity=it[v] / it[v].max() * 100,
                                           precursor=spec2pr.get(spec, 300.0),
                                           adduct=spec2ad.get(spec, "[M+H]+"),
                                           inst=spec2in.get(spec, "QTOF"),
                                           ce=35.0, name=spec2nm.get(spec, spec)))
    return real_items, pred_items

# ================= train 侧 =================
print("载入 train 侧 ...", flush=True)
r_tr, p_tr = load_side("nist2k")
print(f"  train 实验谱 {len(r_tr)}, 预测谱 {len(p_tr)}", flush=True)
E_rtr = encode(r_tr); E_ptr = encode(p_tr)

k2r = {}
for i, r in enumerate(r_tr):
    k2r.setdefault(r["name"], []).append(i)
keys, X, Y = [], [], []
for k, p in enumerate(p_tr):
    idxs = k2r.get(p["name"])
    if not idxs:
        continue
    keys.append(p["name"]); X.append(E_ptr[k]); Y.append(E_rtr[idxs].mean(0))
X = np.stack(X); Y = np.stack(Y)
print(f"  配对数 {len(X)}（{len(set(keys))} 化合物）", flush=True)

adapter = BottleneckAdapter(dim=512, bottleneck_dim=64).to(dev)
opt = torch.optim.Adam(adapter.parameters(), lr=1e-3, weight_decay=1e-5)
Xt = torch.from_numpy(X).to(dev); Yt = torch.from_numpy(Y).to(dev)
dl = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(Xt, Yt), batch_size=256, shuffle=True)
for ep in range(150):
    adapter.train()
    for xb, yb in dl:
        out = adapter(xb)
        loss = F.mse_loss(out, yb) + (1 - F.cosine_similarity(out, yb).mean())
        opt.zero_grad(); loss.backward(); opt.step()
adapter.eval()
torch.save(adapter.state_dict(), f"{B}/adapter_2k.pt")
with torch.no_grad():
    cos_train = float(F.cosine_similarity(adapter(Xt), Yt).mean())
print(f"  训练集拟合余弦（校准后）: {cos_train:.4f}", flush=True)

# ================= test 侧 =================
print("载入 test 侧 ...", flush=True)
r_te, p_te = load_side("nist300")
E_rte = encode(r_te); E_pte = encode(p_te)
print(f"  test 实验谱 {len(r_te)}, 预测谱 {len(p_te)}", flush=True)
with torch.no_grad():
    E_pte_cal = adapter(torch.from_numpy(E_pte).to(dev)).cpu().numpy()
E_pte_cal /= (np.linalg.norm(E_pte_cal, axis=1, keepdims=True) + 1e-8)

A = np.load(f"{B}/emb_a.npy").astype(np.float32)
ameta = pd.read_parquet(f"{B}/meta_a.parquet")
truth = np.array([r["name"] for r in r_te])

def eval_lib(E_add, tag):
    E = np.concatenate([A, E_add], 0)
    faiss.normalize_L2(E)
    idx = faiss.IndexFlatIP(512); idx.add(E)
    D, I = idx.search(E_rte, 10)
    lib_ik = np.concatenate([ameta.ik14.values, np.array([p["name"] for p in p_te])])
    r1 = (lib_ik[I[:, 0]] == truth)
    r5 = np.array([t in lib_ik[I[i, :5]] for i, t in enumerate(truth)])
    return dict(tag=tag, r1=float(r1.mean()), r5=float(r5.mean()), n=int(len(truth)))

res = dict(train_compounds=int(len(set(keys))), train_pairs=int(len(X)), cos_train_after=cos_train,
           B=eval_lib(E_pte, "B_uncal"), C=eval_lib(E_pte_cal, "C_cal"))
json.dump(res, open(f"{B}/adapter_2k_eval.json", "w"), indent=2, ensure_ascii=False)
print()
print("=== 2,000 化合物训练的 Adapter（在 300 个 test 化合物上评测）===")
print(f"  训练化合物 {res['train_compounds']} / 配对 {res['train_pairs']}")
for k in ("B", "C"):
    r = res[k]
    print(f"  {r['tag']:10s} R@1={r['r1']:.4f}  R@5={r['r5']:.4f}  (n={r['n']})")
print("OK_2K_EVAL")
