import fist_paths as _fp
"""按原文数据量（约 5,000 对）重算校准前后的配对余弦分布。"""
import json, sys
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

B = _fp.REPRO_ROOT + '/bench'
FIG = _fp.ZXF_ROOT + '/thesis_extract/figures'
dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(42); np.random.seed(42)

E_q = np.load(f"{B}/E_q_test.npy")
z = np.load(f"{B}/E_q_meta.npz", allow_pickle=True)
truth = z["truth"]
E_pred = np.load(f"{B}/scan_pred.npy"); names = np.load(f"{B}/scan_names.npy", allow_pickle=True)
ds = np.load(f"{B}/scan_ds.npy", allow_pickle=True)
te = np.where(ds == "nist20_test")[0]
E_pte, nm_te = E_pred[te], names[te]

idx = {}
for i, t in enumerate(truth):
    idx.setdefault(str(t), []).append(i)

X, Y, keys = [], [], []
for j, ik in enumerate(nm_te):
    rows = idx.get(str(ik))
    if not rows:
        continue
    for r in rows:
        X.append(E_pte[j]); Y.append(E_q[r]); keys.append(str(ik))
X = np.stack(X); Y = np.stack(Y); keys = np.array(keys)
print(f"配对数 {len(X):,} | 化合物 {len(set(keys)):,}", flush=True)

cb = (X * Y).sum(1)
print(f"校准前 均值={cb.mean():.4f}", flush=True)

uniq = np.array(sorted(set(keys))); np.random.RandomState(42).shuffle(uniq)
n_tr = int(len(uniq) * 0.8); tr_ik = set(uniq[:n_tr])
tr = np.array([k in tr_ik for k in keys])

sys.path.insert(0, _fp.REPRO_ROOT + '/03_Code')
from train_adapter import BottleneckAdapter
ad = BottleneckAdapter(dim=512, bottleneck_dim=64).to(dev)
opt = torch.optim.Adam(ad.parameters(), lr=1e-3, weight_decay=1e-5)
Xt = torch.from_numpy(X[tr]).to(dev); Yt = torch.from_numpy(Y[tr]).to(dev)
dl = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(Xt, Yt), batch_size=512, shuffle=True)
for ep in range(60):
    ad.train()
    for xb, yb in dl:
        out = ad(xb)
        loss = F.mse_loss(out, yb) + (1 - F.cosine_similarity(out, yb).mean())
        opt.zero_grad(); loss.backward(); opt.step()
ad.eval()
with torch.no_grad():
    Xa = ad(torch.from_numpy(X).to(dev)).cpu().numpy()
    Xa /= (np.linalg.norm(Xa, axis=1, keepdims=True) + 1e-8)
ca = (Xa * Y).sum(1)
print(f"校准后 均值={ca.mean():.4f} | 训练 {cb[tr].mean():.3f}->{ca[tr].mean():.3f} "
      f"| 留出 {cb[~tr].mean():.3f}->{ca[~tr].mean():.3f}", flush=True)

np.savez(f"{B}/cos_calib_5k.npz", before=cb, after=ca, heldout=~tr)

plt.rcParams.update({"font.size": 9, "axes.linewidth": 0.8, "figure.dpi": 300,
                     "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7))
bins = np.linspace(0.1, 1.0, 46)
for ax, mask, title in ((axes[0], np.ones_like(tr, bool), "All pairs"),
                        (axes[1], ~tr, "Held-out compounds")):
    ax.hist(cb[mask], bins=bins, alpha=0.62, color="#9DB4D6",
            label=f"Before {cb[mask].mean():.2f}", edgecolor="white", linewidth=0.3)
    ax.hist(ca[mask], bins=bins, alpha=0.62, color="#D1495B",
            label=f"After {ca[mask].mean():.2f}", edgecolor="white", linewidth=0.3)
    ax.set_title(f"{title} (n={int(mask.sum()):,})", fontsize=9)
    ax.set_xlabel("Pairwise cosine")
    ax.legend(frameon=False, fontsize=7)
axes[0].set_ylabel("Count")
fig.tight_layout()
fig.savefig(f"{FIG}/new_cos_calib.png", bbox_inches="tight")
plt.close(fig)

json.dump(dict(n=int(len(X)), n_compounds=int(len(set(keys))),
               before=float(cb.mean()), after=float(ca.mean()),
               train_before=float(cb[tr].mean()), train_after=float(ca[tr].mean()),
               val_before=float(cb[~tr].mean()), val_after=float(ca[~tr].mean()),
               n_val=int((~tr).sum())),
          open(f"{B}/cos_calib_5k.json", "w"), indent=2)
print("CALIB_5K_DONE")
