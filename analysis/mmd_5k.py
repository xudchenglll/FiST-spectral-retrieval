import fist_paths as _fp
"""在 5,000 对样本上计算校准后的跨域 MMD²（留出化合物口径）。"""
import json, sys
import numpy as np
import torch

B = _fp.REPRO_ROOT + '/bench'
dev = "cuda" if torch.cuda.is_available() else "cpu"

E_q = np.load(f"{B}/E_q_test.npy")
z = np.load(f"{B}/E_q_meta.npz", allow_pickle=True)
truth = z["truth"]
E_pred = np.load(f"{B}/scan_pred.npy"); names = np.load(f"{B}/scan_names.npy", allow_pickle=True)
ds = np.load(f"{B}/scan_ds.npy", allow_pickle=True)
te = np.where(ds == "nist20_test")[0]
E_pte, nm_te = E_pred[te], names[te]

sys.path.insert(0, _fp.REPRO_ROOT + '/03_Code')
from train_adapter import BottleneckAdapter
ad = BottleneckAdapter(dim=512, bottleneck_dim=64).to(dev)
ad.load_state_dict(torch.load(f"{B}/adapter_full_fixed.pt", map_location=dev))
ad.eval()
with torch.no_grad():
    E_cal = ad(torch.from_numpy(E_pte).to(dev)).cpu().numpy()
E_cal /= (np.linalg.norm(E_cal, axis=1, keepdims=True) + 1e-8)

idx = {}
for i, t in enumerate(truth):
    idx.setdefault(str(t), []).append(i)

Xb, Xa, Y = [], [], []
for j, ik in enumerate(nm_te):
    rows = idx.get(str(ik))
    if not rows:
        continue
    for r in rows:
        Xb.append(E_pte[j]); Xa.append(E_cal[j]); Y.append(E_q[r])
Xb = np.stack(Xb); Xa = np.stack(Xa); Y = np.stack(Y)
sel = np.random.RandomState(42).choice(len(Xb), size=5000, replace=False)
Xb, Xa, Y = Xb[sel], Xa[sel], Y[sel]

def mmd2(a, b):
    Xt = torch.from_numpy(a).to(dev); Yt = torch.from_numpy(b).to(dev)
    Z = torch.cat([Xt, Yt], 0)
    d2 = torch.cdist(Z, Z) ** 2
    med = torch.median(d2[d2 > 0]); gamma = 1.0 / med
    K = torch.exp(-gamma * d2)
    na = Xt.shape[0]
    return float(K[:na, :na].mean() + K[na:, na:].mean() - 2 * K[:na, na:].mean())

mb = mmd2(Xb, Y); ma = mmd2(Xa, Y)
print(f"MMD² 校准前={mb:.4f} 校准后={ma:.4f}")
json.dump(dict(n=len(Xb), before=mb, after=ma), open(f"{B}/mmd_5k.json", "w"), indent=2)
