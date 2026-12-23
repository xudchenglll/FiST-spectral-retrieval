import fist_paths as _fp
"""按原文数据量（5,000 对）重算表 2：MMD、配对余弦、质量匹配对照。"""
import json
import numpy as np
import torch

B = _fp.REPRO_ROOT + '/bench'
dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(42); np.random.seed(42)

E_q = np.load(f"{B}/E_q_test.npy")
z = np.load(f"{B}/E_q_meta.npz", allow_pickle=True)
truth = z["truth"]
E_pred = np.load(f"{B}/scan_pred.npy"); names = np.load(f"{B}/scan_names.npy", allow_pickle=True)
ds = np.load(f"{B}/scan_ds.npy", allow_pickle=True)
te = np.where(ds == "nist20_test")[0]
E_pte, nm_te = E_pred[te], names[te]

PROTON = 1.007276466
def nm_of(prec, a):
    a = str(a)
    if a.startswith("[M+H]"): return prec - PROTON
    if a.startswith("[M-H]"): return prec + PROTON
    if a.startswith("[M+Na]"): return prec - 22.989218
    if a.startswith("[M+K]"): return prec - 38.963158
    if a.startswith("[M+NH4]"): return prec - 18.033823
    if a.startswith("[M-H2O+H]"): return prec - PROTON + 18.010565
    return prec - PROTON
q_nm = np.array([nm_of(p, a) for p, a in zip(z["prec"], z["adduct"])], dtype=np.float64)

idx = {}
for i, t in enumerate(truth):
    idx.setdefault(str(t), []).append(i)

X, Y, M, K = [], [], [], []
for j, ik in enumerate(nm_te):
    rows = idx.get(str(ik))
    if not rows:
        continue
    for r in rows:
        X.append(E_pte[j]); Y.append(E_q[r]); M.append(q_nm[r]); K.append(str(ik))
X = np.stack(X); Y = np.stack(Y); M = np.array(M); K = np.array(K)
print(f"候选配对 {len(X):,}", flush=True)

# 抽样 5,000 对（与原文一致）
sel = np.random.RandomState(42).choice(len(X), size=min(5000, len(X)), replace=False)
Xs, Ys, Ms, Ks = X[sel], Y[sel], M[sel], K[sel]
print(f"抽样 {len(Xs):,} 对 | 化合物 {len(set(Ks)):,}", flush=True)

def mmd2(a, b, n=5000):
    Xt = torch.from_numpy(a[:n]).to(dev); Yt = torch.from_numpy(b[:n]).to(dev)
    Z = torch.cat([Xt, Yt], 0)
    d2 = torch.cdist(Z, Z) ** 2
    med = torch.median(d2[d2 > 0])
    gamma = 1.0 / med
    Kmat = torch.exp(-gamma * d2)
    na, nb = Xt.shape[0], Yt.shape[0]
    kxx = Kmat[:na, :na].mean()
    kyy = Kmat[na:, na:].mean()
    kxy = Kmat[:na, na:].mean()
    return float(kxx + kyy - 2 * kxy)

cross = mmd2(Xs, Ys)
half = len(Ys) // 2
same = mmd2(Ys[:half], Ys[half:])
print(f"MMD² 跨域={cross:.4f} 同域={same:.4f}", flush=True)

cos_true = float((Xs * Ys).sum(1).mean())
print(f"配对余弦（真配对）={cos_true:.4f}", flush=True)

# 质量匹配伪配对：同质量窗口内换化合物
rng = np.random.RandomState(7)
perm = np.empty(len(Xs), dtype=int)
for i in range(len(Xs)):
    cand = np.where((np.abs(Ms - Ms[i]) <= 5) & (Ks != Ks[i]))[0]
    perm[i] = rng.choice(cand) if len(cand) else i
cos_mass = float((X[sel][perm] * Ys).sum(1).mean())
print(f"质量匹配伪配对={cos_mass:.4f} | 增益={cos_true - cos_mass:+.4f}", flush=True)

res = dict(n_pairs=int(len(Xs)), n_compounds=int(len(set(Ks))),
           mmd_cross=float(cross), mmd_same=float(same),
           cos_true=cos_true, cos_mass=cos_mass, gain=cos_true - cos_mass)
json.dump(res, open(f"{B}/table2_5k.json", "w"), indent=2, ensure_ascii=False)
print(json.dumps(res, indent=2, ensure_ascii=False))
print("TABLE2_DONE")
