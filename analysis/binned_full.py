import fist_paths as _fp
"""全量重算原始谱图层面的 0.1 Da 分箱余弦分布（与原文同口径）。"""
import h5py, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

H5 = _fp.REPRO_ROOT + '/data/nist20_processed.hdf5'
PRED = _fp.REPRO_ROOT + '/bench/pred_full/preds.hdf5'
FIG = _fp.ZXF_ROOT + '/thesis_extract/figures'
OUT = _fp.REPRO_ROOT + '/bench/binned_cos_full.npz'

# 1. 载入真实谱（按 spec 名）
real = {}
with h5py.File(H5, "r") as f:
    md = f["metadata"]
    sids = [x.decode() if isinstance(x, bytes) else x for x in md["spec_ids"][:]]
    for i, sid in enumerate(sids):
        base = sid.split("_CE")[0]
        g = f[f"samples/sample_{i}"]
        real.setdefault(base, []).append((g["mzs"][:], g["intensities"][:]))
print(f"真实谱 {len(real):,}", flush=True)

def binned(mz, it, tol=0.1):
    if len(mz) == 0:
        return np.zeros(0, int), np.zeros(0, float)
    b = np.floor(mz / tol).astype(np.int64)
    u, inv = np.unique(b, return_inverse=True)
    v = np.bincount(inv, weights=it)
    n = np.linalg.norm(v)
    if n == 0:
        return np.zeros(0, int), np.zeros(0, float)
    return u, v / n

def cos_sparse(a, b):
    ia, va = a; ib, vb = b
    if len(ia) == 0 or len(ib) == 0:
        return np.nan
    common, ai, bi = np.intersect1d(ia, ib, assume_unique=True, return_indices=True)
    if len(common) == 0:
        return 0.0
    return float(va[ai] @ vb[bi])

# 2. 每条真实谱 vs 其预测谱
cosines = []
n_pair = 0
with h5py.File(PRED, "r") as f:
    keys = list(f.keys())
    for top in keys:
        spec = top[5:] if top.startswith("pred_") else top
        if spec not in real:
            continue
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
                pb = binned(mz[v], it[v])
                for r_mz, r_it in real[spec]:
                    c = cos_sparse(binned(r_mz, r_it), pb)
                    if np.isfinite(c):
                        cosines.append(c)
                        n_pair += 1
        if n_pair and n_pair % 100000 == 0:
            print(f"  {n_pair:,} 对", flush=True)

cosines = np.array(cosines)
print(f"配对 {len(cosines):,} | 均值 {cosines.mean():.4f} | 中位 {np.median(cosines):.4f} "
      f"| <0.3 {(cosines<0.3).mean()*100:.1f}%", flush=True)
np.savez(OUT, cos=cosines)
json.dump(dict(n=int(len(cosines)), mean=float(cosines.mean()),
               median=float(np.median(cosines)), lt03=float((cosines < 0.3).mean())),
          open(_fp.REPRO_ROOT + '/bench/binned_cos_full.json', "w"), indent=2)

plt.rcParams.update({"font.size": 9, "axes.linewidth": 0.8, "figure.dpi": 300,
                     "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(3.6, 2.7))
ax.hist(cosines, bins=100, color="#4C6FA5", edgecolor="none")
ax.axvline(cosines.mean(), color="#D1495B", ls="--", lw=1.2, label=f"Mean {cosines.mean():.2f}")
ax.axvline(np.median(cosines), color="#2A9D8F", ls=":", lw=1.2, label=f"Median {np.median(cosines):.2f}")
ax.set_xlabel("Binned cosine (0.1 Da)"); ax.set_ylabel("Count")
ax.legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(f"{FIG}/new_cos_raw.png", bbox_inches="tight"); plt.close(fig)
print("BINNED_FULL_DONE")
