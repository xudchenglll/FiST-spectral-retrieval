import fist_paths as _fp
"""按原文数据量口径重算分箱余弦：每个化合物的预测谱 vs 其全部实验谱。"""
import h5py, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

H5 = _fp.REPRO_ROOT + '/data/nist20_processed.hdf5'
PRED = _fp.REPRO_ROOT + '/bench/pred_full/preds.hdf5'
LAB = _fp.REPRO_ROOT + '/bench/labels_full.tsv'
FIG = _fp.ZXF_ROOT + '/thesis_extract/figures'

def binned(mz, it, tol=0.1):
    b = np.floor(mz / tol).astype(np.int64)
    u, inv = np.unique(b, return_inverse=True)
    v = np.bincount(inv, weights=it)
    n = np.linalg.norm(v)
    return u, (v / n if n > 0 else v)

def cos_sparse(a, b):
    ia, va = a; ib, vb = b
    if len(ia) == 0 or len(ib) == 0:
        return np.nan
    common, ai, bi = np.intersect1d(ia, ib, assume_unique=True, return_indices=True)
    return float(va[ai] @ vb[bi]) if len(common) else 0.0

lab = pd.read_csv(LAB, sep="\t")
spec2ik = dict(zip(lab.spec.astype(str), lab.inchikey.astype(str)))

# 预测谱（每化合物一条）
pred_by_ik = {}
with h5py.File(PRED, "r") as f:
    for top in f.keys():
        spec = top[5:] if top.startswith("pred_") else top
        ik = spec2ik.get(spec)
        if ik is None or ik in pred_by_ik:
            continue
        for ikk in f[top].keys():
            for ce in f[top][ikk].keys():
                g = f[top][ikk][ce]
                if "spec" not in g:
                    continue
                sp = g["spec"][()]
                mz, it = sp[:, 0], sp[:, 1]
                v = (mz > 0) & (it > 0)
                if v.sum() >= 3:
                    pred_by_ik[ik] = binned(mz[v], it[v])
print(f"预测覆盖化合物 {len(pred_by_ik):,}", flush=True)

cos = []
with h5py.File(H5, "r") as f:
    md = f["metadata"]
    sids = [x.decode() if isinstance(x, bytes) else x for x in md["spec_ids"][:]]
    iks = [x.decode() if isinstance(x, bytes) else x for x in md["inchikeys"][:]]
    prec = md["precursor_mzs"][:]
    for i, (sid, ik) in enumerate(zip(sids, iks)):
        ik14 = ik[:14]
        pb = pred_by_ik.get(ik14)
        if pb is None:
            continue
        g = f[f"samples/sample_{i}"]
        mz_ = g["mzs"][:]; it_ = g["intensities"][:]
        if len(it_) == 0:
            continue
        base = it_.max()
        keep = (it_ >= 0.001 * base) & (mz_ <= float(prec[i]) + 1.0)
        if keep.sum() < 3:
            continue
        c = cos_sparse(binned(mz_[keep], it_[keep]), pb)
        if np.isfinite(c):
            cos.append(c)
        if len(cos) and len(cos) % 100000 == 0:
            print(f"  {len(cos):,}", flush=True)

cos = np.array(cos)
print(f"配对 {len(cos):,} | 均值 {cos.mean():.4f} | 中位 {np.median(cos):.4f} | <0.3 {(cos<0.3).mean()*100:.1f}%", flush=True)
np.savez(_fp.REPRO_ROOT + '/bench/binned_cos_full.npz', cos=cos)
json.dump(dict(n=int(len(cos)), mean=float(cos.mean()), median=float(np.median(cos)),
               lt03=float((cos < 0.3).mean())),
          open(_fp.REPRO_ROOT + '/bench/binned_cos_full.json', "w"), indent=2)

plt.rcParams.update({"font.size": 9, "axes.linewidth": 0.8, "figure.dpi": 300,
                     "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(3.6, 2.7))
ax.hist(cos, bins=100, color="#4C6FA5", edgecolor="none")
ax.axvline(cos.mean(), color="#D1495B", ls="--", lw=1.2, label=f"Mean {cos.mean():.2f}")
ax.axvline(np.median(cos), color="#2A9D8F", ls=":", lw=1.2, label=f"Median {np.median(cos):.2f}")
ax.set_xlabel("Binned cosine (0.1 Da)"); ax.set_ylabel("Count")
ax.legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(f"{FIG}/new_cos_raw.png", bbox_inches="tight"); plt.close(fig)
print("BINNED_ALL_DONE")
