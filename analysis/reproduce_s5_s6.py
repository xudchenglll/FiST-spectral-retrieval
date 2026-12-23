import fist_paths as _fp
"""复现补充图 S5/S6（标题改为 FiST）。"""
import sys
from collections import defaultdict

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D
from sklearn.decomposition import PCA
import umap

sys.path.insert(0, _fp.REPRO_ROOT + '/03_Code')
from cache_embeddings import spectra_to_pist_input, collate_raw_spectra, load_pist_model

H5 = _fp.REPRO_ROOT + '/data/nist20_processed.hdf5'
B = _fp.REPRO_ROOT + '/bench'
dev = "cuda"
OUT5 = _fp.ZXF_ROOT + '/figs/S5_fixed.png'
OUT6 = _fp.ZXF_ROOT + '/figs/S6_fixed.png'

z = np.load(f"{B}/E_q_meta.npz", allow_pickle=True)
test_compounds = set(z["truth"].astype(str).tolist())

f = h5py.File(H5, "r")
md = f["metadata"]
iks = np.array([x.decode() if isinstance(x, bytes) else x for x in md["inchikeys"][:]])
forms = np.array([x.decode() if isinstance(x, bytes) else x for x in md["formulas"][:]])
ces = md["collision_energies"][:].astype(np.float64)
npeak = md["n_peaks"][:]
adducts = md["adduct_types"][:]
instruments = md["instruments"][:]
precs = md["precursor_mzs"][:]
mask = np.array([k in test_compounds for k in iks])
idx_all = np.where(mask & (npeak >= 5))[0]
print("测试集化合物样品数:", len(idx_all), flush=True)

model = load_pist_model(_fp.REPRO_ROOT + '/weights/pist_v2_best.pt', dev)


def load_peaks(i):
    g = f[f"samples/sample_{i}"]
    return g["mzs"][:].astype(np.float64), g["intensities"][:].astype(np.float64)


def binvec(mz, it, hi=1500.0, tol=0.1):
    n = int(hi / tol)
    v = np.zeros(n, np.float32)
    b = (np.asarray(mz) / tol).astype(int)
    ok = (b >= 0) & (b < n)
    np.maximum.at(v, b[ok], np.asarray(it, np.float32)[ok])
    v = np.sqrt(v)
    nrm = np.linalg.norm(v)
    return v / nrm if nrm > 0 else v


def encode(peaks, ces_, adt_, ins_, prec_):
    buf = [spectra_to_pist_input(m, i, max_peaks=60, precursor_mz=float(p), ce=float(c))
           for (m, i), c, p in zip(peaks, ces_, prec_)]
    col = collate_raw_spectra(buf)
    col["adduct_types"] = torch.tensor([int(a) for a in adt_], dtype=torch.long)
    col["instruments"] = torch.tensor([int(x) for x in ins_], dtype=torch.long)
    d = {k: v.to(dev) for k, v in col.items()}
    with torch.no_grad():
        E = model.encode(mzs=d["mzs"], log_intensities=d["log_intensities"],
                         neutral_losses=d["neutral_losses"], ranks=d["ranks"], masks=d["masks"],
                         collision_energies=d["collision_energies"], precursor_mzs=d["precursor_mzs"],
                         adduct_types=d["adduct_types"], instruments=d["instruments"]).cpu().numpy()
    E = E.astype(np.float32)
    return E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-8)


def ce_bin(c):
    return 0 if c < 20 else (1 if c < 40 else (2 if c < 60 else 3))


def plot_quad(binX, embX, labels, ce_vals, suptitle, color_note, out_png):
    Bp = PCA(n_components=2, random_state=42).fit_transform(binX)
    Ep = PCA(n_components=2, random_state=42).fit_transform(embX)
    Bu = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42).fit_transform(binX)
    Eu = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42).fit_transform(embX)

    groups = sorted(set(labels))
    cmap = plt.get_cmap("tab10")
    palette = {g: cmap(i % 10) for i, g in enumerate(groups)}
    shapes = ["o", "s", "^", "D"]
    shape_names = ["CE < 20", "CE 20-40", "CE 40-60", "CE > 60"]
    cb = np.array([ce_bin(c) for c in ce_vals])

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 7.0))
    panels = [(Bp, "PCA 1", "PCA 2"), (Bu, "UMAP 1", "UMAP 2"),
              (Ep, "PCA 1", "PCA 2"), (Eu, "UMAP 1", "UMAP 2")]
    titles = ["(a) Raw Binned Features — PCA", "(b) Raw Binned Features — UMAP",
              "(c) FiST Embedding — PCA", "(d) FiST Embedding — UMAP"]
    for ax, (P, xl, yl), title in zip(axes.ravel(), panels, titles):
        for g in groups:
            mg = np.array([l == g for l in labels])
            for b in range(4):
                mm = mg & (cb == b)
                if mm.any():
                    ax.scatter(P[mm, 0], P[mm, 1], s=24, marker=shapes[b],
                               c=[palette[g]], edgecolors="none", alpha=0.85)
        ax.set_title(title, fontsize=7.5)
        ax.set_xlabel(xl, fontsize=6.5)
        ax.set_ylabel(yl, fontsize=6.5)
        ax.tick_params(labelsize=5.5)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.grid(alpha=0.15)

    fig.suptitle(f"{suptitle}\nTop: Raw binned spectral vectors  |  Bottom: FiST learned embeddings\n{color_note}",
                 fontsize=7.2)
    handles = [Line2D([], [], marker=shapes[i], linestyle="", color="0.35",
                      markersize=4, label=shape_names[i]) for i in range(4)]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=6,
               frameon=False, bbox_to_anchor=(0.5, -0.005))
    fig.tight_layout(rect=(0, 0.045, 1, 0.92))
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("saved", out_png, flush=True)


# ---------- S5 ----------
by_comp = defaultdict(list)
for i in idx_all:
    by_comp[iks[i]].append(int(i))
scored = []
for k, v in by_comp.items():
    nce = len({round(float(ces[i])) for i in v})
    if len(v) >= 6 and nce >= 3:
        scored.append((nce, len(v), k))
scored.sort(reverse=True)
chosen = [k for _, _, k in scored[:8]]
sel5 = []
for k in chosen:
    sel5 += sorted(by_comp[k], key=lambda x: -npeak[x])[:8]
print("S5 化合物:", len(chosen), "样品:", len(sel5), flush=True)
peaks5 = [load_peaks(i) for i in sel5]
binX5 = np.stack([binvec(m, it) for m, it in peaks5])
emb5 = encode(peaks5, ces[sel5], adducts[sel5], instruments[sel5], precs[sel5])
plot_quad(binX5, emb5, [iks[i] for i in sel5], [float(ces[i]) for i in sel5],
          "CE Invariance Comparison", "(Color = Compound, Shape = Collision Energy Range)", OUT5)

# ---------- S6 ----------
by_form = defaultdict(lambda: defaultdict(list))
for i in idx_all:
    by_form[forms[i]][iks[i]].append(int(i))
cand = [(len(d), sum(len(v) for v in d.values()), fm) for fm, d in by_form.items() if len(d) >= 3]
cand.sort(reverse=True)
fm = cand[0][2]
isomers = list(by_form[fm].keys())[:3]
sel6 = []
for k in isomers:
    sel6 += sorted(by_form[fm][k], key=lambda x: -npeak[x])[:8]
print("S6 分子式:", fm, "异构体:", len(isomers), "样品:", len(sel6), flush=True)
peaks6 = [load_peaks(i) for i in sel6]
binX6 = np.stack([binvec(m, it) for m, it in peaks6])
emb6 = encode(peaks6, ces[sel6], adducts[sel6], instruments[sel6], precs[sel6])
plot_quad(binX6, emb6, [iks[i] for i in sel6], [float(ces[i]) for i in sel6],
          "Isomer Discrimination Comparison", "(Color = InChIKey, Shape = Collision Energy Range)", OUT6)

f.close()
print("DONE", flush=True)
