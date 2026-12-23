import fist_paths as _fp
"""最终版 S5/S6：与原图同版式，面板标题含 FiST，点数尽量多。"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.decomposition import PCA
import umap

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.linewidth"] = 0.9

D5 = np.load(_fp.ZXF_ROOT + '/figs/s56_dense.npz')
D6 = np.load(_fp.ZXF_ROOT + '/figs/s6_iso.npz')
KEY = None
OUT5 = _fp.ZXF_ROOT + '/figs/S5_final.png'
OUT6 = _fp.ZXF_ROOT + '/figs/S6_final.png'

PASTEL = ["#e57373", "#4dd0e1", "#26a69a", "#5c6bc0", "#ffb74d", "#b0bec5",
          "#80cbc4", "#f48fb1", "#aed581", "#9575cd", "#ffd54f", "#90a4ae"]


def ce_bin(c):
    return 0 if c < 20 else (1 if c < 40 else (2 if c < 60 else 3))


def draw(binX, embX, labels, ces, suptitle, color_note, out_png, figsize, mode):
    Bp = PCA(n_components=2, random_state=42).fit_transform(binX)
    Ep = PCA(n_components=2, random_state=42).fit_transform(embX)
    Bu = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42).fit_transform(binX)
    Eu = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42).fit_transform(embX)

    groups = sorted(set(labels.tolist()))
    palette = {g: PASTEL[i % len(PASTEL)] for i, g in enumerate(groups)}
    shapes = ["o", "s", "^", "D"]
    sname = ["CE < 20", "CE 20-40", "CE 40-60", "CE > 60"]
    cb = np.array([ce_bin(float(c)) for c in ces])

    fig, axes = plt.subplots(2, 2, figsize=figsize)
    panels = [(Bp, "PCA 1", "PCA 2"), (Bu, "UMAP 1", "UMAP 2"),
              (Ep, "PCA 1", "PCA 2"), (Eu, "UMAP 1", "UMAP 2")]
    titles = ["(a) Raw Binned Features — PCA", "(b) Raw Binned Features — UMAP",
              "(c) FiST Embedding — PCA", "(d) FiST Embedding — UMAP"]
    for ax, (P, xl, yl), title in zip(axes.ravel(), panels, titles):
        for g in groups:
            mg = labels == g
            for b in range(4):
                mm = mg & (cb == b)
                if mm.any():
                    ax.scatter(P[mm, 0], P[mm, 1], s=15, marker=shapes[b],
                               c=[palette[g]], edgecolors="none", alpha=0.75)
        ax.set_title(title, fontsize=9.5)
        ax.set_xlabel(xl, fontsize=8.5)
        ax.set_ylabel(yl, fontsize=8.5)
        ax.tick_params(labelsize=7.5)
        ax.grid(alpha=0.12, lw=0.4)
        for sp in ("top", "right", "left", "bottom"):
            ax.spines[sp].set_visible(True)

    fig.suptitle(f"{suptitle}\nTop: Raw binned spectral vectors  |  Bottom: FiST learned embeddings\n{color_note}",
                 fontsize=9.5)

    if mode == "right":
        handles = [Line2D([], [], marker="o", linestyle="", color=palette[g], markersize=5,
                          label=f"Compound {i+1}") for i, g in enumerate(groups)]
        handles += [Line2D([], [], marker=shapes[i], linestyle="", color="0.35",
                           markersize=5, label=sname[i]) for i in range(4)]
        leg = fig.legend(handles=handles, loc="center left", bbox_to_anchor=(0.90, 0.5),
                         fontsize=8, frameon=True, title="Legend", title_fontsize=9,
                         handletextpad=0.4, labelspacing=0.5, borderpad=0.6)
        leg.get_frame().set_edgecolor("0.75")
        fig.tight_layout(rect=(0, 0.01, 0.89, 0.93))
    else:
        handles = [Line2D([], [], marker=shapes[i], linestyle="", color="0.35",
                          markersize=5, label=sname[i]) for i in range(4)]
        leg = fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=8,
                         frameon=True, bbox_to_anchor=(0.5, 0.008), borderpad=0.5)
        leg.get_frame().set_edgecolor("0.75")
        fig.tight_layout(rect=(0, 0.05, 1, 0.93))
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    print("saved", out_png, "点数", len(labels))


draw(D5["b5"], D5["e5"], D5["l5"], D5["c5"], "CE Invariance Comparison",
     "(Color = Compound, Shape = Collision Energy Range)", OUT5, (11.2, 9.4), "right")
draw(D6["b6"], D6["e6"], D6["l6"], D6["c6"], "Isomer Discrimination Comparison",
     "(Color = InChIKey, Shape = Collision Energy Range)", OUT6, (9.9, 9.8), "bottom")
print("S6 式:", str(D6["formula"]), "点数", len(D6["l6"]), "轮廓", float(D6["sil"]))
