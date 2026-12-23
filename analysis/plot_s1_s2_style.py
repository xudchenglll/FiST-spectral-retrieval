import fist_paths as _fp
"""按论文原图风格重绘 S1（余弦分布）与 S2（校准前后）。"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13,
                     "axes.linewidth": 1.2, "axes.edgecolor": "black"})

B = _fp.REPRO_ROOT + '/bench'
O1 = _fp.ZXF_ROOT + '/figs/S1_style.png'
O2 = _fp.ZXF_ROOT + '/figs/S2_style.png'

# ---- S1 ----
cos = np.load(f"{B}/binned_cos_full.npz")["cos"].astype(np.float64)
mu, med = cos.mean(), float(np.median(cos))
fig, ax = plt.subplots(figsize=(8.0, 5.8))
ax.hist(cos, bins=40, color="#4c72b0", edgecolor="white", linewidth=0.6)
ax.axvline(mu, color="#d9534f", ls="--", lw=2.0, label=f"Mean = {mu:.3f}")
ax.axvline(med, color="#2ca089", ls=":", lw=2.4, label=f"Median = {med:.3f}")
ax.set_xlabel("Binned Cosine Similarity")
ax.set_ylabel("Count")
ax.set_title("Real vs ICEBERG Predicted: Spectral Similarity Distribution")
ax.legend(loc="upper right", frameon=True, fontsize=12)
ax.grid(alpha=0.25, lw=0.6)
ax.set_xlim(-0.05, 1.02)
fig.tight_layout()
fig.savefig(O1, dpi=300)
plt.close(fig)
print("S1", O1, "n=", cos.size, "mean", round(mu, 3), "median", round(med, 3))

# ---- S2 ----
z = np.load(f"{B}/cos_calib_5k.npz")
before, after = z["before"].astype(np.float64), z["after"].astype(np.float64)
fig, ax = plt.subplots(figsize=(8.7, 5.8))
bins = np.linspace(min(before.min(), after.min()), 1.0, 45)
ax.hist(before, bins=bins, color="#f08080", alpha=0.75, edgecolor="white",
        linewidth=0.5, label=f"Before (mean={before.mean():.3f})")
ax.hist(after, bins=bins, color="#4fc3b8", alpha=0.72, edgecolor="white",
        linewidth=0.5, label=f"After (mean={after.mean():.3f})")
ax.set_xlabel("Paired Cosine Similarity (Real $\\leftrightarrow$ Predicted)")
ax.set_ylabel("Count")
ax.set_title("Paired Cosine Similarity: Before vs After Adapter")
ax.legend(loc="upper left", frameon=True, fontsize=12)
ax.grid(alpha=0.25, lw=0.6)
fig.tight_layout()
fig.savefig(O2, dpi=300)
plt.close(fig)
print("S2", O2, "n=", before.size, "mean", round(before.mean(), 3), round(after.mean(), 3))
