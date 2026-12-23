import fist_paths as _fp
"""检查三细胞系的信号强度是否系统性不同（混杂检验）。"""
import json
import pickle

import numpy as np

G = _fp.ZXF_ROOT + '/realms_test/gastric'
data = pickle.load(open(f"{G}/gastric_parsed.pkl", "rb"))
store = data["store"]

for pol in ("POS", "NEG"):
    print(f"===== {pol} =====")
    print(f"{'细胞系':<8}{'谱数':>8}{'中位峰数':>10}{'中位总强度':>14}{'中位基峰':>14}")
    for cell in ("GSE", "AGS", "HGC"):
        recs = store[f"{pol}_{cell}"]
        npk = np.array([len(r["mz"]) for r in recs])
        tot = np.array([float(r["int"].sum()) for r in recs])
        bp = np.array([float(r["int"].max()) for r in recs])
        print(f"{cell:<8}{len(recs):>8,}{np.median(npk):>10.0f}"
              f"{np.median(tot):>14.2e}{np.median(bp):>14.2e}")
