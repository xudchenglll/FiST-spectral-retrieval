import fist_paths as _fp
import re, glob, os
import numpy as np

D = _fp.ZXF_ROOT + '/卵巢癌 RAW DATA/卵巢癌 RAW DATA'
files = sorted(glob.glob(os.path.join(D, "*.mgf")))
allpk, precs, zeros = [], [], 0
for fp in files:
    cur = None
    stats = {"n": 0, "pk": [], "prec": []}
    for line in open(fp, errors="ignore"):
        line = line.rstrip("\n")
        if line == "BEGIN IONS":
            cur = {"pk": 0, "prec": None, "zero": 0}
        elif line == "END IONS":
            if cur:
                stats["n"] += 1
                stats["pk"].append(cur["pk"])
                if cur["prec"]:
                    stats["prec"].append(cur["prec"])
                zeros += cur["zero"]
            cur = None
        elif cur is not None:
            if line.startswith("PEPMASS="):
                try:
                    cur["prec"] = float(line.split("=")[1].split()[0])
                except Exception:
                    pass
            else:
                p = line.split()
                if len(p) >= 2:
                    try:
                        inten = float(p[1])
                    except ValueError:
                        continue
                    cur["pk"] += 1
                    if inten <= 0:
                        cur["zero"] += 1
    pk = np.array(stats["pk"]); pr = np.array(stats["prec"])
    print(f"{os.path.basename(fp)}: 谱 {stats['n']:,} | 中位峰数 {np.median(pk):.0f} | "
          f"≥5 峰谱 {int((pk >= 5).sum()):,} | 母离子 {pr.min():.1f}-{pr.max():.1f}")
print("零强度峰总数:", zeros)
