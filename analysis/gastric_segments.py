import fist_paths as _fp
"""分析胃癌 MS2 的 RT 结构，找出 bk / Cell 分段（按 RT 空档切分）。"""
import glob
import os
import numpy as np

D = _fp.ZXF_ROOT + '/realms_test/gastric/mgf'

for fp in sorted(glob.glob(os.path.join(D, "*.mgf"))):
    name = os.path.basename(fp).replace(".mgf", "")
    rts, npk = [], []
    cur = None
    for line in open(fp, errors="ignore"):
        line = line.rstrip("\n")
        if line == "BEGIN IONS":
            cur = {"rt": None, "pk": 0}
        elif line == "END IONS":
            if cur and cur["rt"] is not None:
                rts.append(cur["rt"]); npk.append(cur["pk"])
            cur = None
        elif cur is not None:
            if line.startswith("RTINSECONDS="):
                try:
                    cur["rt"] = float(line.split("=")[1])
                except Exception:
                    pass
            else:
                p = line.split()
                if len(p) >= 2 and p[0][0].isdigit():
                    cur["pk"] += 1
    rts = np.array(rts); npk = np.array(npk)
    d = np.diff(np.sort(rts))
    gaps = d[d > 5]
    print(f"{name}")
    print(f"  谱数 {len(rts):,} | RT {rts.min():.1f}-{rts.max():.1f} s | ≥3峰 {int((npk>=3).sum()):,}")
    print(f"  RT 间隔>5s 的断点数 {len(gaps)} | 最大断点 {gaps.max():.0f}s" if len(gaps) else "  无大间隔")
    if len(gaps):
        print("  断点大小（前 40）:", np.round(np.sort(gaps)[::-1][:40], 0))
