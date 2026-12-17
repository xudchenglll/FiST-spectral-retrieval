"""更细致地找样本边界：扫描间隔分布 + 最大间隔的位置。"""
import numpy as np, sys

fp = sys.argv[1]
rts = []
cur_rt = None
for line in open(fp, errors="ignore"):
    line = line.rstrip("\n")
    if line == "BEGIN IONS":
        cur_rt = None
    elif line == "END IONS":
        if cur_rt is not None:
            rts.append(cur_rt)
    elif cur_rt is None and line.startswith("RTINSECONDS="):
        try:
            cur_rt = float(line.split("=")[1])
        except Exception:
            pass

rts = np.array(sorted(rts))
d = np.diff(rts)
print(f"谱数 {len(rts):,} | RT {rts[0]:.2f}-{rts[-1]:.2f}")
print(f"间隔: 中位 {np.median(d)*1000:.1f} ms | 均值 {d.mean()*1000:.1f} ms | p99 {np.percentile(d,99)*1000:.0f} ms | 最大 {d.max():.2f} s")
top = np.argsort(d)[::-1][:45]
print("\n最大 45 个间隔（秒, 位置秒）:")
for k in top:
    print(f"  {d[k]:7.3f}s  @ {rts[k]:8.1f}s", end="")
    if (list(top).index(k) + 1) % 3 == 0:
        print()
print()
# 直方图
for th in (0.1, 0.5, 1.0, 2.0):
    print(f"间隔 > {th}s 的个数: {int((d>th).sum())}")
