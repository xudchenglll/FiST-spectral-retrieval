import fist_paths as _fp
"""胃癌：解析 MS2 → 匹配面板靶标 → 保存可用谱（整文件口径）。"""
import csv
import glob
import os
import pickle
import numpy as np

MGF = _fp.ZXF_ROOT + '/realms_test/gastric/mgf'
PANEL = _fp.ZXF_ROOT + '/胃癌_panel_unique.csv'
OUT = _fp.ZXF_ROOT + '/realms_test/gastric'
TOL = 0.01

panel = list(csv.DictReader(open(PANEL, encoding="utf-8-sig")))
print("面板靶标:", len(panel))
mz_arr = np.array([float(r["mz"]) for r in panel])
names = [r["compound"] for r in panel]
mode = ["POS" if "POS" in r["files"] else "NEG" for r in panel]

pos_mask = np.array([m == "POS" for m in mode])
neg_mask = ~pos_mask
mz_pos = mz_arr[pos_mask]; n_pos = [n for n, m in zip(names, mode) if m == "POS"]
mz_neg = mz_arr[neg_mask]; n_neg = [n for n, m in zip(names, mode) if m == "NEG"]

store = {}
summary = []
for fp in sorted(glob.glob(os.path.join(MGF, "*.mgf"))):
    base = os.path.basename(fp).replace(".mgf", "")
    pol = "POS" if "POS" in base else "NEG"
    cell = "GSE" if "GSE" in base else ("AGS" if "AGS" in base else "HGC")
    ref_mz = mz_pos if pol == "POS" else mz_neg
    ref_name = n_pos if pol == "POS" else n_neg

    recs = []
    cur = None
    for line in open(fp, errors="ignore"):
        line = line.rstrip("\n")
        if line == "BEGIN IONS":
            cur = {"mz": [], "int": [], "prec": None, "rt": None}
        elif line == "END IONS":
            if cur and cur["prec"] and len(cur["mz"]) >= 3:
                j = int(np.argmin(np.abs(ref_mz - cur["prec"])))
                if abs(ref_mz[j] - cur["prec"]) <= TOL:
                    recs.append({"mz": np.asarray(cur["mz"], np.float32),
                                 "int": np.asarray(cur["int"], np.float32),
                                 "rt": cur["rt"], "target": j})
            cur = None
        elif cur is not None:
            if line.startswith("PEPMASS="):
                try:
                    cur["prec"] = float(line.split("=")[1].split()[0])
                except Exception:
                    pass
            elif line.startswith("RTINSECONDS="):
                try:
                    cur["rt"] = float(line.split("=")[1])
                except Exception:
                    pass
            else:
                p = line.split()
                if len(p) >= 2 and p[0][0].isdigit():
                    try:
                        cur["mz"].append(float(p[0])); cur["int"].append(float(p[1]))
                    except ValueError:
                        pass

    tcount = {}
    for r in recs:
        tcount[r["target"]] = tcount.get(r["target"], 0) + 1
    store[f"{pol}_{cell}"] = recs
    summary.append({"file": base, "pol": pol, "cell": cell, "n_spectra": len(recs),
                    "n_targets_hit": len(tcount)})
    print(f"{base}: 匹配谱 {len(recs):,} | 命中靶标 {len(tcount)}/{len(ref_name)}", flush=True)

pickle.dump({"store": store, "panel": panel, "mz_pos": mz_pos, "n_pos": n_pos,
             "mz_neg": mz_neg, "n_neg": n_neg, "summary": summary},
            open(f"{OUT}/gastric_parsed.pkl", "wb"))
print("已保存 gastric_parsed.pkl")

# 每靶标在三细胞系中的检出
import collections
for pol in ("POS", "NEG"):
    print(f"\n===== {pol} =====")
    keys = [f"{pol}_GSE", f"{pol}_AGS", f"{pol}_HGC"]
    if not all(k in store for k in keys):
        print("缺少文件", keys); continue
    cnt = {k: collections.Counter(r["target"] for r in store[k]) for k in keys}
    ref_name = n_pos if pol == "POS" else n_neg
    allt = sorted(set().union(*[set(c) for c in cnt.values()]))
    print(f"面板靶标 {len(ref_name)} 个，至少一个细胞系检出 {len(allt)} 个")
    for thr in (1, 3, 5, 10):
        n3 = sum(1 for t in allt if all(cnt[k].get(t, 0) >= thr for k in keys))
        print(f"  三系均 ≥{thr} 条谱的靶标数: {n3}")
