import fist_paths as _fp
"""统计 4 组真实 LC-MS/MS 数据的 MS2 谱质量。"""
import glob, os, re
import numpy as np
import collections

D = _fp.ZXF_ROOT + '/realms_test/mgf'
files = sorted(glob.glob(os.path.join(D, "*.mgf")))
print("MGF 文件数:", len(files))

stats = collections.defaultdict(lambda: dict(spec=0, nonempty=0, ge5=0, ge10=0,
                                             peaks=[], pepmass=[], dec=0))
for fp in files:
    grp = os.path.basename(fp).split("__")[0]
    cur_peaks = 0; cur_pep = None
    with open(fp, encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.rstrip("\n")
            if line == "BEGIN IONS":
                cur_peaks = 0; cur_pep = None
                continue
            if line == "END IONS":
                s = stats[grp]
                s["spec"] += 1
                if cur_peaks > 0:
                    s["nonempty"] += 1
                    s["peaks"].append(cur_peaks)
                    if cur_pep:
                        s["pepmass"].append(cur_pep)
                        if abs(cur_pep - round(cur_pep)) > 1e-6:
                            s["dec"] += 1
                if cur_peaks >= 5: s["ge5"] += 1
                if cur_peaks >= 10: s["ge10"] += 1
                continue
            if line.startswith("PEPMASS="):
                cur_pep = float(line.split("=")[1].split()[0])
            elif re.match(r"^\d+(\.\d+)?\s+\d", line):
                cur_peaks += 1

print(f"\n{'组别':<10}{'MS2谱':>8}{'有峰':>8}{'≥5峰':>8}{'≥10峰':>8}{'中位峰数':>10}{'前体m/z范围':>18}{'含小数':>8}")
tot = dict(spec=0, nonempty=0, ge5=0, ge10=0)
for grp in ["5637", "TCC", "TCC-CDDP", "UMUC3"]:
    s = stats[grp]
    for k in tot: tot[k] += s[k]
    pk = np.array(s["peaks"]) if s["peaks"] else np.array([0])
    pm = np.array(s["pepmass"]) if s["pepmass"] else np.array([0])
    print(f"{grp:<10}{s['spec']:>8,}{s['nonempty']:>8,}{s['ge5']:>8,}{s['ge10']:>8,}"
          f"{np.median(pk):>10.0f}{f'{pm.min():.1f}-{pm.max():.1f}':>18}{s['dec']:>8,}")
print(f"{'合计':<10}{tot['spec']:>8,}{tot['nonempty']:>8,}{tot['ge5']:>8,}{tot['ge10']:>8,}")
