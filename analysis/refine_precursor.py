import fist_paths as _fp
"""用 MS1 精确质量细化 MS2 的整数前体。"""
import base64
import glob
import json
import os
import re
import zlib
import xml.etree.ElementTree as ET

import numpy as np

MS1 = _fp.ZXF_ROOT + '/realms_test/ms1'
MS2 = _fp.ZXF_ROOT + '/realms_test/mgf'
NS = "{http://psi.hupo.org/ms/mzml}"
TOL_Da = 0.05

def decode_bin(bda):
    """从 binaryDataArray 解出 numpy 数组（自动处理压缩与精度）。"""
    bin_el = bda.find(f"{NS}binary")
    if bin_el is None or not bin_el.text:
        return None
    names = {cv.get("name") for cv in bda.iter(f"{NS}cvParam")}
    raw = base64.b64decode(bin_el.text)
    if "zlib compression" in names:
        raw = zlib.decompress(raw)
    dtype = np.float32 if "32-bit float" in names else np.float64
    return np.frombuffer(raw, dtype=dtype)

def parse_ms1(path):
    """返回 [(rt_sec, mz_array), ...]"""
    out = []
    ctx = ET.iterparse(path, events=("end",))
    for event, el in ctx:
        if el.tag != f"{NS}spectrum":
            continue
        rt = None
        for cv in el.iter(f"{NS}cvParam"):
            if cv.get("name") == "scan start time":
                try:
                    val = float(cv.get("value"))
                except Exception:
                    continue
                unit = (cv.get("unitName") or "").lower()
                rt = val * 60.0 if "minute" in unit else val
                break
        mz_arr = None
        for bda in el.findall(f"{NS}binaryDataArrayList/{NS}binaryDataArray"):
            names = {cv.get("name") for cv in bda.iter(f"{NS}cvParam")}
            if "m/z array" in names:
                mz_arr = decode_bin(bda)
                break
        if rt is not None and mz_arr is not None and len(mz_arr):
            out.append((rt, np.sort(mz_arr)))
        el.clear()
    return out

def parse_ms2(path):
    specs = []
    cur = None
    for line in open(path, errors="ignore"):
        line = line.rstrip("\n")
        if line == "BEGIN IONS":
            cur = {"rt": None, "pep": None, "pk": []}
        elif line == "END IONS":
            if cur and len(cur["pk"]) >= 10 and cur["pep"]:
                specs.append(cur)
            cur = None
        elif cur is not None:
            if line.startswith("PEPMASS="):
                cur["pep"] = float(line.split("=")[1].split()[0])
            elif line.startswith("RTINSECONDS="):
                cur["rt"] = float(line.split("=")[1])
            else:
                m = re.match(r"^(\d+(?:\.\d+)?)\s+(\d+(?:\.\d+)?)", line)
                if m:
                    cur["pk"].append([float(m.group(1)), float(m.group(2))])
    return specs

results = []
for f1 in sorted(glob.glob(os.path.join(MS1, "*.mzML"))):
    base = os.path.basename(f1)[:-5]
    f2 = os.path.join(MS2, base + ".mgf")
    if not os.path.exists(f2):
        continue
    ms1 = parse_ms1(f1)
    if not ms1:
        print("MS1 空:", base)
        continue
    ms1.sort(key=lambda x: x[0])
    rts = np.array([s[0] for s in ms1])
    specs = parse_ms2(f2)
    hit = 0
    for s in specs:
        if s["rt"] is None:
            continue
        j = int(np.searchsorted(rts, s["rt"]))
        best = None
        for k in (j - 1, j, j + 1):
            if 0 <= k < len(rts):
                if best is None or abs(rts[k] - s["rt"]) < abs(rts[best] - s["rt"]):
                    best = k
        if best is None or abs(rts[best] - s["rt"]) > 5.0:
            continue
        mz = ms1[best][1]
        target = s["pep"]
        p = int(np.searchsorted(mz, target))
        cand = [mz[k] for k in (p - 1, p, p + 1) if 0 <= k < len(mz)]
        if not cand:
            continue
        near = min(cand, key=lambda x: abs(x - target))
        if abs(near - target) <= TOL_Da:
            s["pep_refined"] = float(near)
            hit += 1
        else:
            s["pep_refined"] = None
    for s in specs:
        s["file"] = base
        s["group"] = base.split("__")[0]
        results.append(s)
    print(f"{base}: MS2={len(specs)} 细化成功={hit} ({hit/max(len(specs),1)*100:.0f}%)")

# 仅保存细化成功的谱（含峰表）
refined = [{"file": r["file"], "group": r["group"], "rt": r["rt"],
            "pep_int": r["pep"], "pep_refined": r["pep_refined"], "pk": r["pk"]}
           for r in results if r.get("pep_refined")]
json.dump(refined, open(_fp.ZXF_ROOT + '/realms_test/ms2_refined.json', "w"))
n = len(results); nh = sum(1 for r in results if r.get("pep_refined"))
print(f"\n合计 MS2={n} 细化成功={nh} ({nh/max(n,1)*100:.1f}%)")
