import fist_paths as _fp
"""解析 MoNA Experimental MSP（10.7 GB），筛选 MS2 记录并保存为压缩数组。"""
import time
import numpy as np

PATH = _fp.ZXF_ROOT + '/realms_test/mona/MoNA-export-Experimental_Spectra.msp'
OUT = _fp.ZXF_ROOT + '/realms_test/mona/mona_ms2.npz'

t0 = time.time()
n_total = 0
n_ms2 = 0
n_keep = 0
keys, names, precs, ces, modes, instrs, pts = [], [], [], [], [], [], []
mz_k, in_k, off = [], [], [0]


def parse_ce(s):
    s = (s or "").strip()
    if not s:
        return np.nan
    num = ""
    for ch in s.split("(")[0].split(")")[0]:
        if ch.isdigit() or ch == ".":
            num += ch
        elif num:
            break
    try:
        return float(num) if num else np.nan
    except ValueError:
        return np.nan


with open(PATH, errors="ignore") as f:
    cur = None
    peaks = []
    pending_peaks = 0
    for line in f:
        if pending_peaks > 0:
            p = line.split()
            if len(p) >= 2:
                try:
                    peaks.append((float(p[0]), float(p[1])))
                except ValueError:
                    pass
            pending_peaks -= 1
            continue
        if line.startswith("Name:"):
            if cur is not None:
                n_total += 1
                if cur.get("spectrum_type", "").upper() == "MS2" and len(peaks) >= 5 and cur.get("inchikey", ""):
                    try:
                        pr = float(cur.get("precursormz", "nan"))
                    except ValueError:
                        pr = np.nan
                    if pr == pr and pr > 0:
                        n_ms2 += 1
                        keys.append(cur["inchikey"][:14])
                        names.append(cur.get("name", ""))
                        precs.append(pr)
                        ces.append(parse_ce(cur.get("collision_energy", "")))
                        modes.append(cur.get("ion_mode", ""))
                        instrs.append(cur.get("instrument_type", ""))
                        pts.append(cur.get("precursor_type", ""))
                        mz = np.array([x[0] for x in peaks], dtype=np.float32)
                        it = np.array([x[1] for x in peaks], dtype=np.float32)
                        mz_k.append(mz); in_k.append(it); off.append(off[-1] + len(mz))
                        n_keep += 1
            cur = {"name": line.split(":", 1)[1].strip()}
            peaks = []
            pending_peaks = 0
        elif line.startswith("Num Peaks:"):
            try:
                pending_peaks = int(line.split(":")[1])
            except ValueError:
                pending_peaks = 0
        elif cur is not None and ":" in line:
            k, v = line.split(":", 1)
            cur[k.strip().lower()] = v.strip()
    if cur is not None:
        n_total += 1
        if cur.get("spectrum_type", "").upper() == "MS2" and len(peaks) >= 5 and cur.get("inchikey", ""):
            try:
                pr = float(cur.get("precursormz", "nan"))
            except ValueError:
                pr = np.nan
            if pr == pr and pr > 0:
                n_ms2 += 1
                keys.append(cur["inchikey"][:14])
                names.append(cur.get("name", ""))
                precs.append(pr)
                ces.append(parse_ce(cur.get("collision_energy", "")))
                modes.append(cur.get("ion_mode", ""))
                instrs.append(cur.get("instrument_type", ""))
                pts.append(cur.get("precursor_type", ""))
                mz = np.array([x[0] for x in peaks], dtype=np.float32)
                it = np.array([x[1] for x in peaks], dtype=np.float32)
                mz_k.append(mz); in_k.append(it); off.append(off[-1] + len(mz))
                n_keep += 1

print(f"总记录 {n_total:,} | MS2≥5峰 {n_ms2:,} | 保留 {n_keep:,} | 用时 {time.time()-t0:.0f}s", flush=True)
mz_all = np.concatenate(mz_k) if mz_k else np.array([], np.float32)
in_all = np.concatenate(in_k) if in_k else np.array([], np.float32)
np.savez_compressed(
    OUT,
    mz=mz_all.astype(np.float32), inten=in_all.astype(np.float32),
    offset=np.array(off, dtype=np.int64),
    key=np.array(keys), name=np.array(names), prec=np.array(precs, dtype=np.float32),
    ce=np.array(ces, dtype=np.float32), mode=np.array(modes),
    instr=np.array(instrs), ptype=np.array(pts),
)
print("saved", OUT, "谱", len(keys), "峰", len(mz_all), "化合物", len(set(keys)), flush=True)
