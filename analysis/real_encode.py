import fist_paths as _fp
"""真实 LC-MS/MS 数据（4 组膀胱癌细胞系）在统一索引上的可注释性评估。"""
import glob, json, os, re, sys, time
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, _fp.REPRO_ROOT + '/03_Code')
from config import ADDUCT_MAPPING, INSTRUMENT_MAPPING
from cache_embeddings import spectra_to_pist_input, collate_raw_spectra, load_pist_model
from train_adapter import BottleneckAdapter

B = _fp.REPRO_ROOT + '/bench'
MGF = _fp.ZXF_ROOT + '/realms_test/mgf'
dev = "cuda" if torch.cuda.is_available() else "cpu"
MIN_PEAKS = 10
MASS_TOL = 0.5   # Da，因部分文件前体质量为整数

# ---------- 1. 读取 MGF ----------
def parse_mgf(fp, group):
    out = []
    cur = None
    with open(fp, encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.rstrip("\n")
            if line == "BEGIN IONS":
                cur = {"mz": [], "int": [], "pep": None, "rt": None}
            elif line == "END IONS":
                if cur and len(cur["mz"]) >= MIN_PEAKS and cur["pep"]:
                    out.append({"mz": np.array(cur["mz"], np.float32),
                                "int": np.array(cur["int"], np.float32),
                                "precursor": cur["pep"], "rt": cur["rt"], "group": group})
                cur = None
            elif cur is not None:
                if line.startswith("PEPMASS="):
                    try:
                        cur["pep"] = float(line.split("=")[1].split()[0])
                    except Exception:
                        pass
                elif line.startswith("RTINSECONDS="):
                    try:
                        cur["rt"] = float(line.split("=")[1])
                    except Exception:
                        pass
                else:
                    m = re.match(r"^(\d+(?:\.\d+)?)\s+(\d+(?:\.\d+)?)", line)
                    if m:
                        cur["mz"].append(float(m.group(1)))
                        cur["int"].append(float(m.group(2)))
    return out

records = []
for fp in sorted(glob.glob(os.path.join(MGF, "*.mgf"))):
    grp = os.path.basename(fp).split("__")[0]
    records.extend(parse_mgf(fp, grp))
print(f"合格 MS2 谱（≥{MIN_PEAKS} 峰）: {len(records):,}", flush=True)
print(pd.Series([r["group"] for r in records]).value_counts().to_string(), flush=True)

# ---------- 2. 编码 ----------
model = load_pist_model(_fp.REPRO_ROOT + '/weights/pist_v2_best.pt', dev)

def encode(recs):
    inputs, adts, insts = [], [], []
    for r in recs:
        it = r["int"] / max(r["int"].max(), 1e-9) * 100
        inputs.append(spectra_to_pist_input(r["mz"], it, max_peaks=60,
                                            precursor_mz=r["precursor"], ce=35.0))
        adts.append(ADDUCT_MAPPING.get("[M+H]+", 0))
        insts.append(INSTRUMENT_MAPPING.get("HCD", 0))
    out = []
    with torch.no_grad():
        for s in range(0, len(inputs), 512):
            col = collate_raw_spectra(inputs[s:s+512])
            col["adduct_types"] = torch.tensor(adts[s:s+512], dtype=torch.long)
            col["instruments"] = torch.tensor(insts[s:s+512], dtype=torch.long)
            d = {k: v.to(dev) for k, v in col.items()}
            e = model.encode(mzs=d["mzs"], log_intensities=d["log_intensities"],
                             neutral_losses=d["neutral_losses"], ranks=d["ranks"], masks=d["masks"],
                             collision_energies=d["collision_energies"], precursor_mzs=d["precursor_mzs"],
                             adduct_types=d["adduct_types"], instruments=d["instruments"])
            out.append(e.detach().cpu().numpy())
    E = np.concatenate(out).astype(np.float32)
    return E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-8)

t0 = time.time()
E_q = encode(records)
print(f"编码完成 {E_q.shape} ({time.time()-t0:.0f}s)", flush=True)
np.save(_fp.REPRO_ROOT + '/bench/real_E_q.npy', E_q)
json.dump([{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in r.items()} for r in records],
          open(_fp.REPRO_ROOT + '/bench/real_queries_meta.json', "w"))
print("REAL_ENCODE_DONE", flush=True)
