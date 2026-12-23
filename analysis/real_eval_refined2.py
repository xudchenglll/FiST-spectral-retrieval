import fist_paths as _fp
"""细化前体版评测（排序质量 + 二分查找候选，向量化，避免大矩阵）。"""
import json, sys
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, _fp.REPRO_ROOT + '/03_Code')
from config import ADDUCT_MAPPING, INSTRUMENT_MAPPING
from cache_embeddings import spectra_to_pist_input, collate_raw_spectra, load_pist_model
from train_adapter import BottleneckAdapter

B = _fp.REPRO_ROOT + '/bench'
dev = "cuda"
PPM = 10.0
PROTON = 1.007276466

ref = json.load(open(_fp.ZXF_ROOT + '/realms_test/ms2_refined.json'))
print("细化谱数:", len(ref), flush=True)
model = load_pist_model(_fp.REPRO_ROOT + '/weights/pist_v2_best.pt', dev)

inputs = []
for r in ref:
    pk = np.asarray(r["pk"], dtype=np.float64)
    mz, it = pk[:, 0], pk[:, 1]
    inputs.append(spectra_to_pist_input(mz, it, max_peaks=60, precursor_mz=r["pep_refined"], ce=35.0))

BATCH = 512
outs = []
for s0 in range(0, len(inputs), BATCH):
    chunk = inputs[s0:s0 + BATCH]
    col = collate_raw_spectra(chunk)
    col["adduct_types"] = torch.tensor([ADDUCT_MAPPING.get("[M+H]+", 0)] * len(chunk))
    col["instruments"] = torch.tensor([INSTRUMENT_MAPPING.get("HCD", 0)] * len(chunk))
    d = {k: v.to(dev) for k, v in col.items()}
    with torch.no_grad():
        e = model.encode(mzs=d["mzs"], log_intensities=d["log_intensities"],
                         neutral_losses=d["neutral_losses"], ranks=d["ranks"], masks=d["masks"],
                         collision_energies=d["collision_energies"], precursor_mzs=d["precursor_mzs"],
                         adduct_types=d["adduct_types"], instruments=d["instruments"])
    outs.append(e.cpu().numpy().astype(np.float32))
    if (s0 // BATCH) % 2 == 0:
        print(f"  编码 {s0+len(chunk)}/{len(inputs)}", flush=True)
E_q = np.concatenate(outs, 0)
E_q /= (np.linalg.norm(E_q, axis=1, keepdims=True) + 1e-8)
qn = np.array([r["pep_refined"] for r in ref]) - PROTON
groups = np.array([r["group"] for r in ref])
print("编码完成", E_q.shape, flush=True)

ik2mass = json.load(open(f"{B}/ik_mass.json"))
E_tr = np.load(f"{B}/train_real_emb.npy")
ik_tr = np.load(f"{B}/train_real_ik.npy", allow_pickle=True)
meta_a = pd.read_parquet(f"{B}/meta_a.parquet")
E_pred = np.load(f"{B}/scan_pred.npy"); nm = np.load(f"{B}/scan_names.npy", allow_pickle=True)
ds = np.load(f"{B}/scan_ds.npy", allow_pickle=True)
te = np.where(ds == "nist20_test")[0]
E_pte, nm_te = E_pred[te], nm[te]

adapter = BottleneckAdapter(dim=512, bottleneck_dim=64).to(dev)
adapter.load_state_dict(torch.load(f"{B}/adapter_full_fixed.pt", map_location=dev))
adapter.eval()
with torch.no_grad():
    E_cal = adapter(torch.from_numpy(E_pte).to(dev)).cpu().numpy()
E_cal /= (np.linalg.norm(E_cal, axis=1, keepdims=True) + 1e-8)


def lib_masses(ik_arr):
    m = np.array([ik2mass.get(str(k), np.nan) for k in ik_arr], dtype=np.float64)
    return m


def run(E_add, ik_add, tag):
    E_lib = np.concatenate([E_tr, E_add], 0).astype(np.float32)
    E_lib /= (np.linalg.norm(E_lib, axis=1, keepdims=True) + 1e-8)
    ik_lib = np.concatenate([ik_tr, ik_add])
    m_lib = np.concatenate([lib_masses(ik_tr), lib_masses(ik_add)])
    ok = np.isfinite(m_lib)
    order = np.argsort(m_lib[ok])
    idx_sorted = np.where(ok)[0][order]
    m_sorted = m_lib[idx_sorted]

    top_cos = np.full(len(E_q), np.nan)
    n_cand = np.zeros(len(E_q), int)
    for i in range(len(E_q)):
        q = qn[i]
        ppm = PPM * 1e-6
        lo = np.searchsorted(m_sorted, q - q * ppm)
        hi = np.searchsorted(m_sorted, q + q * ppm)
        if hi <= lo:
            continue
        cand = idx_sorted[lo:hi]
        n_cand[i] = len(cand)
        sims = E_lib[cand] @ E_q[i]
        top_cos[i] = float(sims.max())
    return {"tag": tag, "coverage": float((n_cand > 0).mean()),
            "n_cand": int((n_cand > 0).sum()),
            "cos_mean": float(np.nanmean(top_cos)) if np.isfinite(top_cos).any() else None,
            "cos_median": float(np.nanmedian(top_cos)) if np.isfinite(top_cos).any() else None,
            "frac_ge_08": float(np.nanmean(np.where(np.isnan(top_cos), 0, top_cos >= 0.8))),
            "per_group": {g: {"n": int((groups == g).sum()),
                              "coverage": float((n_cand[groups == g] > 0).mean())}
                          for g in sorted(set(groups))}}


resA = run(np.zeros((0, 512), np.float32), np.array([]), "A_exp_only")
resC = run(E_cal, nm_te, "C_cal")
out = {"n": len(ref), "ppm": PPM, "A": resA, "C": resC}
json.dump(out, open(f"{B}/real_refined_results.json", "w"), indent=2, ensure_ascii=False)
print(json.dumps(out, indent=2, ensure_ascii=False))
print("REFINED_EVAL_DONE", flush=True)
