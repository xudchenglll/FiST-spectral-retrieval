"""Per-query decomposition of adding HMDB-ICEBERG predicted spectra to NIST20-only.

Parallel in spirit to the MoNA rescue/crowding decomposition:
- previously uncovered queries that become covered (rescued coverage)
- previously covered queries that gain/lose a Top-1 hit
- conditional hit rates before/after by coverage stratum

Uses only existing embeddings/model outputs and the NIST20-only per-query baseline
already stored in migration_perquery.npz. No new model inference.
"""
import os, sys, json
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fist_paths import ZXF_ROOT, REPRO_ROOT
G = ZXF_ROOT + '/realms_test/gastric'
B = REPRO_ROOT + '/bench'
IDX = ZXF_ROOT + '/NIST20_MSMS_Retrieval_Repro/05_Predicted_Spectra_and_Index/Unified_Vector_Index'
PPM = 10.0

import pickle
data = pickle.load(open(f"{G}/gastric_parsed.pkl", "rb"))
cache = json.load(open(f"{G}/panel_structure_cache.json"))
mz = {"POS": np.array(data["mz_pos"]), "NEG": np.array(data["mz_neg"])}
names = {"POS": data["n_pos"], "NEG": data["n_neg"]}
truth = {p: np.array([(cache.get(n, {}).get("ik") or "")[:14] or None for n in names[p]], dtype=object) for p in ("POS", "NEG")}

# NIST20 training real embeddings (experimental layer baseline)
E_tr = np.load(f"{B}/train_real_emb.npy").astype(np.float32)
ik_tr = np.load(f"{B}/train_real_ik.npy", allow_pickle=True).astype(str)
import pandas as pd
meta_a = pd.read_parquet(f"{B}/meta_a.parquet")
prec_tr = meta_a.precursor_mz.values.astype(np.float64)

# Calibrated HMDB predicted layer used in Table 6 (+HMDB predicted)
md = pickle.load(open(f"{IDX}/metadata.pkl", "rb"))
src = np.array([m["source"] for m in md])
prec_all = np.array([m["precursor_mz"] for m in md], dtype=np.float64)
ik_all = np.array([m["inchikey"][:14] for m in md])
E_cal = np.load(f"{B}/hmdb_E_cal.npy", allow_pickle=True)
hmdb_rows = np.load(f"{B}/hmdb_rows.npy")
E_p = E_cal.astype(np.float32)
ik_p = ik_all[hmdb_rows]
prec_p = prec_all[hmdb_rows]
del md, src, prec_all, E_cal

print('building NIST20+HMDB_pred index', E_tr.shape, E_p.shape, flush=True)
E_lib = np.concatenate([E_tr, E_p], axis=0).astype(np.float32)
ik_lib = np.concatenate([ik_tr, ik_p])
prec_lib = np.concatenate([prec_tr, prec_p])
o = np.argsort(prec_lib)
E_lib = E_lib[o]; ik_lib = ik_lib[o]; prec_lib = prec_lib[o]
del E_tr, E_p, ik_p, ik_tr, prec_p, prec_tr, o
print('index ready', E_lib.shape, flush=True)

mig = np.load(f"{G}/migration_perquery.npz")
out = {}
for pol in ("POS", "NEG"):
    base_top1 = mig[f"NIST20|{pol}__top1"].astype(bool)
    base_ncor = mig[f"NIST20|{pol}__ncor"].astype(np.int32)
    base_nc = mig[f"NIST20|{pol}__nc"].astype(np.int32)
    n_total = len(base_top1)
    new_top1 = np.zeros(n_total, dtype=bool)
    new_ncor = np.zeros(n_total, dtype=np.int32)
    new_nc = np.zeros(n_total, dtype=np.int32)
    start = 0
    for cell in ("GSE", "AGS", "HGC"):
        z = np.load(f"{G}/emb_{pol}_{cell}.npz", allow_pickle=True)
        E, tgt = z["E"].astype(np.float32), z["tgt"].astype(np.int64)
        assert len(E) == len(tgt)
        for i in range(len(E)):
            q = float(mz[pol][tgt[i]]); w = q * PPM * 1e-6
            lo, hi = np.searchsorted(prec_lib, q - w), np.searchsorted(prec_lib, q + w)
            new_nc[start+i] = hi-lo
            if hi <= lo:
                continue
            idx = np.arange(lo, hi)
            s = E_lib[idx] @ E[i]
            j = idx[int(np.argmax(s))]
            new_top1[start+i] = (ik_lib[j] == truth[pol][tgt[i]])
            new_ncor[start+i] = int(np.count_nonzero(ik_lib[idx] == truth[pol][tgt[i]]))
        start += len(E)
        print(pol, cell, 'done', start, flush=True)
    assert start == n_total, (start, n_total)
    out[f"{pol}__new_top1"] = new_top1
    out[f"{pol}__new_ncor"] = new_ncor
    out[f"{pol}__new_nc"] = new_nc
    # summary
    old_cov = base_ncor > 0
    new_cov = new_ncor > 0
    added_cov = (~old_cov) & new_cov
    lost_cov = old_cov & (~new_cov)  # should be zero or rare
    print('\n', pol, 'n', n_total, 'old_cov', int(old_cov.sum()), 'new_cov', int(new_cov.sum()), 'added', int(added_cov.sum()), 'lost', int(lost_cov.sum()))
    print(' old conditional top1', base_top1[old_cov].mean(), ' new conditional top1', new_top1[new_cov].mean())
    print(' new-covered top1', new_top1[added_cov].mean(), 'n', int(added_cov.sum()))
    print(' old-covered new top1', new_top1[old_cov].mean(), 'old', base_top1[old_cov].mean())
    print(' overall old/new R1', base_top1.mean(), new_top1.mean())
    # gains/losses among old covered
    print(' old covered gains/losses', int((~base_top1[old_cov] & new_top1[old_cov]).sum()), int((base_top1[old_cov] & ~new_top1[old_cov]).sum()))
    # previously covered, no new correct candidates
    noc = old_cov & (new_ncor <= base_ncor)
    print(' old covered no new correct n', int(noc.sum()), 'cond old/new', base_top1[noc].mean(), new_top1[noc].mean())
    print(' added correct candidates in old covered n', int((old_cov & (new_ncor > base_ncor)).sum()))
    print(' newly covered count with top1', base_top1[added_cov].sum(), new_top1[added_cov].sum())
    print(' new_nc mean old vs new', base_nc.mean(), new_nc.mean(), flush=True)

np.savez_compressed(f"{G}/pred_decomp_perquery.npz", **out)
# Save machine-readable summary
summary = {}
for pol in ("POS", "NEG"):
    base_top1 = mig[f"NIST20|{pol}__top1"].astype(bool); base_ncor = mig[f"NIST20|{pol}__ncor"].astype(np.int32)
    base_nc = mig[f"NIST20|{pol}__nc"].astype(np.int32)
    new_top1 = out[f"{pol}__new_top1"]; new_ncor = out[f"{pol}__new_ncor"]
    old_cov = base_ncor > 0; new_cov = new_ncor > 0; added = (~old_cov) & new_cov
    summary[pol] = {
        'n_queries': int(len(base_top1)),
        'old_covered': int(old_cov.sum()), 'new_covered': int(new_cov.sum()),
        'newly_covered': int(added.sum()), 'newly_covered_top1': int(new_top1[added].sum()),
        'old_covered_top1': int(base_top1[old_cov].sum()), 'old_covered_top1_after': int(new_top1[old_cov].sum()),
        'old_covered_n': int(old_cov.sum()),
        'gains_old_covered': int((~base_top1[old_cov] & new_top1[old_cov]).sum()),
        'losses_old_covered': int((base_top1[old_cov] & ~new_top1[old_cov]).sum()),
        'old_conditional_hit': float(base_top1[old_cov].mean()), 'new_conditional_hit_oldcovered': float(new_top1[old_cov].mean()),
        'newly_covered_conditional_hit': float(new_top1[added].mean()),
        'overall_old_R1': float(base_top1.mean()), 'overall_new_R1': float(new_top1.mean()),
        'mean_candidates_old': float(base_nc.mean()),
        'mean_candidates_new': float(out[f"{pol}__new_nc"].mean()),
    }
open(f"{G}/pred_decomp_summary.json", "w").write(json.dumps(summary, indent=1))
print('DONE')
