import fist_paths as _fp
"""瓶颈迁移分析 1：查询级覆盖 + 兑现率 + 候选密度（干扰）曲线。

只用已有的 FiST 嵌入与库 embedding，不训练任何模型。
输出: ${FIST_ZXF_ROOT}/realms_test/gastric/migration_stats.json, migration_perquery.npz
"""
import json
import pickle
import time

import numpy as np
import pandas as pd

B = _fp.REPRO_ROOT + '/bench'
MB = _fp.ZXF_ROOT + '/realms_test/massbank'
GL = _fp.ZXF_ROOT + '/realms_test/gnps_lib'
G = _fp.ZXF_ROOT + '/realms_test/gastric'
PPM = 10.0

t0 = time.time()

# ---------- 库 ----------
meta_a = pd.read_parquet(f"{B}/meta_a.parquet")
E1 = np.load(f"{B}/train_real_emb.npy").astype(np.float32)
ik1 = np.load(f"{B}/train_real_ik.npy", allow_pickle=True).astype(str)
p1 = meta_a.precursor_mz.values.astype(np.float64)

zg = np.load(f"{GL}/gnps_emb.npz", allow_pickle=True)
E2, ik2, p2 = zg["E"].astype(np.float32), zg["keys"].astype(str), zg["prec"].astype(np.float64)

zm = np.load(f"{MB}/massbank_emb3.npz", allow_pickle=True)
E3, ik3, p3 = zm["E"].astype(np.float32), zm["keys"].astype(str), zm["prec"].astype(np.float64)

SRC = []
for E, ik, pr in ((E1, ik1, p1), (E2, ik2, p2), (E3, ik3, p3)):
    o = np.argsort(pr, kind="stable")
    SRC.append((E[o], ik[o], pr[o]))
print("sources loaded", [len(s[1]) for s in SRC], f"{time.time()-t0:.0f}s", flush=True)

CFG = {"NIST20": [0], "NIST20+GNPS": [0, 1], "NIST20+GNPS+MB": [0, 1, 2]}

# ---------- 查询 ----------
parsed = pickle.load(open(f"{G}/gastric_parsed.pkl", "rb"))
cache = json.load(open(f"{G}/panel_structure_cache.json"))
mz_by_pol = {"POS": np.array(parsed["mz_pos"]), "NEG": np.array(parsed["mz_neg"])}
names_by_pol = {"POS": parsed["n_pos"], "NEG": parsed["n_neg"]}
truth_by_pol = {}
for pol in ("POS", "NEG"):
    arr = []
    for n in names_by_pol[pol]:
        c = cache.get(n, {})
        arr.append((c.get("ik") or "")[:14])
    truth_by_pol[pol] = np.array(arr)

CELLS = ("GSE", "AGS", "HGC")
bins = np.array([1, 2, 3, 6, 11, 21, 51, 101, 201, 10**9])
bin_labels = ["1", "2", "3-5", "6-10", "11-20", "21-50", "51-100", "101-200", ">200"]

summary = {}
perquery = {}

for cfg_name, cfg_src in CFG.items():
    for pol in ("POS", "NEG"):
        key = f"{cfg_name}|{pol}"
        all_nc, all_ht, all_top1, all_ntruth = [], [], [], []
        for cell in CELLS:
            d = np.load(f"{G}/emb_{pol}_{cell}.npz", allow_pickle=True)
            E_q = d["E"].astype(np.float32)
            tgt = d["tgt"]
            q_mz = mz_by_pol[pol][tgt]
            truth_q = truth_by_pol[pol][tgt]

            nc = np.zeros(len(E_q), dtype=np.int32)
            ncor = np.zeros(len(E_q), dtype=np.int16)
            top1 = np.zeros(len(E_q), dtype=bool)
            for i in range(len(E_q)):
                q = float(q_mz[i])
                w = q * PPM * 1e-6
                sims_parts, ik_parts = [], []
                for si in cfg_src:
                    Es, iks, ps = SRC[si]
                    lo, hi = np.searchsorted(ps, q - w), np.searchsorted(ps, q + w)
                    if hi <= lo:
                        continue
                    sims_parts.append(Es[lo:hi] @ E_q[i])
                    ik_parts.append(iks[lo:hi])
                if not sims_parts:
                    continue
                s = np.concatenate(sims_parts)
                k = np.concatenate(ik_parts)
                nc[i] = len(s)
                eq = (k == truth_q[i])
                ncor[i] = int(eq.sum())
                top1[i] = bool(k[int(np.argmax(s))] == truth_q[i]) if truth_q[i] else False
            all_nc.append(nc)
            all_ht.append(ncor > 0)
            all_top1.append(top1)
            all_ntruth.append(ncor)
            print(key, cell, "n", len(E_q), "covq %.1f%%" % (100 * (ncor > 0).mean()),
                  "R1 %.2f%%" % (100 * top1.mean()), f"{time.time()-t0:.0f}s", flush=True)

        nc = np.concatenate(all_nc).astype(np.int32)
        ncor = np.concatenate(all_ntruth).astype(np.int16)
        ht = np.concatenate(all_ht)
        top1 = np.concatenate(all_top1)
        n = len(nc)
        covered = ht
        # bins
        b = {}
        bi = np.digitize(nc, bins, right=True) - 1
        for j, lab in enumerate(bin_labels):
            m = (bi == j) & covered
            m_all = (bi == j)
            if m_all.sum() == 0:
                continue
            b[lab] = {
                "n_queries": int(m_all.sum()),
                "n_covered": int(m.sum()),
                "cond_acc": float(top1[m].mean()) if m.sum() else None,
                "mean_nc": float(nc[m_all].mean()),
            }
        summary[key] = {
            "n_queries": int(n),
            "query_coverage": float(covered.mean()),
            "n_covered": int(covered.sum()),
            "R1": float(top1.mean()),
            "conditional_R1": float(top1[covered].mean()),
            "mean_nc": float(nc.mean()),
            "median_nc": float(np.median(nc)),
            "mean_nc_covered": float(nc[covered].mean()),
            "mean_distractor_covered": float((nc[covered] - ncor[covered]).mean()),
            "ncorrect_mean_covered": float(ncor[covered].mean()),
            "bins": b,
        }
        perquery[key] = {"nc": nc, "ncor": ncor, "top1": top1}
        print("SUMMARY", key, json.dumps(summary[key], ensure_ascii=False)[:500], flush=True)

json.dump(summary, open(f"{G}/migration_stats.json", "w"), indent=1, ensure_ascii=False)
np.savez_compressed(f"{G}/migration_perquery.npz",
                    **{f"{k}__{f}": v[f] for k, v in perquery.items() for f in ("nc", "ncor", "top1")})
print("DONE", f"{time.time()-t0:.0f}s", flush=True)
