# Reproducibility notes

## What is where

- **Code**: this repository (`core/` and `analysis/`).
- **Model weights and the unified vector index**: GitHub Release **`v1.0.0-artifacts`**  
  https://github.com/xudchenglll/FiST-spectral-retrieval/releases/tag/v1.0.0-artifacts
- **Public database originals**: not redistributed here. NIST20 is commercially licensed; GNPS, MassBank, MoNA, HMDB and PubChem follow their own terms. See the manuscript's Data availability statement.
- **Source data for the main tables/figures**: the derived analysis outputs are in the manuscript record (`补充实验_表格版.md`) and can be regenerated with the scripts below.

## Artifacts in Release `v1.0.0-artifacts`

| Asset | Contents | Size |
|---|---|---:|
| `pist_v2_best.pt` | FiST encoder checkpoint (`pist_v2` is the internal code name of FiST) | 278.5 MiB |
| `adapter_full_fixed.pt` | Final bottleneck residual Adapter | 333 KiB |
| `unified_index.faiss.part00`, `.part01` | Split flat FAISS inner-product index, 1,565,135 × 512 vectors | 1.50 + 1.49 GiB |
| `metadata.pkl` | Row-aligned metadata list for the unified index | 321 MiB |
| `precursor_mz_index.npy`, `build_info.json`, `training_config.json` | Original index lookup, build manifest and sanitized training config | small |
| `reassemble_index.py`, `reconstruct_embeddings.py`, `SHA256SUMS.txt` | Reassembly/verification helpers and checksums | small |

`unified_index.faiss` contains NIST20 training spectra plus ICEBERG-predicted HMDB spectra. The original `embeddings.npy` is redundant with the vectors stored inside FAISS; `reconstruct_embeddings.py` regenerates it. **NIST20-derived artifacts are subject to the NIST20 licence**; downloaders must hold a valid licence and must not redistribute them if their licence does not allow it.

## Setting paths (no absolute paths in code)

All scripts resolve paths from `fist_paths.py` (bundled in the repository root, `core/`, `analysis/` and `core/data_preprocess/`). Set these environment variables to your local data roots:

| Variable | Intended location |
|---|---|
| `FIST_DATA_ROOT` | optional base for all four roots (default: `<repo>/external_data`) |
| `FIST_REPRO_ROOT` | original WSL `repro` folder: `bench/`, `data/`, `weights/`, `03_Code/` |
| `FIST_ZXF_ROOT` | exported data root: `realms_test/`, `NIST20_MSMS_Retrieval_Repro/` |
| `FIST_IHD_ROOT` | optional IHD data root |
| `FIST_LEGACY_ROOT` | optional legacy spectral_encoder data root |

Example for the original workstation layout (Linux/WSL):

```bash
export FIST_REPRO_ROOT=/home/youruser/repro
export FIST_ZXF_ROOT=/data/yourdata/zxf
export FIST_IHD_ROOT=/data/yourdata/ihdu
export FIST_LEGACY_ROOT=/your/legacy/SpectralVec
```

If unset, the roots default to `external_data/repro`, `external_data/zxf`, `external_data/ihdu` and `external_data/zhangxiaofeng` under the repository root. Place the release artifacts at `$FIST_REPRO_ROOT/weights/pist_v2_best.pt`, `$FIST_REPRO_ROOT/bench/adapter_full_fixed.pt`, and the reassembled index under `$FIST_ZXF_ROOT/NIST20_MSMS_Retrieval_Repro/05_Predicted_Spectra_and_Index/Unified_Vector_Index/`.

## Environment

Python 3.10.22, PyTorch 2.5.1+cu121 (CUDA 12.1), NumPy 2.2.6, pandas 2.3.3, scikit-learn 1.7.2, h5py 3.16.0, RDKit 2023.09.4, FAISS-CPU 1.15.1; see `requirements.txt` for the full snapshot.

## Core-evidence analysis order

1. **Candidate coverage / hit-rate decomposition** — `analysis/migration_stats.py` (needs FiST embeddings from cached data).
2. **MoNA mechanism (rescue vs crowding)** — `analysis/mona_mechanism_counts.py`, `analysis/mona_mechanism_official_top1.py`.
3. **Controlled candidate crowding** — `analysis/gastric_crowding_relative.py` (all covered queries, distractor fractions), `analysis/gastric_crowding_subsampling.py` (absolute D in a high-crowd cohort), `analysis/gastric_baseline_crowding.py` (FiST vs Modified Cosine), `analysis/gastric_structural_distractors_fist.py` + `analysis/build_library_fp.py` (ECFP4 Tanimoto distractors).
4. **Cluster bootstrap** — `analysis/gastric_cluster_bootstrap.py` (compound clusters across cell lines), `analysis/gastric_cluster_bootstrap_cellstrat.py` (cell-line-stratified sensitivity).
5. **PubChem re-ranking leak fix** — `analysis/rerank_v2_nestedcv.py` (compound-grouped 5-fold tuning), `analysis/rerank_v2_tanimoto_oof.py`.
6. **Instrument/CE/source stratification** — `analysis/nist20_instrument_ce_analysis.py`, `analysis/ce_source_metadata_summary.py`.
7. **Predicted-layer rescue/crowding decomposition** — `analysis/gastric_pred_decomp.py` (per-query NIST20-only vs NIST20+calibrated-HMDB-predicted comparisons; outputs `pred_decomp_perquery.npz` and `pred_decomp_summary.json`).

Each script reads cached arrays produced by the preceding preprocessing/model stages described in `docs/CORE_README_legacy.md`; key inputs include `train_real_emb.npy`, `train_real_ik.npy`, `meta_a.parquet`, `E_q_test.npy`, `E_q_meta.npz`, `scan_pred.npy`, `migration_perquery.npz`, `mona_mechanism_official_top1.npz`, `gnps_emb.npz`, `massbank_emb3.npz` and the gastric `emb_*.npz` files. The scripts write JSON/NPZ outputs; all outputs quoted in the manuscript are in `补充实验_表格版.md` with file names and script names.

## Caveats

- Some legacy analysis scripts depend on cached intermediates; they are not yet a one-button pipeline.
- Weight and index artifacts are large; download them selectively.
- The NIST20 test-set R@1 reported in Table 1 (91.31%) and the direct recomputation from the cached `E_q_test.npy` (92.68%) still need reconciliation; the raw source of that old number is not included in this repository.
