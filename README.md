# FiST — Coverage sets the ceiling, discrimination decides the hit

Code accompanying the manuscript

> **Coverage sets the ceiling, discrimination decides the hit: a shifting bottleneck in tandem mass spectrometry identification**

FiST is a 6-layer Transformer spectral encoder with mass-difference-biased self-attention, global condition embeddings and cross-attention pooling. The working code uses the internal name **PiST / PiST v2** for the same model (it appears in the class names and checkpoint filenames); **FiST** is the name used in the manuscript.

## Repository layout

| Path | Contents |
|---|---|
| `core/` | Core model, training, evaluation, Adapter calibration, embedding extraction, FAISS indexing and retrieval code. |
| `core/data_preprocess/` | NIST20 preprocessing, Murcko-scaffold split and data validation. |
| `analysis/` | Analysis scripts for the final manuscript: bottleneck-migration statistics, coverage/ladder analyses, MoNA and multi-source evaluation, other cancer types, CE sensitivity and quantitative latent-space checks. |
| `docs/CORE_README_legacy.md` | The original detailed README of the core code base (Chinese). It documents every core module and gives additional commands. |
| `docs/ANALYSIS_INDEX.md` | One-line description of each script in `analysis/`. |
| `requirements.txt` | Exact package snapshot of the Python environment used for the experiments. |
| `requirements_core.txt` | The original dependency suggestions with comments. |

## Environment used

Python 3.10.22, PyTorch 2.5.1+cu121 (CUDA 12.1), NumPy 2.2.6, pandas 2.3.3, scikit-learn 1.7.2, h5py 3.16.0, RDKit 2023.09.4 and FAISS-CPU 1.15.1. Training was performed on a single NVIDIA RTX 3090 GPU.

```bash
python -m venv .venv
# activate the environment for your shell, then:
pip install -r requirements.txt
```

The full snapshot contains extra packages from the working environment; `requirements_core.txt` lists the packages needed by the core pipeline more concisely.

## Data and paths

The original data are **not** included in this repository. In particular, NIST 20 is commercially licensed and cannot be redistributed; GNPS, MassBank, MoNA, HMDB and PubChem are public resources listed in the manuscript's Data availability statement. Expected inputs for the core pipeline are `nist20_processed.hdf5`, `labels_with_split.tsv`, `hmdb_processed.hdf5`, `hmdb_labels.tsv` and a trained `best.pt`; the legacy README explains their provenance.

### Configure paths (no source edits needed)

All Python entry points import `fist_paths.py` and resolve file locations from environment variables. The original absolute workstation prefixes have been removed from the code. Set the roots for your local copies:

```bash
export FIST_DATA_ROOT=/path/to/fist_data          # optional parent for all four roots
export FIST_REPRO_ROOT=$FIST_DATA_ROOT/repro      # bench/, data/, weights/, 03_Code/
export FIST_ZXF_ROOT=$FIST_DATA_ROOT/zxf          # realms_test/, NIST20_MSMS_Retrieval_Repro/
export FIST_IHD_ROOT=$FIST_DATA_ROOT/ihdu
export FIST_LEGACY_ROOT=$FIST_DATA_ROOT/zhangxiaofeng
```

PowerShell example: `$env:FIST_ZXF_ROOT='D:\fist_data\zxf'`. If unset, roots default to `external_data/{repro,zxf,ihdu,zhangxiaofeng}` under the repository root. `fist_paths.py` is bundled in `core/`, `analysis/` and `core/data_preprocess/`. The precomputed weights and index artifacts are linked in the **Releases** section of this repository (see `docs/REPRODUCIBILITY.md`).

## Quick start (core pipeline)

From `core/`:

```bash
# Train FiST (training calls the checkpoint "pist_v2")
python train.py \
  --hdf5 data/nist20_processed.hdf5 \
  --labels data/labels_with_split.tsv \
  --output-dir experiments/pist_v2 \
  --epochs 100 --batch-size 256

# Evaluate the main model
python evaluate.py \
  --checkpoint experiments/pist_v2/best.pt \
  --hdf5 data/nist20_processed.hdf5 \
  --labels data/labels_with_split.tsv \
  --output-dir experiments/pist_v2/eval \
  --split test --save-embeddings --visualize

# Retrieval benchmark and ablations
python run_exp_a.py --checkpoint experiments/pist_v2/best.pt \
  --hdf5 data/nist20_processed.hdf5 --labels data/labels_with_split.tsv \
  --output-dir experiments/exp_a --methods pist,binned_cosine,modified_cosine,spec2vec,ms2deepscore --tolerance-ppm 10

python run_exp_b.py all --hdf5 data/nist20_processed.hdf5 \
  --labels data/labels_with_split.tsv --output-dir experiments/exp_b \
  --full-checkpoint experiments/pist_v2/best.pt --epochs 100 --batch-size 256
```

Adapter calibration, multi-source index construction, and retrieval evaluation (`cache_embeddings.py`, `train_adapter.py`, `eval_adapter.py`, `build_multi_index.py`, `run_rag_e2.py`) are documented in `docs/CORE_README_legacy.md`.

## Analysis scripts for the manuscript

`analysis/` contains the scripts actually used for the quantitative claims in the final manuscript. The main entry points are:

| Analysis | Scripts |
|---|---|
| Query-level coverage, conditional hit rate and candidate crowding | `analysis/migration_stats.py`, `analysis/defense_batch1.py`, `analysis/coverage_three3.py` |
| FiST vs Modified Cosine and 2×2 attribution | `analysis/E2_attribution_2x2.py`, `analysis/E1_modcos_merged.py` |
| Library-expansion performance | `analysis/gastric_eval.py`, `analysis/gastric_gnps_layer.py`, `analysis/gastric_gnps_pred.py`, `analysis/taskA_mb3.py` |
| MoNA expansion | `analysis/parse_mona.py`, `analysis/encode_mona.py`, `analysis/mona_cov.py`, `analysis/eval_with_mona.py` |
| Predicted-layer effect | `analysis/gnps_hmdb_only.py`, `analysis/nist_hmdb.py` (legacy documentation) |
| Other cancer types | `analysis/bladder_eval.py`, `analysis/ovar_bladder_eval.py`, `analysis/ovarian_AC.py` |
| Collision-energy sensitivity | `analysis/taskB_ce_sweep.py` |
| Latent-space quantification | `analysis/reproduce_s5_s6.py`, `analysis/eval_s5_s6_quality.py` |
| Domain gap and calibration | `analysis/recompute_gap.py`, `analysis/mmd_5k.py`, `analysis/calib_5k.py`, `analysis/train_eval_full.py` |

The scripts are research code: they load cached arrays produced by earlier steps and write JSON/NPZ outputs that are then used by downstream scripts. Paths are resolved through `fist_paths.py` and environment variables rather than edited in source. `docs/ANALYSIS_INDEX.md` gives a one-line purpose for every included script.

### New core-evidence analyses (December 2026)

The controlled candidate-crowding titration, compound-cluster bootstrap, MoNA rescue/crowding decomposition, nested-CV PubChem re-ranking, and instrument/CE stratification scripts are included in `analysis/` and listed at the end of `docs/ANALYSIS_INDEX.md`. They read the same cached FiST embeddings and spectrum tables described above; key intermediates are `migration_perquery.npz`, `mona_mechanism_official_top1.npz`, `E_q_test.npy`, `meta_a.parquet`, `train_real_emb.npy`, `gnps_emb.npz` and `massbank_emb3.npz`. The scripts resolve their roots through `fist_paths.py`; see `docs/REPRODUCIBILITY.md` for the expected inputs, outputs and data layout. Output JSON/NPZ files carry the numerical results reported in the revised manuscript.

## Notes

- Figure schematics (encoder architecture, sampler, workflows) were prepared separately and are not generated by this code.
- The code base was not refactored between the internal `PiST` naming and the manuscript `FiST` naming; both names refer to the same model.
- Please contact the corresponding author for derived data, trained weights and any script not listed here.
