# Spectral Encoder v3 / PiST-RAG

本项目实现了一个用于 MS/MS 谱图表征与检索的 PiST v2 编码器，以及基于 FAISS 的 PiST-RAG 检索实验流程。核心目标是把真实谱图和预测谱图编码到统一向量空间中，用于同化合物检索、同分异构体区分、预测谱图库扩展、Adapter 域对齐和 PubChem reranking 分析。

当前目录已经包含预处理后的 NIST20/HMDB 数据、训练好的 PiST checkpoint、缓存 embedding、E2 多源索引和若干实验结果，因此可以直接运行大部分评估脚本。

## 目录结构

```text
spectral_encoder_v3/
├── data/                  # 已处理数据、标签和划分文件
├── data_preprocess/       # 原始 NIST20 数据预处理、划分、验证与统计脚本
├── experiments/           # 训练 checkpoint、评估结果、论文实验输出
├── outputs/cache/         # 已缓存的真实/预测谱图 embedding
├── outputs/indices_e2/    # E2 实验使用的 A-E 多源 FAISS 索引
├── rag/                   # 早期统一 RAG 索引与 RAG 实验输出
├── PubChem_index/         # PubChem 离线索引 pickle 文件
├── spec2vec/              # Spec2Vec baseline 模型文件
├── ms2deepscore/          # MS2DeepScore baseline 模型文件
└── figures/               # 额外绘图脚本与图像
```

## 环境依赖

建议使用 conda 或 virtualenv，并安装与当前 CUDA/PyTorch 版本匹配的包。

```bash
cd /data/zhangxiaofeng/SpectralVec/spectral_encoder_v3

# 示例：按机器环境选择合适的 PyTorch/CUDA 版本
pip install numpy pandas h5py tqdm scikit-learn matplotlib tensorboard
pip install rdkit faiss-cpu

# 可选依赖：运行对应 baseline/可视化/预处理时才需要
pip install umap-learn matchms spec2vec gensim pathos multiprocess
```

如果使用 GPU 版 FAISS，可将 `faiss-cpu` 替换为 `faiss-gpu`。项目中的训练和检索脚本会自动使用 CUDA；部分 RAG 脚本默认设备为 `cuda:1`，如果机器只有一张卡，请显式传入 `--device cuda` 或 `--device cpu`。

## 关键数据与产物

```text
data/nist20_processed.hdf5       # NIST20 真实谱图预处理结果
data/labels.tsv                  # NIST20 标签
data/labels_with_split.tsv       # 带 train/val/test scaffold split 的标签
data/hmdb_processed.hdf5         # HMDB/ICEBERG 预测谱图处理结果
data/hmdb_labels.tsv             # HMDB 标签
data/e3_unknown_queries.json     # E3 open-set 查询配置

experiments/pist_v2/best.pt      # 主 PiST v2 模型 checkpoint
outputs/cache/*.npy              # 已提取的 512D embedding
outputs/cache/*_meta.json        # embedding 元数据
outputs/indices_e2/*_index.faiss # E2 A-E 配置索引
outputs/indices_e2/*_meta.json   # E2 A-E 配置索引元数据
PubChem_index/*.pkl              # PubChem 离线检索索引
```

## 快速运行

### 1. 训练 PiST v2

如果需要重新训练主模型：

```bash
python train.py \
  --hdf5 data/nist20_processed.hdf5 \
  --labels data/labels_with_split.tsv \
  --output-dir experiments/pist_v2 \
  --epochs 100 \
  --batch-size 256 \
  --num-workers 8
```

输出包括 `best.pt`、`final.pt`、中间 epoch checkpoint、`train.log` 和 TensorBoard 日志。

### 2. 评估主模型

```bash
python evaluate.py \
  --checkpoint experiments/pist_v2/best.pt \
  --hdf5 data/nist20_processed.hdf5 \
  --labels data/labels_with_split.tsv \
  --output-dir experiments/pist_v2/eval \
  --split test \
  --save-embeddings \
  --visualize
```

主要输出：`metrics.json`、`embeddings.npy`、`embedding_metadata.csv` 和若干可视化图。

### 3. 运行主检索对比实验 Exp-A / Ch5 E1

```bash
python run_exp_a.py \
  --checkpoint experiments/pist_v2/best.pt \
  --hdf5 data/nist20_processed.hdf5 \
  --labels data/labels_with_split.tsv \
  --output-dir experiments/exp_a \
  --methods pist,binned_cosine,modified_cosine,spec2vec,ms2deepscore \
  --tolerance-ppm 10
```

如果缺少某些 baseline 依赖，脚本会跳过或提示安装对应包。只跑 PiST 时可传 `--methods pist`。

### 4. 运行消融实验 Exp-B

一键训练并评估 A1/A2/A4 消融变体：

```bash
python run_exp_b.py all \
  --hdf5 data/nist20_processed.hdf5 \
  --labels data/labels_with_split.tsv \
  --output-dir experiments/exp_b \
  --full-checkpoint experiments/pist_v2/best.pt \
  --epochs 100 \
  --batch-size 256
```

也可以只训练或只评估：

```bash
python run_exp_b.py train --hdf5 data/nist20_processed.hdf5 --labels data/labels_with_split.tsv
python run_exp_b.py eval  --hdf5 data/nist20_processed.hdf5 --labels data/labels_with_split.tsv --full-checkpoint experiments/pist_v2/best.pt
```

### 5. 运行表征质量分析 Exp-C

```bash
python run_exp_c.py \
  --hdf5 data/nist20_processed.hdf5 \
  --labels data/labels_with_split.tsv \
  --full-checkpoint experiments/pist_v2/best.pt \
  --ablation-dir experiments/exp_b \
  --output-dir experiments/exp_c
```

只评估 Full 模型：

```bash
python run_exp_c.py \
  --hdf5 data/nist20_processed.hdf5 \
  --labels data/labels_with_split.tsv \
  --full-checkpoint experiments/pist_v2/best.pt \
  --output-dir experiments/exp_c \
  --variants Full
```

### 6. 运行潜空间可视化 Exp-D

```bash
python run_exp_d.py \
  --checkpoint experiments/pist_v2/best.pt \
  --hdf5 data/nist20_processed.hdf5 \
  --labels data/labels_with_split.tsv \
  --output-dir experiments/exp_d
```

如果已经有缓存 embedding：

```bash
python run_exp_d.py \
  --embeddings-npz experiments/exp_d/embeddings_full.npz \
  --output-dir experiments/exp_d
```

## RAG 与预测谱图库流程

### 1. 提取真实谱图 embedding

```bash
python encode_predicted_spectra.py \
  --mode nist20 \
  --model-path experiments/pist_v2/best.pt \
  --input-hdf5 data/nist20_processed.hdf5 \
  --labels data/labels_with_split.tsv \
  --split train \
  --output-prefix outputs/cache/nist20_train \
  --batch-size 256 \
  --device cuda
```

### 2. 提取预测谱图 embedding

ICEBERG/HMDB/NIST 预测谱图可使用 `mode=iceberg`。如果要应用 Adapter，传入 `--adapter-path`。

```bash
python encode_predicted_spectra.py \
  --mode iceberg \
  --model-path experiments/pist_v2/best.pt \
  --adapter-path experiments/ch4_domain_gap/models/best_adapter_bottleneck.pt \
  --input-hdf5 data/hmdb_processed.hdf5 \
  --label-files data/hmdb_labels.tsv \
  --mz-lookup-hdf5 data/nist20_processed.hdf5 \
  --output-prefix outputs/cache/hmdb_pred_adapter \
  --batch-size 256 \
  --device cuda
```

### 3. 构建 E2 多源索引

当前目录已存在 `outputs/indices_e2/`。如需重建：

```bash
python build_multi_index.py \
  --nist-real-prefix outputs/cache/nist20_train \
  --nist-pred-raw-prefix outputs/cache/nist_pred_raw \
  --nist-pred-adapter-prefix outputs/cache/nist_pred_adapter \
  --hmdb-pred-adapter-prefix outputs/cache/hmdb_pred_adapter_adapted \
  --output-dir outputs/indices_e2 \
  --config all \
  --exclude-labels data/labels_with_split.tsv \
  --exclude-split test \
  --smart-filter \
  --nist-real-meta outputs/cache/nist20_train_meta.json
```

索引配置含义：

```text
A: NIST20 Real only
B: NIST20 Real + NIST20 Predicted, no Adapter
C: NIST20 Real + NIST20 Predicted, with Adapter
D: NIST20 Real + HMDB Predicted, with Adapter
E: NIST20 Real + NIST20 Predicted + HMDB Predicted, with Adapter
```

注意：请以 `build_multi_index.py` 当前源码为准检查 B/C 的输入 prefix 映射；文件顶部注释描述的是实验意图。

### 4. 运行 E2：预测谱图库增益与 Adapter 消融

```bash
python run_rag_e2.py \
  --hdf5 data/nist20_processed.hdf5 \
  --labels data/labels_with_split.tsv \
  --checkpoint experiments/pist_v2/best.pt \
  --index-dir outputs/indices_e2 \
  --output-dir experiments/ch5_e2 \
  --configs A,B,C,D,E \
  --ppm 10 \
  --device cuda
```

输出：`experiments/ch5_e2/e2_results.json` 和 `e2_table.tex`。

### 5. 准备 E3 unknown queries

```bash
python prepare_unknown_queries.py \
  --nist-hdf5 data/nist20_processed.hdf5 \
  --nist-labels data/labels_with_split.tsv \
  --hmdb-hdf5 data/hmdb_processed.hdf5 \
  --output data/e3_unknown_queries.json
```

### 6. 构建或使用 PubChem 离线索引

当前目录已存在 `PubChem_index/*.pkl`。如需从 PubChem 原始 txt 重新构建：

```bash
python build_pubchem_index.py \
  --pubchem-dir /path/to/PubChem \
  --output-dir PubChem_index
```

原始目录需要包含 `CID-InChI-Key.txt`、`CID-Mass.txt` 和 `CID-SMILES.txt`。

### 7. 运行 E3：Open-set + PubChem reranking

```bash
python run_rag_e3.py \
  --hdf5 data/nist20_processed.hdf5 \
  --labels data/labels_with_split.tsv \
  --checkpoint experiments/pist_v2/best.pt \
  --index-dir outputs/indices_e2 \
  --index-config E \
  --unknown-queries data/e3_unknown_queries.json \
  --pubchem-index-dir PubChem_index \
  --output-dir experiments/ch5_e3 \
  --ppm 10 \
  --device cuda
```

加 `--grid-search` 可搜索 reranking 权重；用 `--sub-experiments 1,2,3` 控制子实验。

## 从原始 NIST20 数据重新生成

如果需要从 SDF 重新开始：

```bash
python data_preprocess/preprocess_nist20.py \
  --input-file /path/to/hr_msms_nist.SDF \
  --output-dir data \
  --workers 32
```

生成 `data/nist20_processed.hdf5` 和 `data/labels.tsv`。

然后做 scaffold split：

```bash
python data_preprocess/split_dataset.py \
  --labels-file data/labels.tsv \
  --output-dir data \
  --train-ratio 0.8 \
  --val-ratio 0.1 \
  --test-ratio 0.1
```

验证数据：

```bash
python data_preprocess/validate_data.py \
  --hdf5-file data/nist20_processed.hdf5 \
  --labels-file data/labels.tsv
```

## Adapter 域对齐流程

### 1. 缓存真实/预测谱图配对 embedding

```bash
python cache_embeddings.py \
  --pist-checkpoint experiments/pist_v2/best.pt \
  --real-jsonl /path/to/cleaned_filtered.jsonl \
  --split-indices /path/to/data_split_indices_threshold3.json \
  --predicted-hdf5 /path/to/preds_train.hdf5 /path/to/preds_val.hdf5 /path/to/preds_test.hdf5 \
  --output-dir experiments/ch4_domain_gap/cache \
  --batch-size 256
```

### 2. 训练 Adapter

```bash
python train_adapter.py \
  --cache experiments/ch4_domain_gap/cache/paired_embeddings.npz \
  --adapter-type bottleneck \
  --output-dir experiments/ch4_domain_gap/models \
  --epochs 100
```

### 3. 评估 Adapter

```bash
python eval_adapter.py \
  --cache experiments/ch4_domain_gap/cache/paired_embeddings.npz \
  --adapter-checkpoint experiments/ch4_domain_gap/models/best_adapter_bottleneck.pt \
  --output-dir experiments/ch4_domain_gap/results
```

### 4. 分析真实/预测谱图 domain gap

```bash
python run_ch4_domain_gap.py \
  --real-jsonl /path/to/cleaned_filtered.jsonl \
  --split-indices /path/to/data_split_indices_threshold3.json \
  --predicted-hdf5 /path/to/preds_train.hdf5 /path/to/preds_val.hdf5 /path/to/preds_test.hdf5 \
  --pist-checkpoint experiments/pist_v2/best.pt \
  --output-dir experiments/ch4_domain_gap
```

## 文件作用

### 核心模型与训练

| 文件 | 作用 |
| --- | --- |
| `config.py` | PiST v2 的数据、模型、训练超参数配置，以及加合物/仪器/中性丢失常量。 |
| `models.py` | PiST v2 模型结构：m/z 与 neutral loss 正弦编码、peak embedding、condition embedding、Transformer、mass difference bias、pooling 与 fingerprint head。 |
| `loss.py` | SupCon + fingerprint 联合损失、动态 fingerprint 权重、contrastive/fingerprint 指标。 |
| `pist_dataset.py` | 训练/评估数据集，读取 HDF5，生成 Morgan fingerprint，实现同分异构体感知 batch sampler 和 collate 函数。 |
| `train.py` | 主模型训练入口，负责 dataloader、优化器、warmup-cosine 调度、AMP、checkpoint 和 TensorBoard。 |
| `evaluate.py` | 主模型评估入口，提取 embedding，计算 Recall@K/MRR、同分异构体区分、CE 不变性和可视化。 |
| `data_utils.py` | 谱图清洗、结构标准化、加合物/仪器规范化、分子式/质量/scaffold 等基础化学工具。 |

### 数据预处理

| 文件 | 作用 |
| --- | --- |
| `data_preprocess/preprocess_nist20.py` | 从 NIST20 SDF 读取原始 MS/MS 谱图，完成样本过滤、结构标准化、CE 拆分、物理特征计算，输出 HDF5 和 labels。 |
| `data_preprocess/split_dataset.py` | 基于 Murcko scaffold 生成 train/val/test 划分，防止 scaffold 泄露。 |
| `data_preprocess/validate_data.py` | 验证 HDF5 结构、标签统计、同分异构体分布等。 |
| `data_preprocess/data_utils.py` | 供预处理脚本使用的化学和谱图处理工具，与根目录 `data_utils.py` 功能相近。 |
| `data_preprocess/dataset.py` | 早期/独立的数据集读取与 batch 测试脚本。 |
| `data_preprocess/dataset_statistics.py` | 数据集统计分析脚本。 |
| `data_preprocess/dataset_figures.py` | 生成数据集概览图和论文图。 |

### 实验脚本

| 文件 | 作用 |
| --- | --- |
| `run_exp_a.py` | Exp-A/Ch5 E1：PiST 与 binned cosine、modified cosine、Spec2Vec、MS2DeepScore 等 baseline 的检索性能对比。 |
| `run_exp_b.py` | Exp-B：训练和评估消融变体 A1/A2/A4。 |
| `run_exp_c.py` | Exp-C：对 Full 与消融模型计算 alignment、uniformity、同分异构体区分和 CE 不变性。 |
| `run_exp_d.py` | Exp-D：潜空间 PCA/UMAP 可视化、CE 不变性可视化、异构体可视化和雷达图。 |
| `run_ch4_domain_gap.py` | 第四章 domain gap 分析：比较真实谱图与 ICEBERG 预测谱图 embedding 分布。 |
| `verify_issues.py` | 检查 E1/E2/E3 实验中的数据泄漏、元数据一致性、PubChem 索引等问题。 |

### Adapter 与预测谱图处理

| 文件 | 作用 |
| --- | --- |
| `cache_embeddings.py` | 用冻结 PiST 编码器离线提取真实/预测谱图 embedding，并按 SMILES 配对保存为 Adapter 训练缓存。 |
| `train_adapter.py` | 训练 Linear/MLP/Bottleneck Adapter，把预测谱图 embedding 映射到真实谱图空间。 |
| `eval_adapter.py` | 评估 Adapter 前后 embedding 分布、余弦相似度、PCA 可视化等。 |
| `preprocess_hmdb_preds.py` | 将 HMDB 或 NIST20 的 ICEBERG 预测谱图整理成 PiST 可读的 HDF5/labels 格式。 |
| `merge_nist20_preds.py` | 合并多个 NIST20 预测谱图 HDF5 文件。 |
| `encode_predicted_spectra.py` | 对 NIST20 真实谱图或 ICEBERG 预测谱图提取 PiST embedding，可选加载 Adapter。 |

### RAG / FAISS / PubChem

| 文件 | 作用 |
| --- | --- |
| `build_index.py` | 构建单个统一 FAISS 检索索引，支持多个数据源、flat/ivf 索引和 precursor m/z 辅助数组。 |
| `build_multi_index.py` | 构建 E2 实验 A-E 多源 FAISS 索引，支持预测谱图泄漏过滤和 smart filter。 |
| `build_pubchem_index.py` | 从 PubChem 原始 txt 文件构建 CID/InChIKey/质量/SMILES 离线 pickle 索引。 |
| `rag_retrieval.py` | PiST-RAG 端到端检索类：加载模型、FAISS 索引、元数据，编码查询并返回 Top-K。 |
| `rag_utils.py` | 第五章 RAG 实验公共工具：Tanimoto、scaffold、PubChem 查找、FAISS 加载、m/z 预过滤、评估指标。 |
| `rag_experiments.py` | 早期 PiST-RAG 对比实验入口，支持多个 RAG 子实验。 |
| `prepare_unknown_queries.py` | 为 E3 open-set 实验准备 unknown compound 查询 JSON。 |
| `run_rag_e2.py` | E2：评估 A-E 多源索引，量化预测谱图库增益与 Adapter 消融。 |
| `run_rag_e3.py` | E3：open-set 检索、PubChem reranking 和 PubChem 覆盖率分析。 |

### 其他文件/目录

| 路径 | 作用 |
| --- | --- |
| `data/` | 已处理数据、标签、split、E3 unknown queries。 |
| `outputs/cache/` | 真实/预测谱图 embedding 缓存及元数据。 |
| `outputs/indices_e2/` | E2 A-E FAISS 索引、m/z 数组、元数据和构建统计。 |
| `experiments/` | 训练 checkpoint、实验 JSON/CSV/TEX、可视化图片和日志。 |
| `rag/` | 早期统一索引 `unified_index.faiss`、`metadata.pkl`、`embeddings.npy` 和 RAG 实验结果。 |
| `PubChem_index/` | PubChem 离线索引 pickle 文件。 |
| `spec2vec/` | Spec2Vec baseline 预训练模型。 |
| `ms2deepscore/` | MS2DeepScore baseline 模型文件。 |
| `figures/1.py` | 正弦编码示意图绘制脚本。 |
| `nohup.out` / `experiments.log` | 后台任务日志。 |
| `__pycache__/` | Python 字节码缓存，可忽略。 |

## 常见注意事项

1. 绝大多数脚本应在项目根目录运行：`/data/zhangxiaofeng/SpectralVec/spectral_encoder_v3`。
2. `labels_with_split.tsv` 是训练/评估常用标签文件；如果从 `labels.tsv` 重新开始，需要先运行 `split_dataset.py`。
3. `InChIKey` 前 14 位通常作为同一 2D 结构的匹配标准。
4. RAG 检索通常先用 precursor m/z 做 ±ppm 预过滤，再在候选集中做向量内积/余弦检索。
5. 运行 baseline 时，`matchms`、`spec2vec`、`ms2deepscore` 等依赖可能需要额外安装或版本适配。
6. 长时间训练建议使用 `nohup` 或 `tmux`，例如：

```bash
nohup python train.py \
  --hdf5 data/nist20_processed.hdf5 \
  --labels data/labels_with_split.tsv \
  --output-dir experiments/pist_v2 \
  --epochs 100 \
  --batch-size 256 > train_nohup.log 2>&1 &
```
