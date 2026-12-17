"""
run_rag_e2.py - E2: 预测谱图库增益 + Adapter 消融实验

实验目的:
    量化逐步数据扩展和域对齐 (Adapter) 在检索任务中的价值。

索引配置:
    A: NIST20 Real only              → 基线
    B: A + NIST20 Predicted (无 Adapter)  → 消融: 不对齐
    C: A + NIST20 Predicted (有 Adapter)  → Adapter 价值验证
    D: A + HMDB Predicted (有 Adapter)    → 跨库扩展
    E: A + NIST Pred(Adapter) + HMDB Pred(Adapter) → 完整系统

查询集: NIST20 test split 真实谱图

输出:
    - A→E 逐步增益表
    - B vs C Adapter 消融对比
    - 配置 E 的 Top-1 来源分布
    - HMDB 独有化合物命中统计
    - (可选) Baseline 在 A/E 上的退化

使用方法:
    python run_rag_e2.py \\
        --hdf5 /path/to/nist20_processed.hdf5 \\
        --labels /path/to/labels_with_split.tsv \\
        --checkpoint /path/to/best.pt \\
        --index-dir outputs/indices_e2 \\
        --output-dir experiments/ch5_e2 \\
        --configs A,B,C,D,E
"""

import os
import sys
import json
import time
import argparse
import logging
from pathlib import Path
from collections import Counter

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))

from config import get_default_config, DataConfig
from models import create_model
from pist_dataset import PiSTDataset, pist_collate_fn
from torch.utils.data import DataLoader

from rag_utils import (
    load_faiss_index,
    reconstruct_embeddings,
    build_mz_candidate_map,
    evaluate_retrieval,
    print_metrics_table,
    save_results,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)


def safe_torch_load(path, map_location=None):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


# =============================================================================
# 查询嵌入提取
# =============================================================================

def encode_queries(checkpoint_path, hdf5_path, labels_path, split,
                   device, batch_size=256, num_workers=4):
    """
    对查询集 (NIST20 test) 提取 PiST 嵌入。

    Returns:
        embeddings: (N, D) float32, L2 归一化
        inchikeys_14: list[str]
        smiles_list: list[str]
        formulas: list[str]
        precursor_mzs: np.ndarray
    """
    import gc

    logging.info(f"Encoding queries: split={split}")
    checkpoint = safe_torch_load(checkpoint_path, map_location="cpu")

    config = get_default_config()
    if "config" in checkpoint:
        config.model.embed_dim = checkpoint["config"].get("model_embed_dim", 512)
        config.model.num_layers = checkpoint["config"].get("model_num_layers", 6)

    model = create_model(config.model)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device).eval()

    del checkpoint
    gc.collect()
    if device.type == "cuda:1":
        torch.cuda.empty_cache()

    data_config = DataConfig()
    data_config.max_peaks = 60

    dataset = PiSTDataset(
        hdf5_path=hdf5_path,
        labels_path=labels_path,
        split=split,
        config=data_config,
        cache_fingerprints=False,
        augment=False,
    )

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=pist_collate_fn,
        num_workers=num_workers,
        pin_memory=True,
    )

    all_embs = []
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="PiST encoding (queries)"):
            dev = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                   for k, v in batch.items()}
            emb = model.encode(
                mzs=dev["mzs"], log_intensities=dev["log_intensities"],
                neutral_losses=dev["neutral_losses"], ranks=dev["ranks"],
                masks=dev["masks"], collision_energies=dev["collision_energies"],
                precursor_mzs=dev["precursor_mzs"],
                adduct_types=dev["adduct_types"], instruments=dev["instruments"],
            )
            all_embs.append(emb.cpu().numpy())

    embeddings = np.concatenate(all_embs, axis=0).astype(np.float32)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings = embeddings / np.maximum(norms, 1e-8)

    # 提取元数据
    import h5py
    import pandas as pd
    h5 = h5py.File(hdf5_path, "r")
    meta = h5["metadata"]
    spec_ids = [s.decode() if isinstance(s, bytes) else s for s in meta["spec_ids"][:]]
    inchikeys = [s.decode() if isinstance(s, bytes) else s for s in meta["inchikeys"][:]]
    smiles_arr = [s.decode() if isinstance(s, bytes) else s for s in meta["smiles"][:]]
    formulas_arr = [s.decode() if isinstance(s, bytes) else s for s in meta["formulas"][:]]
    precursor_mzs_all = meta["precursor_mzs"][:]
    h5.close()

    labels_df = pd.read_csv(labels_path, sep="\t")
    valid_ids = set(labels_df[labels_df["split"] == split]["spec_id"].tolist())
    indices = [i for i, sid in enumerate(spec_ids) if sid in valid_ids]

    inchikeys_14 = [inchikeys[i][:14] for i in indices]
    smiles_list = [smiles_arr[i] for i in indices]
    formulas = [formulas_arr[i] for i in indices]
    precursor_mzs = precursor_mzs_all[indices].astype(np.float32)

    dataset.close()
    del model
    gc.collect()
    if device.type == "cuda:1":
        torch.cuda.empty_cache()

    logging.info(f"  Encoded {embeddings.shape[0]} queries, dim={embeddings.shape[1]}")
    return embeddings, inchikeys_14, smiles_list, formulas, precursor_mzs


# =============================================================================
# 单个配置评估
# =============================================================================

def evaluate_config(
    config_name, index_dir, query_embs, query_ik14s, query_smiles,
    query_formulas, query_mzs, ppm=10.0, top_k=20,
):
    """在一种索引配置上评估 PiST 检索性能."""
    logging.info(f"\n--- Config {config_name} ---")
    t0 = time.time()

    # 加载索引
    try:
        index, gallery_meta, gallery_mzs = load_faiss_index(index_dir, config_name)
    except FileNotFoundError as e:
        logging.warning(f"Config {config_name}: {e}. Skipping.")
        return None

    # m/z 预过滤
    candidates_list = build_mz_candidate_map(query_mzs, gallery_mzs, ppm=ppm)

    n_cands = [len(c) for c in candidates_list]
    logging.info(f"  Candidates: mean={np.mean(n_cands):.0f}, "
                 f"median={np.median(n_cands):.0f}, "
                 f"zero={sum(1 for c in n_cands if c == 0)}")

    # 逐 query 在候选集中检索
    index_embs = None  # 用 FAISS 的全索引做精确 IP 搜索

    # 读取索引中的全部嵌入
    all_gallery_embs = reconstruct_embeddings(index)

    scores_list = []
    for q_idx in range(len(query_embs)):
        cands = candidates_list[q_idx]
        if len(cands) == 0:
            scores_list.append(np.array([], dtype=np.float32))
            continue
        q_vec = query_embs[q_idx]  # (D,)
        g_vecs = all_gallery_embs[cands]  # (M, D)
        scores = g_vecs @ q_vec  # 内积 (余弦, 已归一化)
        scores_list.append(scores)

    t_retrieval = time.time() - t0

    # 评估
    metrics = evaluate_retrieval(
        query_ik14s=query_ik14s,
        query_smiles=query_smiles,
        gallery_meta=gallery_meta,
        candidates_list=candidates_list,
        scores_list=scores_list,
        compute_tanimoto_flag=True,
    )
    metrics["retrieval_time_sec"] = round(t_retrieval, 2)
    metrics["avg_latency_ms"] = round(t_retrieval / len(query_embs) * 1000, 2)
    metrics["index_size"] = index.ntotal

    # 来源统计
    source_counts = Counter(m.get("source_tag", "unknown") for m in gallery_meta)
    metrics["index_source_composition"] = dict(source_counts)

    # 新化合物分析 (对配置 D, E)
    hmdb_unique = set()
    nist_ik14s = set()
    for m in gallery_meta:
        ik = m.get("inchikey", "")[:14]
        tag = m.get("source_tag", "")
        if "nist_real" in tag:
            nist_ik14s.add(ik)
        if "hmdb" in tag:
            hmdb_unique.add(ik)
    hmdb_only = hmdb_unique - nist_ik14s
    metrics["hmdb_only_compounds"] = len(hmdb_only)

    # 统计 HMDB 独有化合物的命中数
    hmdb_hits = 0
    for q_idx in range(len(query_ik14s)):
        cands = candidates_list[q_idx]
        if len(cands) == 0:
            continue
        scores = scores_list[q_idx]
        top1_idx = cands[np.argmax(scores)]
        top1_meta = gallery_meta[top1_idx]
        top1_ik14 = top1_meta.get("inchikey", "")[:14]
        if top1_ik14 in hmdb_only and top1_ik14 == query_ik14s[q_idx]:
            hmdb_hits += 1
    metrics["hmdb_only_correct_hits"] = hmdb_hits

    print_metrics_table(f"Config {config_name}", metrics)
    return metrics


# =============================================================================
# 主流程
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="E2: Augmentation & Adapter Ablation Experiment"
    )
    parser.add_argument("--hdf5", type=str, required=True)
    parser.add_argument("--labels", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--index-dir", type=str, required=True,
                        help="Directory containing A-E FAISS indices")
    parser.add_argument("--output-dir", type=str, default="experiments/ch5_e2")
    parser.add_argument("--configs", type=str, default="A,B,C,D,E",
                        help="Comma-separated config names to evaluate")
    parser.add_argument("--ppm", type=float, default=10.0)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="cuda:1")

    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    logging.info(f"Device: {device}")

    # Step 1: 编码查询集 (只做一次)
    query_embs, query_ik14s, query_smiles, query_formulas, query_mzs = encode_queries(
        checkpoint_path=args.checkpoint,
        hdf5_path=args.hdf5,
        labels_path=args.labels,
        split="test",
        device=device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    # Step 2: 遍历索引配置
    configs = [c.strip() for c in args.configs.split(",")]
    all_results = {}

    for config_name in configs:
        metrics = evaluate_config(
            config_name=config_name,
            index_dir=args.index_dir,
            query_embs=query_embs,
            query_ik14s=query_ik14s,
            query_smiles=query_smiles,
            query_formulas=query_formulas,
            query_mzs=query_mzs,
            ppm=args.ppm,
        )
        if metrics is not None:
            all_results[config_name] = metrics

    # Step 3: 汇总
    logging.info("\n" + "=" * 70)
    logging.info("E2 SUMMARY: A→E Progressive Gain")
    logging.info("=" * 70)

    header = f"{'Config':<8}"
    for k in [1, 5, 10, 20]:
        header += f" {'R@' + str(k):>8}"
    header += f" {'MRR':>8} {'T1-Tan':>8} {'Size':>10}"
    logging.info(header)
    logging.info("-" * len(header))

    for c in configs:
        if c not in all_results:
            continue
        m = all_results[c]
        row = f"{c:<8}"
        for k in [1, 5, 10, 20]:
            row += f" {m.get(f'recall@{k}', 0):>8.4f}"
        row += f" {m.get('mrr', 0):>8.4f}"
        row += f" {m.get('top1_tanimoto_mean', 0):>8.4f}"
        row += f" {m.get('index_size', 0):>10,}"
        logging.info(row)

    # B vs C 消融
    if "B" in all_results and "C" in all_results:
        logging.info("\n--- Adapter Ablation (B vs C) ---")
        for k in [1, 5, 10]:
            b_val = all_results["B"].get(f"recall@{k}", 0)
            c_val = all_results["C"].get(f"recall@{k}", 0)
            delta = c_val - b_val
            logging.info(f"  Recall@{k}: B={b_val:.4f}, C={c_val:.4f}, "
                         f"Δ={delta:+.4f} ({'↑' if delta > 0 else '↓'})")

    # 保存
    save_results(
        {"experiment": "E2_augmentation_ablation",
         "configs": all_results,
         "query_split": "test", "n_queries": len(query_ik14s),
         "ppm": args.ppm},
        str(output_dir), "e2_results.json"
    )

    # LaTeX 表格
    _save_latex_table(all_results, configs, output_dir / "e2_table.tex")

    logging.info(f"\nE2 experiment complete! Results: {output_dir}")


def _save_latex_table(results, configs, path):
    """输出 LaTeX 表格."""
    try:
        with open(path, "w") as f:
            f.write("\\begin{table}[htbp]\n\\centering\n")
            f.write("\\caption{E2: Augmentation \\& Adapter Ablation}\n")
            f.write("\\label{tab:e2}\n")
            f.write("\\begin{tabular}{lcccccc}\n\\toprule\n")
            f.write("Config & R@1 & R@5 & R@10 & R@20 & MRR & Index Size \\\\\n")
            f.write("\\midrule\n")
            for c in configs:
                if c not in results:
                    continue
                m = results[c]
                f.write(f"{c} & {m.get('recall@1',0):.4f} & "
                        f"{m.get('recall@5',0):.4f} & "
                        f"{m.get('recall@10',0):.4f} & "
                        f"{m.get('recall@20',0):.4f} & "
                        f"{m.get('mrr',0):.4f} & "
                        f"{m.get('index_size',0):,} \\\\\n")
            f.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")
        logging.info(f"LaTeX table saved: {path}")
    except Exception as e:
        logging.warning(f"Failed to save LaTeX: {e}")


if __name__ == "__main__":
    main()
