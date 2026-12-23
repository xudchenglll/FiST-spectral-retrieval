import fist_paths as _fp
"""
rag_experiments.py - PiST-RAG 对比实验

实验内容:
    Exp1: 同库检索 — NIST20 test → NIST20 train (基线性能)
    Exp2: 跨CE检索 — 同化合物不同CE互检 (CE鲁棒性)
    Exp3: 实验→预测库 — NIST20 test → HMDB 预测谱图 (跨库泛化)
    Exp4: Baseline对比 — PiST vs Cosine vs ModifiedCosine vs Spec2Vec

指标:
    Recall@1/5/10/20, MRR, Hit Rate
    按分子式/数据源/CE 分组统计

输出:
    JSON 格式详细指标 (方便后续 matplotlib 画图)

Author: PiST-RAG
"""

import os
import sys
import json
import pickle
import logging
import time
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from collections import defaultdict

import numpy as np
import h5py
import torch
from tqdm import tqdm

try:
    import faiss
except ImportError:
    print("请安装 faiss: pip install faiss-cpu")
    sys.exit(1)

# 导入检索模块
from rag_retrieval import (
    SpectralRAG, RAGConfig,
    BinnedCosineBaseline, ModifiedCosineBaseline, Spec2VecBaseline,
    compute_retrieval_metrics, load_gallery_from_hdf5,
    ADDUCT_MAPPING, INSTRUMENT_MAPPING,
)


# =============================================================================
# 数据加载工具
# =============================================================================

def load_queries_from_hdf5(hdf5_path, labels_path, split="test", max_queries=None):
    """
    从 HDF5 加载查询谱图
    
    Returns:
        queries: List[Dict] 每个包含 mzs, intensities, precursor_mz, 
                 collision_energy, adduct, instrument, inchikey, ...
    """
    import pandas as pd
    
    h5 = h5py.File(hdf5_path, "r")
    samples_grp = h5["samples"]
    meta_grp = h5["metadata"]
    
    spec_ids = [s.decode() if isinstance(s, bytes) else s 
                for s in meta_grp["spec_ids"][:]]
    smiles_arr = [s.decode() if isinstance(s, bytes) else s 
                  for s in meta_grp["smiles"][:]]
    inchikeys_arr = [s.decode() if isinstance(s, bytes) else s 
                     for s in meta_grp["inchikeys"][:]]
    formulas_arr = [s.decode() if isinstance(s, bytes) else s 
                    for s in meta_grp["formulas"][:]]
    precursor_mzs = meta_grp["precursor_mzs"][:]
    collision_energies = meta_grp["collision_energies"][:]
    adduct_types = meta_grp["adduct_types"][:]
    instruments = meta_grp["instruments"][:]
    
    # 确定索引
    labels_df = pd.read_csv(labels_path, sep="\t")
    if "split" in labels_df.columns:
        valid_ids = set(labels_df[labels_df["split"] == split]["spec_id"].tolist())
        indices = [i for i, sid in enumerate(spec_ids) if sid in valid_ids]
    else:
        indices = list(range(len(spec_ids)))
    
    if max_queries and len(indices) > max_queries:
        np.random.seed(42)
        indices = list(np.random.choice(indices, max_queries, replace=False))
    
    # 反向映射 adduct index → adduct string
    idx_to_adduct = {v: k for k, v in ADDUCT_MAPPING.items()}
    idx_to_instrument = {v: k for k, v in INSTRUMENT_MAPPING.items()}
    
    queries = []
    for idx in tqdm(indices, desc=f"Loading queries ({split})"):
        grp = samples_grp[f"sample_{idx}"]
        mzs = grp["mzs"][:]
        intensities = grp["intensities"][:]
        
        queries.append({
            "spec_id": spec_ids[idx],
            "mzs": mzs,
            "intensities": intensities,
            "precursor_mz": float(precursor_mzs[idx]),
            "collision_energy": float(collision_energies[idx]),
            "adduct": idx_to_adduct.get(int(adduct_types[idx]), "[M+H]+"),
            "instrument": idx_to_instrument.get(int(instruments[idx]), "HCD"),
            "adduct_type": int(adduct_types[idx]),
            "instrument_type": int(instruments[idx]),
            "inchikey": inchikeys_arr[idx],
            "smiles": smiles_arr[idx],
            "formula": formulas_arr[idx],
        })
    
    h5.close()
    logging.info(f"加载 {len(queries)} 条查询谱图 (split={split})")
    return queries


def group_queries_by_ce(queries):
    """按碰撞能量分组查询"""
    ce_groups = defaultdict(list)
    for q in queries:
        ce = q["collision_energy"]
        ce_groups[ce].append(q)
    return dict(ce_groups)


def group_queries_by_inchikey(queries):
    """按InChIKey分组查询"""
    ik_groups = defaultdict(list)
    for q in queries:
        ik14 = q["inchikey"][:14]
        ik_groups[ik14].append(q)
    return dict(ik_groups)


# =============================================================================
# 分组指标计算
# =============================================================================

def compute_grouped_metrics(all_results, queries, group_key="formula", k_list=[1, 5, 10, 20]):
    """
    按分组计算指标
    
    Args:
        all_results: 检索结果
        queries: 查询列表
        group_key: 分组键 (formula / source / collision_energy)
        k_list: K值列表
    
    Returns:
        Dict[group_name -> metrics]
    """
    groups = defaultdict(lambda: {"results": [], "inchikeys": []})
    
    for results, query in zip(all_results, queries):
        key = str(query.get(group_key, "unknown"))
        groups[key]["results"].append(results)
        groups[key]["inchikeys"].append(query["inchikey"])
    
    grouped_metrics = {}
    for group_name, data in groups.items():
        if len(data["results"]) >= 5:  # 至少5个样本才统计
            metrics = compute_retrieval_metrics(
                data["results"], data["inchikeys"], k_list
            )
            grouped_metrics[group_name] = metrics
    
    return grouped_metrics


# =============================================================================
# 实验 1: 同库检索
# =============================================================================

def exp1_same_library(args, rag: SpectralRAG, queries, output_dir):
    """
    实验1: 同库检索 — NIST20 test → NIST20 train 索引
    
    验证: 基线检索性能，化合物在库中的情况
    """
    logging.info("\n" + "=" * 70)
    logging.info("实验1: 同库检索 (NIST20 test → 统一索引)")
    logging.info("=" * 70)
    
    t0 = time.time()
    all_results = []
    all_inchikeys = []
    
    for q in tqdm(queries, desc="Exp1 - Same Library"):
        results = rag.retrieve(
            mzs=q["mzs"],
            intensities=q["intensities"],
            precursor_mz=q["precursor_mz"],
            adduct=q["adduct"],
            instrument=q["instrument"],
            ce=q["collision_energy"],
            top_k=args.top_k,
        )
        all_results.append(results)
        all_inchikeys.append(q["inchikey"])
    
    elapsed = time.time() - t0
    
    # 整体指标
    metrics = compute_retrieval_metrics(all_results, all_inchikeys)
    metrics["elapsed_seconds"] = elapsed
    metrics["avg_latency_ms"] = elapsed / len(queries) * 1000
    
    # 分组指标
    formula_metrics = compute_grouped_metrics(all_results, queries, "formula")
    ce_metrics = compute_grouped_metrics(all_results, queries, "collision_energy")
    
    result = {
        "experiment": "exp1_same_library",
        "description": "NIST20 test → 统一索引，化合物在库中",
        "overall": metrics,
        "by_formula": formula_metrics,
        "by_ce": ce_metrics,
        "per_query": _build_per_query_results(all_results, queries),
    }
    
    # 保存
    out_path = output_dir / "exp1_same_library.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    
    _print_metrics("Exp1 - Same Library", metrics)
    return result


# =============================================================================
# 实验 2: 跨CE检索
# =============================================================================

def exp2_cross_ce(args, rag: SpectralRAG, queries, output_dir):
    """
    实验2: 跨CE检索 — 同化合物不同CE的谱图互相检索
    
    验证: PiST 对碰撞能量的鲁棒性
    """
    logging.info("\n" + "=" * 70)
    logging.info("实验2: 跨CE检索")
    logging.info("=" * 70)
    
    # 按InChIKey分组
    ik_groups = group_queries_by_inchikey(queries)
    
    # 找到有多个CE的化合物
    cross_ce_pairs = []
    for ik14, group_queries in ik_groups.items():
        ces = list(set(q["collision_energy"] for q in group_queries))
        if len(ces) >= 2:
            # 取不同CE的谱图作为查询
            for q in group_queries:
                cross_ce_pairs.append(q)
    
    if not cross_ce_pairs:
        logging.warning("没有找到多CE化合物，跳过跨CE实验")
        return {"experiment": "exp2_cross_ce", "overall": {}, "note": "no multi-CE compounds"}
    
    logging.info(f"找到 {len(cross_ce_pairs)} 条跨CE查询")
    
    t0 = time.time()
    all_results = []
    all_inchikeys = []
    
    for q in tqdm(cross_ce_pairs, desc="Exp2 - Cross CE"):
        results = rag.retrieve(
            mzs=q["mzs"],
            intensities=q["intensities"],
            precursor_mz=q["precursor_mz"],
            adduct=q["adduct"],
            instrument=q["instrument"],
            ce=q["collision_energy"],
            top_k=args.top_k,
        )
        all_results.append(results)
        all_inchikeys.append(q["inchikey"])
    
    elapsed = time.time() - t0
    
    metrics = compute_retrieval_metrics(all_results, all_inchikeys)
    metrics["elapsed_seconds"] = elapsed
    metrics["n_multi_ce_compounds"] = len(set(q["inchikey"][:14] for q in cross_ce_pairs))
    
    ce_metrics = compute_grouped_metrics(all_results, cross_ce_pairs, "collision_energy")
    
    result = {
        "experiment": "exp2_cross_ce",
        "description": "同化合物不同CE互检，验证CE鲁棒性",
        "overall": metrics,
        "by_ce": ce_metrics,
        "per_query": _build_per_query_results(all_results, cross_ce_pairs),
    }
    
    out_path = output_dir / "exp2_cross_ce.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    
    _print_metrics("Exp2 - Cross CE", metrics)
    return result


# =============================================================================
# 实验 3: 实验→预测库检索
# =============================================================================

def exp3_exp_to_predicted(args, rag: SpectralRAG, queries, output_dir):
    """
    实验3: 实验→预测库 — NIST20 test → HMDB 预测谱图
    
    验证: 预测谱图库的检索价值
    """
    logging.info("\n" + "=" * 70)
    logging.info("实验3: 实验→预测库检索 (NIST20 test → HMDB pred)")
    logging.info("=" * 70)
    
    # 加载 unified 索引的 metadata，区分 NIST20 和 HMDB
    # 检索时不做 source 限制，但在评估时分析 source 分布
    
    t0 = time.time()
    all_results = []
    all_inchikeys = []
    
    # 统计结果来源
    source_hit_counts = defaultdict(int)
    
    for q in tqdm(queries, desc="Exp3 - Exp→Pred"):
        results = rag.retrieve(
            mzs=q["mzs"],
            intensities=q["intensities"],
            precursor_mz=q["precursor_mz"],
            adduct=q["adduct"],
            instrument=q["instrument"],
            ce=q["collision_energy"],
            top_k=args.top_k,
        )
        all_results.append(results)
        all_inchikeys.append(q["inchikey"])
        
        # 分析 Top-1 结果的来源
        if results:
            top1_source = results[0].get("source", "unknown")
            source_hit_counts[top1_source] += 1
    
    elapsed = time.time() - t0
    
    metrics = compute_retrieval_metrics(all_results, all_inchikeys)
    metrics["elapsed_seconds"] = elapsed
    metrics["source_distribution"] = dict(source_hit_counts)
    
    # 分别统计：只看 HMDB 来源的结果
    hmdb_recall_at_1 = 0
    hmdb_recall_at_10 = 0
    for results, true_ik in zip(all_results, all_inchikeys):
        true_ik14 = true_ik[:14]
        # 只看 hmdb 来源
        hmdb_results = [r for r in results if r.get("source") == "hmdb"]
        for r in hmdb_results:
            r_ik14 = r.get("inchikey", "")[:14]
            if r_ik14 == true_ik14:
                if r["rank"] <= 1:
                    hmdb_recall_at_1 += 1
                if r["rank"] <= 10:
                    hmdb_recall_at_10 += 1
                break
    
    n = len(queries) if len(queries) > 0 else 1
    metrics["hmdb_only_recall@1"] = hmdb_recall_at_1 / n
    metrics["hmdb_only_recall@10"] = hmdb_recall_at_10 / n
    
    result = {
        "experiment": "exp3_exp_to_predicted",
        "description": "NIST20 test → 统一索引 (含HMDB_Predicted_Spectra图)，分析预测库价值",
        "overall": metrics,
        "per_query": _build_per_query_results(all_results, queries),
    }
    
    out_path = output_dir / "exp3_exp_to_predicted.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    
    _print_metrics("Exp3 - Exp→Pred", metrics)
    return result


# =============================================================================
# 实验 4: Baseline 对比
# =============================================================================

def exp4_baseline_comparison(args, rag: SpectralRAG, queries, output_dir):
    """
    实验4: Baseline对比
    
    PiST-RAG vs:
      - Binned Cosine Similarity
      - Modified Cosine Similarity  
      - Spec2Vec
    
    为公平对比，所有方法使用相同的 m/z 预过滤候选集
    """
    logging.info("\n" + "=" * 70)
    logging.info("实验4: Baseline对比")
    logging.info("=" * 70)
    
    # 限制查询数以控制 baseline 的运行时间
    max_baseline_queries = args.max_baseline_queries
    if len(queries) > max_baseline_queries:
        np.random.seed(42)
        eval_indices = np.random.choice(len(queries), max_baseline_queries, replace=False)
        eval_queries = [queries[i] for i in eval_indices]
        logging.info(f"Baseline评估使用 {max_baseline_queries} 条查询")
    else:
        eval_queries = queries
    
    # 加载 gallery 数据 (用于 baseline)
    logging.info("加载 gallery 谱图数据 (用于 baseline 方法)...")
    gallery_specs, gallery_metadata = load_gallery_from_hdf5(
        args.nist20_hdf5, args.nist20_labels, split="train",
        max_samples=args.max_gallery_samples,
    )
    logging.info(f"Gallery 大小: {len(gallery_specs)}")
    
    all_method_results = {}
    
    # ===== PiST-RAG =====
    logging.info("\n--- PiST-RAG ---")
    t0 = time.time()
    pist_results = []
    pist_inchikeys = []
    for q in tqdm(eval_queries, desc="PiST-RAG"):
        results = rag.retrieve(
            mzs=q["mzs"],
            intensities=q["intensities"],
            precursor_mz=q["precursor_mz"],
            adduct=q["adduct"],
            instrument=q["instrument"],
            ce=q["collision_energy"],
            top_k=args.top_k,
        )
        pist_results.append(results)
        pist_inchikeys.append(q["inchikey"])
    
    pist_metrics = compute_retrieval_metrics(pist_results, pist_inchikeys)
    pist_metrics["elapsed_seconds"] = time.time() - t0
    all_method_results["PiST-RAG"] = {
        "metrics": pist_metrics,
        "per_query": _build_per_query_results(pist_results, eval_queries),
    }
    _print_metrics("PiST-RAG", pist_metrics)
    
    # ===== Binned Cosine =====
    logging.info("\n--- Binned Cosine ---")
    binned = BinnedCosineBaseline(bin_size=0.1)
    t0 = time.time()
    binned_results = []
    binned_inchikeys = []
    for q in tqdm(eval_queries, desc="Binned Cosine"):
        results = binned.retrieve(
            q["mzs"], q["intensities"],
            gallery_specs, gallery_metadata,
            precursor_mz=q["precursor_mz"],
            ppm=10.0, top_k=args.top_k,
        )
        binned_results.append(results)
        binned_inchikeys.append(q["inchikey"])
    
    binned_metrics = compute_retrieval_metrics(binned_results, binned_inchikeys)
    binned_metrics["elapsed_seconds"] = time.time() - t0
    all_method_results["Binned Cosine"] = {
        "metrics": binned_metrics,
        "per_query": _build_per_query_results(binned_results, eval_queries),
    }
    _print_metrics("Binned Cosine", binned_metrics)
    
    # ===== Modified Cosine =====
    logging.info("\n--- Modified Cosine ---")
    mod_cos = ModifiedCosineBaseline(bin_size=0.1, fragment_tol=0.05)
    t0 = time.time()
    modcos_results = []
    modcos_inchikeys = []
    for q in tqdm(eval_queries, desc="Modified Cosine"):
        results = mod_cos.retrieve(
            q["mzs"], q["intensities"], q["precursor_mz"],
            gallery_specs, gallery_metadata,
            ppm=10.0, top_k=args.top_k,
        )
        modcos_results.append(results)
        modcos_inchikeys.append(q["inchikey"])
    
    modcos_metrics = compute_retrieval_metrics(modcos_results, modcos_inchikeys)
    modcos_metrics["elapsed_seconds"] = time.time() - t0
    all_method_results["Modified Cosine"] = {
        "metrics": modcos_metrics,
        "per_query": _build_per_query_results(modcos_results, eval_queries),
    }
    _print_metrics("Modified Cosine", modcos_metrics)
    
    # ===== Spec2Vec =====
    logging.info("\n--- Spec2Vec ---")
    spec2vec = Spec2VecBaseline(bin_size=1.0, vector_size=300)
    spec2vec.train(gallery_specs)
    
    t0 = time.time()
    s2v_results = []
    s2v_inchikeys = []
    for q in tqdm(eval_queries, desc="Spec2Vec"):
        results = spec2vec.retrieve(
            q["mzs"], q["intensities"],
            gallery_specs, gallery_metadata,
            precursor_mz=q["precursor_mz"],
            ppm=10.0, top_k=args.top_k,
        )
        s2v_results.append(results)
        s2v_inchikeys.append(q["inchikey"])
    
    s2v_metrics = compute_retrieval_metrics(s2v_results, s2v_inchikeys)
    s2v_metrics["elapsed_seconds"] = time.time() - t0
    all_method_results["Spec2Vec"] = {
        "metrics": s2v_metrics,
        "per_query": _build_per_query_results(s2v_results, eval_queries),
    }
    _print_metrics("Spec2Vec", s2v_metrics)
    
    # ===== 汇总对比表 =====
    logging.info("\n" + "=" * 70)
    logging.info("Baseline 对比汇总")
    logging.info("=" * 70)
    
    header = f"{'Method':<20} {'R@1':>8} {'R@5':>8} {'R@10':>8} {'R@20':>8} {'MRR':>8} {'Time(s)':>8}"
    logging.info(header)
    logging.info("-" * len(header))
    for method, data in all_method_results.items():
        m = data["metrics"]
        logging.info(
            f"{method:<20} "
            f"{m.get('recall@1', 0):.4f}  "
            f"{m.get('recall@5', 0):.4f}  "
            f"{m.get('recall@10', 0):.4f}  "
            f"{m.get('recall@20', 0):.4f}  "
            f"{m.get('mrr', 0):.4f}  "
            f"{m.get('elapsed_seconds', 0):>7.1f}"
        )
    
    # 保存
    result = {
        "experiment": "exp4_baseline_comparison",
        "description": "PiST-RAG vs Binned Cosine vs Modified Cosine vs Spec2Vec",
        "n_queries": len(eval_queries),
        "n_gallery": len(gallery_specs),
        "methods": {
            name: data["metrics"]
            for name, data in all_method_results.items()
        },
        "per_query": {
            name: data["per_query"]
            for name, data in all_method_results.items()
        },
    }
    
    out_path = output_dir / "exp4_baseline_comparison.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    
    return result


# =============================================================================
# 工具函数
# =============================================================================

def _build_per_query_results(all_results, queries):
    """构建 per-query 结果 (用于后续画图)"""
    per_query = []
    for results, q in zip(all_results, queries):
        true_ik14 = q["inchikey"][:14]
        
        # 找到正确结果的 rank
        found_rank = None
        top1_score = results[0]["score"] if results else 0.0
        for r in results:
            r_ik14 = r.get("inchikey", "")[:14]
            if r_ik14 == true_ik14:
                found_rank = r["rank"]
                break
        
        per_query.append({
            "spec_id": q["spec_id"],
            "inchikey": q["inchikey"],
            "formula": q["formula"],
            "precursor_mz": q["precursor_mz"],
            "collision_energy": q["collision_energy"],
            "found_rank": found_rank,
            "top1_score": top1_score,
            "is_correct_at_1": found_rank == 1 if found_rank else False,
            "is_correct_at_10": (found_rank is not None and found_rank <= 10),
        })
    
    return per_query


def _print_metrics(title, metrics):
    """打印指标"""
    logging.info(f"\n  [{title}]")
    logging.info(f"  Recall@1:  {metrics.get('recall@1', 0):.4f}")
    logging.info(f"  Recall@5:  {metrics.get('recall@5', 0):.4f}")
    logging.info(f"  Recall@10: {metrics.get('recall@10', 0):.4f}")
    logging.info(f"  Recall@20: {metrics.get('recall@20', 0):.4f}")
    logging.info(f"  MRR:       {metrics.get('mrr', 0):.4f}")
    logging.info(f"  Hit Rate:  {metrics.get('hit_rate', 0):.4f}")
    logging.info(f"  N Queries: {metrics.get('n_queries', 0)}")
    if "elapsed_seconds" in metrics:
        logging.info(f"  Time:      {metrics['elapsed_seconds']:.1f}s")


# =============================================================================
# 主流程
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="PiST-RAG 对比实验")
    
    # 数据路径
    parser.add_argument("--nist20-hdf5", type=str, 
        default=_fp.LEGACY_ROOT + '/SpectralVec/spectral_encoder_v3/data/nist20_processed.hdf5',
        help="NIST20 HDF5 数据路径")
    parser.add_argument("--nist20-labels", type=str,
        default=_fp.LEGACY_ROOT + '/SpectralVec/spectral_encoder_v3/data/labels_with_split.tsv',
        help="NIST20 标签文件路径")
    
    # RAG 配置
    parser.add_argument("--index-dir", type=str,
        default=_fp.LEGACY_ROOT + '/SpectralVec/spectral_encoder_v3/rag',
        help="FAISS 索引目录")
    parser.add_argument("--checkpoint", type=str,
        default=_fp.LEGACY_ROOT + '/SpectralVec/spectral_encoder_v3/experiments/pist_v2/best.pt',
        help="PiST v2 模型路径")
    
    # 实验参数
    parser.add_argument("--experiments", nargs="+", type=int, default=[1, 2, 3, 4],
        help="要运行的实验编号 (1-4)")
    parser.add_argument("--top-k", type=int, default=20,
        help="Top-K 结果")
    parser.add_argument("--max-queries", type=int, default=None,
        help="最大查询数 (None=全部)")
    parser.add_argument("--max-baseline-queries", type=int, default=2000,
        help="Baseline实验最大查询数 (Baseline较慢)")
    parser.add_argument("--max-gallery-samples", type=int, default=None,
        help="Baseline gallery 最大样本数")
    
    # 输出
    parser.add_argument("--output-dir", type=str,
        default=_fp.LEGACY_ROOT + '/SpectralVec/spectral_encoder_v3/rag/experiments',
        help="实验结果输出目录")
    
    args = parser.parse_args()
    
    # 日志
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(
                os.path.join(args.output_dir, "experiments.log") 
                if os.path.exists(args.output_dir) else "experiments.log",
                mode="w",
            ),
        ],
    )
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 重新设定日志文件
    for handler in logging.root.handlers[:]:
        if isinstance(handler, logging.FileHandler):
            logging.root.removeHandler(handler)
    logging.root.addHandler(
        logging.FileHandler(str(output_dir / "experiments.log"), mode="w")
    )
    
    logging.info("=" * 70)
    logging.info("PiST-RAG 对比实验")
    logging.info("=" * 70)
    logging.info(f"实验编号: {args.experiments}")
    logging.info(f"NIST20 HDF5: {args.nist20_hdf5}")
    logging.info(f"索引目录: {args.index_dir}")
    logging.info(f"输出目录: {args.output_dir}")
    
    # 初始化 RAG
    rag_config = RAGConfig(
        index_dir=args.index_dir,
        checkpoint=args.checkpoint,
        top_k=args.top_k,
    )
    rag = SpectralRAG(rag_config)
    rag.initialize()
    
    # 加载查询数据
    queries = load_queries_from_hdf5(
        args.nist20_hdf5, args.nist20_labels,
        split="test", max_queries=args.max_queries,
    )
    
    all_exp_results = {}
    
    # 实验 1
    if 1 in args.experiments:
        result = exp1_same_library(args, rag, queries, output_dir)
        all_exp_results["exp1"] = result
    
    # 实验 2
    if 2 in args.experiments:
        result = exp2_cross_ce(args, rag, queries, output_dir)
        all_exp_results["exp2"] = result
    
    # 实验 3
    if 3 in args.experiments:
        result = exp3_exp_to_predicted(args, rag, queries, output_dir)
        all_exp_results["exp3"] = result
    
    # 实验 4
    if 4 in args.experiments:
        result = exp4_baseline_comparison(args, rag, queries, output_dir)
        all_exp_results["exp4"] = result
    
    # 汇总保存
    summary = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "config": {
            "nist20_hdf5": args.nist20_hdf5,
            "index_dir": args.index_dir,
            "checkpoint": args.checkpoint,
            "top_k": args.top_k,
            "n_queries": len(queries),
        },
        "experiments": {},
    }
    
    for exp_name, result in all_exp_results.items():
        if "overall" in result:
            summary["experiments"][exp_name] = result["overall"]
        elif "methods" in result:
            summary["experiments"][exp_name] = result["methods"]
    
    summary_path = output_dir / "summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    
    logging.info(f"\n实验结果已保存到: {output_dir}")
    logging.info(f"汇总文件: {summary_path}")
    
    # 打印最终汇总
    logging.info("\n" + "=" * 70)
    logging.info("实验汇总")
    logging.info("=" * 70)
    for exp_name, result in all_exp_results.items():
        if "overall" in result:
            m = result["overall"]
            logging.info(f"  {exp_name}: R@1={m.get('recall@1', 0):.4f}, "
                        f"R@10={m.get('recall@10', 0):.4f}, "
                        f"MRR={m.get('mrr', 0):.4f}")
        elif "methods" in result:
            for method, m in result["methods"].items():
                logging.info(f"  {exp_name}/{method}: R@1={m.get('recall@1', 0):.4f}, "
                            f"R@10={m.get('recall@10', 0):.4f}, "
                            f"MRR={m.get('mrr', 0):.4f}")


if __name__ == "__main__":
    main()
