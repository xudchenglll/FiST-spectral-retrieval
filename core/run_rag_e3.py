"""
run_rag_e3.py - E3: 开放库检索 + PubChem 知识辅助重排序

子实验:
    E3.1 未知物检索能力评估 (Tanimoto, Same-Formula, Same-Scaffold)
    E3.2 PubChem 知识辅助重排序 (mass consistency + pubchem_known → rerank)
    E3.3 PubChem 覆盖度与检索难度分析

使用方法:
    python run_rag_e3.py \\
        --hdf5 /path/to/nist20_processed.hdf5 \\
        --labels /path/to/labels_with_split.tsv \\
        --checkpoint /path/to/best.pt \\
        --index-dir outputs/indices_e2 \\
        --index-config E \\
        --unknown-queries /path/to/e3_unknown_queries.json \\
        --pubchem-index-dir /data/PubChem_index \\
        --output-dir experiments/ch5_e3
"""

import os
import sys
import json
import time
import argparse
import logging
import gc
from pathlib import Path
from collections import Counter, defaultdict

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
    mz_prefilter,
    evaluate_retrieval,
    evaluate_open_set,
    PubChemIndex,
    compute_tanimoto,
    batch_tanimoto,
    print_metrics_table,
    save_results,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)

# 加合物质量偏移表 (用于 precursor_mz → neutral mass 转换)
ADDUCT_MASS_OFFSETS = {
    "[M+H]+": 1.007276,      # H - e
    "[M-H]-": -1.007276,     # -H + e
    "[M+Na]+": 22.989218,
    "[M+K]+": 38.963158,
    "[M]+": -0.000549,
    "[M+NH4]+": 18.034164,
    "[M+H-H2O]+": -17.002740,
    "[M-H2O+H]+": -17.002740,
    "[M+Cl]-": 34.969402,
}


def precursor_to_neutral_mass(precursor_mz: float, adduct_str: str) -> float:
    """
    将 precursor m/z 转换为中性分子质量 (monoisotopic mass)。
    neutral_mass = precursor_mz - adduct_offset
    """
    offset = ADDUCT_MASS_OFFSETS.get(adduct_str, ADDUCT_MASS_OFFSETS.get("[M+H]+", 1.007276))
    return precursor_mz - offset


def safe_torch_load(path, map_location=None):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


# =============================================================================
# 查询编码 (复用 E2 逻辑)
# =============================================================================

def encode_test_queries(checkpoint_path, hdf5_path, labels_path, device,
                        batch_size=256, num_workers=4):
    """编码 NIST20 test 集, 返回嵌入和元数据."""
    import pandas as pd
    import h5py

    logging.info("Encoding NIST20 test queries...")
    checkpoint = safe_torch_load(checkpoint_path, map_location="cpu")
    config = get_default_config()
    if "config" in checkpoint:
        config.model.embed_dim = checkpoint["config"].get("model_embed_dim", 512)
        config.model.num_layers = checkpoint["config"].get("model_num_layers", 6)

    model = create_model(config.model)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device).eval()
    del checkpoint; gc.collect()
    if device.type == "cuda:1":
        torch.cuda.empty_cache()

    data_config = DataConfig()
    data_config.max_peaks = 60
    dataset = PiSTDataset(hdf5_path=hdf5_path, labels_path=labels_path,
                          split="test", config=data_config,
                          cache_fingerprints=False, augment=False)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                            collate_fn=pist_collate_fn, num_workers=num_workers,
                            pin_memory=True)

    all_embs = []
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="PiST encoding"):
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

    # 元数据
    h5 = h5py.File(hdf5_path, "r")
    meta = h5["metadata"]
    spec_ids = [s.decode() if isinstance(s, bytes) else s for s in meta["spec_ids"][:]]
    inchikeys = [s.decode() if isinstance(s, bytes) else s for s in meta["inchikeys"][:]]
    smiles_arr = [s.decode() if isinstance(s, bytes) else s for s in meta["smiles"][:]]
    formulas_arr = [s.decode() if isinstance(s, bytes) else s for s in meta["formulas"][:]]
    precursor_mzs_all = meta["precursor_mzs"][:]
    # 读取加合物类型
    if "adduct_strs" in meta:
        adduct_strs_arr = [s.decode() if isinstance(s, bytes) else s
                          for s in meta["adduct_strs"][:]]
    else:
        adduct_strs_arr = ["[M+H]+"] * len(inchikeys)  # 默认
    h5.close()

    labels_df = pd.read_csv(labels_path, sep="\t")
    valid_ids = set(labels_df[labels_df["split"] == "test"]["spec_id"].tolist())
    indices = [i for i, sid in enumerate(spec_ids) if sid in valid_ids]

    test_meta = {
        "spec_ids": [spec_ids[i] for i in indices],
        "inchikeys": [inchikeys[i] for i in indices],
        "inchikeys_14": [inchikeys[i][:14] for i in indices],
        "smiles": [smiles_arr[i] for i in indices],
        "formulas": [formulas_arr[i] for i in indices],
        "adduct_strs": [adduct_strs_arr[i] for i in indices],
        "precursor_mzs": precursor_mzs_all[indices].astype(np.float32),
    }

    dataset.close()
    del model; gc.collect()
    if device.type == "cuda:1":
        torch.cuda.empty_cache()

    logging.info(f"  Encoded {embeddings.shape[0]} queries")
    return embeddings, test_meta


# =============================================================================
# E3.1: 未知物检索能力
# =============================================================================

def exp3_1_unknown_retrieval(
    unknown_queries_json, test_embs, test_meta,
    index, gallery_meta, gallery_mzs, ppm, top_k=20,
):
    """
    E3.1: 在统一索引中检索"未知物"查询, 评估化学空间合理性。
    """
    logging.info("\n" + "=" * 60)
    logging.info("E3.1: Unknown Compound Retrieval")
    logging.info("=" * 60)

    # 加载未知查询集
    with open(unknown_queries_json, "r") as f:
        unknown_list = json.load(f)

    unknown_spec_ids = set(q["spec_id"] for q in unknown_list)
    logging.info(f"  Unknown queries loaded: {len(unknown_list)}")

    # 找到对应的嵌入索引
    spec_id_to_idx = {sid: i for i, sid in enumerate(test_meta["spec_ids"])}
    valid_indices = []
    for q in unknown_list:
        sid = q["spec_id"]
        if sid in spec_id_to_idx:
            valid_indices.append(spec_id_to_idx[sid])

    if not valid_indices:
        logging.warning("No valid unknown queries found in embeddings!")
        return {}

    logging.info(f"  Matched in embeddings: {len(valid_indices)}")

    # 提取子集
    unk_embs = test_embs[valid_indices]
    unk_ik14s = [test_meta["inchikeys_14"][i] for i in valid_indices]
    unk_smiles = [test_meta["smiles"][i] for i in valid_indices]
    unk_formulas = [test_meta["formulas"][i] for i in valid_indices]
    unk_mzs = test_meta["precursor_mzs"][valid_indices]

    # m/z 预过滤
    candidates_list = build_mz_candidate_map(unk_mzs, gallery_mzs, ppm=ppm)

    # 检索
    all_gallery_embs = reconstruct_embeddings(index)

    scores_list = []
    for q_idx in range(len(unk_embs)):
        cands = candidates_list[q_idx]
        if len(cands) == 0:
            scores_list.append(np.array([], dtype=np.float32))
            continue
        scores = all_gallery_embs[cands] @ unk_embs[q_idx]
        scores_list.append(scores)

    # 精确匹配率 (预期接近 0)
    exact_metrics = evaluate_retrieval(
        query_ik14s=unk_ik14s, query_smiles=unk_smiles,
        gallery_meta=gallery_meta, candidates_list=candidates_list,
        scores_list=scores_list, compute_tanimoto_flag=True,
    )

    # 开集指标 (Tanimoto, Same-Formula, Same-Scaffold)
    open_metrics = evaluate_open_set(
        query_smiles=unk_smiles, query_formulas=unk_formulas,
        gallery_meta=gallery_meta, candidates_list=candidates_list,
        scores_list=scores_list, top_k=5,
    )

    results = {
        "n_unknown_queries": len(valid_indices),
        "exact_match": exact_metrics,
        "open_set": {k: v for k, v in open_metrics.items() if not k.startswith("_")},
    }

    print_metrics_table("E3.1 Exact Match (expected ≈ 0)", exact_metrics)
    print_metrics_table("E3.1 Open-Set Quality", open_metrics)

    return results


# =============================================================================
# E3.2: PubChem 重排序
# =============================================================================

def exp3_2_pubchem_reranking(
    test_embs, test_meta, index, gallery_meta, gallery_mzs,
    pubchem: PubChemIndex, ppm=10.0, top_k_retrieve=50,
    alpha=0.7, beta=0.2, gamma=0.1,
    grid_search=False,
):
    """
    E3.2: PubChem 知识辅助重排序。

    Score_final = α * cosine + β * mass_consistency + γ * pubchem_known
    """
    logging.info("\n" + "=" * 60)
    logging.info("E3.2: PubChem-assisted Reranking")
    logging.info("=" * 60)

    query_mzs = test_meta["precursor_mzs"]
    query_ik14s = test_meta["inchikeys_14"]
    query_smiles = test_meta["smiles"]

    # 全量检索 Top-50
    candidates_list = build_mz_candidate_map(query_mzs, gallery_mzs, ppm=ppm)

    d = test_embs.shape[1]
    all_gallery_embs = reconstruct_embeddings(index)

    scores_list = []
    for q_idx in range(len(test_embs)):
        cands = candidates_list[q_idx]
        if len(cands) == 0:
            scores_list.append(np.array([], dtype=np.float32))
            continue
        scores = all_gallery_embs[cands] @ test_embs[q_idx]
        # 只保留 Top-K candidates
        if len(scores) > top_k_retrieve:
            top_idx = np.argsort(-scores)[:top_k_retrieve]
            candidates_list[q_idx] = cands[top_idx]
            scores_list.append(scores[top_idx])
        else:
            scores_list.append(scores)

    # --- 重排前指标 ---
    before_metrics = evaluate_retrieval(
        query_ik14s, query_smiles, gallery_meta,
        candidates_list, scores_list, compute_tanimoto_flag=True,
    )
    logging.info("Before reranking:")
    print_metrics_table("Before Reranking", before_metrics)

    # --- PubChem 重排序 ---
    def rerank(a, b, g):
        reranked_scores_list = []
        for q_idx in range(len(test_embs)):
            cands = candidates_list[q_idx]
            if len(cands) == 0:
                reranked_scores_list.append(np.array([], dtype=np.float32))
                continue

            cosine_scores = scores_list[q_idx]
            q_mz = float(query_mzs[q_idx])

            new_scores = np.zeros(len(cands), dtype=np.float32)
            for j, g_idx in enumerate(cands):
                meta_j = gallery_meta[g_idx]

                # 1. PubChem 已知?
                ik_j = meta_j.get("inchikey", "")
                pk_known = 1.0 if pubchem.is_known(ik_j) else 0.0

                # 2. 质量一致性
                g_mz = meta_j.get("precursor_mz", 0.0)
                if g_mz > 0:
                    mass_err_ppm = abs(g_mz - q_mz) / q_mz * 1e6
                    mass_ok = 1.0 if mass_err_ppm <= 5.0 else 0.0
                else:
                    mass_ok = 0.0

                new_scores[j] = a * cosine_scores[j] + b * mass_ok + g * pk_known

            reranked_scores_list.append(new_scores)
        return reranked_scores_list

    if grid_search:
        logging.info("Grid searching α, β, γ...")
        best_r1 = 0
        best_params = (alpha, beta, gamma)
        for a_val in [0.5, 0.6, 0.7, 0.8, 0.9]:
            for b_val in [0.05, 0.1, 0.15, 0.2, 0.3]:
                g_val = 1.0 - a_val - b_val
                if g_val < 0:
                    continue
                reranked = rerank(a_val, b_val, g_val)
                m = evaluate_retrieval(
                    query_ik14s, query_smiles, gallery_meta,
                    candidates_list, reranked, compute_tanimoto_flag=False,
                )
                if m["recall@1"] > best_r1:
                    best_r1 = m["recall@1"]
                    best_params = (a_val, b_val, g_val)
        alpha, beta, gamma = best_params
        logging.info(f"Best params: α={alpha}, β={beta}, γ={gamma}, R@1={best_r1:.4f}")

    reranked_scores_list = rerank(alpha, beta, gamma)

    # --- 重排后指标 ---
    after_metrics = evaluate_retrieval(
        query_ik14s, query_smiles, gallery_meta,
        candidates_list, reranked_scores_list, compute_tanimoto_flag=True,
    )
    logging.info("After reranking:")
    print_metrics_table("After Reranking", after_metrics)

    # 排名变化分析
    rank_improvements = []
    for q_idx in range(len(query_ik14s)):
        cands = candidates_list[q_idx]
        if len(cands) == 0:
            continue

        def find_rank(sc):
            order = np.argsort(-sc)
            q_ik = query_ik14s[q_idx]
            for r, g_idx in enumerate(cands[order]):
                g_ik = gallery_meta[g_idx].get("inchikey", "")[:14]
                if g_ik == q_ik:
                    return r + 1
            return len(cands) + 1

        rank_before = find_rank(scores_list[q_idx])
        rank_after = find_rank(reranked_scores_list[q_idx])
        rank_improvements.append(rank_before - rank_after)

    results = {
        "before": {k: v for k, v in before_metrics.items() if not k.startswith("_")},
        "after": {k: v for k, v in after_metrics.items() if not k.startswith("_")},
        "params": {"alpha": alpha, "beta": beta, "gamma": gamma},
        "rank_improvement_mean": float(np.mean(rank_improvements)) if rank_improvements else 0,
        "rank_improvement_median": float(np.median(rank_improvements)) if rank_improvements else 0,
    }

    return results


# =============================================================================
# E3.3: PubChem 覆盖度分析
# =============================================================================

def exp3_3_pubchem_coverage(test_meta, pubchem: PubChemIndex, ppm=10.0):
    """
    E3.3: 分析 NIST20 test 在 PubChem 中的覆盖情况。
    注意: PubChem 存储的是 monoisotopic mass, 查询用 precursor_mz 需先转换。
    """
    logging.info("\n" + "=" * 60)
    logging.info("E3.3: PubChem Coverage Analysis")
    logging.info("=" * 60)

    query_mzs = test_meta["precursor_mzs"]
    query_ik14s = test_meta["inchikeys_14"]
    query_adducts = test_meta.get("adduct_strs", ["[M+H]+"] * len(query_mzs))

    pubchem_candidate_counts = []
    query_in_pubchem = 0

    for q_idx in tqdm(range(len(query_mzs)), desc="PubChem coverage"):
        q_mz = float(query_mzs[q_idx])
        q_ik14 = query_ik14s[q_idx]
        q_adduct = query_adducts[q_idx] if q_idx < len(query_adducts) else "[M+H]+"

        # ① 正确答案是否在 PubChem 中?
        if pubchem.is_known(q_ik14):
            query_in_pubchem += 1

        # ② 将 precursor_mz 转换为 neutral mass 再查找 PubChem
        neutral_mass = precursor_to_neutral_mass(q_mz, q_adduct)
        cids = pubchem.search_by_mass_ppm(neutral_mass, ppm=ppm)
        pubchem_candidate_counts.append(len(cids))

    counts = np.array(pubchem_candidate_counts)

    results = {
        "n_queries": len(query_mzs),
        "query_in_pubchem": query_in_pubchem,
        "query_in_pubchem_rate": query_in_pubchem / len(query_mzs) if len(query_mzs) > 0 else 0,
        "pubchem_candidates_mean": float(counts.mean()),
        "pubchem_candidates_median": float(np.median(counts)),
        "pubchem_candidates_min": int(counts.min()) if len(counts) > 0 else 0,
        "pubchem_candidates_max": int(counts.max()) if len(counts) > 0 else 0,
        # 分布分段
        "candidates_0": int(np.sum(counts == 0)),
        "candidates_1_10": int(np.sum((counts >= 1) & (counts <= 10))),
        "candidates_11_100": int(np.sum((counts >= 11) & (counts <= 100))),
        "candidates_101_1000": int(np.sum((counts >= 101) & (counts <= 1000))),
        "candidates_1000+": int(np.sum(counts > 1000)),
        # 原始数据 (用于画图)
        "_candidate_counts": pubchem_candidate_counts,
    }

    print_metrics_table("E3.3 PubChem Coverage", results)
    return results


# =============================================================================
# 主流程
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="E3: Open-set + PubChem Reranking")
    parser.add_argument("--hdf5", type=str, required=True)
    parser.add_argument("--labels", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--index-dir", type=str, required=True)
    parser.add_argument("--index-config", type=str, default="E")
    parser.add_argument("--unknown-queries", type=str, required=True,
                        help="Path to e3_unknown_queries.json")
    parser.add_argument("--pubchem-index-dir", type=str, required=True,
                        help="Directory with PubChem pickle indices")
    parser.add_argument("--output-dir", type=str, default="experiments/ch5_e3")
    parser.add_argument("--ppm", type=float, default=10.0)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="cuda:1")
    parser.add_argument("--grid-search", action="store_true",
                        help="Grid search α,β,γ for reranking")
    parser.add_argument("--sub-experiments", type=str, default="1,2,3",
                        help="Which sub-experiments to run (comma-separated: 1,2,3)")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    sub_exps = [int(x.strip()) for x in args.sub_experiments.split(",")]

    # 编码查询
    test_embs, test_meta = encode_test_queries(
        args.checkpoint, args.hdf5, args.labels, device,
        args.batch_size, args.num_workers,
    )

    # 加载统一索引
    index, gallery_meta, gallery_mzs = load_faiss_index(
        args.index_dir, args.index_config
    )

    # 加载 PubChem
    pubchem = PubChemIndex(args.pubchem_index_dir) if (2 in sub_exps or 3 in sub_exps) else None

    all_results = {"index_config": args.index_config}

    # E3.1
    if 1 in sub_exps:
        r = exp3_1_unknown_retrieval(
            args.unknown_queries, test_embs, test_meta,
            index, gallery_meta, gallery_mzs, args.ppm,
        )
        all_results["e3_1_unknown_retrieval"] = r

    # E3.2
    if 2 in sub_exps:
        r = exp3_2_pubchem_reranking(
            test_embs, test_meta, index, gallery_meta, gallery_mzs,
            pubchem, ppm=args.ppm, grid_search=args.grid_search,
        )
        all_results["e3_2_pubchem_reranking"] = r

    # E3.3
    if 3 in sub_exps:
        r = exp3_3_pubchem_coverage(test_meta, pubchem, ppm=args.ppm)
        all_results["e3_3_pubchem_coverage"] = r

    # 保存
    save_results(all_results, str(output_dir), "e3_results.json")
    logging.info(f"\nE3 experiment complete! Results: {output_dir}")


if __name__ == "__main__":
    main()
