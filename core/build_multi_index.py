"""
build_multi_index.py - 构建多源 FAISS 索引 (用于 E2 实验)

配置:
    A: NIST20 Real only
    B: NIST20 Real + NIST20 Predicted (No Adapter)
    C: NIST20 Real + NIST20 Predicted (With Adapter)
    D: NIST20 Real + HMDB Predicted (With Adapter)
    E: NIST20 Real + NIST20 Predicted (Adapter) + HMDB Predicted (Adapter)

使用方法:
    python build_multi_index.py --nist-real-prefix ${FIST_LEGACY_ROOT}/SpectralVec/spectral_encoder_v3/outputs/cache/nist20_train --nist-pred-raw-prefix ${FIST_LEGACY_ROOT}/SpectralVec/spectral_encoder_v3/outputs/cache/nist_pred_raw --nist-pred-adapter-prefix ${FIST_LEGACY_ROOT}/SpectralVec/spectral_encoder_v3/outputs/cache/nist_pred_adapter --hmdb-pred-adapter-prefix ${FIST_LEGACY_ROOT}/SpectralVec/spectral_encoder_v3/outputs/cache/hmdb_pred_adapter_adapted --output-dir ${FIST_LEGACY_ROOT}/SpectralVec/spectral_encoder_v3/outputs/indices_e2 --config all --exclude-labels ${FIST_LEGACY_ROOT}/SpectralVec/spectral_encoder_v3/data/labels_with_split.tsv --exclude-split test --smart-filter --nist-real-meta ${FIST_LEGACY_ROOT}/SpectralVec/spectral_encoder_v3/outputs/cache/nist20_train_meta.json
"""


import os
import sys
import json
import argparse
import logging
import time

import numpy as np
from tqdm import tqdm

try:
    import faiss
except ImportError:
    print("FAISS 未安装。请运行: pip install faiss-cpu (或 faiss-gpu)")
    sys.exit(1)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)


# =====================================================================
# 智能过滤: 仅排除 test∩train 重叠化合物的预测谱图
# =====================================================================

def load_exclude_inchikeys(labels_path, split="test"):
    """
    从 labels_with_split.tsv 中加载指定 split 的所有 InChIKey 前 14 位。
    (保留原函数签名，供兼容调用)
    """
    import pandas as pd

    logging.info(f"Loading exclude list: split='{split}' from {labels_path}")
    df = pd.read_csv(labels_path, sep="\t")

    ik_col = None
    for col in ["inchikey", "InChIKey", "INCHIKEY", "inchi_key"]:
        if col in df.columns:
            ik_col = col
            break

    if ik_col is None:
        logging.warning("No inchikey column in labels. Trying spec_id based exclusion.")
        exclude_spec_ids = set(df[df["split"] == split]["spec_id"].tolist())
        return None, exclude_spec_ids

    split_df = df[df["split"] == split]
    exclude_ik14 = set(split_df[ik_col].str[:14].unique())

    logging.info(f"  Total {len(exclude_ik14)} unique InChIKey14 compounds in '{split}' split")
    logging.info(f"  (covering {len(split_df)} spectra)")

    return exclude_ik14, None


def load_smart_exclude(labels_path, nist_real_meta_path, exclude_split="test"):
    """
    智能过滤: 仅排除 test ∩ train 重叠化合物的预测谱图。

    原理:
      ICEBERG 从分子结构 (SMILES) 预测谱图, 不依赖实验谱图。
      对于训练集中已有真实谱图的化合物, 再加入其预测谱图会造成
      不公平的双重覆盖; 但对于训练集中没有真实谱图的化合物,
      预测谱图是唯一的覆盖手段, 是系统扩展化合物覆盖的核心价值。

    过滤规则:
      exclude = test_ik14 ∩ train_ik14  (已有真实谱图, 排除预测)
      keep    = test_ik14 - train_ik14  (仅靠预测谱图覆盖, 保留)

    Args:
        labels_path: labels_with_split.tsv
        nist_real_meta_path: nist20_train_meta.json
        exclude_split: split 名称 (默认 "test")

    Returns:
        exclude_ik14: set, 需要从预测谱图中排除的 InChIKey14
        pred_only_ik14: set, 仅靠预测谱图覆盖的测试化合物
    """
    import pandas as pd

    logging.info(f"Loading SMART exclude list (overlap-only filtering)")

    # 1. test split
    df = pd.read_csv(labels_path, sep="\t")
    ik_col = None
    for col in ["inchikey", "InChIKey", "INCHIKEY", "inchi_key"]:
        if col in df.columns:
            ik_col = col
            break
    if ik_col is None:
        logging.error("No inchikey column found in labels!")
        return set(), set()

    test_df = df[df["split"] == exclude_split]
    test_ik14 = set(test_df[ik_col].str[:14].unique())
    logging.info(f"  Test compounds: {len(test_ik14)} unique InChIKey14")

    # 2. train (nist_real) 的 InChIKey14
    if not os.path.exists(nist_real_meta_path):
        logging.error(f"  nist_real meta not found: {nist_real_meta_path}")
        logging.warning("  Falling back to full test exclusion")
        return test_ik14, set()

    with open(nist_real_meta_path, "r") as f:
        nist_real_meta = json.load(f)
    train_ik14 = set()
    for m in nist_real_meta:
        ik = m.get("inchikey", "")
        if len(ik) >= 14:
            train_ik14.add(ik[:14])
    logging.info(f"  Train compounds (nist_real): {len(train_ik14)} unique InChIKey14")

    # 3. 计算
    overlap = test_ik14 & train_ik14
    pred_only = test_ik14 - train_ik14

    logging.info(f"  test ∩ train (EXCLUDE from pred): {len(overlap)} compounds")
    logging.info(f"  test - train (KEEP in pred, new coverage): {len(pred_only)} compounds")

    return overlap, pred_only


def filter_by_inchikey(embs, meta, exclude_ik14, source_tag):
    """
    从嵌入和元数据中过滤掉 exclude_ik14 中的化合物。
    
    Returns:
        filtered_embs, filtered_meta, n_removed
    """
    if exclude_ik14 is None or len(exclude_ik14) == 0:
        return embs, meta, 0
    
    keep_mask = []
    for m in meta:
        ik = m.get("inchikey", "")
        ik14 = ik[:14] if len(ik) >= 14 else ik
        keep_mask.append(ik14 not in exclude_ik14)
    
    keep_mask = np.array(keep_mask, dtype=bool)
    n_removed = int((~keep_mask).sum())
    n_kept = int(keep_mask.sum())
    
    if n_removed > 0:
        logging.info(f"  [{source_tag}] Filtered: {n_removed:,} removed "
                     f"(leaked test compounds), {n_kept:,} kept")
        
        # 统计被移除的化合物数
        removed_ik14s = set()
        for i, m in enumerate(meta):
            if not keep_mask[i]:
                removed_ik14s.add(m.get("inchikey", "")[:14])
        logging.info(f"  [{source_tag}] Removed compounds: {len(removed_ik14s)} unique InChIKey14")
    else:
        logging.info(f"  [{source_tag}] No leaked compounds found, all {n_kept:,} kept")
    
    filtered_embs = embs[keep_mask]
    filtered_meta = [m for m, k in zip(meta, keep_mask) if k]
    
    return filtered_embs, filtered_meta, n_removed


def load_embeddings_and_meta(prefix):
    """
    加载嵌入向量和元数据。

    期望文件:
        {prefix}.npy        - embeddings (N, D) float32
        {prefix}_meta.json  - metadata list[dict]

    Returns:
        embeddings: (N, D) float32, L2-normalized
        metadata: list[dict]
    """
    emb_path = f"{prefix}.npy"
    meta_path = f"{prefix}_meta.json"

    if not os.path.exists(emb_path):
        raise FileNotFoundError(f"Embeddings not found: {emb_path}")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"Metadata not found: {meta_path}")

    logging.info(f"Loading: {emb_path}")
    embs = np.load(emb_path).astype(np.float32)

    logging.info(f"Loading: {meta_path}")
    with open(meta_path, "r") as f:
        meta = json.load(f)

    if len(embs) != len(meta):
        raise ValueError(
            f"Size mismatch: {len(embs)} embeddings vs {len(meta)} metadata entries "
            f"in {prefix}"
        )

    # L2 normalize for cosine similarity via inner product
    norms = np.linalg.norm(embs, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-8)
    embs = embs / norms

    logging.info(f"  Shape: {embs.shape}, metadata entries: {len(meta)}")
    return embs, meta


def build_faiss_index(embeddings, use_ivf=False, nlist=4096):
    """
    构建 FAISS 内积索引。
    """
    n, d = embeddings.shape
    logging.info(f"Building FAISS index: N={n:,}, D={d}")

    if use_ivf and n > 100000:
        quantizer = faiss.IndexFlatIP(d)
        index = faiss.IndexIVFFlat(quantizer, d, min(nlist, n // 10),
                                    faiss.METRIC_INNER_PRODUCT)
        logging.info(f"  Training IVF (nlist={min(nlist, n // 10)})...")
        index.train(embeddings)
        index.nprobe = 64
    else:
        index = faiss.IndexFlatIP(d)

    batch_size = 100000
    for i in tqdm(range(0, n, batch_size), desc="Adding to FAISS"):
        index.add(embeddings[i : i + batch_size])

    logging.info(f"  Index built: {index.ntotal:,} vectors")
    return index


def process_config(config_name, sources, output_dir, use_ivf=False,
                   exclude_ik14=None):
    """
    构建一个索引配置。

    Args:
        config_name: 配置名 (A/B/C/D/E)
        sources: list of (prefix_path, source_tag)
        output_dir: 输出目录
        use_ivf: 是否使用 IVF
        exclude_ik14: set of InChIKey14 to exclude (test compounds)
    """
    logging.info(f"\n{'=' * 60}")
    logging.info(f"Building Config: {config_name}")
    logging.info(f"{'=' * 60}")

    all_embs = []
    all_meta = []
    embed_dim = None
    total_removed = 0

    for prefix, tag in sources:
        try:
            embs, meta = load_embeddings_and_meta(prefix)
        except (FileNotFoundError, ValueError) as e:
            logging.error(f"Failed to load source '{tag}' ({prefix}): {e}")
            return

        # 检查维度一致性
        if embed_dim is None:
            embed_dim = embs.shape[1]
        elif embs.shape[1] != embed_dim:
            logging.error(
                f"Dimension mismatch: expected {embed_dim}, got {embs.shape[1]} "
                f"from {prefix}"
            )
            return

        # ============================================================
        # 关键修改: 对预测谱图源进行泄漏过滤
        # nist_real 不需要过滤 (它本身就是 train split)
        # 只对 pred 类的源过滤
        # ============================================================
        if exclude_ik14 and "pred" in tag:
            embs, meta, n_removed = filter_by_inchikey(
                embs, meta, exclude_ik14, tag
            )
            total_removed += n_removed
            if len(embs) == 0:
                logging.warning(f"  [{tag}] All vectors removed after filtering! Skipping source.")
                continue

        # 标记数据来源
        for m in meta:
            m["source_tag"] = tag

        all_embs.append(embs)
        all_meta.extend(meta)

    if not all_embs:
        logging.error("No valid sources. Skipping.")
        return

    final_embs = np.vstack(all_embs)
    assert len(final_embs) == len(all_meta)

    logging.info(f"Total vectors: {len(final_embs):,}, dim: {final_embs.shape[1]}")
    if total_removed > 0:
        logging.info(f"Total leaked vectors removed: {total_removed:,}")

    # 构建索引
    t0 = time.time()
    index = build_faiss_index(final_embs, use_ivf=use_ivf)
    dt = time.time() - t0

    # 保存
    idx_path = os.path.join(output_dir, f"{config_name}_index.faiss")
    meta_path = os.path.join(output_dir, f"{config_name}_meta.json")
    mz_path = os.path.join(output_dir, f"{config_name}_precursor_mz.npy")

    faiss.write_index(index, idx_path)
    logging.info(f"  Saved index: {idx_path}")

    with open(meta_path, "w") as f:
        json.dump(all_meta, f)
    logging.info(f"  Saved metadata: {meta_path}")

    mz_array = np.array(
        [m.get("precursor_mz", 0.0) for m in all_meta], dtype=np.float32
    )
    np.save(mz_path, mz_array)
    logging.info(f"  Saved precursor_mz index: {mz_path}")

    # 来源统计
    from collections import Counter
    tag_counts = Counter(m["source_tag"] for m in all_meta)
    for tag, cnt in tag_counts.items():
        logging.info(f"    [{tag}] {cnt:,} vectors")

    # 保存过滤统计 (用于论文记录)
    stats = {
        "config": config_name,
        "total_vectors": len(final_embs),
        "leaked_removed": total_removed,
        "source_composition": dict(tag_counts),
        "build_time_sec": round(dt, 1),
    }
    stats_path = os.path.join(output_dir, f"{config_name}_build_stats.json")
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)

    logging.info(f"  Build time: {dt:.1f}s")


# =============================================================================
# 索引配置定义
# =============================================================================

CONFIG_DESCRIPTIONS = {
    "A": "NIST20 Real only (baseline)",
    "B": "NIST20 Real + NIST20 Predicted (No Adapter)",
    "C": "NIST20 Real + NIST20 Predicted (With Adapter)",
    "D": "NIST20 Real + HMDB Predicted (With Adapter)",
    "E": "NIST20 Real + NIST20 Pred (Adapter) + HMDB Pred (Adapter)",
}


def main():
    parser = argparse.ArgumentParser(
        description="Build multi-source FAISS indices for E2 experiment",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="\n".join(f"  {k}: {v}" for k, v in CONFIG_DESCRIPTIONS.items()),
    )

    parser.add_argument(
        "--nist-real-prefix", type=str, required=True,
        help="Prefix for NIST20 train real embeddings (.npy + _meta.json)",
    )
    parser.add_argument(
        "--nist-pred-raw-prefix", type=str, default=None,
        help="Prefix for NIST20 predicted embeddings (No Adapter)",
    )
    parser.add_argument(
        "--nist-pred-adapter-prefix", type=str, default=None,
        help="Prefix for NIST20 predicted embeddings (With Adapter)",
    )
    parser.add_argument(
        "--hmdb-pred-adapter-prefix", type=str, default=None,
        help="Prefix for HMDB predicted embeddings (With Adapter)",
    )
    parser.add_argument(
        "--output-dir", type=str, default="outputs/indices_e2",
        help="Directory to save indices",
    )
    parser.add_argument(
        "--config", type=str, default="all",
        choices=["all", "A", "B", "C", "D", "E"],
        help="Which configuration(s) to build",
    )
    parser.add_argument(
        "--use-ivf", action="store_true",
        help="Use IVF approximate index (for large datasets)",
    )
    # ============================================================
    # 新增参数: 泄漏过滤
    # ============================================================
    parser.add_argument(
        "--exclude-labels", type=str, default=None,
        help="Path to labels_with_split.tsv for leak filtering",
    )
    parser.add_argument(
        "--exclude-split", type=str, default="test",
        help="Which split's compounds to exclude from predicted spectra (default: test)",
    )
    parser.add_argument(
        "--smart-filter", action="store_true",
        help="Smart filtering: only exclude test∩train overlap from pred "
             "(keep test-only compounds in pred for genuine coverage expansion). "
             "Requires --nist-real-meta.",
    )
    parser.add_argument(
        "--nist-real-meta", type=str, default=None,
        help="Path to nist20_train_meta.json (required for --smart-filter)",
    )

    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # ============================================================
    # 加载排除列表
    # ============================================================
    exclude_ik14 = None
    if args.exclude_labels:
        if args.smart_filter:
            # 智能过滤: 仅排除 test∩train 重叠
            meta_path = args.nist_real_meta
            if meta_path is None:
                # 自动推断路径
                meta_path = args.nist_real_prefix + "_meta.json"
            exclude_ik14, pred_only_ik14 = load_smart_exclude(
                args.exclude_labels, meta_path, args.exclude_split
            )
            logging.info(f"SMART filter: exclude {len(exclude_ik14)} overlap compounds, "
                         f"keep {len(pred_only_ik14)} pred-only compounds in index")
        else:
            # 原始过滤: 排除全部 test 化合物
            exclude_ik14, _ = load_exclude_inchikeys(
                args.exclude_labels, args.exclude_split
            )
        if exclude_ik14:
            logging.info(f"Will exclude {len(exclude_ik14)} InChIKey14 "
                         f"from predicted spectra sources")
    else:
        logging.warning(
            "WARNING: --exclude-labels not provided! "
            "Predicted spectra will NOT be filtered."
        )

    # 定义配置
    config_defs = {
        "A": [(args.nist_real_prefix, "nist_real")],
    }

    if args.nist_pred_adapter_prefix:
        config_defs["B"] = [
            (args.nist_real_prefix, "nist_real"),
            (args.nist_pred_adapter_prefix, "nist_pred_no_adapter"),
        ]

    if args.nist_pred_raw_prefix:
        config_defs["C"] = [
            (args.nist_real_prefix, "nist_real"),
            (args.nist_pred_raw_prefix, "nist_pred_adapter"),
        ]

    if args.hmdb_pred_adapter_prefix:
        config_defs["D"] = [
            (args.nist_real_prefix, "nist_real"),
            (args.hmdb_pred_adapter_prefix, "hmdb_pred_adapter"),
        ]

    if args.nist_pred_raw_prefix and args.hmdb_pred_adapter_prefix:
        config_defs["E"] = [
            (args.nist_real_prefix, "nist_real"),
            (args.nist_pred_raw_prefix, "nist_pred_adapter"),
            (args.hmdb_pred_adapter_prefix, "hmdb_pred_adapter"),
        ]

    # 构建
    configs_to_build = (
        sorted(config_defs.keys()) if args.config == "all" else [args.config]
    )

    for c in configs_to_build:
        if c not in config_defs:
            logging.warning(
                f"Config {c} requires source prefixes not provided. Skipping."
            )
            continue
        logging.info(f"\nConfig {c}: {CONFIG_DESCRIPTIONS.get(c, '')}")
        process_config(
            c, config_defs[c], args.output_dir,
            use_ivf=args.use_ivf,
            exclude_ik14=exclude_ik14,
        )

    logging.info("\nAll configurations built!")


if __name__ == "__main__":
    main()