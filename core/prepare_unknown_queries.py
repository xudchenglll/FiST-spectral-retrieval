"""
prepare_unknown_queries.py - 筛选 "未知化合物" 查询集 (E3 实验用)

功能:
    从 NIST20 test split 中筛选出 InChIKey14 既不在 NIST20 train
    也不在 HMDB 参考库中的谱图，作为 "真正未知" 的查询集。

输入:
    - NIST20 HDF5 + labels (含 split 列)
    - HMDB processed HDF5 (preprocess_hmdb_preds.py 生成)

输出:
    - e3_unknown_queries.json: 未知查询列表

使用方法:
    python prepare_unknown_queries.py \
        --nist-hdf5 /path/to/nist20_processed.hdf5 \
        --nist-labels /path/to/labels_with_split.tsv \
        --hmdb-hdf5 /path/to/hmdb_processed.hdf5 \
        --output /path/to/e3_unknown_queries.json
"""

import os
import sys
import json
import argparse
import logging
from collections import defaultdict

import numpy as np
import pandas as pd
import h5py
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)


def get_inchikey14_set_from_nist(hdf5_path, labels_path, split):
    """
    从 NIST20 的指定 split 中提取所有 InChIKey14。
    仅读取 metadata，不加载谱图数据。
    """
    logging.info(f"Extracting InChIKey14 from NIST20 split='{split}'...")

    labels_df = pd.read_csv(labels_path, sep="\t")
    if "split" not in labels_df.columns:
        logging.error("labels 文件缺少 'split' 列")
        return set()

    split_ids = set(labels_df[labels_df["split"] == split]["spec_id"].tolist())

    with h5py.File(hdf5_path, "r") as f:
        meta = f["metadata"]
        spec_ids = [
            s.decode() if isinstance(s, bytes) else s
            for s in meta["spec_ids"][:]
        ]
        inchikeys = [
            s.decode() if isinstance(s, bytes) else s
            for s in meta["inchikeys"][:]
        ]

    ik14_set = set()
    for sid, ik in zip(spec_ids, inchikeys):
        if sid in split_ids:
            ik14 = ik[:14] if len(ik) >= 14 else ik
            if ik14:
                ik14_set.add(ik14)

    logging.info(f"  {split}: {len(ik14_set):,} unique InChIKey14")
    return ik14_set


def get_inchikey14_set_from_hmdb(hmdb_hdf5_path):
    """
    从 HMDB processed HDF5 中提取所有 InChIKey14。
    兼容两种格式:
        1. PiST 格式: /metadata/inchikeys (由 preprocess_hmdb_preds.py 生成)
        2. ICEBERG 原始格式: 顶层 key 包含 InChIKey
    """
    logging.info(f"Extracting InChIKey14 from HMDB: {hmdb_hdf5_path}")

    if not os.path.exists(hmdb_hdf5_path):
        logging.warning(f"HMDB file not found: {hmdb_hdf5_path}")
        return set()

    ik14_set = set()

    with h5py.File(hmdb_hdf5_path, "r") as f:
        # 尝试 PiST 格式
        if "metadata" in f and "inchikeys" in f["metadata"]:
            inchikeys = [
                s.decode() if isinstance(s, bytes) else s
                for s in f["metadata"]["inchikeys"][:]
            ]
            for ik in inchikeys:
                ik14 = ik[:14] if len(ik) >= 14 else ik
                if ik14:
                    ik14_set.add(ik14)
        else:
            # ICEBERG 原始格式: 顶层 key 可能是 pred_hmdb_xxx 或 InChIKey
            for key in f.keys():
                # 尝试从 attrs 获取 InChIKey
                grp = f[key]
                if isinstance(grp, h5py.Group):
                    for sub_key in grp.keys():
                        sub = grp[sub_key]
                        if isinstance(sub, h5py.Group):
                            ik = sub.attrs.get("ikey", b"")
                            if isinstance(ik, bytes):
                                ik = ik.decode()
                            if ik:
                                ik14_set.add(ik[:14])
                        # 如果 sub_key 本身看起来像 InChIKey
                        elif len(sub_key) >= 14 and sub_key.isalpha():
                            ik14_set.add(sub_key[:14])

    logging.info(f"  HMDB: {len(ik14_set):,} unique InChIKey14")
    return ik14_set


def prepare_unknown_queries(
    nist_hdf5_path,
    nist_labels_path,
    hmdb_hdf5_path,
    output_path,
):
    """
    主流程: 筛选未知查询集
    """
    # 1. NIST20 train InChIKey14
    train_ik14 = get_inchikey14_set_from_nist(
        nist_hdf5_path, nist_labels_path, "train"
    )

    # val 也算已知
    val_ik14 = get_inchikey14_set_from_nist(
        nist_hdf5_path, nist_labels_path, "val"
    )
    known_nist = train_ik14 | val_ik14

    # 2. HMDB InChIKey14
    hmdb_ik14 = get_inchikey14_set_from_hmdb(hmdb_hdf5_path)

    # 3. 合并已知集合
    all_known = known_nist | hmdb_ik14
    logging.info(f"\nKnown compounds: NIST={len(known_nist):,}, HMDB={len(hmdb_ik14):,}, "
                 f"Total unique={len(all_known):,}")

    # 4. 从 test split 筛选未知查询
    logging.info("Filtering NIST20 test queries...")

    labels_df = pd.read_csv(nist_labels_path, sep="\t")
    test_ids = set(labels_df[labels_df["split"] == "test"]["spec_id"].tolist())

    with h5py.File(nist_hdf5_path, "r") as f:
        meta = f["metadata"]
        spec_ids = [
            s.decode() if isinstance(s, bytes) else s
            for s in meta["spec_ids"][:]
        ]
        inchikeys = [
            s.decode() if isinstance(s, bytes) else s
            for s in meta["inchikeys"][:]
        ]
        smiles_list = [
            s.decode() if isinstance(s, bytes) else s
            for s in meta["smiles"][:]
        ]
        formulas = [
            s.decode() if isinstance(s, bytes) else s
            for s in meta["formulas"][:]
        ]
        precursor_mzs = meta["precursor_mzs"][:]
        collision_energies = meta["collision_energies"][:]

    unknown_queries = []
    test_total = 0

    for i, sid in enumerate(spec_ids):
        if sid not in test_ids:
            continue
        test_total += 1

        ik = inchikeys[i]
        ik14 = ik[:14] if len(ik) >= 14 else ik

        if ik14 not in all_known:
            unknown_queries.append({
                "spec_id": sid,
                "index": i,
                "inchikey": ik,
                "inchikey14": ik14,
                "smiles": smiles_list[i],
                "formula": formulas[i],
                "precursor_mz": float(precursor_mzs[i]),
                "collision_energy": float(collision_energies[i]),
            })

    logging.info(f"\nResults:")
    logging.info(f"  Total test queries: {test_total:,}")
    logging.info(f"  Unknown queries (not in train/val/HMDB): {len(unknown_queries):,}")
    logging.info(f"  Unknown ratio: {len(unknown_queries) / max(test_total, 1):.1%}")

    # 5. 保存
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(unknown_queries, f, indent=2)
    logging.info(f"  Saved: {output_path}")

    # 6. 统计分子式分布
    from collections import Counter
    formula_counts = Counter(q["formula"] for q in unknown_queries)
    logging.info(f"\n  Top-10 formulas in unknown queries:")
    for formula, cnt in formula_counts.most_common(10):
        logging.info(f"    {formula}: {cnt}")

    return unknown_queries


def main():
    parser = argparse.ArgumentParser(
        description="Prepare unknown compound queries for E3 experiment"
    )
    parser.add_argument(
        "--nist-hdf5", type=str, required=True,
        help="Path to NIST20 processed HDF5",
    )
    parser.add_argument(
        "--nist-labels", type=str, required=True,
        help="Path to labels_with_split.tsv",
    )
    parser.add_argument(
        "--hmdb-hdf5", type=str, required=True,
        help="Path to HMDB processed HDF5 (from preprocess_hmdb_preds.py)",
    )
    parser.add_argument(
        "--output", type=str, default="data/e3_unknown_queries.json",
        help="Output JSON path",
    )
    args = parser.parse_args()

    prepare_unknown_queries(
        args.nist_hdf5,
        args.nist_labels,
        args.hmdb_hdf5,
        args.output,
    )


if __name__ == "__main__":
    main()