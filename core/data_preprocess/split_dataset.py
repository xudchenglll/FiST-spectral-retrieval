import fist_paths as _fp
"""
split_dataset.py - 基于Scaffold的数据集划分脚本

功能:
1. 按Murcko Scaffold进行分层划分 (防止骨架泄露)
2. 生成train/val/test划分文件
3. 支持自定义划分比例

使用方法:
    python split_dataset.py --labels-file ${FIST_LEGACY_ROOT}/SpectralVec/spectral_encoder_v3/data/labels.tsv --output-dir ${FIST_LEGACY_ROOT}/SpectralVec/spectral_encoder_v3/data --train-ratio 0.8 --val-ratio 0.1 --test-ratio 0.1
"""

import argparse
import sys
from pathlib import Path
from collections import defaultdict
import random

import numpy as np
import pandas as pd
from tqdm import tqdm


def scaffold_split(
    df: pd.DataFrame,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> pd.DataFrame:
    """
    基于Scaffold的数据集划分
    
    策略:
    1. 按Scaffold分组
    2. 随机分配整个Scaffold组到train/val/test
    3. 尽量接近目标比例
    
    返回:
        带有 'split' 列的DataFrame
    """
    
    random.seed(seed)
    np.random.seed(seed)
    
    # 获取所有scaffolds及其样本
    scaffold_to_indices = defaultdict(list)
    for idx, row in df.iterrows():
        scaffold = row["scaffold"] if pd.notna(row["scaffold"]) else f"_empty_{idx}"
        scaffold_to_indices[scaffold].append(idx)
    
    scaffolds = list(scaffold_to_indices.keys())
    random.shuffle(scaffolds)
    
    n_total = len(df)
    n_train_target = int(n_total * train_ratio)
    n_val_target = int(n_total * val_ratio)
    
    train_indices = []
    val_indices = []
    test_indices = []
    
    n_train = 0
    n_val = 0
    
    for scaffold in tqdm(scaffolds, desc="Splitting by scaffold"):
        indices = scaffold_to_indices[scaffold]
        
        if n_train < n_train_target:
            train_indices.extend(indices)
            n_train += len(indices)
        elif n_val < n_val_target:
            val_indices.extend(indices)
            n_val += len(indices)
        else:
            test_indices.extend(indices)
    
    # 创建split列
    df = df.copy()
    df["split"] = "test"  # 默认
    df.loc[train_indices, "split"] = "train"
    df.loc[val_indices, "split"] = "val"
    
    return df


def random_split(
    df: pd.DataFrame,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> pd.DataFrame:
    """
    简单随机划分 (用于对比)
    """
    
    np.random.seed(seed)
    
    n_total = len(df)
    indices = np.arange(n_total)
    np.random.shuffle(indices)
    
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)
    
    train_indices = indices[:n_train]
    val_indices = indices[n_train:n_train + n_val]
    test_indices = indices[n_train + n_val:]
    
    df = df.copy()
    df["split"] = "test"
    df.loc[train_indices, "split"] = "train"
    df.loc[val_indices, "split"] = "val"
    
    return df


def check_scaffold_leakage(df: pd.DataFrame) -> dict:
    """检查Scaffold泄露情况"""
    
    train_scaffolds = set(df[df["split"] == "train"]["scaffold"].dropna())
    val_scaffolds = set(df[df["split"] == "val"]["scaffold"].dropna())
    test_scaffolds = set(df[df["split"] == "test"]["scaffold"].dropna())
    
    train_val_overlap = train_scaffolds & val_scaffolds
    train_test_overlap = train_scaffolds & test_scaffolds
    val_test_overlap = val_scaffolds & test_scaffolds
    
    return {
        "train_scaffolds": len(train_scaffolds),
        "val_scaffolds": len(val_scaffolds),
        "test_scaffolds": len(test_scaffolds),
        "train_val_overlap": len(train_val_overlap),
        "train_test_overlap": len(train_test_overlap),
        "val_test_overlap": len(val_test_overlap),
    }


def main():
    parser = argparse.ArgumentParser(description="Split dataset by scaffold")
    parser.add_argument(
        "--labels-file",
        type=str,
        default=_fp.LEGACY_ROOT + '/SpectralVec/spectral_encoder_v3/data/labels.tsv',
        help="Path to labels.tsv file",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=_fp.LEGACY_ROOT + '/SpectralVec/spectral_encoder_v3/data',
        help="Output directory",
    )
    parser.add_argument("--train-ratio", type=float, default=0.8, help="Train ratio")
    parser.add_argument("--val-ratio", type=float, default=0.1, help="Val ratio")
    parser.add_argument("--test-ratio", type=float, default=0.1, help="Test ratio")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()
    
    # 检查比例
    total_ratio = args.train_ratio + args.val_ratio + args.test_ratio
    if abs(total_ratio - 1.0) > 0.001:
        print(f"Warning: Ratios sum to {total_ratio}, not 1.0")
    
    # 读取labels
    labels_path = Path(args.labels_file)
    if not labels_path.exists():
        print(f"Error: File not found: {labels_path}")
        sys.exit(1)
    
    df = pd.read_csv(labels_path, sep="\t")
    print(f"Loaded {len(df)} samples")
    
    # Scaffold划分
    print("\nPerforming scaffold-based split...")
    df_split = scaffold_split(
        df,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )
    
    # 统计
    split_counts = df_split["split"].value_counts()
    print(f"\n[Split Statistics]")
    for split_name in ["train", "val", "test"]:
        count = split_counts.get(split_name, 0)
        pct = count / len(df_split) * 100
        print(f"  {split_name}: {count} ({pct:.1f}%)")
    
    # 检查泄露
    leakage = check_scaffold_leakage(df_split)
    print(f"\n[Scaffold Leakage Check]")
    print(f"  Train scaffolds: {leakage['train_scaffolds']}")
    print(f"  Val scaffolds: {leakage['val_scaffolds']}")
    print(f"  Test scaffolds: {leakage['test_scaffolds']}")
    print(f"  Train-Val overlap: {leakage['train_val_overlap']}")
    print(f"  Train-Test overlap: {leakage['train_test_overlap']}")
    print(f"  Val-Test overlap: {leakage['val_test_overlap']}")
    
    if leakage['train_val_overlap'] == 0 and leakage['train_test_overlap'] == 0:
        print("  ✓ No scaffold leakage detected!")
    else:
        print("  ⚠ Scaffold leakage detected!")
    
    # 保存
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 保存完整的带split列的labels
    output_labels = output_dir / "labels_with_split.tsv"
    df_split.to_csv(output_labels, sep="\t", index=False)
    print(f"\nSaved: {output_labels}")
    
    # 保存划分文件 (只包含spec_id和split)
    output_split = output_dir / "scaffold_splits.tsv"
    df_split[["spec_id", "scaffold", "split"]].to_csv(output_split, sep="\t", index=False)
    print(f"Saved: {output_split}")
    
    # 分别保存各子集的spec_id
    for split_name in ["train", "val", "test"]:
        split_ids = df_split[df_split["split"] == split_name]["spec_id"].tolist()
        split_file = output_dir / f"{split_name}_ids.txt"
        with open(split_file, "w") as f:
            f.write("\n".join(split_ids))
        print(f"Saved: {split_file} ({len(split_ids)} samples)")
    
    print("\nDone!")


if __name__ == "__main__":
    main()
