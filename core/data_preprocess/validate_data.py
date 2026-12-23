import fist_paths as _fp
"""
validate_data.py - 数据验证脚本

功能:
1. 验证HDF5文件结构完整性
2. 统计数据分布
3. 检查同分异构体区分能力
4. 生成验证报告

使用方法:
    python validate_data.py --hdf5-file ${FIST_LEGACY_ROOT}/SpectralVec/spectral_encoder_v3/data/nist20_processed.hdf5 --labels-file ${FIST_LEGACY_ROOT}/SpectralVec/spectral_encoder_v3/data/labels.tsv
"""

import argparse
import sys
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import h5py
from tqdm import tqdm


def validate_hdf5_structure(hdf5_path: Path) -> dict:
    """验证HDF5文件结构"""
    
    print("=" * 60)
    print("HDF5 Structure Validation")
    print("=" * 60)
    
    results = {"valid": True, "errors": [], "warnings": []}
    
    with h5py.File(hdf5_path, 'r') as f:
        # 检查全局属性
        print(f"\n[Attributes]")
        n_samples = f.attrs.get("n_samples", 0)
        version = f.attrs.get("version", "unknown")
        print(f"  n_samples: {n_samples}")
        print(f"  version: {version}")
        
        # 检查主要组
        print(f"\n[Groups]")
        for key in f.keys():
            print(f"  /{key}")
        
        if "samples" not in f:
            results["errors"].append("Missing /samples group")
            results["valid"] = False
        
        if "metadata" not in f:
            results["errors"].append("Missing /metadata group")
            results["valid"] = False
        
        # 检查samples
        if "samples" in f:
            samples_grp = f["samples"]
            sample_count = len(samples_grp.keys())
            print(f"\n[Samples]")
            print(f"  Total samples: {sample_count}")
            
            if sample_count != n_samples:
                results["warnings"].append(
                    f"n_samples mismatch: attr={n_samples}, actual={sample_count}"
                )
            
            # 检查第一个样本的结构
            if sample_count > 0:
                first_key = list(samples_grp.keys())[0]
                first_sample = samples_grp[first_key]
                print(f"\n[Sample Structure ({first_key})]")
                for ds_name in first_sample.keys():
                    ds = first_sample[ds_name]
                    print(f"    {ds_name}: shape={ds.shape}, dtype={ds.dtype}")
        
        # 检查metadata
        if "metadata" in f:
            metadata_grp = f["metadata"]
            print(f"\n[Metadata]")
            for key in metadata_grp.keys():
                ds = metadata_grp[key]
                print(f"    {key}: shape={ds.shape}, dtype={ds.dtype}")
    
    # 输出结果
    print(f"\n[Validation Result]")
    if results["errors"]:
        print(f"  Errors: {len(results['errors'])}")
        for err in results["errors"]:
            print(f"    - {err}")
    if results["warnings"]:
        print(f"  Warnings: {len(results['warnings'])}")
        for warn in results["warnings"]:
            print(f"    - {warn}")
    if results["valid"]:
        print("  Status: VALID ✓")
    else:
        print("  Status: INVALID ✗")
    
    return results


def analyze_labels(labels_path: Path) -> dict:
    """分析labels.tsv统计分布"""
    
    print("\n" + "=" * 60)
    print("Labels Analysis")
    print("=" * 60)
    
    df = pd.read_csv(labels_path, sep="\t")
    
    stats = {}
    
    # 基本统计
    print(f"\n[Basic Statistics]")
    print(f"  Total samples: {len(df)}")
    print(f"  Columns: {list(df.columns)}")
    
    stats["n_samples"] = len(df)
    
    # 化合物统计
    print(f"\n[Compound Statistics]")
    n_unique_inchikey = df["inchikey"].nunique()
    n_unique_inchikey_2d = df["inchikey_2d"].nunique()
    n_unique_smiles = df["smiles"].nunique()
    n_unique_scaffold = df["scaffold"].nunique()
    
    print(f"  Unique InChIKey (3D): {n_unique_inchikey}")
    print(f"  Unique InChIKey (2D): {n_unique_inchikey_2d}")
    print(f"  Unique SMILES: {n_unique_smiles}")
    print(f"  Unique Scaffolds: {n_unique_scaffold}")
    
    stats["n_unique_inchikey"] = n_unique_inchikey
    stats["n_unique_inchikey_2d"] = n_unique_inchikey_2d
    
    # 同分异构体分析
    print(f"\n[Isomer Analysis]")
    formula_counts = df.groupby("formula")["inchikey"].nunique()
    isomer_formulas = formula_counts[formula_counts > 1]
    
    print(f"  Formulas with multiple isomers: {len(isomer_formulas)}")
    print(f"  Total isomer samples: {df[df['formula'].isin(isomer_formulas.index)].shape[0]}")
    
    if len(isomer_formulas) > 0:
        print(f"\n  Top 10 formulas by isomer count:")
        for formula, count in isomer_formulas.sort_values(ascending=False).head(10).items():
            samples = df[df["formula"] == formula]
            print(f"    {formula}: {count} isomers, {len(samples)} samples")
    
    stats["n_isomer_formulas"] = len(isomer_formulas)
    
    # 加合物分布
    print(f"\n[Adduct Distribution]")
    adduct_counts = df["adduct"].value_counts()
    for adduct, count in adduct_counts.items():
        pct = count / len(df) * 100
        print(f"    {adduct}: {count} ({pct:.1f}%)")
    
    # 仪器分布
    print(f"\n[Instrument Distribution]")
    instrument_counts = df["instrument"].value_counts()
    for inst, count in instrument_counts.items():
        pct = count / len(df) * 100
        print(f"    {inst}: {count} ({pct:.1f}%)")
    
    # 碰撞能量分布
    print(f"\n[Collision Energy Distribution]")
    ce_valid = df["collision_energy"].dropna()
    if len(ce_valid) > 0:
        print(f"    Min: {ce_valid.min():.1f} eV")
        print(f"    Max: {ce_valid.max():.1f} eV")
        print(f"    Mean: {ce_valid.mean():.1f} eV")
        print(f"    Median: {ce_valid.median():.1f} eV")
    
    # 峰数分布
    print(f"\n[Peak Count Distribution]")
    print(f"    Min: {df['n_peaks'].min()}")
    print(f"    Max: {df['n_peaks'].max()}")
    print(f"    Mean: {df['n_peaks'].mean():.1f}")
    print(f"    Median: {df['n_peaks'].median():.1f}")
    
    # 质量分布
    print(f"\n[Mass Distribution]")
    print(f"    Min: {df['exact_mass'].min():.2f} Da")
    print(f"    Max: {df['exact_mass'].max():.2f} Da")
    print(f"    Mean: {df['exact_mass'].mean():.2f} Da")
    print(f"    Median: {df['exact_mass'].median():.2f} Da")
    
    return stats


def check_isomer_discrimination(labels_path: Path, hdf5_path: Path, n_samples: int = 5):
    """检查同分异构体的数据差异"""
    
    print("\n" + "=" * 60)
    print("Isomer Discrimination Check")
    print("=" * 60)
    
    df = pd.read_csv(labels_path, sep="\t")
    
    # 找到有多个异构体的分子式
    formula_counts = df.groupby("formula")["inchikey"].nunique()
    isomer_formulas = formula_counts[formula_counts > 1].index.tolist()
    
    if not isomer_formulas:
        print("  No isomers found in dataset.")
        return
    
    # 选择一个示例分子式
    example_formula = isomer_formulas[0]
    example_df = df[df["formula"] == example_formula].head(n_samples)
    
    print(f"\n[Example: {example_formula}]")
    print(f"  Found {len(example_df)} samples with this formula")
    
    with h5py.File(hdf5_path, 'r') as f:
        metadata = f["metadata"]
        spec_ids = [s.decode() if isinstance(s, bytes) else s for s in metadata["spec_ids"][:]]
        
        for _, row in example_df.iterrows():
            spec_id = row["spec_id"]
            idx = spec_ids.index(spec_id) if spec_id in spec_ids else -1
            
            print(f"\n  Sample: {spec_id}")
            print(f"    SMILES: {row['smiles']}")
            print(f"    InChIKey: {row['inchikey']}")
            print(f"    CE: {row['collision_energy']} eV")
            print(f"    n_peaks: {row['n_peaks']}")
            
            if idx >= 0:
                sample = f["samples"][f"sample_{idx}"]
                mzs = sample["mzs"][:]
                intensities = sample["intensities"][:]
                
                # 打印前5个最强峰
                top_idx = np.argsort(intensities)[-5:][::-1]
                print(f"    Top 5 peaks (m/z, intensity):")
                for i in top_idx:
                    print(f"      {mzs[i]:.4f}, {intensities[i]:.4f}")


def main():
    parser = argparse.ArgumentParser(description="Validate NIST20 processed data")
    parser.add_argument(
        "--hdf5-file",
        type=str,
        default=_fp.LEGACY_ROOT + '/SpectralVec/spectral_encoder_v3/data/nist20_processed.hdf5',
        help="Path to HDF5 file",
    )
    parser.add_argument(
        "--labels-file",
        type=str,
        default=_fp.LEGACY_ROOT + '/SpectralVec/spectral_encoder_v3/data/labels.tsv',
        help="Path to labels.tsv file",
    )
    args = parser.parse_args()
    
    hdf5_path = Path(args.hdf5_file)
    labels_path = Path(args.labels_file)
    
    # 检查文件存在
    if not hdf5_path.exists():
        print(f"Error: HDF5 file not found: {hdf5_path}")
        sys.exit(1)
    if not labels_path.exists():
        print(f"Error: Labels file not found: {labels_path}")
        sys.exit(1)
    
    # 执行验证
    hdf5_results = validate_hdf5_structure(hdf5_path)
    label_stats = analyze_labels(labels_path)
    check_isomer_discrimination(labels_path, hdf5_path)
    
    print("\n" + "=" * 60)
    print("Validation Complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
