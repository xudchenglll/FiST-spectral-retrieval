import fist_paths as _fp
"""
dataset_statistics.py - 论文2.1.2节所需的数据集统计脚本

用法:
    python dataset_statistics.py

输出: 打印所有统计数据，可直接用于论文撰写
"""

import pandas as pd
import numpy as np
from collections import Counter

# =====================================================================
# 路径配置 (根据你的服务器实际路径修改)
# =====================================================================
NIST20_LABELS = _fp.LEGACY_ROOT + '/SpectralVec/spectral_encoder_v3/data/labels_with_split.tsv'
HMDB_LABELS = _fp.LEGACY_ROOT + '/SpectralVec/spectral_encoder_v3/data/hmdb_labels.tsv'


def print_section(title):
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}")


def analyze_nist20(path):
    print_section("NIST20 数据集统计")
    df = pd.read_csv(path, sep="\t")
    
    # --- 基本规模 ---
    print(f"\n【基本规模】")
    print(f"  总谱图数: {len(df)}")
    print(f"  唯一 InChIKey (完整): {df['inchikey'].nunique()}")
    print(f"  唯一 InChIKey_2D (前14位): {df['inchikey_2d'].nunique()}")
    print(f"  唯一 SMILES: {df['smiles'].nunique()}")
    print(f"  唯一分子式: {df['formula'].nunique()}")
    if 'scaffold' in df.columns:
        print(f"  唯一 Scaffold: {df['scaffold'].dropna().nunique()}")
    
    # --- 数据划分 ---
    print(f"\n【数据划分 (Scaffold-based)】")
    for split in ['train', 'val', 'test']:
        sub = df[df['split'] == split]
        n_spectra = len(sub)
        n_compounds = sub['inchikey_2d'].nunique()
        pct = n_spectra / len(df) * 100
        print(f"  {split:5s}: {n_spectra:>8,} 条谱图 ({pct:.1f}%), {n_compounds:>6,} 个化合物")
    
    # 检查化合物泄露
    train_compounds = set(df[df['split']=='train']['inchikey_2d'])
    val_compounds = set(df[df['split']=='val']['inchikey_2d'])
    test_compounds = set(df[df['split']=='test']['inchikey_2d'])
    print(f"  Train-Val 化合物重叠: {len(train_compounds & val_compounds)}")
    print(f"  Train-Test 化合物重叠: {len(train_compounds & test_compounds)}")
    print(f"  Val-Test 化合物重叠: {len(val_compounds & test_compounds)}")
    
    # --- 质量范围 ---
    print(f"\n【质量分布】")
    print(f"  精确质量范围: {df['exact_mass'].min():.2f} - {df['exact_mass'].max():.2f} Da")
    print(f"  精确质量均值: {df['exact_mass'].mean():.2f} Da")
    print(f"  精确质量中位数: {df['exact_mass'].median():.2f} Da")
    print(f"  前驱体 m/z 范围: {df['precursor_mz'].min():.2f} - {df['precursor_mz'].max():.2f}")
    print(f"  前驱体 m/z 均值: {df['precursor_mz'].mean():.2f}")
    
    # 质量区间分布
    bins = [0, 200, 400, 600, 800, 1000, 1500]
    labels_bin = ['<200', '200-400', '400-600', '600-800', '800-1000', '1000-1500']
    df['mass_bin'] = pd.cut(df['exact_mass'], bins=bins, labels=labels_bin)
    print(f"\n  质量区间分布:")
    for lb in labels_bin:
        count = (df['mass_bin'] == lb).sum()
        pct = count / len(df) * 100
        print(f"    {lb:>10s}: {count:>8,} ({pct:.1f}%)")
    
    # --- 碰撞能量 ---
    print(f"\n【碰撞能量分布】")
    ce = df['collision_energy']
    print(f"  范围: {ce.min():.1f} - {ce.max():.1f} eV")
    print(f"  均值: {ce.mean():.1f} eV")
    print(f"  中位数: {ce.median():.1f} eV")
    ce_counts = ce.value_counts().head(10)
    print(f"  Top-10 碰撞能量值:")
    for val, cnt in ce_counts.items():
        print(f"    CE={val}: {cnt:>8,} ({cnt/len(df)*100:.1f}%)")
    
    # --- 加合物类型 ---
    print(f"\n【加合物类型分布】")
    adduct_counts = df['adduct'].value_counts()
    for adduct, cnt in adduct_counts.items():
        print(f"  {adduct:>20s}: {cnt:>8,} ({cnt/len(df)*100:.1f}%)")
    
    # 正/负离子模式
    pos = df['adduct'].str.contains(r'\+$', regex=True).sum() if 'adduct' in df.columns else 0
    neg = len(df) - pos
    print(f"  正离子模式: {pos:>8,} ({pos/len(df)*100:.1f}%)")
    print(f"  负离子模式: {neg:>8,} ({neg/len(df)*100:.1f}%)")
    
    # --- 仪器类型 ---
    print(f"\n【仪器类型分布】")
    inst_counts = df['instrument'].value_counts()
    for inst, cnt in inst_counts.items():
        print(f"  {str(inst):>10s}: {cnt:>8,} ({cnt/len(df)*100:.1f}%)")
    
    # --- 峰数分布 ---
    print(f"\n【峰数分布】")
    print(f"  范围: {df['n_peaks'].min()} - {df['n_peaks'].max()}")
    print(f"  均值: {df['n_peaks'].mean():.1f}")
    print(f"  中位数: {df['n_peaks'].median():.1f}")
    
    # --- 每化合物谱图数 ---
    print(f"\n【每化合物的谱图数分布】")
    spectra_per_compound = df.groupby('inchikey_2d').size()
    print(f"  均值: {spectra_per_compound.mean():.2f}")
    print(f"  中位数: {spectra_per_compound.median():.1f}")
    print(f"  最大值: {spectra_per_compound.max()}")
    print(f"  只有1条谱图的化合物: {(spectra_per_compound == 1).sum()}")
    print(f"  >=5条谱图的化合物: {(spectra_per_compound >= 5).sum()}")
    print(f"  >=10条谱图的化合物: {(spectra_per_compound >= 10).sum()}")
    
    # --- 同分异构体统计 ---
    print(f"\n【同分异构体统计】")
    isomers_per_formula = df.groupby('formula')['inchikey_2d'].nunique()
    formulas_with_isomers = (isomers_per_formula > 1).sum()
    print(f"  含有同分异构体的分子式数: {formulas_with_isomers}")
    print(f"  同分异构体数量均值: {isomers_per_formula.mean():.2f}")
    print(f"  同分异构体数量最大值: {isomers_per_formula.max()}")
    top_iso = isomers_per_formula.nlargest(5)
    print(f"  Top-5 同分异构体最多的分子式:")
    for formula, n_iso in top_iso.items():
        print(f"    {formula}: {n_iso} 个异构体")
    
    return df


def analyze_hmdb(path):
    print_section("HMDB (ICEBERG预测) 数据集统计")
    df = pd.read_csv(path, sep="\t")
    
    # 提取 inchikey 前14位用于跨库对比
    if 'inchikey' in df.columns:
        df['inchikey_2d'] = df['inchikey'].str[:14]
    
    # --- 基本规模 ---
    print(f"\n【基本规模】")
    print(f"  总谱图数: {len(df)}")
    print(f"  唯一 InChIKey (完整): {df['inchikey'].nunique()}")
    if 'inchikey_2d' in df.columns:
        print(f"  唯一 InChIKey_2D (前14位): {df['inchikey_2d'].nunique()}")
    print(f"  唯一 SMILES: {df['smiles'].nunique()}")
    print(f"  唯一分子式: {df['formula'].nunique()}")
    
    # --- 质量分布 ---
    print(f"\n【质量分布】")
    print(f"  前驱体 m/z 范围: {df['precursor_mz'].min():.2f} - {df['precursor_mz'].max():.2f}")
    print(f"  前驱体 m/z 均值: {df['precursor_mz'].mean():.2f}")
    print(f"  前驱体 m/z 中位数: {df['precursor_mz'].median():.2f}")
    
    # --- 碰撞能量 ---
    print(f"\n【碰撞能量分布】")
    ce = df['collision_energy']
    print(f"  范围: {ce.min():.1f} - {ce.max():.1f} eV")
    print(f"  均值: {ce.mean():.1f} eV")
    ce_counts = ce.value_counts().head(10)
    print(f"  Top-10 碰撞能量值:")
    for val, cnt in ce_counts.items():
        print(f"    CE={val}: {cnt:>8,} ({cnt/len(df)*100:.1f}%)")
    
    # --- 加合物类型 ---
    print(f"\n【加合物类型分布】")
    adduct_counts = df['adduct'].value_counts()
    for adduct, cnt in adduct_counts.items():
        print(f"  {adduct:>20s}: {cnt:>8,} ({cnt/len(df)*100:.1f}%)")
    
    # --- 峰数分布 ---
    print(f"\n【峰数分布】")
    print(f"  范围: {df['n_peaks'].min()} - {df['n_peaks'].max()}")
    print(f"  均值: {df['n_peaks'].mean():.1f}")
    print(f"  中位数: {df['n_peaks'].median():.1f}")
    
    # --- 每化合物谱图数 ---
    print(f"\n【每化合物的谱图数分布】")
    if 'inchikey_2d' in df.columns:
        spectra_per_compound = df.groupby('inchikey_2d').size()
        print(f"  均值: {spectra_per_compound.mean():.2f}")
        print(f"  中位数: {spectra_per_compound.median():.1f}")
        print(f"  最大值: {spectra_per_compound.max()}")
    
    # --- source 分布 ---
    if 'source' in df.columns:
        print(f"\n【来源分布】")
        src_counts = df['source'].value_counts()
        for src, cnt in src_counts.items():
            print(f"  {str(src):>15s}: {cnt:>8,} ({cnt/len(df)*100:.1f}%)")
    
    return df


def cross_dataset_analysis(nist_df, hmdb_df):
    print_section("跨数据集对比分析")
    
    # NIST20 inchikey_2d
    nist_compounds = set(nist_df['inchikey_2d'].unique())
    
    # HMDB inchikey_2d
    if 'inchikey_2d' not in hmdb_df.columns:
        hmdb_df['inchikey_2d'] = hmdb_df['inchikey'].str[:14]
    hmdb_compounds = set(hmdb_df['inchikey_2d'].unique())
    
    overlap = nist_compounds & hmdb_compounds
    nist_only = nist_compounds - hmdb_compounds
    hmdb_only = hmdb_compounds - nist_compounds
    
    print(f"\n【化合物覆盖 (InChIKey_2D)】")
    print(f"  NIST20 化合物数: {len(nist_compounds):>8,}")
    print(f"  HMDB 化合物数:   {len(hmdb_compounds):>8,}")
    print(f"  重叠化合物数:    {len(overlap):>8,}")
    print(f"  NIST20 独有:     {len(nist_only):>8,}")
    print(f"  HMDB 独有:       {len(hmdb_only):>8,}")
    print(f"  合并后总化合物:  {len(nist_compounds | hmdb_compounds):>8,}")
    
    # 合并后的总谱图数
    print(f"\n【合并规模】")
    print(f"  NIST20 谱图数: {len(nist_df):>10,}")
    print(f"  HMDB 谱图数:   {len(hmdb_df):>10,}")
    print(f"  合并总谱图数:  {len(nist_df) + len(hmdb_df):>10,}")
    
    # NIST20 各split与HMDB的化合物重叠
    print(f"\n【NIST20 各子集与 HMDB 的化合物重叠】")
    for split in ['train', 'val', 'test']:
        split_compounds = set(nist_df[nist_df['split'] == split]['inchikey_2d'])
        split_hmdb_overlap = split_compounds & hmdb_compounds
        print(f"  {split}: {len(split_compounds)} 个化合物, 与HMDB重叠 {len(split_hmdb_overlap)} 个")


if __name__ == "__main__":
    print("=" * 70)
    print("  论文 2.1.2 节 - 数据集统计汇总")
    print("=" * 70)
    
    nist_df = analyze_nist20(NIST20_LABELS)
    hmdb_df = analyze_hmdb(HMDB_LABELS)
    cross_dataset_analysis(nist_df, hmdb_df)
    
    print(f"\n{'='*70}")
    print("  统计完成！请将上述数据填入论文 2.1.2 节")
    print(f"{'='*70}")
