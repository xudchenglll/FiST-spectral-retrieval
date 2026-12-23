"""
preprocess_hmdb_preds.py - HMDB ICEBERG 预测谱图 → PiST HDF5 格式转换

功能:
    将 ICEBERG 预测的 HMDB 谱图 (preds.hdf5) 转换为与 NIST20 相同的
    PiST 兼容 HDF5 格式，用于后续的索引构建和检索。

输入:
    - preds.hdf5: ICEBERG 预测的HMDB谱图
      结构: pred_{spec_name}/ikey {InChIKey}/collision {CE}/spec (N, 2)
    - labels_hmdb.tsv: 标签文件 (dataset, spec, name, formula, ionization, 
      smiles, inchikey, precursor, collision_energies, instrument)

输出:
    - hmdb_processed.hdf5: PiST 兼容格式
      结构: /samples/sample_{i}/{mzs, intensities, neutral_losses, ranks, log_intensities}
             /metadata/{spec_ids, smiles, inchikeys, formulas, precursor_mzs, ...}
    - hmdb_labels_with_split.tsv: 用于 PiSTDataset 的标签文件

Author: PiST-RAG
"""

import os
import ast
import h5py
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from collections import defaultdict
import argparse
import logging
import json


# =============================================================================
# 常量 (与 config.py 保持一致)
# =============================================================================

ADDUCT_MAPPING = {
    "[M+H]+": 0,
    "[M-H]-": 1,
    "[M+Na]+": 2,
    "[M+K]+": 3,
    "[M-H2O+H]+": 4,
    "[M+NH4]+": 5,
    "[M+H3N+H]+": 5,
    "[M-H4O2+H]+": 6,
    "[M+H-2H2O]+": 6,
    "[M+Cl]-": 7,
    "[M-H2O-H]-": 8,
    "[M-H-H2O]-": 8,
    "[M-H-CO2]-": 9,
    "[M]+": 10,
}

INSTRUMENT_MAPPING = {
    "HCD": 0,
    "Orbitrap": 0,  # Orbitrap → HCD
    "QTOF": 1,
    "Q-TOF": 1,
}

# 默认未知值
UNKNOWN_ADDUCT_IDX = 0
UNKNOWN_INSTRUMENT_IDX = 0


# =============================================================================
# 谱图处理函数
# =============================================================================

def process_spectrum(spec_data, precursor_mz, intensity_threshold=0.001,
                     max_peaks=60, min_peaks=2):
    """
    处理 ICEBERG 预测的谱图数据
    
    Args:
        spec_data: (N, 2) float32 数组, 列0=m/z, 列1=intensity
        precursor_mz: 前体离子m/z
        intensity_threshold: 相对强度阈值 (默认0.1%)
        max_peaks: 最大峰数量
        min_peaks: 最小峰数量
    
    Returns:
        dict 或 None (处理失败时)
    """
    if spec_data is None or len(spec_data) == 0:
        return None
    
    mzs = spec_data[:, 0].astype(np.float32)
    intensities = spec_data[:, 1].astype(np.float32)
    
    # 过滤无效峰 (m/z <= 0 或 intensity <= 0)
    valid = (mzs > 0) & (intensities > 0)
    mzs = mzs[valid]
    intensities = intensities[valid]
    
    if len(mzs) < min_peaks:
        return None
    
    # 强度归一化
    max_intensity = intensities.max()
    if max_intensity <= 0:
        return None
    rel_intensities = intensities / max_intensity
    
    # 强度阈值过滤
    above_threshold = rel_intensities >= intensity_threshold
    mzs = mzs[above_threshold]
    rel_intensities = rel_intensities[above_threshold]
    
    if len(mzs) < min_peaks:
        return None
    
    # 移除超过 precursor_mz 的峰 (+1 Da 容差)
    within_range = mzs <= (precursor_mz + 1.0)
    mzs = mzs[within_range]
    rel_intensities = rel_intensities[within_range]
    
    if len(mzs) < min_peaks:
        return None
    
    # 按 m/z 排序
    sort_idx = np.argsort(mzs)
    mzs = mzs[sort_idx]
    rel_intensities = rel_intensities[sort_idx]
    
    # 截断到 max_peaks (按强度保留最强的)
    if len(mzs) > max_peaks:
        top_idx = np.argsort(rel_intensities)[-max_peaks:]
        top_idx = np.sort(top_idx)  # 保持 m/z 顺序
        mzs = mzs[top_idx]
        rel_intensities = rel_intensities[top_idx]
    
    # 计算 PiST 特征
    neutral_losses = precursor_mz - mzs
    log_intensities = np.log10(rel_intensities * 1000 + 1).astype(np.float32)
    ranks = (np.argsort(np.argsort(-rel_intensities)) + 1).astype(np.int32)
    
    return {
        "mzs": mzs.astype(np.float32),
        "intensities": rel_intensities.astype(np.float32),
        "neutral_losses": neutral_losses.astype(np.float32),
        "log_intensities": log_intensities,
        "ranks": ranks,
        "n_peaks": len(mzs),
    }


# =============================================================================
# 主处理流程
# =============================================================================

def build_spec_name_lookup(labels_df):
    """构建 spec_name → labels行 的查找表"""
    lookup = {}
    for _, row in labels_df.iterrows():
        spec_name = row["spec"]  # e.g. "hmdb_HMDB0000010_pos"
        lookup[spec_name] = row
    return lookup


def parse_top_key(top_key):
    """
    解析 HDF5 顶层 key
    
    e.g. "pred_hmdb_HMDB0000010_neg" → ("hmdb_HMDB0000010_neg", "neg")
    """
    # 去除 "pred_" 前缀
    spec_name = top_key[5:]  # "hmdb_HMDB0000010_neg"
    
    # 提取极性
    if spec_name.endswith("_neg"):
        polarity = "neg"
    elif spec_name.endswith("_pos"):
        polarity = "pos"
    else:
        polarity = "unknown"
    
    return spec_name, polarity


def preprocess_hmdb(
    preds_hdf5_path: str,
    labels_tsv_path: str,
    output_hdf5_path: str,
    output_labels_path: str,
    max_peaks: int = 60,
    intensity_threshold: float = 0.001,
    min_peaks: int = 2,
):
    """
    主处理函数：将 ICEBERG preds.hdf5 转换为 PiST HDF5 格式
    """
    logging.info(f"加载 labels: {labels_tsv_path}")
    labels_df = pd.read_csv(labels_tsv_path, sep="\t")
    logging.info(f"  labels 条目数: {len(labels_df):,}")
    
    # 解析 collision_energies 列 (字符串 "[20, 35, 50]" → list)
    if labels_df["collision_energies"].dtype == object:
        labels_df["collision_energies"] = labels_df["collision_energies"].apply(
            lambda x: ast.literal_eval(x) if isinstance(x, str) else x
        )
    
    # 构建查找表
    spec_lookup = build_spec_name_lookup(labels_df)
    logging.info(f"  构建查找表: {len(spec_lookup)} 条")
    
    # 打开 ICEBERG HDF5
    logging.info(f"打开 ICEBERG HDF5: {preds_hdf5_path}")
    h5_in = h5py.File(preds_hdf5_path, "r")
    top_keys = list(h5_in.keys())
    logging.info(f"  顶层 groups: {len(top_keys):,}")
    
    # 收集所有样本
    all_samples = []
    stats = defaultdict(int)
    
    logging.info("开始处理谱图...")
    for top_key in tqdm(top_keys, desc="Processing ICEBERG spectra"):
        spec_name, polarity = parse_top_key(top_key)
        
        # 在 labels 中查找
        if spec_name not in spec_lookup:
            stats["no_label"] += 1
            continue
        
        label_row = spec_lookup[spec_name]
        precursor_mz = float(label_row["precursor"])
        ionization = str(label_row["ionization"])
        instrument = str(label_row["instrument"])
        smiles = str(label_row["smiles"])
        inchikey = str(label_row["inchikey"])
        formula = str(label_row["formula"])
        
        # 映射加合物和仪器
        adduct_idx = ADDUCT_MAPPING.get(ionization, UNKNOWN_ADDUCT_IDX)
        instrument_idx = INSTRUMENT_MAPPING.get(instrument, UNKNOWN_INSTRUMENT_IDX)
        
        # 遍历 InChIKey groups
        top_grp = h5_in[top_key]
        for ikey_name in top_grp.keys():
            ikey_grp = top_grp[ikey_name]
            
            # 遍历 collision energy groups
            for ce_key in ikey_grp.keys():
                ce_value = float(ce_key.split()[-1])  # "collision 20" → 20.0
                
                ce_grp = ikey_grp[ce_key]
                
                # 读取谱图数据
                if "spec" not in ce_grp:
                    stats["no_spec"] += 1
                    continue
                
                spec_data = ce_grp["spec"][:]  # (N, 2) float32
                
                # 处理谱图
                processed = process_spectrum(
                    spec_data, precursor_mz,
                    intensity_threshold=intensity_threshold,
                    max_peaks=max_peaks,
                    min_peaks=min_peaks,
                )
                
                if processed is None:
                    stats["process_failed"] += 1
                    continue
                
                # 构建样本 ID
                sample_id = f"{spec_name}_CE{int(ce_value)}"
                
                all_samples.append({
                    "spec_id": sample_id,
                    "smiles": smiles,
                    "inchikey": inchikey,
                    "formula": formula,
                    "precursor_mz": precursor_mz,
                    "collision_energy": ce_value,
                    "adduct_type": adduct_idx,
                    "instrument": instrument_idx,
                    "ionization": ionization,
                    "instrument_name": instrument,
                    **processed,
                })
                stats["success"] += 1
    
    h5_in.close()
    
    # 打印统计
    logging.info("\n" + "=" * 60)
    logging.info("处理统计:")
    logging.info(f"  成功: {stats['success']:,}")
    logging.info(f"  无label: {stats['no_label']:,}")
    logging.info(f"  无spec: {stats['no_spec']:,}")
    logging.info(f"  处理失败: {stats['process_failed']:,}")
    logging.info(f"  总样本数: {len(all_samples):,}")
    
    if len(all_samples) == 0:
        logging.error("没有成功处理的样本！")
        return
    
    # 写入 PiST HDF5 格式
    logging.info(f"\n写入 HDF5: {output_hdf5_path}")
    output_path = Path(output_hdf5_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with h5py.File(output_hdf5_path, "w") as h5_out:
        # 创建 samples group
        samples_grp = h5_out.create_group("samples")
        
        for i, sample in enumerate(tqdm(all_samples, desc="Writing HDF5")):
            grp = samples_grp.create_group(f"sample_{i}")
            grp.create_dataset("mzs", data=sample["mzs"])
            grp.create_dataset("intensities", data=sample["intensities"])
            grp.create_dataset("neutral_losses", data=sample["neutral_losses"])
            grp.create_dataset("log_intensities", data=sample["log_intensities"])
            grp.create_dataset("ranks", data=sample["ranks"])
        
        # 创建 metadata group
        meta_grp = h5_out.create_group("metadata")
        
        n = len(all_samples)
        
        # 字符串数组
        dt = h5py.string_dtype()
        meta_grp.create_dataset("spec_ids", data=[s["spec_id"] for s in all_samples], dtype=dt)
        meta_grp.create_dataset("smiles", data=[s["smiles"] for s in all_samples], dtype=dt)
        meta_grp.create_dataset("inchikeys", data=[s["inchikey"] for s in all_samples], dtype=dt)
        meta_grp.create_dataset("formulas", data=[s["formula"] for s in all_samples], dtype=dt)
        
        # 数值数组
        meta_grp.create_dataset("precursor_mzs",
            data=np.array([s["precursor_mz"] for s in all_samples], dtype=np.float32))
        meta_grp.create_dataset("collision_energies",
            data=np.array([s["collision_energy"] for s in all_samples], dtype=np.float32))
        meta_grp.create_dataset("adduct_types",
            data=np.array([s["adduct_type"] for s in all_samples], dtype=np.int32))
        meta_grp.create_dataset("instruments",
            data=np.array([s["instrument"] for s in all_samples], dtype=np.int32))
        meta_grp.create_dataset("n_peaks",
            data=np.array([s["n_peaks"] for s in all_samples], dtype=np.int32))
        
        # 属性
        h5_out.attrs["n_samples"] = n
        h5_out.attrs["source"] = "hmdb_iceberg"
        h5_out.attrs["version"] = "1.0"
    
    logging.info(f"  写入完成: {n:,} 样本")
    
    # 生成 labels TSV
    logging.info(f"\n生成 labels: {output_labels_path}")
    labels_records = []
    for s in all_samples:
        labels_records.append({
            "spec_id": s["spec_id"],
            "smiles": s["smiles"],
            "inchikey": s["inchikey"],
            "formula": s["formula"],
            "precursor_mz": s["precursor_mz"],
            "collision_energy": s["collision_energy"],
            "adduct": s["ionization"],
            "instrument": s["instrument_name"],
            "n_peaks": s["n_peaks"],
            "source": "hmdb",
            "split": "gallery",  # HMDB 全部作为检索库
        })
    
    labels_out_df = pd.DataFrame(labels_records)
    labels_out_df.to_csv(output_labels_path, sep="\t", index=False)
    logging.info(f"  写入完成: {len(labels_out_df):,} 条")
    
    # 统计摘要
    logging.info("\n" + "=" * 60)
    logging.info("数据摘要:")
    logging.info(f"  唯一化合物 (InChIKey): {labels_out_df['inchikey'].nunique():,}")
    logging.info(f"  唯一分子式: {labels_out_df['formula'].nunique():,}")
    logging.info(f"  谱图总数: {len(labels_out_df):,}")
    logging.info(f"  每化合物平均谱图数: {len(labels_out_df) / labels_out_df['inchikey'].nunique():.1f}")
    
    # CE分布
    ce_counts = labels_out_df["collision_energy"].value_counts().sort_index()
    logging.info(f"  CE分布: {dict(ce_counts)}")
    
    # 加合物分布
    adduct_counts = labels_out_df["adduct"].value_counts()
    logging.info(f"  加合物分布: {dict(adduct_counts)}")
    
    # 峰数分布
    peak_stats = labels_out_df["n_peaks"].describe()
    logging.info(f"  峰数统计: mean={peak_stats['mean']:.1f}, "
                 f"median={peak_stats['50%']:.1f}, "
                 f"min={peak_stats['min']:.0f}, max={peak_stats['max']:.0f}")
    
    return all_samples


# =============================================================================
# 也可以处理 NIST20 的 ICEBERG 预测数据
# =============================================================================

def preprocess_nist20_iceberg(
    preds_hdf5_path: str,
    nist_labels_path: str,
    output_hdf5_path: str,
    output_labels_path: str,
    split: str = "test",
    max_peaks: int = 60,
):
    """
    处理 NIST20 的 ICEBERG 预测数据 (用于baseline对比)
    
    NIST20 ICEBERG 的 key 格式: pred_nist_{InChIKey14}_{split}
    """
    logging.info(f"处理 NIST20 ICEBERG 数据: {preds_hdf5_path}")
    
    # 加载 NIST20 原始 labels（用于获取 metadata）
    nist_labels = pd.read_csv(nist_labels_path, sep="\t")
    
    # 构建 InChIKey14 → metadata 的查找表
    ik14_lookup = {}
    for _, row in nist_labels.iterrows():
        spec_name = str(row.get("spec", ""))
        # 提取 InChIKey 前14位
        ik = str(row.get("inchikey", ""))
        if len(ik) >= 14:
            ik14 = ik[:14]
            if ik14 not in ik14_lookup:
                ik14_lookup[ik14] = row
    
    logging.info(f"  InChIKey14 查找表: {len(ik14_lookup)} 条")
    
    h5_in = h5py.File(preds_hdf5_path, "r")
    top_keys = list(h5_in.keys())
    logging.info(f"  顶层 groups: {len(top_keys):,}")
    
    all_samples = []
    stats = defaultdict(int)
    
    for top_key in tqdm(top_keys, desc=f"Processing NIST20-{split} ICEBERG"):
        # 解析 key: "pred_nist_AAAQFGUYHFJNHI_train"
        parts = top_key.split("_")
        # pred_nist_{IK14}_{split} → IK14 可能包含下划线，取倒数第一个为split
        ik14 = "_".join(parts[2:-1])
        
        if ik14 not in ik14_lookup:
            stats["no_label"] += 1
            continue
        
        label_row = ik14_lookup[ik14]
        precursor_mz = float(label_row.get("precursor", 0))
        ionization = str(label_row.get("ionization", "[M+H]+"))
        instrument = str(label_row.get("instrument", "Orbitrap"))
        smiles = str(label_row.get("smiles", ""))
        inchikey = str(label_row.get("inchikey", ""))
        formula = str(label_row.get("formula", ""))
        
        if precursor_mz <= 0:
            stats["no_precursor"] += 1
            continue
        
        adduct_idx = ADDUCT_MAPPING.get(ionization, UNKNOWN_ADDUCT_IDX)
        instrument_idx = INSTRUMENT_MAPPING.get(instrument, UNKNOWN_INSTRUMENT_IDX)
        
        top_grp = h5_in[top_key]
        for ikey_name in top_grp.keys():
            ikey_grp = top_grp[ikey_name]
            
            for ce_key in ikey_grp.keys():
                ce_value = float(ce_key.split()[-1])
                ce_grp = ikey_grp[ce_key]
                
                if "spec" not in ce_grp:
                    stats["no_spec"] += 1
                    continue
                
                spec_data = ce_grp["spec"][:]
                processed = process_spectrum(
                    spec_data, precursor_mz,
                    max_peaks=max_peaks,
                )
                
                if processed is None:
                    stats["process_failed"] += 1
                    continue
                
                sample_id = f"nist_{ik14}_{split}_iceberg_CE{int(ce_value)}"
                
                all_samples.append({
                    "spec_id": sample_id,
                    "smiles": smiles,
                    "inchikey": inchikey,
                    "formula": formula,
                    "precursor_mz": precursor_mz,
                    "collision_energy": ce_value,
                    "adduct_type": adduct_idx,
                    "instrument": instrument_idx,
                    "ionization": ionization,
                    "instrument_name": instrument,
                    **processed,
                })
                stats["success"] += 1
    
    h5_in.close()
    
    logging.info(f"\n  成功: {stats['success']:,}")
    logging.info(f"  失败: no_label={stats['no_label']}, "
                 f"no_spec={stats['no_spec']}, "
                 f"process_failed={stats['process_failed']}")
    
    if len(all_samples) == 0:
        logging.error("没有成功处理的样本！")
        return
    
    # 写入 HDF5 (与HMDB相同格式)
    logging.info(f"\n写入 HDF5: {output_hdf5_path}")
    output_path = Path(output_hdf5_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with h5py.File(output_hdf5_path, "w") as h5_out:
        samples_grp = h5_out.create_group("samples")
        for i, sample in enumerate(tqdm(all_samples, desc="Writing HDF5")):
            grp = samples_grp.create_group(f"sample_{i}")
            grp.create_dataset("mzs", data=sample["mzs"])
            grp.create_dataset("intensities", data=sample["intensities"])
            grp.create_dataset("neutral_losses", data=sample["neutral_losses"])
            grp.create_dataset("log_intensities", data=sample["log_intensities"])
            grp.create_dataset("ranks", data=sample["ranks"])
        
        meta_grp = h5_out.create_group("metadata")
        dt = h5py.string_dtype()
        meta_grp.create_dataset("spec_ids", data=[s["spec_id"] for s in all_samples], dtype=dt)
        meta_grp.create_dataset("smiles", data=[s["smiles"] for s in all_samples], dtype=dt)
        meta_grp.create_dataset("inchikeys", data=[s["inchikey"] for s in all_samples], dtype=dt)
        meta_grp.create_dataset("formulas", data=[s["formula"] for s in all_samples], dtype=dt)
        meta_grp.create_dataset("precursor_mzs",
            data=np.array([s["precursor_mz"] for s in all_samples], dtype=np.float32))
        meta_grp.create_dataset("collision_energies",
            data=np.array([s["collision_energy"] for s in all_samples], dtype=np.float32))
        meta_grp.create_dataset("adduct_types",
            data=np.array([s["adduct_type"] for s in all_samples], dtype=np.int32))
        meta_grp.create_dataset("instruments",
            data=np.array([s["instrument"] for s in all_samples], dtype=np.int32))
        meta_grp.create_dataset("n_peaks",
            data=np.array([s["n_peaks"] for s in all_samples], dtype=np.int32))
        
        h5_out.attrs["n_samples"] = len(all_samples)
        h5_out.attrs["source"] = f"nist20_iceberg_{split}"
        h5_out.attrs["version"] = "1.0"
    
    # 生成 labels
    labels_records = [{
        "spec_id": s["spec_id"],
        "smiles": s["smiles"],
        "inchikey": s["inchikey"],
        "formula": s["formula"],
        "precursor_mz": s["precursor_mz"],
        "collision_energy": s["collision_energy"],
        "adduct": s["ionization"],
        "instrument": s["instrument_name"],
        "n_peaks": s["n_peaks"],
        "source": f"nist20_iceberg_{split}",
        "split": split,
    } for s in all_samples]
    
    labels_out_df = pd.DataFrame(labels_records)
    labels_out_df.to_csv(output_labels_path, sep="\t", index=False)
    
    logging.info(f"  完成: {len(all_samples):,} 样本")
    return all_samples


# =============================================================================
# CLI 
#  python preprocess_hmdb_preds.py hmdb --preds-hdf5 ${FIST_LEGACY_ROOT}/SpectralVec/spectral_encoder_v2/predicted_spectra/hmdb/preds.hdf5 --labels-tsv ${FIST_LEGACY_ROOT}/SpectralVec/spectral_encoder_v2/iceberg_data/labels_hmdb.tsv --output-hdf5 ${FIST_LEGACY_ROOT}/SpectralVec/spectral_encoder_v3/data/hmdb_processed.hdf5 --output-labels ${FIST_LEGACY_ROOT}/SpectralVec/spectral_encoder_v3/data/hmdb_labels.tsv
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Preprocess ICEBERG predictions for PiST-RAG")
    subparsers = parser.add_subparsers(dest="mode", help="Processing mode")
    
    # HMDB 模式
    hmdb_parser = subparsers.add_parser("hmdb", help="Process HMDB ICEBERG predictions")
    hmdb_parser.add_argument("--preds-hdf5", type=str, required=True,
        help="Path to HMDB preds.hdf5")
    hmdb_parser.add_argument("--labels-tsv", type=str, required=True,
        help="Path to labels_hmdb.tsv")
    hmdb_parser.add_argument("--output-hdf5", type=str, required=True,
        help="Output HDF5 path")
    hmdb_parser.add_argument("--output-labels", type=str, required=True,
        help="Output labels TSV path")
    hmdb_parser.add_argument("--max-peaks", type=int, default=60)
    hmdb_parser.add_argument("--min-peaks", type=int, default=2)
    hmdb_parser.add_argument("--intensity-threshold", type=float, default=0.001)
    
    # NIST20 ICEBERG 模式
    nist_parser = subparsers.add_parser("nist", help="Process NIST20 ICEBERG predictions")
    nist_parser.add_argument("--preds-hdf5", type=str, required=True,
        help="Path to NIST20 ICEBERG preds.hdf5")
    nist_parser.add_argument("--labels-tsv", type=str, required=True,
        help="Path to NIST20 ICEBERG labels TSV")
    nist_parser.add_argument("--output-hdf5", type=str, required=True,
        help="Output HDF5 path")
    nist_parser.add_argument("--output-labels", type=str, required=True,
        help="Output labels TSV path")
    nist_parser.add_argument("--split", type=str, default="test")
    nist_parser.add_argument("--max-peaks", type=int, default=60)
    
    args = parser.parse_args()
    
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    
    if args.mode == "hmdb":
        preprocess_hmdb(
            preds_hdf5_path=args.preds_hdf5,
            labels_tsv_path=args.labels_tsv,
            output_hdf5_path=args.output_hdf5,
            output_labels_path=args.output_labels,
            max_peaks=args.max_peaks,
            min_peaks=args.min_peaks,
            intensity_threshold=args.intensity_threshold,
        )
    elif args.mode == "nist":
        preprocess_nist20_iceberg(
            preds_hdf5_path=args.preds_hdf5,
            nist_labels_path=args.labels_tsv,
            output_hdf5_path=args.output_hdf5,
            output_labels_path=args.output_labels,
            split=args.split,
            max_peaks=args.max_peaks,
        )
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
