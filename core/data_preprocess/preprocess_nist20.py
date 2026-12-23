import fist_paths as _fp
"""
preprocess_nist20.py - NIST20 MS/MS数据预处理主脚本

功能:
1. 读取NIST20 SDF文件
2. 应用样本筛选和结构标准化
3. 拆分不同碰撞能量为独立样本
4. 计算物理特征
5. 输出HDF5和labels.tsv

使用方法:
    python preprocess_nist20.py --input-file ${FIST_LEGACY_ROOT}/FragRAG/data/raw/nist20/hr_msms_nist.SDF --output-dir ${FIST_LEGACY_ROOT}/SpectralVec/spectral_encoder_v3/data --workers 32
"""

import sys
import argparse
import json
import re
import logging
from pathlib import Path
from typing import Iterator, Dict, List, Tuple, Optional
from itertools import groupby
from collections import defaultdict
from functools import partial

import numpy as np
import pandas as pd
from tqdm import tqdm
import h5py

# 并行处理
import multiprocess.context as ctx
ctx._force_start_method('spawn')
from pathos import multiprocessing as mp

# 化学处理
from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')

# 本地工具
from data_utils import (
    VALID_ELEMENTS,
    ADDUCT_MASS_MAP,
    ADDUCT_TO_INDEX,
    ADDUCT_ALIASES,
    INSTRUMENT_TO_INDEX,
    sample_filter,
    standardize_structure,
    process_spectrum,
    parse_collision_energy,
    normalize_adduct,
    normalize_instrument,
    extract_elements,
)


# =============================================================================
# SDF解析
# =============================================================================

NAME_PATTERN = re.compile(r"<(.*)>")
COLLISION_REGEX = re.compile(r"(\d+\.?\d*)")


def parse_sdf_entry(lines: List[str]) -> Dict:
    """解析单个SDF条目"""
    
    entry_iterator = groupby(lines, key=lambda x: x.startswith(">"))
    
    # 第一部分是MolBlock
    try:
        mol_block = "".join(next(entry_iterator)[1])
    except StopIteration:
        return {}
    
    output_dict = {"mol_block": mol_block}
    
    # 解析字段
    for is_header, field in entry_iterator:
        name_line = "".join(field).strip()
        
        try:
            data_lines = next(entry_iterator)[1]
            data = "".join(data_lines).strip()
        except StopIteration:
            break
        
        match = NAME_PATTERN.search(name_line)
        if not match:
            continue
        name = match.group(1)
        
        # 处理特定字段
        if name == "MASS SPECTRAL PEAKS":
            peaks = []
            for line in data.split("\n"):
                # 只取前两个数值 (mz, intensity)
                parts = line.split('"')[0].split()
                if len(parts) >= 2:
                    try:
                        mz = float(parts[0])
                        intensity = float(parts[1])
                        peaks.append([mz, intensity])
                    except ValueError:
                        continue
            output_dict["Peaks"] = peaks
        elif name == "NISTNO":
            output_dict[name] = data
            output_dict["base_id"] = f"nist_{data}"
        elif name == "SYNONYMS":
            output_dict[name] = data.split("\n")[0].strip()
        else:
            output_dict[name] = data.strip()
    
    return output_dict


def read_sdf_file(input_file: str, debug: bool = False) -> List[List[str]]:
    """读取SDF文件，返回条目列表"""
    
    key_func = lambda x: "$$" in x
    entries = []
    
    logging.info(f"Reading SDF file: {input_file}")
    
    debug_limit = 10000 if debug else float('inf')
    
    with open(input_file, "r", encoding="utf-8", errors="ignore") as fp:
        for idx, (is_separator, lines) in enumerate(tqdm(groupby(fp, key=key_func), desc="Reading SDF")):
            if is_separator:
                continue
            entries.append(list(lines))
            if idx >= debug_limit:
                break
    
    logging.info(f"Read {len(entries)} entries from SDF file")
    return entries


# =============================================================================
# 数据处理流程
# =============================================================================

def process_single_entry(lines: List[str]) -> Optional[Dict]:
    """处理单个SDF条目，返回解析后的字典"""
    
    # 1. 解析SDF
    entry = parse_sdf_entry(lines)
    if not entry or "mol_block" not in entry:
        return None
    
    # 2. 样本筛选
    if not sample_filter(entry):
        return None
    
    # 3. 结构标准化
    struct_info = standardize_structure(entry["mol_block"])
    if struct_info is None:
        return None
    
    # 4. 合并信息
    entry.update(struct_info)
    
    # 5. 标准化仪器和加合物
    entry["instrument_normalized"] = normalize_instrument(entry.get("INSTRUMENT TYPE", ""))
    entry["adduct_normalized"] = normalize_adduct(entry.get("PRECURSOR TYPE", ""))
    
    return entry


def split_by_collision_energy(entry: Dict) -> List[Dict]:
    """
    将单个化合物条目拆分为多个独立的CE样本
    
    NIST中一个条目可能包含多个碰撞能量的谱图，需要拆分
    """
    
    # 对于NIST格式，每个条目只有一个CE
    # 但同一化合物不同CE的条目会被后续合并，这里处理单条目
    
    ce_str = entry.get("COLLISION ENERGY", "")
    ce_value = parse_collision_energy(ce_str)
    
    # 获取前体m/z
    try:
        precursor_mz = float(entry.get("PRECURSOR M/Z", 0))
    except (ValueError, TypeError):
        return []
    
    if precursor_mz <= 0:
        return []
    
    # 处理谱图
    peaks = entry.get("Peaks", [])
    spec_features = process_spectrum(
        peaks=peaks,
        precursor_mz=precursor_mz,
        intensity_threshold=0.001,  # 0.1%
        min_peaks=3,
        max_peaks=None,  # 不限制
    )
    
    if spec_features is None:
        return []
    
    # 构建样本
    sample = {
        # 标识信息
        "spec_id": f"{entry['base_id']}_CE{int(ce_value) if not np.isnan(ce_value) else 'nan'}",
        "base_id": entry["base_id"],
        
        # 结构信息
        "smiles": entry["smiles"],
        "inchikey": entry["inchikey"],
        "inchikey_2d": entry["inchikey_2d"],
        "scaffold": entry["scaffold"],
        "formula": entry["formula"],
        "exact_mass": entry["exact_mass"],
        
        # 实验条件
        "precursor_mz": precursor_mz,
        "collision_energy": ce_value,
        "adduct_type": ADDUCT_TO_INDEX.get(entry["adduct_normalized"], 0),
        "adduct_str": entry["adduct_normalized"],
        "instrument": INSTRUMENT_TO_INDEX.get(entry["instrument_normalized"], 0),
        "instrument_str": entry["instrument_normalized"],
        
        # 谱图特征
        **spec_features,
    }
    
    return [sample]


def process_entry_full(lines: List[str]) -> List[Dict]:
    """完整处理流程: 解析 -> 筛选 -> 标准化 -> 拆分CE"""
    
    entry = process_single_entry(lines)
    if entry is None:
        return []
    
    samples = split_by_collision_energy(entry)
    return samples


# =============================================================================
# 并行处理
# =============================================================================

def chunked_parallel(
    input_list: List,
    function,
    chunks: int = 100,
    max_cpu: int = 16,
    desc: str = "Processing",
) -> List:
    """分块并行处理"""
    
    def batch_func(items):
        results = []
        for item in items:
            result = function(item)
            if result:
                results.extend(result)
        return results
    
    list_len = len(input_list)
    if list_len == 0:
        return []
    
    num_chunks = min(list_len, chunks)
    step_size = max(1, len(input_list) // num_chunks)
    
    chunked_list = [
        input_list[i:i+step_size] 
        for i in range(0, len(input_list), step_size)
    ]
    
    cpus = min(mp.cpu_count(), max_cpu)
    
    with mp.ProcessPool(processes=cpus) as pool:
        results = list(tqdm(
            pool.imap(batch_func, chunked_list),
            total=len(chunked_list),
            desc=desc,
        ))
    
    # 展平结果
    flat_results = [item for sublist in results for item in sublist]
    return flat_results


# =============================================================================
# 数据合并与去重
# =============================================================================

def merge_and_deduplicate(samples: List[Dict]) -> List[Dict]:
    """
    合并和去重样本
    
    策略: 同一 (inchikey, adduct, CE) 组合只保留一个样本
    """
    
    seen = set()
    unique_samples = []
    
    for sample in samples:
        # 创建唯一键
        key = (
            sample["inchikey"],
            sample["adduct_str"],
            f"{sample['collision_energy']:.0f}",
        )
        
        if key not in seen:
            seen.add(key)
            unique_samples.append(sample)
    
    logging.info(f"Deduplicated: {len(samples)} -> {len(unique_samples)} samples")
    return unique_samples


# =============================================================================
# HDF5存储
# =============================================================================

def save_to_hdf5(samples: List[Dict], output_path: Path):
    """
    将样本保存到HDF5文件
    
    结构:
    /samples/sample_0/mzs, intensities, ...
    /metadata/spec_ids, smiles, ...
    """
    
    logging.info(f"Saving {len(samples)} samples to {output_path}")
    
    with h5py.File(output_path, 'w') as f:
        # 创建组
        samples_grp = f.create_group("samples")
        metadata_grp = f.create_group("metadata")
        
        # 收集元数据
        spec_ids = []
        smiles_list = []
        inchikeys = []
        inchikeys_2d = []
        scaffolds = []
        formulas = []
        exact_masses = []
        precursor_mzs = []
        collision_energies = []
        adduct_types = []
        adduct_strs = []
        instruments = []
        instrument_strs = []
        n_peaks_list = []
        
        for idx, sample in enumerate(tqdm(samples, desc="Writing HDF5")):
            # 创建样本组
            sample_grp = samples_grp.create_group(f"sample_{idx}")
            
            # 存储变长数组
            sample_grp.create_dataset("mzs", data=sample["mzs"], compression="gzip")
            sample_grp.create_dataset("intensities", data=sample["intensities"], compression="gzip")
            sample_grp.create_dataset("neutral_losses", data=sample["neutral_losses"], compression="gzip")
            sample_grp.create_dataset("relative_mzs", data=sample["relative_mzs"], compression="gzip")
            sample_grp.create_dataset("ranks", data=sample["ranks"], compression="gzip")
            sample_grp.create_dataset("log_intensities", data=sample["log_intensities"], compression="gzip")
            sample_grp.create_dataset("sqrt_intensities", data=sample["sqrt_intensities"], compression="gzip")
            
            # 收集元数据
            spec_ids.append(sample["spec_id"])
            smiles_list.append(sample["smiles"])
            inchikeys.append(sample["inchikey"])
            inchikeys_2d.append(sample["inchikey_2d"])
            scaffolds.append(sample["scaffold"])
            formulas.append(sample["formula"])
            exact_masses.append(sample["exact_mass"])
            precursor_mzs.append(sample["precursor_mz"])
            collision_energies.append(sample["collision_energy"])
            adduct_types.append(sample["adduct_type"])
            adduct_strs.append(sample["adduct_str"])
            instruments.append(sample["instrument"])
            instrument_strs.append(sample["instrument_str"])
            n_peaks_list.append(sample["n_peaks"])
        
        # 存储元数据
        dt = h5py.special_dtype(vlen=str)
        
        metadata_grp.create_dataset("spec_ids", data=spec_ids, dtype=dt)
        metadata_grp.create_dataset("smiles", data=smiles_list, dtype=dt)
        metadata_grp.create_dataset("inchikeys", data=inchikeys, dtype=dt)
        metadata_grp.create_dataset("inchikeys_2d", data=inchikeys_2d, dtype=dt)
        metadata_grp.create_dataset("scaffolds", data=scaffolds, dtype=dt)
        metadata_grp.create_dataset("formulas", data=formulas, dtype=dt)
        metadata_grp.create_dataset("exact_masses", data=np.array(exact_masses, dtype=np.float32))
        metadata_grp.create_dataset("precursor_mzs", data=np.array(precursor_mzs, dtype=np.float32))
        metadata_grp.create_dataset("collision_energies", data=np.array(collision_energies, dtype=np.float32))
        metadata_grp.create_dataset("adduct_types", data=np.array(adduct_types, dtype=np.int32))
        metadata_grp.create_dataset("adduct_strs", data=adduct_strs, dtype=dt)
        metadata_grp.create_dataset("instruments", data=np.array(instruments, dtype=np.int32))
        metadata_grp.create_dataset("instrument_strs", data=instrument_strs, dtype=dt)
        metadata_grp.create_dataset("n_peaks", data=np.array(n_peaks_list, dtype=np.int32))
        
        # 存储全局属性
        f.attrs["n_samples"] = len(samples)
        f.attrs["adduct_mapping"] = json.dumps(ADDUCT_TO_INDEX)
        f.attrs["instrument_mapping"] = json.dumps(INSTRUMENT_TO_INDEX)
        f.attrs["version"] = "2.0"
    
    logging.info(f"HDF5 file saved to {output_path}")


def save_labels_tsv(samples: List[Dict], output_path: Path):
    """保存标签文件 (labels.tsv)"""
    
    records = []
    for sample in samples:
        records.append({
            "spec_id": sample["spec_id"],
            "smiles": sample["smiles"],
            "inchikey": sample["inchikey"],
            "inchikey_2d": sample["inchikey_2d"],
            "scaffold": sample["scaffold"],
            "formula": sample["formula"],
            "exact_mass": sample["exact_mass"],
            "precursor_mz": sample["precursor_mz"],
            "collision_energy": sample["collision_energy"],
            "adduct": sample["adduct_str"],
            "instrument": sample["instrument_str"],
            "n_peaks": sample["n_peaks"],
        })
    
    df = pd.DataFrame(records)
    df.to_csv(output_path, sep="\t", index=False)
    logging.info(f"Labels saved to {output_path}")


# =============================================================================
# 主函数
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="NIST20 MS/MS Data Preprocessing")
    parser.add_argument(
        "--input-file",
        type=str,
        default=_fp.LEGACY_ROOT + '/FragRAG/data/raw/nist20/hr_msms_nist.SDF',
        help="Input NIST20 SDF file path",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=_fp.LEGACY_ROOT + '/SpectralVec/spectral_encoder_v3/data',
        help="Output directory path",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=32,
        help="Number of parallel workers",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Debug mode (process only 10000 entries)",
    )
    args = parser.parse_args()
    
    # 设置日志
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    
    # 创建输出目录
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 输出文件路径
    hdf5_path = output_dir / "nist20_processed.hdf5"
    labels_path = output_dir / "labels.tsv"
    
    # Step 1: 读取SDF
    entries = read_sdf_file(args.input_file, debug=args.debug)
    
    # Step 2: 并行处理
    logging.info("Processing entries...")
    if args.debug:
        samples = []
        for entry in tqdm(entries[:1000], desc="Debug processing"):
            result = process_entry_full(entry)
            samples.extend(result)
    else:
        samples = chunked_parallel(
            entries,
            process_entry_full,
            chunks=1000,
            max_cpu=args.workers,
            desc="Processing entries",
        )
    
    logging.info(f"Generated {len(samples)} samples before deduplication")
    
    # Step 3: 去重
    samples = merge_and_deduplicate(samples)
    
    # Step 4: 保存
    save_to_hdf5(samples, hdf5_path)
    save_labels_tsv(samples, labels_path)
    
    # 统计信息
    logging.info("=" * 60)
    logging.info("Processing Complete!")
    logging.info(f"Total samples: {len(samples)}")
    logging.info(f"Unique InChIKeys: {len(set(s['inchikey'] for s in samples))}")
    logging.info(f"Unique 2D InChIKeys: {len(set(s['inchikey_2d'] for s in samples))}")
    logging.info(f"Unique Scaffolds: {len(set(s['scaffold'] for s in samples if s['scaffold']))}")
    logging.info(f"HDF5: {hdf5_path}")
    logging.info(f"Labels: {labels_path}")
    logging.info("=" * 60)


if __name__ == "__main__":
    main()
