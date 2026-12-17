"""
pist_dataset.py - PiST v2 数据集与采样器

包含:
1. PiSTDataset - 从HDF5加载数据，支持Fingerprint生成
2. IsomerBatchSampler - 同分异构体感知的批采样器
3. collate_fn - 批处理函数
"""

import random
from pathlib import Path
from typing import Optional, Dict, List, Tuple
from collections import defaultdict

import numpy as np
import pandas as pd
import h5py
import torch
from torch.utils.data import Dataset, DataLoader, Sampler

from rdkit import Chem
from rdkit.Chem import AllChem

from config import DataConfig, ADDUCT_MAPPING, INSTRUMENT_MAPPING


# =============================================================================
# Fingerprint Generation
# =============================================================================

def compute_morgan_fingerprint(
    smiles: str,
    radius: int = 2,
    nbits: int = 2048,
    as_uint8: bool = False,
) -> Optional[np.ndarray]:
    """
    计算Morgan Fingerprint
    
    Args:
        smiles: 分子SMILES
        radius: Morgan半径
        nbits: 指纹位数
        as_uint8: 是否返回uint8格式（节省内存）
    
    Returns:
        np.ndarray: [nbits] 二值指纹，失败返回None
    """
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=nbits)
        
        if as_uint8:
            # 使用uint8节省内存 (1 byte vs 4 bytes per element)
            arr = np.zeros(nbits, dtype=np.uint8)
        else:
            arr = np.zeros(nbits, dtype=np.float32)
        
        AllChem.DataStructs.ConvertToNumpyArray(fp, arr)
        return arr
    except Exception:
        return None


# =============================================================================
# PiST Dataset
# =============================================================================

class PiSTDataset(Dataset):
    """
    PiST v2 数据集
    
    特点:
    - 从HDF5加载预处理数据
    - 计算Morgan Fingerprint
    - 为每个InChIKey分配唯一的compound_id (用于SupCon)
    - 支持数据增强 (peak masking)
    """
    
    def __init__(
        self,
        hdf5_path: str,
        labels_path: str,
        split: Optional[str] = None,
        config: Optional[DataConfig] = None,
        cache_fingerprints: bool = True,
        augment: bool = False,
    ):
        """
        Args:
            hdf5_path: HDF5文件路径
            labels_path: labels.tsv文件路径
            split: 'train', 'val', 'test' 或 None (全部)
            config: 数据配置
            cache_fingerprints: 是否缓存指纹
            augment: 是否启用数据增强
        """
        self.config = config or DataConfig()
        self.augment = augment
        
        # 打开HDF5文件
        self.hdf5_path = Path(hdf5_path)
        self.h5_file = h5py.File(self.hdf5_path, 'r')
        self.samples_grp = self.h5_file["samples"]
        self.metadata_grp = self.h5_file["metadata"]
        
        # 加载元数据
        self.spec_ids = [
            s.decode() if isinstance(s, bytes) else s
            for s in self.metadata_grp["spec_ids"][:]
        ]
        self.smiles_list = [
            s.decode() if isinstance(s, bytes) else s
            for s in self.metadata_grp["smiles"][:]
        ]
        self.inchikeys = [
            s.decode() if isinstance(s, bytes) else s
            for s in self.metadata_grp["inchikeys"][:]
        ]
        self.formulas = [
            s.decode() if isinstance(s, bytes) else s
            for s in self.metadata_grp["formulas"][:]
        ]
        
        # 数值元数据
        self.precursor_mzs = self.metadata_grp["precursor_mzs"][:]
        self.collision_energies = self.metadata_grp["collision_energies"][:]
        self.adduct_types = self.metadata_grp["adduct_types"][:]
        self.instruments = self.metadata_grp["instruments"][:]
        self.n_peaks_arr = self.metadata_grp["n_peaks"][:]
        
        # 处理split过滤
        if split is not None:
            labels_df = pd.read_csv(labels_path, sep="\t")
            if "split" in labels_df.columns:
                valid_ids = set(labels_df[labels_df["split"] == split]["spec_id"].tolist())
                self.indices = [
                    idx for idx, sid in enumerate(self.spec_ids)
                    if sid in valid_ids
                ]
            else:
                self.indices = list(range(len(self.spec_ids)))
        else:
            self.indices = list(range(len(self.spec_ids)))
        
        # 创建InChIKey到compound_id的映射
        unique_inchikeys = sorted(set(self.inchikeys))
        self.inchikey_to_compound_id = {ik: i for i, ik in enumerate(unique_inchikeys)}
        self.num_compounds = len(unique_inchikeys)
        
        # 创建sample到compound_id的映射
        self.compound_ids = [
            self.inchikey_to_compound_id[self.inchikeys[idx]]
            for idx in self.indices
        ]
        
        # 指纹缓存
        self.cache_fingerprints = cache_fingerprints
        if cache_fingerprints:
            self._build_fingerprint_cache()
        
        print(f"PiSTDataset: {len(self.indices)} samples, {self.num_compounds} compounds (split={split})")
    
    def _build_fingerprint_cache(self):
        """预计算所有指纹（使用uint8节省内存）"""
        print("Building fingerprint cache (uint8 format for memory efficiency)...")
        
        # 按SMILES去重计算
        unique_smiles = set(self.smiles_list[idx] for idx in self.indices)
        self.fp_cache = {}
        
        for smiles in unique_smiles:
            fp = compute_morgan_fingerprint(
                smiles,
                radius=self.config.fingerprint_radius,
                nbits=self.config.fingerprint_nbits,
                as_uint8=True,  # 使用uint8节省内存
            )
            if fp is not None:
                self.fp_cache[smiles] = fp
            else:
                # 失败时使用全0指纹
                self.fp_cache[smiles] = np.zeros(self.config.fingerprint_nbits, dtype=np.uint8)
        
        # 计算内存占用
        memory_mb = len(self.fp_cache) * self.config.fingerprint_nbits / (1024 * 1024)
        print(f"Fingerprint cache built: {len(self.fp_cache)} unique SMILES (~{memory_mb:.1f} MB)")
    
    def __len__(self) -> int:
        return len(self.indices)
    
    def __getitem__(self, idx: int) -> Dict:
        real_idx = self.indices[idx]
        
        # 从HDF5加载谱图数据
        sample_grp = self.samples_grp[f"sample_{real_idx}"]
        
        mzs = sample_grp["mzs"][:]
        intensities = sample_grp["intensities"][:]
        neutral_losses = sample_grp["neutral_losses"][:]
        ranks = sample_grp["ranks"][:]
        log_intensities = sample_grp["log_intensities"][:]
        
        n_peaks = len(mzs)
        
        # 应用max_peaks限制
        if self.config.max_peaks is not None and n_peaks > self.config.max_peaks:
            # 按强度排序，保留最强的max_peaks个
            top_idx = np.argsort(intensities)[-self.config.max_peaks:]
            top_idx = np.sort(top_idx)  # 保持m/z顺序
            
            mzs = mzs[top_idx]
            intensities = intensities[top_idx]
            neutral_losses = neutral_losses[top_idx]
            log_intensities = log_intensities[top_idx]
            ranks = np.arange(1, len(top_idx) + 1)  # 重新计算rank
            n_peaks = len(mzs)
        
        # 数据增强: 随机mask低强度峰
        if self.augment and random.random() < 0.5:
            mask_ratio = self.config.peak_mask_ratio
            n_mask = int(n_peaks * mask_ratio)
            if n_mask > 0:
                # 倾向于mask低强度峰
                mask_probs = 1.0 - intensities / (intensities.max() + 1e-8)
                mask_probs = mask_probs / mask_probs.sum()
                mask_indices = np.random.choice(n_peaks, n_mask, replace=False, p=mask_probs)
                intensities[mask_indices] = 0.0
                log_intensities[mask_indices] = 0.0
        
        # 获取指纹
        smiles = self.smiles_list[real_idx]
        if self.cache_fingerprints:
            fp_cached = self.fp_cache.get(
                smiles, 
                np.zeros(self.config.fingerprint_nbits, dtype=np.uint8)
            )
            # 转换为float32用于模型训练
            fingerprint = fp_cached.astype(np.float32)
        else:
            fingerprint = compute_morgan_fingerprint(
                smiles, self.config.fingerprint_radius, self.config.fingerprint_nbits
            )
            if fingerprint is None:
                fingerprint = np.zeros(self.config.fingerprint_nbits, dtype=np.float32)
        
        return {
            # 标识
            "spec_id": self.spec_ids[real_idx],
            "smiles": smiles,
            "inchikey": self.inchikeys[real_idx],
            "formula": self.formulas[real_idx],
            "compound_id": self.compound_ids[idx],
            
            # 谱图特征
            "mzs": mzs.astype(np.float32),
            "intensities": intensities.astype(np.float32),
            "neutral_losses": neutral_losses.astype(np.float32),
            "log_intensities": log_intensities.astype(np.float32),
            "ranks": ranks.astype(np.int64),
            "n_peaks": n_peaks,
            
            # 实验条件
            "precursor_mz": float(self.precursor_mzs[real_idx]),
            "collision_energy": float(self.collision_energies[real_idx]),
            "adduct_type": int(self.adduct_types[real_idx]),
            "instrument": int(self.instruments[real_idx]),
            
            # 指纹
            "fingerprint": fingerprint,
        }
    
    def get_labels_df(self) -> pd.DataFrame:
        """获取标签DataFrame（用于IsomerBatchSampler）"""
        records = []
        for idx in range(len(self.indices)):
            real_idx = self.indices[idx]
            records.append({
                "idx": idx,
                "spec_id": self.spec_ids[real_idx],
                "inchikey": self.inchikeys[real_idx],
                "formula": self.formulas[real_idx],
                "compound_id": self.compound_ids[idx],
            })
        return pd.DataFrame(records)
    
    def close(self):
        """关闭HDF5文件"""
        self.h5_file.close()
    
    def __del__(self):
        try:
            self.h5_file.close()
        except:
            pass


# =============================================================================
# Isomer Batch Sampler
# =============================================================================

class IsomerBatchSampler(Sampler):
    """
    同分异构体感知的批采样器
    
    策略:
    1. 每个batch选择n_formulas个不同的分子式
    2. 对于每个分子式，采样其下的异构体
    3. 对于每个异构体，采样多个不同条件的谱图
    
    确保batch内充满"难以区分的兄弟姐妹"
    """
    
    def __init__(
        self,
        labels_df: pd.DataFrame,
        batch_size: int = 64,
        n_formulas_per_batch: int = 8,
        samples_per_inchikey: int = 4,
        max_isomers_per_formula: int = 8,
        shuffle: bool = True,
        drop_last: bool = False,
    ):
        """
        Args:
            labels_df: 包含idx, inchikey, formula列的DataFrame
            batch_size: 目标batch大小
            n_formulas_per_batch: 每batch的分子式数量
            samples_per_inchikey: 每个InChIKey采样的样本数
            max_isomers_per_formula: 每个分子式最多采样的异构体数
            shuffle: 是否打乱
            drop_last: 是否丢弃最后不完整的batch
        """
        self.batch_size = batch_size
        self.n_formulas = n_formulas_per_batch
        self.samples_per_inchikey = samples_per_inchikey
        self.max_isomers = max_isomers_per_formula
        self.shuffle = shuffle
        self.drop_last = drop_last
        
        # 构建索引结构
        # formula -> inchikey -> [sample_indices]
        self.formula_structure = defaultdict(lambda: defaultdict(list))
        
        for _, row in labels_df.iterrows():
            formula = row["formula"]
            inchikey = row["inchikey"]
            idx = row["idx"]
            self.formula_structure[formula][inchikey].append(idx)
        
        # 分离有异构体的分子式和无异构体的分子式
        self.isomer_formulas = []
        self.single_formulas = []
        
        for formula, isomers in self.formula_structure.items():
            if len(isomers) > 1:
                self.isomer_formulas.append(formula)
            else:
                self.single_formulas.append(formula)
        
        print(f"IsomerBatchSampler: {len(self.isomer_formulas)} formulas with isomers, "
              f"{len(self.single_formulas)} without")
        
        # 所有样本索引 (用于计算长度)
        self.all_indices = labels_df["idx"].tolist()
    
    def __iter__(self):
        """
        生成batch的迭代器
        
        修复版本：不再重置迭代器，遍历完所有分子式后结束epoch
        """
        # 1. 每个Epoch开始前重新打乱分子式列表
        if self.shuffle:
            random.shuffle(self.isomer_formulas)
            random.shuffle(self.single_formulas)
        
        # 2. 将列表转换为迭代器
        isomer_iter = iter(self.isomer_formulas)
        single_iter = iter(self.single_formulas)
        
        batch = []
        
        # 3. 使用标志位判断是否两个队列都空了
        has_more_isomers = True
        has_more_singles = True
        
        while has_more_isomers or has_more_singles:
            
            # --- A. 尝试填充异构体 ---
            if has_more_isomers:
                # 尝试取n_formulas个分子式
                formulas_to_process = []
                for _ in range(self.n_formulas):
                    try:
                        formulas_to_process.append(next(isomer_iter))
                    except StopIteration:
                        has_more_isomers = False
                        break
                
                # 对选中的分子式进行采样
                for formula in formulas_to_process:
                    isomers = dict(self.formula_structure[formula])
                    inchikeys = list(isomers.keys())
                    
                    # 限制异构体数量
                    if len(inchikeys) > self.max_isomers:
                        inchikeys = random.sample(inchikeys, self.max_isomers)
                    
                    # 采样每个异构体的样本
                    for ik in inchikeys:
                        indices = isomers[ik]
                        n_sample = min(self.samples_per_inchikey, len(indices))
                        sampled = random.sample(indices, n_sample) if self.shuffle else indices[:n_sample]
                        batch.extend(sampled)
            
            # --- B. 如果Batch没满，用单一化合物填充 ---
            while len(batch) < self.batch_size and has_more_singles:
                try:
                    formula = next(single_iter)
                    # 处理该单一化合物
                    inchikey = list(self.formula_structure[formula].keys())[0]
                    indices = self.formula_structure[formula][inchikey]
                    n_sample = min(self.samples_per_inchikey, len(indices))
                    sampled = random.sample(indices, n_sample) if self.shuffle else indices[:n_sample]
                    batch.extend(sampled)
                except StopIteration:
                    has_more_singles = False
                    break
            
            # --- C. Yield Batch ---
            if len(batch) >= self.batch_size:
                yield batch[:self.batch_size]
                batch = batch[self.batch_size:]  # 保留多余的到下一轮
            elif not has_more_isomers and not has_more_singles:
                # 两个队列都空了，yield最后一个batch
                if not self.drop_last and len(batch) > 0:
                    yield batch
                break  # 退出while循环，结束Epoch
    
    def __len__(self) -> int:
        # 估算batch数量
        return (len(self.all_indices) + self.batch_size - 1) // self.batch_size


# =============================================================================
# Collate Function
# =============================================================================

def pist_collate_fn(batch: List[Dict]) -> Dict:
    """
    批处理函数
    
    将变长谱图padding到相同长度
    """
    batch_size = len(batch)
    max_peaks = max(sample["n_peaks"] for sample in batch)
    
    # 初始化张量
    mzs = torch.zeros(batch_size, max_peaks, dtype=torch.float32)
    intensities = torch.zeros(batch_size, max_peaks, dtype=torch.float32)
    neutral_losses = torch.zeros(batch_size, max_peaks, dtype=torch.float32)
    log_intensities = torch.zeros(batch_size, max_peaks, dtype=torch.float32)
    ranks = torch.zeros(batch_size, max_peaks, dtype=torch.long)
    masks = torch.zeros(batch_size, max_peaks, dtype=torch.bool)
    
    # 标量和label
    precursor_mzs = torch.zeros(batch_size, dtype=torch.float32)
    collision_energies = torch.zeros(batch_size, dtype=torch.float32)
    adduct_types = torch.zeros(batch_size, dtype=torch.long)
    instruments = torch.zeros(batch_size, dtype=torch.long)
    compound_ids = torch.zeros(batch_size, dtype=torch.long)
    
    # 指纹
    fp_dim = batch[0]["fingerprint"].shape[0]
    fingerprints = torch.zeros(batch_size, fp_dim, dtype=torch.float32)
    
    for i, sample in enumerate(batch):
        n = sample["n_peaks"]
        
        mzs[i, :n] = torch.from_numpy(sample["mzs"])
        intensities[i, :n] = torch.from_numpy(sample["intensities"])
        neutral_losses[i, :n] = torch.from_numpy(sample["neutral_losses"])
        log_intensities[i, :n] = torch.from_numpy(sample["log_intensities"])
        ranks[i, :n] = torch.from_numpy(sample["ranks"])
        masks[i, :n] = True
        
        precursor_mzs[i] = sample["precursor_mz"]
        collision_energies[i] = sample["collision_energy"]
        adduct_types[i] = sample["adduct_type"]
        instruments[i] = sample["instrument"]
        compound_ids[i] = sample["compound_id"]
        
        fingerprints[i] = torch.from_numpy(sample["fingerprint"])
    
    return {
        # 谱图特征
        "mzs": mzs,
        "intensities": intensities,
        "neutral_losses": neutral_losses,
        "log_intensities": log_intensities,
        "ranks": ranks,
        "masks": masks,
        
        # 实验条件
        "precursor_mzs": precursor_mzs,
        "collision_energies": collision_energies,
        "adduct_types": adduct_types,
        "instruments": instruments,
        
        # Labels
        "compound_ids": compound_ids,
        "fingerprints": fingerprints,
        
        # 元信息
        "spec_ids": [s["spec_id"] for s in batch],
        "smiles": [s["smiles"] for s in batch],
        "inchikeys": [s["inchikey"] for s in batch],
        "formulas": [s["formula"] for s in batch],
    }


# =============================================================================
# Data Module Factory
# =============================================================================

def create_dataloader(
    hdf5_path: str,
    labels_path: str,
    split: str,
    config: DataConfig,
    batch_size: int,
    use_isomer_sampler: bool = True,
    num_workers: int = 4,
    shuffle: bool = True,
) -> DataLoader:
    """
    创建DataLoader
    
    Args:
        hdf5_path: HDF5文件路径
        labels_path: labels文件路径
        split: 'train', 'val', 'test'
        config: 数据配置
        batch_size: batch大小
        use_isomer_sampler: 是否使用IsomerBatchSampler
        num_workers: 工作进程数
        shuffle: 是否打乱 (当use_isomer_sampler=True时忽略)
    
    Returns:
        DataLoader
    """
    dataset = PiSTDataset(
        hdf5_path=hdf5_path,
        labels_path=labels_path,
        split=split,
        config=config,
        cache_fingerprints=True,
        augment=(split == "train"),
    )
    
    if use_isomer_sampler and split == "train":
        labels_df = dataset.get_labels_df()
        sampler = IsomerBatchSampler(
            labels_df=labels_df,
            batch_size=batch_size,
            n_formulas_per_batch=config.n_formulas_per_batch if hasattr(config, 'n_formulas_per_batch') else 16,
            samples_per_inchikey=config.samples_per_inchikey if hasattr(config, 'samples_per_inchikey') else 4,
            max_isomers_per_formula=config.max_isomers_per_formula if hasattr(config, 'max_isomers_per_formula') else 8,
            shuffle=True,
        )
        
        dataloader = DataLoader(
            dataset,
            batch_sampler=sampler,
            collate_fn=pist_collate_fn,
            num_workers=num_workers,
            pin_memory=config.pin_memory,
        )
    else:
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            collate_fn=pist_collate_fn,
            num_workers=num_workers,
            pin_memory=config.pin_memory,
            drop_last=False,
        )
    
    return dataloader


# =============================================================================
# 测试
# =============================================================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--hdf5", type=str, required=True)
    parser.add_argument("--labels", type=str, required=True)
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    
    config = DataConfig()
    config.max_peaks = 60
    
    # 创建数据集
    dataset = PiSTDataset(
        hdf5_path=args.hdf5,
        labels_path=args.labels,
        split=args.split,
        config=config,
    )
    
    print(f"\nDataset size: {len(dataset)}")
    print(f"Number of compounds: {dataset.num_compounds}")
    
    # 测试单个样本
    sample = dataset[0]
    print(f"\nSample keys: {sample.keys()}")
    print(f"mzs shape: {sample['mzs'].shape}")
    print(f"fingerprint shape: {sample['fingerprint'].shape}")
    print(f"compound_id: {sample['compound_id']}")
    
    # 测试IsomerBatchSampler
    labels_df = dataset.get_labels_df()
    sampler = IsomerBatchSampler(
        labels_df=labels_df,
        batch_size=args.batch_size,
    )
    
    print(f"\nSampler length: {len(sampler)}")
    
    # 测试DataLoader
    dataloader = DataLoader(
        dataset,
        batch_sampler=sampler,
        collate_fn=pist_collate_fn,
        num_workers=0,
    )
    
    batch = next(iter(dataloader))
    print(f"\nBatch keys: {batch.keys()}")
    print(f"mzs shape: {batch['mzs'].shape}")
    print(f"masks shape: {batch['masks'].shape}")
    print(f"compound_ids: {batch['compound_ids'][:10]}")
    print(f"formulas: {batch['formulas'][:5]}")
    
    # 分析batch中的异构体分布
    from collections import Counter
    formula_counts = Counter(batch['formulas'])
    print(f"\nFormula distribution in batch:")
    for formula, count in formula_counts.most_common(5):
        print(f"  {formula}: {count} samples")
    
    dataset.close()
