"""
dataset.py - PyTorch Dataset类

功能:
1. 从HDF5文件加载预处理数据
2. 支持按split过滤 (train/val/test)
3. 提供collate函数用于DataLoader

使用方法:
    from dataset import NIST20Dataset, collate_fn
    
    dataset = NIST20Dataset(
        hdf5_path="${FIST_LEGACY_ROOT}/SpectralVec/spectral_encoder_v3/data/nist20_processed.hdf5",
        labels_path="${FIST_LEGACY_ROOT}/SpectralVec/spectral_encoder_v3/data/labels_with_split.tsv",
        split="train",
    )
    
    dataloader = DataLoader(dataset, batch_size=32, collate_fn=collate_fn)
"""

from pathlib import Path
from typing import Optional, Dict, List

import numpy as np
import pandas as pd
import h5py
import torch
from torch.utils.data import Dataset, DataLoader


class NIST20Dataset(Dataset):
    """
    NIST20 MS/MS数据集
    
    参数:
        hdf5_path: HDF5文件路径
        labels_path: labels.tsv文件路径 (可选，如果需要split过滤)
        split: 'train', 'val', 'test' 或 None (全部)
        max_peaks: 最大峰数限制 (可选)
        transform: 数据变换函数 (可选)
    """
    
    def __init__(
        self,
        hdf5_path: str,
        labels_path: Optional[str] = None,
        split: Optional[str] = None,
        max_peaks: Optional[int] = None,
        transform=None,
    ):
        self.hdf5_path = Path(hdf5_path)
        self.max_peaks = max_peaks
        self.transform = transform
        
        # 打开HDF5文件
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
        self.precursor_mzs = self.metadata_grp["precursor_mzs"][:]
        self.collision_energies = self.metadata_grp["collision_energies"][:]
        self.adduct_types = self.metadata_grp["adduct_types"][:]
        self.instruments = self.metadata_grp["instruments"][:]
        self.n_peaks = self.metadata_grp["n_peaks"][:]
        
        # 创建索引映射
        self.spec_id_to_idx = {sid: idx for idx, sid in enumerate(self.spec_ids)}
        
        # 处理split过滤
        if split is not None and labels_path is not None:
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
        
        print(f"NIST20Dataset: {len(self.indices)} samples loaded (split={split})")
    
    def __len__(self) -> int:
        return len(self.indices)
    
    def __getitem__(self, idx: int) -> Dict:
        real_idx = self.indices[idx]
        
        # 从HDF5加载谱图数据
        sample_grp = self.samples_grp[f"sample_{real_idx}"]
        
        mzs = sample_grp["mzs"][:]
        intensities = sample_grp["intensities"][:]
        neutral_losses = sample_grp["neutral_losses"][:]
        relative_mzs = sample_grp["relative_mzs"][:]
        ranks = sample_grp["ranks"][:]
        log_intensities = sample_grp["log_intensities"][:]
        sqrt_intensities = sample_grp["sqrt_intensities"][:]
        
        # 峰数限制
        if self.max_peaks is not None and len(mzs) > self.max_peaks:
            top_idx = np.argsort(intensities)[-self.max_peaks:]
            top_idx = np.sort(top_idx)
            mzs = mzs[top_idx]
            intensities = intensities[top_idx]
            neutral_losses = neutral_losses[top_idx]
            relative_mzs = relative_mzs[top_idx]
            ranks = np.argsort(np.argsort(-intensities)) + 1  # 重新计算rank
            log_intensities = log_intensities[top_idx]
            sqrt_intensities = sqrt_intensities[top_idx]
        
        sample = {
            # 标识
            "spec_id": self.spec_ids[real_idx],
            "smiles": self.smiles_list[real_idx],
            "idx": real_idx,
            
            # 谱图特征
            "mzs": mzs,
            "intensities": intensities,
            "neutral_losses": neutral_losses,
            "relative_mzs": relative_mzs,
            "ranks": ranks,
            "log_intensities": log_intensities,
            "sqrt_intensities": sqrt_intensities,
            "n_peaks": len(mzs),
            
            # 实验条件
            "precursor_mz": float(self.precursor_mzs[real_idx]),
            "collision_energy": float(self.collision_energies[real_idx]),
            "adduct_type": int(self.adduct_types[real_idx]),
            "instrument": int(self.instruments[real_idx]),
        }
        
        if self.transform is not None:
            sample = self.transform(sample)
        
        return sample
    
    def close(self):
        """关闭HDF5文件"""
        self.h5_file.close()
    
    def __del__(self):
        try:
            self.h5_file.close()
        except:
            pass


def collate_fn(batch: List[Dict]) -> Dict:
    """
    批处理函数，将变长谱图整理为张量
    
    返回:
        Dict: 包含padding后的张量和掩码
    """
    batch_size = len(batch)
    max_peaks = max(sample["n_peaks"] for sample in batch)
    
    # 初始化张量
    mzs = torch.zeros(batch_size, max_peaks, dtype=torch.float32)
    intensities = torch.zeros(batch_size, max_peaks, dtype=torch.float32)
    neutral_losses = torch.zeros(batch_size, max_peaks, dtype=torch.float32)
    relative_mzs = torch.zeros(batch_size, max_peaks, dtype=torch.float32)
    ranks = torch.zeros(batch_size, max_peaks, dtype=torch.long)
    log_intensities = torch.zeros(batch_size, max_peaks, dtype=torch.float32)
    sqrt_intensities = torch.zeros(batch_size, max_peaks, dtype=torch.float32)
    
    # 掩码
    masks = torch.zeros(batch_size, max_peaks, dtype=torch.bool)
    
    # 标量特征
    precursor_mzs = torch.zeros(batch_size, dtype=torch.float32)
    collision_energies = torch.zeros(batch_size, dtype=torch.float32)
    adduct_types = torch.zeros(batch_size, dtype=torch.long)
    instruments = torch.zeros(batch_size, dtype=torch.long)
    n_peaks_tensor = torch.zeros(batch_size, dtype=torch.long)
    
    for i, sample in enumerate(batch):
        n = sample["n_peaks"]
        mzs[i, :n] = torch.from_numpy(sample["mzs"])
        intensities[i, :n] = torch.from_numpy(sample["intensities"])
        neutral_losses[i, :n] = torch.from_numpy(sample["neutral_losses"])
        relative_mzs[i, :n] = torch.from_numpy(sample["relative_mzs"])
        ranks[i, :n] = torch.from_numpy(sample["ranks"].astype(np.int64))
        log_intensities[i, :n] = torch.from_numpy(sample["log_intensities"])
        sqrt_intensities[i, :n] = torch.from_numpy(sample["sqrt_intensities"])
        masks[i, :n] = True
        
        precursor_mzs[i] = sample["precursor_mz"]
        collision_energies[i] = sample["collision_energy"]
        adduct_types[i] = sample["adduct_type"]
        instruments[i] = sample["instrument"]
        n_peaks_tensor[i] = n
    
    return {
        # 谱图特征 [B, max_peaks]
        "mzs": mzs,
        "intensities": intensities,
        "neutral_losses": neutral_losses,
        "relative_mzs": relative_mzs,
        "ranks": ranks,
        "log_intensities": log_intensities,
        "sqrt_intensities": sqrt_intensities,
        
        # 掩码 [B, max_peaks]
        "masks": masks,
        
        # 标量特征 [B]
        "precursor_mzs": precursor_mzs,
        "collision_energies": collision_energies,
        "adduct_types": adduct_types,
        "instruments": instruments,
        "n_peaks": n_peaks_tensor,
        
        # 元信息
        "smiles": [sample["smiles"] for sample in batch],
        "spec_ids": [sample["spec_id"] for sample in batch],
    }


# =============================================================================
# 测试
# =============================================================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--hdf5", type=str, required=True)
    parser.add_argument("--labels", type=str, required=True)
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    
    # 创建数据集
    dataset = NIST20Dataset(
        hdf5_path=args.hdf5,
        labels_path=args.labels,
        split=args.split,
    )
    
    # 创建DataLoader
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=0,
    )
    
    # 测试一个batch
    batch = next(iter(dataloader))
    
    print("\n[Batch Info]")
    print(f"  Batch size: {len(batch['smiles'])}")
    print(f"  mzs shape: {batch['mzs'].shape}")
    print(f"  masks shape: {batch['masks'].shape}")
    print(f"  precursor_mzs: {batch['precursor_mzs']}")
    print(f"  collision_energies: {batch['collision_energies']}")
    print(f"  n_peaks: {batch['n_peaks']}")
    print(f"  smiles[0]: {batch['smiles'][0][:50]}...")
    
    dataset.close()
