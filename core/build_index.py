"""
build_index.py - 构建 PiST-RAG 统一 FAISS 索引

功能:
    使用训练好的 PiST v2 模型 (best.pt) 对 NIST20 + HMDB 谱图进行批量推理，
    生成 512D embedding，并构建 FAISS 向量索引。

输入:
    - best.pt: 训练好的 PiST v2 模型
    - NIST20 HDF5 + labels
    - HMDB processed HDF5 + labels (由 preprocess_hmdb_preds.py 生成)

输出:
    - unified_index.faiss: FAISS 索引 (或按数据源分离)
    - metadata.pkl: 化合物元数据
    - precursor_mz_index.npy: precursor m/z 数组 (用于预过滤)

    python build_index.py --checkpoint ${FIST_LEGACY_ROOT}/SpectralVec/spectral_encoder_v3/experiments/pist_v2/best.pt --sources nist20:${FIST_LEGACY_ROOT}/SpectralVec/spectral_encoder_v3/data/nist20_processed.hdf5:${FIST_LEGACY_ROOT}/SpectralVec/spectral_encoder_v3/data/labels_with_split.tsv:train hmdb:${FIST_LEGACY_ROOT}/SpectralVec/spectral_encoder_v3/data/hmdb_processed.hdf5:${FIST_LEGACY_ROOT}/SpectralVec/spectral_encoder_v3/data/hmdb_labels.tsv --output-dir ${FIST_LEGACY_ROOT}/SpectralVec/spectral_encoder_v3/rag/ --index-type flat --batch-size 256
    
Author: PiST-RAG
"""

import os
import sys
import pickle
import argparse
import logging
import time
from pathlib import Path
from typing import List, Dict, Optional, Tuple

import numpy as np
import h5py
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

try:
    import faiss
except ImportError:
    print("FAISS 未安装, 请运行: pip install faiss-cpu  (或 faiss-gpu)")
    sys.exit(1)


# =============================================================================
# 简化的 Dataset (不需要指纹，只做编码推理)
# =============================================================================

class InferenceDataset(Dataset):
    """
    精简的推理数据集 - 用于索引构建
    
    与 PiSTDataset 格式兼容，但不计算指纹
    """
    
    def __init__(self, hdf5_path: str, labels_path: str, split: str = None, max_peaks: int = 60):
        self.max_peaks = max_peaks
        self.h5_file = h5py.File(hdf5_path, "r")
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
        
        self.precursor_mzs = self.metadata_grp["precursor_mzs"][:]
        self.collision_energies = self.metadata_grp["collision_energies"][:]
        self.adduct_types = self.metadata_grp["adduct_types"][:]
        self.instruments = self.metadata_grp["instruments"][:]
        self.n_peaks_arr = self.metadata_grp["n_peaks"][:]
        
        # 可选的split过滤
        if split is not None:
            import pandas as pd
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
        
        logging.info(f"InferenceDataset: {len(self.indices)} samples from {hdf5_path}")
    
    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        real_idx = self.indices[idx]
        
        sample_grp = self.samples_grp[f"sample_{real_idx}"]
        
        mzs = sample_grp["mzs"][:]
        intensities = sample_grp["intensities"][:]
        neutral_losses = sample_grp["neutral_losses"][:]
        log_intensities = sample_grp["log_intensities"][:]
        ranks = sample_grp["ranks"][:]
        
        n_peaks = len(mzs)
        
        # 截断到 max_peaks (按强度保留最强的峰)
        if self.max_peaks is not None and n_peaks > self.max_peaks:
            top_idx = np.argsort(intensities)[-self.max_peaks:]
            top_idx = np.sort(top_idx)  # 保持 m/z 顺序
            mzs = mzs[top_idx]
            intensities = intensities[top_idx]
            neutral_losses = neutral_losses[top_idx]
            log_intensities = log_intensities[top_idx]
            ranks = np.arange(1, len(top_idx) + 1).astype(ranks.dtype)
            n_peaks = len(mzs)
        
        return {
            "spec_id": self.spec_ids[real_idx],
            "smiles": self.smiles_list[real_idx],
            "inchikey": self.inchikeys[real_idx],
            "formula": self.formulas[real_idx],
            "mzs": mzs.astype(np.float32),
            "intensities": intensities.astype(np.float32),
            "neutral_losses": neutral_losses.astype(np.float32),
            "log_intensities": log_intensities.astype(np.float32),
            "ranks": ranks.astype(np.int64),
            "n_peaks": n_peaks,
            "precursor_mz": float(self.precursor_mzs[real_idx]),
            "collision_energy": float(self.collision_energies[real_idx]),
            "adduct_type": int(self.adduct_types[real_idx]),
            "instrument": int(self.instruments[real_idx]),
        }
    
    def close(self):
        if hasattr(self, 'h5_file') and self.h5_file:
            self.h5_file.close()
    
    def __del__(self):
        self.close()


def inference_collate_fn(batch):
    """精简的 collate function (不含指纹和compound_id)"""
    batch_size = len(batch)
    max_peaks = max(s["n_peaks"] for s in batch)
    
    mzs = torch.zeros(batch_size, max_peaks, dtype=torch.float32)
    neutral_losses = torch.zeros(batch_size, max_peaks, dtype=torch.float32)
    log_intensities = torch.zeros(batch_size, max_peaks, dtype=torch.float32)
    ranks = torch.zeros(batch_size, max_peaks, dtype=torch.long)
    masks = torch.zeros(batch_size, max_peaks, dtype=torch.bool)
    
    precursor_mzs = torch.zeros(batch_size, dtype=torch.float32)
    collision_energies = torch.zeros(batch_size, dtype=torch.float32)
    adduct_types = torch.zeros(batch_size, dtype=torch.long)
    instruments = torch.zeros(batch_size, dtype=torch.long)
    
    for i, sample in enumerate(batch):
        n = sample["n_peaks"]
        mzs[i, :n] = torch.from_numpy(sample["mzs"])
        neutral_losses[i, :n] = torch.from_numpy(sample["neutral_losses"])
        log_intensities[i, :n] = torch.from_numpy(sample["log_intensities"])
        ranks[i, :n] = torch.from_numpy(sample["ranks"])
        masks[i, :n] = True
        
        precursor_mzs[i] = sample["precursor_mz"]
        collision_energies[i] = sample["collision_energy"]
        adduct_types[i] = sample["adduct_type"]
        instruments[i] = sample["instrument"]
    
    return {
        "mzs": mzs,
        "log_intensities": log_intensities,
        "neutral_losses": neutral_losses,
        "ranks": ranks,
        "masks": masks,
        "precursor_mzs": precursor_mzs,
        "collision_energies": collision_energies,
        "adduct_types": adduct_types,
        "instruments": instruments,
        # 元信息 (不送入模型)
        "spec_ids": [s["spec_id"] for s in batch],
        "smiles": [s["smiles"] for s in batch],
        "inchikeys": [s["inchikey"] for s in batch],
        "formulas": [s["formula"] for s in batch],
    }


# =============================================================================
# 模型加载
# =============================================================================

def load_model(checkpoint_path: str, device: torch.device):
    """加载 PiST v2 模型"""
    # 动态导入 (避免硬依赖)
    sys.path.insert(0, str(Path(checkpoint_path).parent.parent))
    from config import get_default_config
    from models import create_model
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    config = get_default_config()
    if "config" in checkpoint:
        config.model.embed_dim = checkpoint["config"].get("model_embed_dim", 512)
        config.model.num_layers = checkpoint["config"].get("model_num_layers", 6)
    
    model = create_model(config.model)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()
    
    epoch = checkpoint.get("epoch", "unknown")
    logging.info(f"模型加载完成 (epoch={epoch}, embed_dim={config.model.embed_dim})")
    
    return model, config


# =============================================================================
# 批量推理
# =============================================================================

def _encode_chunk(model, chunk_inputs, device, use_amp):
    """对一个 chunk 做编码，返回 numpy embedding"""
    model_inputs = {
        "mzs": chunk_inputs["mzs"].to(device),
        "log_intensities": chunk_inputs["log_intensities"].to(device),
        "neutral_losses": chunk_inputs["neutral_losses"].to(device),
        "ranks": chunk_inputs["ranks"].to(device),
        "masks": chunk_inputs["masks"].to(device),
        "collision_energies": chunk_inputs["collision_energies"].to(device),
        "precursor_mzs": chunk_inputs["precursor_mzs"].to(device),
        "adduct_types": chunk_inputs["adduct_types"].to(device),
        "instruments": chunk_inputs["instruments"].to(device),
    }
    if use_amp and device.type == "cuda":
        with torch.cuda.amp.autocast():
            emb = model.encode(**model_inputs)
    else:
        emb = model.encode(**model_inputs)
    return emb.cpu().numpy()


def _slice_batch(batch, start, end):
    """从 collated batch 中切出 [start:end] 子 batch"""
    sub = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            sub[k] = v[start:end]
        elif isinstance(v, list):
            sub[k] = v[start:end]
        else:
            sub[k] = v
    return sub


@torch.no_grad()
def extract_embeddings(
    model,
    dataloader,
    device,
    use_amp: bool = True,
) -> Tuple[np.ndarray, List[Dict]]:
    """
    批量提取 embedding (带 OOM 自动降级)
    
    如果一个 batch 发生 CUDA OOM，自动拆分为更小的 chunk 重试。
    
    Returns:
        embeddings: [N, embed_dim] float32
        metadata: List[Dict]
    """
    all_embeddings = []
    all_metadata = []
    oom_count = 0
    
    for batch in tqdm(dataloader, desc="Extracting embeddings"):
        batch_size = len(batch["spec_ids"])
        
        # 尝试整个 batch 直接推理
        try:
            emb_np = _encode_chunk(model, batch, device, use_amp)
            all_embeddings.append(emb_np)
        except RuntimeError as e:
            if "out of memory" not in str(e).lower():
                raise
            # OOM: 清理显存，拆分为小 chunk 逐个处理
            oom_count += 1
            if oom_count <= 3:
                logging.warning(f"OOM on batch (size={batch_size}), 拆分为小 chunk 重试...")
            torch.cuda.empty_cache()
            
            chunk_size = max(1, batch_size // 4)  # 拆成 ~4 份
            chunk_embs = []
            for cs in range(0, batch_size, chunk_size):
                ce = min(cs + chunk_size, batch_size)
                sub_batch = _slice_batch(batch, cs, ce)
                try:
                    sub_emb = _encode_chunk(model, sub_batch, device, use_amp)
                    chunk_embs.append(sub_emb)
                except RuntimeError as e2:
                    if "out of memory" not in str(e2).lower():
                        raise
                    # 再次 OOM: 逐样本处理
                    torch.cuda.empty_cache()
                    for si in range(cs, ce):
                        single = _slice_batch(batch, si, si + 1)
                        single_emb = _encode_chunk(model, single, device, use_amp)
                        chunk_embs.append(single_emb)
                        torch.cuda.empty_cache()
            
            emb_np = np.vstack(chunk_embs)
            all_embeddings.append(emb_np)
        
        # 收集元数据
        for i in range(batch_size):
            all_metadata.append({
                "spec_id": batch["spec_ids"][i],
                "smiles": batch["smiles"][i],
                "inchikey": batch["inchikeys"][i],
                "formula": batch["formulas"][i],
                "precursor_mz": float(batch["precursor_mzs"][i]),
                "collision_energy": float(batch["collision_energies"][i]),
                "adduct_type": int(batch["adduct_types"][i]),
                "instrument": int(batch["instruments"][i]),
            })
        
        # 定期清理显存
        if device.type == "cuda":
            torch.cuda.empty_cache()
    
    if oom_count > 0:
        logging.warning(f"共发生 {oom_count} 次 OOM, 均已通过拆分 chunk 恢复")
    
    all_embeddings = np.vstack(all_embeddings)
    logging.info(f"提取完成: {all_embeddings.shape}")
    
    return all_embeddings, all_metadata


# =============================================================================
# FAISS 索引构建
# =============================================================================

def build_faiss_index(
    embeddings: np.ndarray,
    index_type: str = "flat",
    nlist: int = 4096,
    normalize: bool = True,
) -> faiss.Index:
    """
    构建 FAISS 索引
    
    Args:
        embeddings: [N, D] float32
        index_type: "flat" (暴力搜索) 或 "ivf" (倒排索引)
        nlist: IVF 的聚类中心数
        normalize: 是否L2归一化 (推荐，使内积等价于余弦相似度)
    
    Returns:
        FAISS Index
    """
    n, d = embeddings.shape
    logging.info(f"构建 FAISS 索引: N={n:,}, D={d}, type={index_type}")
    
    if normalize:
        logging.info("  L2 归一化...")
        faiss.normalize_L2(embeddings)
    
    if index_type == "flat":
        # 精确搜索 (无损)
        index = faiss.IndexFlatIP(d)
        index.add(embeddings)
        logging.info(f"  IndexFlatIP: {index.ntotal:,} 向量")
        
    elif index_type == "ivf":
        # IVF 倒排索引 (近似搜索)
        quantizer = faiss.IndexFlatIP(d)
        index = faiss.IndexIVFFlat(quantizer, d, nlist, faiss.METRIC_INNER_PRODUCT)
        
        logging.info(f"  训练 IVF (nlist={nlist})...")
        index.train(embeddings)
        index.add(embeddings)
        index.nprobe = 64  # 默认搜索64个聚类
        logging.info(f"  IndexIVFFlat: {index.ntotal:,} 向量, nprobe={index.nprobe}")
    
    else:
        raise ValueError(f"未知的索引类型: {index_type}")
    
    return index


# =============================================================================
# 主流程
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Build PiST-RAG FAISS Index")
    
    # 模型
    parser.add_argument("--checkpoint", type=str, required=True,
        help="PiST v2 模型路径 (best.pt)")
    
    # 数据源 (可指定多个)
    parser.add_argument("--sources", nargs="+", type=str, required=True,
        help="数据源配置, 格式: name:hdf5_path:labels_path[:split]"
             " 例: nist20:/data/nist20.hdf5:/data/labels.tsv:train"
             "     hmdb:/data/hmdb.hdf5:/data/hmdb_labels.tsv")
    
    # 输出
    parser.add_argument("--output-dir", type=str, required=True,
        help="输出目录")
    
    # 索引配置
    parser.add_argument("--index-type", type=str, default="flat",
        choices=["flat", "ivf"],
        help="FAISS索引类型: flat (精确) 或 ivf (近似)")
    parser.add_argument("--nlist", type=int, default=4096,
        help="IVF 聚类中心数 (仅对 ivf 有效)")
    parser.add_argument("--no-normalize", action="store_true",
        help="不进行L2归一化 (默认会归一化)")
    
    # 推理参数
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-peaks", type=int, default=60,
        help="最大峰数量 (截断到此值，防止OOM)")
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--no-amp", action="store_true",
        help="禁用混合精度推理")
    
    args = parser.parse_args()
    
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    
    # 设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"设备: {device}")
    
    # 创建输出目录
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 加载模型
    model, config = load_model(args.checkpoint, device)
    
    # 处理所有数据源
    all_embeddings = []
    all_metadata = []
    source_stats = {}
    
    for source_spec in args.sources:
        parts = source_spec.split(":")
        if len(parts) < 3:
            logging.error(f"数据源格式错误: {source_spec}")
            logging.error("正确格式: name:hdf5_path:labels_path[:split]")
            continue
        
        source_name = parts[0]
        hdf5_path = parts[1]
        labels_path = parts[2]
        split = parts[3] if len(parts) > 3 else None
        
        logging.info(f"\n{'='*60}")
        logging.info(f"处理数据源: {source_name}")
        logging.info(f"  HDF5: {hdf5_path}")
        logging.info(f"  Labels: {labels_path}")
        logging.info(f"  Split: {split or 'all'}")
        
        # 创建数据集
        dataset = InferenceDataset(hdf5_path, labels_path, split=split, max_peaks=args.max_peaks)
        dataloader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=inference_collate_fn,
            num_workers=args.num_workers,
            pin_memory=True,
        )
        
        # 提取 embedding
        t0 = time.time()
        embeddings, metadata = extract_embeddings(
            model, dataloader, device,
            use_amp=not args.no_amp,
        )
        dt = time.time() - t0
        
        # 标记数据源
        for m in metadata:
            m["source"] = source_name
        
        all_embeddings.append(embeddings)
        all_metadata.extend(metadata)
        
        source_stats[source_name] = {
            "n_samples": len(metadata),
            "n_unique_inchikeys": len(set(m["inchikey"] for m in metadata)),
            "time_seconds": dt,
        }
        
        logging.info(f"  完成: {len(metadata):,} 样本, {dt:.1f}s")
        
        dataset.close()
    
    # 合并所有 embedding
    all_embeddings = np.vstack(all_embeddings)
    logging.info(f"\n总计: {all_embeddings.shape[0]:,} 样本, {all_embeddings.shape[1]}D")
    
    # 构建 FAISS 索引
    t0 = time.time()
    index = build_faiss_index(
        all_embeddings,
        index_type=args.index_type,
        nlist=args.nlist,
        normalize=not args.no_normalize,
    )
    dt_index = time.time() - t0
    
    # 保存
    index_path = output_dir / "unified_index.faiss"
    metadata_path = output_dir / "metadata.pkl"
    mz_index_path = output_dir / "precursor_mz_index.npy"
    embeddings_path = output_dir / "embeddings.npy"
    
    logging.info(f"\n保存索引和元数据...")
    faiss.write_index(index, str(index_path))
    logging.info(f"  FAISS 索引: {index_path} ({index_path.stat().st_size / 1024**2:.1f} MB)")
    
    with open(metadata_path, "wb") as f:
        pickle.dump(all_metadata, f)
    logging.info(f"  元数据: {metadata_path} ({metadata_path.stat().st_size / 1024**2:.1f} MB)")
    
    # precursor m/z 索引
    mz_array = np.array([m["precursor_mz"] for m in all_metadata], dtype=np.float32)
    np.save(mz_index_path, mz_array)
    logging.info(f"  m/z 索引: {mz_index_path}")
    
    # 保存原始 embedding (用于后续分析)
    np.save(embeddings_path, all_embeddings)
    logging.info(f"  Embedding: {embeddings_path} ({embeddings_path.stat().st_size / 1024**2:.1f} MB)")
    
    # 统计摘要
    logging.info(f"\n{'='*60}")
    logging.info("构建完成！索引摘要:")
    logging.info(f"  总向量数: {index.ntotal:,}")
    logging.info(f"  向量维度: {all_embeddings.shape[1]}")
    logging.info(f"  索引类型: {args.index_type}")
    logging.info(f"  索引构建耗时: {dt_index:.1f}s")
    logging.info(f"  唯一化合物数: {len(set(m['inchikey'] for m in all_metadata)):,}")
    
    for src, stats in source_stats.items():
        logging.info(f"  [{src}] {stats['n_samples']:,} 样本, "
                     f"{stats['n_unique_inchikeys']:,} 化合物, "
                     f"{stats['time_seconds']:.1f}s")
    
    # 保存构建配置
    build_info = {
        "checkpoint": args.checkpoint,
        "sources": args.sources,
        "index_type": args.index_type,
        "nlist": args.nlist,
        "normalized": not args.no_normalize,
        "n_total": index.ntotal,
        "embed_dim": all_embeddings.shape[1],
        "source_stats": source_stats,
    }
    
    import json
    with open(output_dir / "build_info.json", "w") as f:
        json.dump(build_info, f, indent=2)


if __name__ == "__main__":
    main()