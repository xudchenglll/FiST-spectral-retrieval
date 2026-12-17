"""
run_exp_c.py - Exp-C: 表征质量定量分析

对 Full 模型和消融变体的嵌入空间进行定量分析, 计算以下指标:
  C1: 对齐度 (Alignment) 与 均匀度 (Uniformity)
  C2: 同分异构体区分度 (类内/类间余弦距离)
  C3: CE 不变性 (同化合物不同碰撞能量的嵌入一致性)

评估模型: Full + A1 (no MDB) + A2 (no Condition) + A4 (no Isomer Sampler)

使用方法:
    python run_exp_c.py --hdf5 /data/zhangxiaofeng/SpectralVec/spectral_encoder_v3/data/nist20_processed.hdf5 --labels /data/zhangxiaofeng/SpectralVec/spectral_encoder_v3/data/labels_with_split.tsv --full-checkpoint /data/zhangxiaofeng/SpectralVec/spectral_encoder_v3/experiments/pist_v2/best.pt --ablation-dir /data/zhangxiaofeng/SpectralVec/spectral_encoder_v3/experiments/exp_b --output-dir /data/zhangxiaofeng/SpectralVec/spectral_encoder_v3/experiments/exp_c

    # 仅评估 Full 模型
    python run_exp_c.py \
        --hdf5 /data/zhangxiaofeng/SpectralVec/spectral_encoder_v3/data/nist20_processed.hdf5 \
        --labels /data/zhangxiaofeng/SpectralVec/spectral_encoder_v3/data/labels_with_split.tsv \
        --full-checkpoint /data/zhangxiaofeng/SpectralVec/spectral_encoder_v3/experiments/pist_v2/best.pt \
        --output-dir /data/zhangxiaofeng/SpectralVec/spectral_encoder_v3/experiments/exp_c \
        --variants Full
"""

import os
import sys
import argparse
import json
import gc
import logging
import time
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

# 本地模块
from config import get_default_config, DataConfig, ModelConfig
from models import PiSTModel, create_model
from pist_dataset import PiSTDataset, pist_collate_fn


# =============================================================================
# 消融模型支持 (与 run_exp_b.py 一致)
# =============================================================================

class PiSTModel_NoCondition(PiSTModel):
    """A2 变体: 移除 ConditionEmbedding"""

    def encode(
        self,
        mzs, log_intensities, neutral_losses, ranks, masks,
        collision_energies, precursor_mzs, adduct_types, instruments,
    ) -> torch.Tensor:
        peak_emb = self.peak_embedding(mzs, log_intensities, neutral_losses, ranks)
        encoded = self.encoder(peak_emb, mzs, masks)
        embedding = self.pooling(encoded, masks)
        return embedding


def create_ablation_model(config: ModelConfig, variant: str) -> PiSTModel:
    """根据消融变体创建模型"""
    import torch.nn as nn
    if variant == "A2":
        model = PiSTModel_NoCondition(config)
    else:
        model = PiSTModel(config)

    for m in model.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    return model


def safe_torch_load(path, map_location=None):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


# =============================================================================
# 嵌入提取
# =============================================================================

@torch.no_grad()
def extract_embeddings(
    checkpoint_path: str,
    variant: str,
    hdf5_path: str,
    labels_path: str,
    split: str,
    device: torch.device,
    batch_size: int = 256,
    num_workers: int = 4,
    max_peaks: int = 60,
) -> Tuple[np.ndarray, List[str], List[str], List[float]]:
    """
    提取嵌入向量及元数据

    Returns:
        embeddings, inchikeys_14, formulas, collision_energies
    """
    logging.info(f"加载模型: {variant} ({checkpoint_path})")
    checkpoint = safe_torch_load(checkpoint_path, map_location='cpu')

    config = get_default_config()
    if "config" in checkpoint:
        ckpt_cfg = checkpoint["config"]
        config.model.embed_dim = ckpt_cfg.get("model_embed_dim", config.model.embed_dim)
        config.model.num_layers = ckpt_cfg.get("model_num_layers", config.model.num_layers)
        config.model.use_mass_diff_bias = ckpt_cfg.get("use_mass_diff_bias", config.model.use_mass_diff_bias)
    config.data.max_peaks = max_peaks

    ckpt_variant = checkpoint.get("variant", "Full")
    model = create_ablation_model(config.model, ckpt_variant)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    del checkpoint
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()

    # 数据集
    data_config = DataConfig()
    data_config.max_peaks = max_peaks

    dataset = PiSTDataset(
        hdf5_path=hdf5_path,
        labels_path=labels_path,
        split=split,
        config=data_config,
        cache_fingerprints=False,
        augment=False,
    )

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=pist_collate_fn,
        num_workers=num_workers,
    )

    all_embeddings = []
    all_inchikeys = []
    all_formulas = []
    all_ces = []

    for batch in tqdm(dataloader, desc=f"[{variant}] Extracting embeddings", leave=False):
        batch_device = {
            k: v.to(device) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()
        }
        embedding = model.encode(
            mzs=batch_device["mzs"],
            log_intensities=batch_device["log_intensities"],
            neutral_losses=batch_device["neutral_losses"],
            ranks=batch_device["ranks"],
            masks=batch_device["masks"],
            collision_energies=batch_device["collision_energies"],
            precursor_mzs=batch_device["precursor_mzs"],
            adduct_types=batch_device["adduct_types"],
            instruments=batch_device["instruments"],
        )
        all_embeddings.append(embedding.cpu().numpy())
        all_inchikeys.extend(batch["inchikeys"])
        all_formulas.extend(batch["formulas"])
        # collision_energies 是 tensor
        all_ces.extend(batch["collision_energies"].cpu().numpy().tolist())

    embeddings = np.concatenate(all_embeddings, axis=0)
    inchikeys_14 = [ik[:14] for ik in all_inchikeys]

    logging.info(f"  [{variant}] 嵌入 shape={embeddings.shape}, "
                 f"化合物数={len(set(inchikeys_14))}")

    dataset.close()
    del model
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()

    return embeddings, inchikeys_14, all_formulas, all_ces


# =============================================================================
# C1: Alignment & Uniformity
# =============================================================================

def compute_alignment(
    embeddings: np.ndarray,
    inchikeys: List[str],
    max_pairs: int = 500000,
) -> float:
    """
    计算对齐度: 正样本对嵌入的 L2 距离平方的期望

    正样本定义: 同 InChIKey14 的不同谱图

    ℓ_align = E_{(x, x+) ~ p_pos} [ ||z_x - z_{x+}||^2 ]
    越小越好
    """
    # L2 归一化
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-8
    emb_norm = embeddings / norms

    # 按 InChIKey 分组
    ik_to_indices = defaultdict(list)
    for i, ik in enumerate(inchikeys):
        ik_to_indices[ik].append(i)

    # 收集所有正样本对
    pos_pairs = []
    for ik, indices in ik_to_indices.items():
        if len(indices) < 2:
            continue
        for i in range(len(indices)):
            for j in range(i + 1, len(indices)):
                pos_pairs.append((indices[i], indices[j]))

    if not pos_pairs:
        return 0.0

    # 如果对数太多, 随机采样
    if len(pos_pairs) > max_pairs:
        rng = np.random.RandomState(42)
        selected = rng.choice(len(pos_pairs), max_pairs, replace=False)
        pos_pairs = [pos_pairs[s] for s in selected]

    # 计算 L2 距离的平方
    l2_sq_sum = 0.0
    for i, j in pos_pairs:
        diff = emb_norm[i] - emb_norm[j]
        l2_sq_sum += np.dot(diff, diff)

    alignment = l2_sq_sum / len(pos_pairs)
    return float(alignment)


def compute_uniformity(
    embeddings: np.ndarray,
    n_pairs: int = 100000,
    t: float = 2.0,
) -> float:
    """
    计算均匀度: 随机样本对的高斯核期望的对数

    ℓ_uniform = log E_{(x, y) ~ p_data} [ exp(-t * ||z_x - z_y||^2) ]
    越小越好 (表示嵌入越均匀分布在超球面上)
    """
    # L2 归一化
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-8
    emb_norm = embeddings / norms

    n = len(emb_norm)
    rng = np.random.RandomState(42)

    # 随机采样配对
    idx_a = rng.randint(0, n, size=n_pairs)
    idx_b = rng.randint(0, n, size=n_pairs)
    # 排除自身
    mask = idx_a != idx_b
    idx_a = idx_a[mask]
    idx_b = idx_b[mask]

    # 计算 ||z_a - z_b||^2
    diff = emb_norm[idx_a] - emb_norm[idx_b]
    sq_dists = np.sum(diff ** 2, axis=1)

    # log mean exp(-t * dist^2)
    log_vals = -t * sq_dists
    # 数值稳定的 log-mean-exp
    max_val = np.max(log_vals)
    uniformity = max_val + np.log(np.mean(np.exp(log_vals - max_val)))

    return float(uniformity)


# =============================================================================
# C2: 同分异构体区分度
# =============================================================================

def compute_isomer_discrimination(
    embeddings: np.ndarray,
    inchikeys: List[str],
    formulas: List[str],
) -> Dict:
    """
    计算同分异构体区分度

    类内余弦距离: 同 InChIKey 的嵌入与类均值的平均余弦距离
    类间余弦距离: 同分子式不同 InChIKey 的类均值嵌入间的余弦距离
    区分度比值: 类间 / 类内 (越大越好)
    """
    # L2 归一化
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-8
    emb_norm = embeddings / norms

    # 按 (分子式, InChIKey) 分组
    formula_structure = defaultdict(lambda: defaultdict(list))
    for i, (formula, ik) in enumerate(zip(formulas, inchikeys)):
        formula_structure[formula][ik].append(i)

    intra_distances = []
    inter_distances = []
    n_isomer_formulas = 0

    for formula, isomers in formula_structure.items():
        if len(isomers) < 2:
            continue
        n_isomer_formulas += 1

        # 计算每个 InChIKey 的类均值
        ik_means = {}
        for ik, indices in isomers.items():
            ik_means[ik] = emb_norm[indices].mean(axis=0)
            mean_vec = ik_means[ik]
            mean_norm = np.linalg.norm(mean_vec) + 1e-8
            mean_vec_normed = mean_vec / mean_norm

            # 类内距离: 每个样本与类均值的余弦距离
            if len(indices) > 1:
                for idx in indices:
                    cos_dist = 1 - np.dot(emb_norm[idx], mean_vec_normed)
                    intra_distances.append(cos_dist)

        # 类间距离: 不同 InChIKey 的类均值之间
        iks = list(ik_means.keys())
        for i in range(len(iks)):
            for j in range(i + 1, len(iks)):
                m_i = ik_means[iks[i]]
                m_j = ik_means[iks[j]]
                cos_dist = 1 - np.dot(
                    m_i / (np.linalg.norm(m_i) + 1e-8),
                    m_j / (np.linalg.norm(m_j) + 1e-8),
                )
                inter_distances.append(cos_dist)

    avg_intra = float(np.mean(intra_distances)) if intra_distances else 0.0
    avg_inter = float(np.mean(inter_distances)) if inter_distances else 0.0
    std_intra = float(np.std(intra_distances)) if intra_distances else 0.0
    std_inter = float(np.std(inter_distances)) if inter_distances else 0.0

    return {
        "intra_class_distance": avg_intra,
        "intra_class_distance_std": std_intra,
        "inter_class_distance": avg_inter,
        "inter_class_distance_std": std_inter,
        "isomer_discrimination_ratio": avg_inter / (avg_intra + 1e-8),
        "n_isomer_formulas": n_isomer_formulas,
        "n_intra_pairs": len(intra_distances),
        "n_inter_pairs": len(inter_distances),
    }


# =============================================================================
# C3: CE 不变性
# =============================================================================

def compute_ce_invariance(
    embeddings: np.ndarray,
    inchikeys: List[str],
    collision_energies: List[float],
) -> Dict:
    """
    评估碰撞能量不变性:
    同 InChIKey 不同碰撞能量的嵌入应保持一致

    指标:
    - 全局平均余弦距离 (越小越好)
    - 按 |ΔCE| 区间分段统计
    """
    # L2 归一化
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-8
    emb_norm = embeddings / norms

    # 按 InChIKey 分组
    ik_to_data = defaultdict(list)
    for i, ik in enumerate(inchikeys):
        ik_to_data[ik].append((i, collision_energies[i]))

    # 计算同化合物不同 CE 的余弦距离
    all_distances = []
    all_delta_ces = []
    n_compounds_multi_ce = 0

    for ik, items in ik_to_data.items():
        if len(items) < 2:
            continue

        # 检查是否有不同 CE
        ces = set(ce for _, ce in items)
        if len(ces) < 2:
            continue

        n_compounds_multi_ce += 1

        for a in range(len(items)):
            for b in range(a + 1, len(items)):
                idx_a, ce_a = items[a]
                idx_b, ce_b = items[b]
                cos_dist = 1 - np.dot(emb_norm[idx_a], emb_norm[idx_b])
                delta_ce = abs(ce_a - ce_b)
                all_distances.append(cos_dist)
                all_delta_ces.append(delta_ce)

    if not all_distances:
        return {
            "ce_invariance_avg_distance": 0.0,
            "ce_invariance_std_distance": 0.0,
            "n_compounds_multi_ce": 0,
            "n_pairs": 0,
        }

    all_distances = np.array(all_distances)
    all_delta_ces = np.array(all_delta_ces)

    # 全局统计
    result = {
        "ce_invariance_avg_distance": float(np.mean(all_distances)),
        "ce_invariance_std_distance": float(np.std(all_distances)),
        "ce_invariance_median_distance": float(np.median(all_distances)),
        "n_compounds_multi_ce": n_compounds_multi_ce,
        "n_pairs": len(all_distances),
    }

    # 按 |ΔCE| 区间分段
    bins = [(0, 10), (10, 30), (30, 60), (60, float('inf'))]
    bin_names = ["delta_ce_0_10", "delta_ce_10_30", "delta_ce_30_60", "delta_ce_60_plus"]

    for (lo, hi), name in zip(bins, bin_names):
        mask = (all_delta_ces >= lo) & (all_delta_ces < hi)
        if mask.sum() > 0:
            result[f"{name}_avg_dist"] = float(np.mean(all_distances[mask]))
            result[f"{name}_n_pairs"] = int(mask.sum())
        else:
            result[f"{name}_avg_dist"] = 0.0
            result[f"{name}_n_pairs"] = 0

    return result


# =============================================================================
# 单个模型的完整评估
# =============================================================================

VARIANT_DESCRIPTIONS = {
    "Full": "完整模型 (Full PiST)",
    "A1": "移除质量差偏置 (No Mass Difference Bias)",
    "A2": "移除全局条件嵌入 (No Condition Embedding)",
    "A4": "移除异构体采样 (No Isomer Batch Sampler)",
}


def evaluate_variant(
    variant: str,
    checkpoint_path: str,
    hdf5_path: str,
    labels_path: str,
    split: str,
    device: torch.device,
    batch_size: int = 256,
    num_workers: int = 4,
    max_peaks: int = 60,
) -> Dict:
    """评估单个模型变体的所有 Exp-C 指标"""
    logging.info(f"\n{'='*60}")
    logging.info(f"评估变体: {variant} — {VARIANT_DESCRIPTIONS.get(variant, '')}")
    logging.info(f"{'='*60}")
    t0 = time.time()

    # 1. 提取嵌入
    embeddings, inchikeys, formulas, ces = extract_embeddings(
        checkpoint_path, variant,
        hdf5_path, labels_path, split,
        device, batch_size, num_workers, max_peaks,
    )

    # 2. C1: Alignment & Uniformity
    logging.info(f"[{variant}] 计算 Alignment...")
    alignment = compute_alignment(embeddings, inchikeys)
    logging.info(f"[{variant}]   ℓ_align = {alignment:.6f}")

    logging.info(f"[{variant}] 计算 Uniformity...")
    uniformity = compute_uniformity(embeddings)
    logging.info(f"[{variant}]   ℓ_uniform = {uniformity:.6f}")

    # 3. C2: 同分异构体区分度
    logging.info(f"[{variant}] 计算异构体区分度...")
    isomer_metrics = compute_isomer_discrimination(embeddings, inchikeys, formulas)
    logging.info(f"[{variant}]   类内={isomer_metrics['intra_class_distance']:.6f}, "
                 f"类间={isomer_metrics['inter_class_distance']:.6f}, "
                 f"比值={isomer_metrics['isomer_discrimination_ratio']:.4f}")

    # 4. C3: CE 不变性
    logging.info(f"[{variant}] 计算 CE 不变性...")
    ce_metrics = compute_ce_invariance(embeddings, inchikeys, ces)
    logging.info(f"[{variant}]   CE 不变性距离={ce_metrics['ce_invariance_avg_distance']:.6f}, "
                 f"多CE化合物数={ce_metrics['n_compounds_multi_ce']}")

    elapsed = time.time() - t0

    # 合并结果
    result = {
        "variant": variant,
        "description": VARIANT_DESCRIPTIONS.get(variant, ""),
        "n_spectra": len(embeddings),
        "n_compounds": len(set(inchikeys)),
        "embed_dim": embeddings.shape[1],
        # C1
        "alignment": alignment,
        "uniformity": uniformity,
        # C2
        **isomer_metrics,
        # C3
        **ce_metrics,
        # 时间
        "time_seconds": elapsed,
    }

    logging.info(f"[{variant}] 完成 ({elapsed:.1f}s)")
    return result


# =============================================================================
# 结果汇总
# =============================================================================

def format_results_table(all_results: Dict[str, Dict]) -> str:
    """格式化结果表格"""
    variants = list(all_results.keys())
    sep = "-" * 120

    lines = [
        "\n" + "=" * 120,
        "Exp-C: 表征质量定量分析",
        "=" * 120,
    ]

    # 表1: Alignment & Uniformity & CE 不变性
    lines.append("\n[C1 + C3] Alignment / Uniformity / CE Invariance")
    lines.append(sep)
    header = f"{'Variant':<12} {'Description':<35} {'Align↓':>10} {'Uniform↓':>10} {'CE-Dist↓':>10} {'CE-Std':>10} {'#Multi-CE':>10}"
    lines.append(header)
    lines.append(sep)
    for v in variants:
        r = all_results[v]
        lines.append(
            f"{r['variant']:<12} "
            f"{r['description']:<35} "
            f"{r['alignment']:>10.6f} "
            f"{r['uniformity']:>10.4f} "
            f"{r['ce_invariance_avg_distance']:>10.6f} "
            f"{r['ce_invariance_std_distance']:>10.6f} "
            f"{r['n_compounds_multi_ce']:>10d}"
        )
    lines.append(sep)

    # 表2: 同分异构体区分度
    lines.append("\n[C2] Isomer Discrimination")
    lines.append(sep)
    header = f"{'Variant':<12} {'Description':<35} {'Intra↓':>10} {'Inter↑':>10} {'Ratio↑':>10} {'#Formulas':>10}"
    lines.append(header)
    lines.append(sep)
    for v in variants:
        r = all_results[v]
        lines.append(
            f"{r['variant']:<12} "
            f"{r['description']:<35} "
            f"{r['intra_class_distance']:>10.6f} "
            f"{r['inter_class_distance']:>10.6f} "
            f"{r['isomer_discrimination_ratio']:>10.4f} "
            f"{r['n_isomer_formulas']:>10d}"
        )
    lines.append(sep)

    # 表3: CE 不变性按 ΔCE 分段
    lines.append("\n[C3-Detail] CE Invariance by ΔCE Range")
    lines.append(sep)
    header = f"{'Variant':<12} {'ΔCE<10':>12} {'ΔCE 10-30':>12} {'ΔCE 30-60':>12} {'ΔCE>60':>12}"
    lines.append(header)
    lines.append(sep)
    for v in variants:
        r = all_results[v]
        lines.append(
            f"{r['variant']:<12} "
            f"{r.get('delta_ce_0_10_avg_dist', 0):>12.6f} "
            f"{r.get('delta_ce_10_30_avg_dist', 0):>12.6f} "
            f"{r.get('delta_ce_30_60_avg_dist', 0):>12.6f} "
            f"{r.get('delta_ce_60_plus_avg_dist', 0):>12.6f}"
        )
    lines.append(sep)
    lines.append("")

    return "\n".join(lines)


def save_results(all_results: Dict[str, Dict], output_dir: Path):
    """保存结果"""
    output_dir.mkdir(parents=True, exist_ok=True)

    # JSON
    json_path = output_dir / "exp_c_results.json"
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False, default=str)
    logging.info(f"JSON 已保存: {json_path}")

    # CSV (扁平化)
    csv_path = output_dir / "exp_c_results.csv"
    rows = []
    for v, r in all_results.items():
        row = {
            "variant": r["variant"],
            "description": r["description"],
            "alignment": r["alignment"],
            "uniformity": r["uniformity"],
            "intra_class_distance": r["intra_class_distance"],
            "inter_class_distance": r["inter_class_distance"],
            "isomer_discrimination_ratio": r["isomer_discrimination_ratio"],
            "ce_invariance_avg_distance": r["ce_invariance_avg_distance"],
            "ce_invariance_std_distance": r["ce_invariance_std_distance"],
            "n_compounds_multi_ce": r["n_compounds_multi_ce"],
        }
        # ΔCE 分段
        for key in ["delta_ce_0_10_avg_dist", "delta_ce_10_30_avg_dist",
                     "delta_ce_30_60_avg_dist", "delta_ce_60_plus_avg_dist"]:
            row[key] = r.get(key, 0.0)
        rows.append(row)

    pd.DataFrame(rows).to_csv(csv_path, index=False)
    logging.info(f"CSV 已保存: {csv_path}")

    # 人类可读表格
    table_str = format_results_table(all_results)
    table_path = output_dir / "exp_c_results.txt"
    with open(table_path, 'w', encoding='utf-8') as f:
        f.write(table_str)
    print(table_str)


# =============================================================================
# 主函数
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Exp-C: 表征质量定量分析",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # 数据
    parser.add_argument("--hdf5", type=str, required=True, help="NIST20 HDF5 文件路径")
    parser.add_argument("--labels", type=str, required=True, help="labels_with_split.tsv 路径")

    # 模型
    parser.add_argument("--full-checkpoint", type=str, required=True,
                        help="Full 模型检查点路径")
    parser.add_argument("--ablation-dir", type=str, default=None,
                        help="消融模型目录 (包含 A1/best.pt, A2/best.pt, A4/best.pt)")

    # 评估范围
    parser.add_argument("--variants", type=str, default="Full,A1,A2,A4",
                        help="要评估的变体列表, 逗号分隔")
    parser.add_argument("--split", type=str, default="test",
                        help="评估数据集 split (默认: test)")

    # 参数
    parser.add_argument("--batch-size", type=int, default=256, help="batch size")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader workers")
    parser.add_argument("--max-peaks", type=int, default=60, help="最大峰数")

    # 输出
    parser.add_argument("--output-dir", type=str, default="./experiments/exp_c",
                        help="输出目录")

    args = parser.parse_args()

    # 设置日志
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(output_dir / "exp_c.log", mode='a', encoding='utf-8'),
        ],
    )

    # 解析变体列表
    variants = [v.strip() for v in args.variants.split(",")]
    logging.info(f"评估变体: {variants}")

    # 构建 checkpoint 映射
    checkpoint_map = {}
    for v in variants:
        if v == "Full":
            checkpoint_map[v] = args.full_checkpoint
        else:
            if args.ablation_dir is None:
                logging.warning(f"消融变体 {v} 需要 --ablation-dir 参数, 跳过")
                continue
            ckpt_path = os.path.join(args.ablation_dir, v, "best.pt")
            if os.path.exists(ckpt_path):
                checkpoint_map[v] = ckpt_path
            else:
                logging.warning(f"变体 {v} 的检查点不存在: {ckpt_path}, 跳过")

    if not checkpoint_map:
        logging.error("没有可用的模型检查点!")
        return

    logging.info(f"可用模型: {list(checkpoint_map.keys())}")

    # 设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"设备: {device}")

    # 评估各变体
    all_results = {}
    for variant, ckpt_path in checkpoint_map.items():
        result = evaluate_variant(
            variant=variant,
            checkpoint_path=ckpt_path,
            hdf5_path=args.hdf5,
            labels_path=args.labels,
            split=args.split,
            device=device,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            max_peaks=args.max_peaks,
        )
        all_results[variant] = result

    # 保存结果
    save_results(all_results, output_dir)
    logging.info("Exp-C 评估完成!")


if __name__ == "__main__":
    main()
