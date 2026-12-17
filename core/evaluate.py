"""
evaluate.py - PiST v2 评估脚本

功能:
1. 加载训练好的模型
2. 提取测试集Embedding
3. 计算检索指标 (Recall@K, MRR)
4. 同分异构体区分能力评估
5. t-SNE可视化

使用方法:
    python evaluate.py --checkpoint /data/zhangxiaofeng/SpectralVec/spectral_encoder_v3/experiments/pist_v2/best.pt --hdf5 /data/zhangxiaofeng/SpectralVec/spectral_encoder_v3/data/nist20_processed.hdf5 --labels /data/zhangxiaofeng/SpectralVec/spectral_encoder_v3/data/labels_with_split.tsv --output-dir /data/zhangxiaofeng/SpectralVec/spectral_encoder_v3/experiments/pist_v2/eval
"""

import os
import sys
import argparse
import json
import logging
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

# 尝试导入UMAP (可选依赖)
try:
    import umap
    HAS_UMAP = True
except ImportError:
    HAS_UMAP = False
    print("Warning: UMAP not installed. Run 'pip install umap-learn' for UMAP visualization.")

# 本地模块
from config import PiSTConfig, get_default_config, ModelConfig
from models import PiSTModel, create_model
from pist_dataset import PiSTDataset, pist_collate_fn


# =============================================================================
# Embedding提取
# =============================================================================

@torch.no_grad()
def extract_embeddings(
    model: PiSTModel,
    dataloader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, List[str], List[str], List[str]]:
    """
    提取所有样本的Embedding
    
    Returns:
        embeddings: [N, D] numpy array
        spec_ids: List of spec_id
        inchikeys: List of inchikey
        formulas: List of formula
    """
    model.eval()
    
    all_embeddings = []
    all_spec_ids = []
    all_inchikeys = []
    all_formulas = []
    
    for batch in tqdm(dataloader, desc="Extracting embeddings"):
        # 移动到设备
        batch_device = {}
        for key, value in batch.items():
            if isinstance(value, torch.Tensor):
                batch_device[key] = value.to(device)
            else:
                batch_device[key] = value
        
        # 前向传播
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
        all_spec_ids.extend(batch["spec_ids"])
        all_inchikeys.extend(batch["inchikeys"])
        all_formulas.extend(batch["formulas"])
    
    embeddings = np.concatenate(all_embeddings, axis=0)
    
    return embeddings, all_spec_ids, all_inchikeys, all_formulas


# =============================================================================
# 检索评估
# =============================================================================

def compute_retrieval_metrics(
    query_embeddings: np.ndarray,
    query_inchikeys: List[str],
    gallery_embeddings: np.ndarray,
    gallery_inchikeys: List[str],
    top_k: List[int] = [1, 5, 10, 20],
    exclude_self: bool = True,
) -> Dict[str, float]:
    """
    计算检索指标
    
    Args:
        query_embeddings: [N_q, D] 查询Embedding
        query_inchikeys: [N_q] 查询的InChIKey
        gallery_embeddings: [N_g, D] 库Embedding
        gallery_inchikeys: [N_g] 库的InChIKey
        top_k: 计算Recall@K的K值列表
        exclude_self: 是否排除自己检索自己 (当query和gallery相同时)
    
    Returns:
        Dict with Recall@K and MRR
    """
    # 归一化
    query_embeddings = query_embeddings / (np.linalg.norm(query_embeddings, axis=1, keepdims=True) + 1e-8)
    gallery_embeddings = gallery_embeddings / (np.linalg.norm(gallery_embeddings, axis=1, keepdims=True) + 1e-8)
    
    # 计算相似度矩阵 [N_q, N_g]
    similarity = np.dot(query_embeddings, gallery_embeddings.T)
    
    # 关键修复：如果query和gallery相同，排除自己检索自己
    if exclude_self and len(query_embeddings) == len(gallery_embeddings):
        # 把对角线设为负无穷大，确保不会检索到自己
        np.fill_diagonal(similarity, float('-inf'))
    
    # 对于每个query，找到排序后的gallery索引
    sorted_indices = np.argsort(-similarity, axis=1)
    
    # 计算指标
    recalls = {k: 0.0 for k in top_k}
    reciprocal_ranks = []
    
    for i in range(len(query_inchikeys)):
        query_ik = query_inchikeys[i]
        ranked_iks = [gallery_inchikeys[j] for j in sorted_indices[i]]
        
        # 找到第一个匹配的位置 (必须是不同样本但相同InChIKey)
        first_match = None
        for rank, ik in enumerate(ranked_iks):
            if ik == query_ik:
                first_match = rank + 1  # 1-indexed
                break
        
        if first_match is not None:
            reciprocal_ranks.append(1.0 / first_match)
            for k in top_k:
                if first_match <= k:
                    recalls[k] += 1
        else:
            reciprocal_ranks.append(0.0)
    
    # 平均
    n_queries = len(query_inchikeys)
    metrics = {}
    for k in top_k:
        metrics[f"recall@{k}"] = recalls[k] / n_queries
    metrics["mrr"] = np.mean(reciprocal_ranks)
    
    return metrics


# =============================================================================
# 同分异构体评估
# =============================================================================

def evaluate_isomer_discrimination(
    embeddings: np.ndarray,
    inchikeys: List[str],
    formulas: List[str],
) -> Dict[str, float]:
    """
    评估同分异构体区分能力
    
    对于每个有异构体的分子式:
    1. 计算同InChIKey内的平均距离 (intra-class)
    2. 计算不同InChIKey间的平均距离 (inter-class)
    3. 区分度 = inter-class / intra-class
    """
    # 归一化
    embeddings = embeddings / (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-8)
    
    # 构建formula -> inchikey -> indices
    formula_structure = defaultdict(lambda: defaultdict(list))
    for i, (formula, ik) in enumerate(zip(formulas, inchikeys)):
        formula_structure[formula][ik].append(i)
    
    # 只评估有多个异构体的分子式
    intra_distances = []
    inter_distances = []
    discrimination_ratios = []
    
    for formula, isomers in formula_structure.items():
        if len(isomers) < 2:
            continue
        
        iks = list(isomers.keys())
        
        # 计算每对异构体之间的距离
        for i, ik1 in enumerate(iks):
            indices1 = isomers[ik1]
            emb1 = embeddings[indices1].mean(axis=0, keepdims=True)  # 平均embedding
            
            # Intra-class: 同InChIKey内
            if len(indices1) > 1:
                for idx in indices1:
                    dist = 1 - np.dot(emb1.flatten(), embeddings[idx])
                    intra_distances.append(dist)
            
            # Inter-class: 不同InChIKey
            for j, ik2 in enumerate(iks):
                if i >= j:
                    continue
                indices2 = isomers[ik2]
                emb2 = embeddings[indices2].mean(axis=0, keepdims=True)
                
                dist = 1 - np.dot(emb1.flatten(), emb2.flatten())
                inter_distances.append(dist)
    
    # 统计
    avg_intra = np.mean(intra_distances) if intra_distances else 0.0
    avg_inter = np.mean(inter_distances) if inter_distances else 0.0
    
    # 区分度
    discrimination = avg_inter / (avg_intra + 1e-8)
    
    return {
        "intra_class_distance": avg_intra,
        "inter_class_distance": avg_inter,
        "isomer_discrimination_ratio": discrimination,
        "n_isomer_formulas": sum(1 for f, isomers in formula_structure.items() if len(isomers) > 1),
    }


# =============================================================================
# t-SNE可视化
# =============================================================================

def visualize_embeddings(
    embeddings: np.ndarray,
    formulas: List[str],
    inchikeys: List[str],
    output_path: Path,
    n_samples: int = 5000,
    n_formulas_to_highlight: int = 5,
):
    """
    t-SNE可视化Embedding
    
    高亮显示几个有异构体的分子式，展示聚类效果
    """
    # 采样
    if len(embeddings) > n_samples:
        indices = np.random.choice(len(embeddings), n_samples, replace=False)
        embeddings = embeddings[indices]
        formulas = [formulas[i] for i in indices]
        inchikeys = [inchikeys[i] for i in indices]
    
    # 找有多个异构体的分子式
    formula_to_iks = defaultdict(set)
    for f, ik in zip(formulas, inchikeys):
        formula_to_iks[f].add(ik)
    
    isomer_formulas = [f for f, iks in formula_to_iks.items() if len(iks) >= 3]
    isomer_formulas = sorted(isomer_formulas, key=lambda f: -len(formula_to_iks[f]))[:n_formulas_to_highlight]
    
    # t-SNE
    print(f"Running t-SNE on {len(embeddings)} samples...")
    tsne = TSNE(n_components=2, perplexity=30, random_state=42)
    coords = tsne.fit_transform(embeddings)
    
    # 绘图
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # 背景点
    ax.scatter(coords[:, 0], coords[:, 1], c='lightgray', s=5, alpha=0.3)
    
    # 高亮异构体
    colors = plt.cm.tab10(np.linspace(0, 1, n_formulas_to_highlight))
    
    for formula, color in zip(isomer_formulas, colors):
        indices = [i for i, f in enumerate(formulas) if f == formula]
        iks = [inchikeys[i] for i in indices]
        unique_iks = sorted(set(iks))
        
        for j, ik in enumerate(unique_iks):
            ik_indices = [indices[k] for k in range(len(indices)) if iks[k] == ik]
            marker = ['o', 's', '^', 'D', 'v', '<', '>', 'p', '*', 'h'][j % 10]
            ax.scatter(
                coords[ik_indices, 0], coords[ik_indices, 1],
                c=[color], s=30, marker=marker, alpha=0.8,
                label=f"{formula[:15]}... ({ik[:8]}...)" if j == 0 else ""
            )
    
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.set_title("PiST v2 Embedding Visualization (Isomers Highlighted)")
    ax.legend(loc='upper right', fontsize=8)
    
    plt.tight_layout()
    plt.savefig(output_path / "tsne_visualization.png", dpi=150)
    plt.close()
    
    print(f"t-SNE visualization saved to {output_path / 'tsne_visualization.png'}")


def visualize_specific_isomers(
    embeddings: np.ndarray,
    formulas: List[str],
    inchikeys: List[str],
    collision_energies: List[float],
    output_path: Path,
    n_formulas: int = 5,
    random_select: bool = False,
):
    """
    "显微镜"模式：专门可视化特定异构体组的精细分布
    
    Args:
        embeddings: [N, D] Embedding数组
        formulas: 分子式列表
        inchikeys: InChIKey列表  
        collision_energies: 碰撞能量列表
        output_path: 输出目录
        n_formulas: 选择的分子式数量
        random_select: 是否随机选择，否则选异构体最多的
    """
    import random as py_random
    
    # 构建 formula -> inchikey -> indices 结构
    formula_structure = defaultdict(lambda: defaultdict(list))
    for i, (formula, ik) in enumerate(zip(formulas, inchikeys)):
        formula_structure[formula][ik].append(i)
    
    # 选择有多个异构体的分子式
    isomer_formulas = [
        (formula, len(isomers), isomers) 
        for formula, isomers in formula_structure.items() 
        if len(isomers) >= 3  # 至少3个异构体
    ]
    
    if len(isomer_formulas) == 0:
        print("No formulas with >= 3 isomers found.")
        return
    
    # 排序并选择
    if random_select:
        selected = py_random.sample(isomer_formulas, min(n_formulas, len(isomer_formulas)))
    else:
        # 按异构体数量降序排序，选前n个
        isomer_formulas.sort(key=lambda x: -x[1])
        selected = isomer_formulas[:n_formulas]
    
    print(f"Selected {len(selected)} formulas for detailed visualization:")
    for formula, n_isomers, _ in selected:
        print(f"  - {formula}: {n_isomers} isomers")
    
    # 收集这些分子式的所有样本索引
    selected_indices = []
    selected_formulas = []
    selected_inchikeys = []
    selected_ces = []
    
    for formula, _, isomers in selected:
        for ik, indices in isomers.items():
            for idx in indices:
                selected_indices.append(idx)
                selected_formulas.append(formula)
                selected_inchikeys.append(ik)
                selected_ces.append(collision_energies[idx])
    
    print(f"Total samples for visualization: {len(selected_indices)}")
    
    if len(selected_indices) < 10:
        print("Too few samples for t-SNE visualization.")
        return
    
    # 提取embedding并做t-SNE
    selected_embeddings = embeddings[selected_indices]
    
    print(f"Running t-SNE on {len(selected_embeddings)} samples (isomers only)...")
    tsne = TSNE(n_components=2, perplexity=min(30, len(selected_embeddings) // 3), random_state=42)
    coords = tsne.fit_transform(selected_embeddings)
    
    # 绘图
    fig, ax = plt.subplots(figsize=(14, 12))
    
    # 为每个分子式分配颜色
    unique_formulas = list(set(selected_formulas))
    formula_colors = {f: plt.cm.tab10(i % 10) for i, f in enumerate(unique_formulas)}
    
    # 为CE范围分配marker
    # 离散化CE: < 20, 20-40, 40-60, > 60
    ce_markers = {
        'low': 'o',      # < 20
        'med-low': 's',  # 20-40
        'med-high': '^', # 40-60
        'high': 'D',     # > 60
    }
    
    def get_ce_category(ce):
        if ce < 20:
            return 'low'
        elif ce < 40:
            return 'med-low'
        elif ce < 60:
            return 'med-high'
        else:
            return 'high'
    
    # 为每个 (formula, inchikey) 组合绘制
    plotted_legend = set()
    
    for i in range(len(selected_indices)):
        formula = selected_formulas[i]
        ik = selected_inchikeys[i]
        ce = selected_ces[i]
        
        color = formula_colors[formula]
        ce_cat = get_ce_category(ce)
        marker = ce_markers[ce_cat]
        
        # 创建唯一标签
        label_key = (formula, ik[:8])
        if label_key not in plotted_legend:
            label = f"{formula[:20]}... | {ik[:8]}..."
            plotted_legend.add(label_key)
        else:
            label = None
        
        ax.scatter(
            coords[i, 0], coords[i, 1],
            c=[color], s=80, marker=marker, alpha=0.8,
            edgecolors='black', linewidths=0.5,
            label=label
        )
    
    # 添加CE图例
    ce_legend_elements = [
        plt.Line2D([0], [0], marker='o', color='gray', label='CE < 20', markersize=10, linestyle='None'),
        plt.Line2D([0], [0], marker='s', color='gray', label='CE 20-40', markersize=10, linestyle='None'),
        plt.Line2D([0], [0], marker='^', color='gray', label='CE 40-60', markersize=10, linestyle='None'),
        plt.Line2D([0], [0], marker='D', color='gray', label='CE > 60', markersize=10, linestyle='None'),
    ]
    
    # 主图例 (异构体)
    ax.legend(loc='upper left', fontsize=7, ncol=2, bbox_to_anchor=(0, 1))
    
    # CE图例
    ax2 = ax.twinx()
    ax2.set_yticks([])
    legend2 = ax2.legend(
        handles=ce_legend_elements, 
        loc='upper right', 
        title='Collision Energy',
        fontsize=9
    )
    ax2.add_artist(legend2)
    
    ax.set_xlabel("t-SNE 1", fontsize=12)
    ax.set_ylabel("t-SNE 2", fontsize=12)
    ax.set_title("Isomer Discrimination Visualization\n(Color = InChIKey, Shape = Collision Energy)", fontsize=14)
    
    plt.tight_layout()
    plt.savefig(output_path / "isomer_detailed_visualization.png", dpi=200)
    plt.close()
    
    print(f"Detailed isomer visualization saved to {output_path / 'isomer_detailed_visualization.png'}")
    
    # 额外：为每个分子式单独画图
    for formula, _, isomers in selected[:3]:  # 只画前3个
        fig2, ax2 = plt.subplots(figsize=(10, 8))
        
        # 收集该分子式的数据
        formula_indices = []
        formula_iks = []
        formula_ces = []
        
        for ik, indices in isomers.items():
            for idx in indices:
                formula_indices.append(idx)
                formula_iks.append(ik)
                formula_ces.append(collision_energies[idx])
        
        if len(formula_indices) < 5:
            plt.close()
            continue
        
        # t-SNE
        f_emb = embeddings[formula_indices]
        perp = min(30, len(f_emb) // 3)
        if perp < 5:
            perp = 5
        
        try:
            f_coords = TSNE(n_components=2, perplexity=perp, random_state=42).fit_transform(f_emb)
        except Exception:
            plt.close()
            continue
        
        # 为每个InChIKey分配颜色
        unique_iks = list(set(formula_iks))
        ik_colors = {ik: plt.cm.Set1(i % 9) for i, ik in enumerate(unique_iks)}
        
        for i in range(len(formula_indices)):
            ik = formula_iks[i]
            ce = formula_ces[i]
            color = ik_colors[ik]
            marker = ce_markers[get_ce_category(ce)]
            
            ax2.scatter(
                f_coords[i, 0], f_coords[i, 1],
                c=[color], s=100, marker=marker, alpha=0.8,
                edgecolors='black', linewidths=0.5,
            )
        
        # 添加图例
        ik_legend = [plt.Line2D([0], [0], marker='o', color=ik_colors[ik], 
                                 label=f"{ik[:14]}...", markersize=10, linestyle='None')
                     for ik in unique_iks]
        ax2.legend(handles=ik_legend + ce_legend_elements, loc='best', fontsize=8)
        
        ax2.set_xlabel("t-SNE 1")
        ax2.set_ylabel("t-SNE 2")
        ax2.set_title(f"Isomers of {formula}\n({len(unique_iks)} isomers, {len(formula_indices)} spectra)")
        
        safe_formula = formula.replace('/', '_').replace('\\', '_')[:30]
        plt.tight_layout()
        plt.savefig(output_path / f"isomer_{safe_formula}.png", dpi=150)
        plt.close()
        
        print(f"  Saved isomer plot for {formula}")


def visualize_isomers_multi_method(
    embeddings: np.ndarray,
    formulas: List[str],
    inchikeys: List[str],
    collision_energies: List[float],
    output_path: Path,
    n_formulas: int = 5,
):
    """
    使用多种降维方法(t-SNE, PCA, UMAP)可视化同分异构体区分效果
    
    Args:
        embeddings: [N, D] Embedding数组
        formulas: 分子式列表
        inchikeys: InChIKey列表
        collision_energies: 碰撞能量列表
        output_path: 输出目录
        n_formulas: 选择的分子式数量
    """
    print("\n" + "=" * 60)
    print("Multi-Method Isomer Visualization")
    print("=" * 60)
    
    # 构建 formula -> inchikey -> indices 结构
    formula_structure = defaultdict(lambda: defaultdict(list))
    for i, (formula, ik) in enumerate(zip(formulas, inchikeys)):
        formula_structure[formula][ik].append(i)
    
    # 选择异构体最多的分子式
    isomer_formulas = [
        (formula, len(isomers), isomers) 
        for formula, isomers in formula_structure.items() 
        if len(isomers) >= 3
    ]
    isomer_formulas.sort(key=lambda x: -x[1])
    selected = isomer_formulas[:n_formulas]
    
    if len(selected) == 0:
        print("No formulas with >= 3 isomers found.")
        return
    
    print(f"Selected {len(selected)} formulas:")
    for formula, n_isomers, _ in selected:
        print(f"  - {formula}: {n_isomers} isomers")
    
    # 收集样本
    selected_indices = []
    selected_formulas = []
    selected_inchikeys = []
    selected_ces = []
    
    for formula, _, isomers in selected:
        for ik, indices in isomers.items():
            for idx in indices:
                selected_indices.append(idx)
                selected_formulas.append(formula)
                selected_inchikeys.append(ik)
                selected_ces.append(collision_energies[idx])
    
    n_samples = len(selected_indices)
    print(f"Total samples: {n_samples}")
    
    if n_samples < 15:
        print("Too few samples for visualization.")
        return
    
    selected_embeddings = embeddings[selected_indices]
    
    # CE分类函数
    def get_ce_category(ce):
        if ce < 20:
            return 'low'
        elif ce < 40:
            return 'med-low'
        elif ce < 60:
            return 'med-high'
        else:
            return 'high'
    
    ce_markers = {'low': 'o', 'med-low': 's', 'med-high': '^', 'high': 'D'}
    ce_labels = {'low': 'CE < 20', 'med-low': 'CE 20-40', 'med-high': 'CE 40-60', 'high': 'CE > 60'}
    
    # 为每个InChIKey分配颜色
    unique_iks = list(set(selected_inchikeys))
    n_colors = len(unique_iks)
    if n_colors <= 10:
        cmap = plt.cm.tab10
    elif n_colors <= 20:
        cmap = plt.cm.tab20
    else:
        cmap = plt.cm.gist_rainbow
    
    ik_colors = {ik: cmap(i / max(n_colors, 1)) for i, ik in enumerate(unique_iks)}
    
    # ===================== 降维方法 =====================
    reduction_methods = {}
    
    # 1. PCA
    print("Running PCA...")
    pca = PCA(n_components=2, random_state=42)
    reduction_methods['PCA'] = pca.fit_transform(selected_embeddings)
    pca_explained = pca.explained_variance_ratio_
    print(f"  PCA explained variance: {pca_explained[0]:.2%}, {pca_explained[1]:.2%}")
    
    # 2. t-SNE
    print("Running t-SNE...")
    perplexity = min(30, n_samples // 3)
    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=42, n_iter=1000)
    reduction_methods['t-SNE'] = tsne.fit_transform(selected_embeddings)
    
    # 3. UMAP
    if HAS_UMAP:
        print("Running UMAP...")
        n_neighbors = min(15, n_samples // 2)
        umap_reducer = umap.UMAP(n_components=2, n_neighbors=n_neighbors, min_dist=0.1, random_state=42)
        reduction_methods['UMAP'] = umap_reducer.fit_transform(selected_embeddings)
    else:
        print("Skipping UMAP (not installed)")
    
    # ===================== 绘制对比图 =====================
    n_methods = len(reduction_methods)
    fig, axes = plt.subplots(1, n_methods, figsize=(6 * n_methods, 6))
    if n_methods == 1:
        axes = [axes]
    
    for ax, (method_name, coords) in zip(axes, reduction_methods.items()):
        # 绘制每个点
        for i in range(n_samples):
            ik = selected_inchikeys[i]
            ce = selected_ces[i]
            color = ik_colors[ik]
            marker = ce_markers[get_ce_category(ce)]
            
            ax.scatter(
                coords[i, 0], coords[i, 1],
                c=[color], s=60, marker=marker, alpha=0.8,
                edgecolors='white', linewidths=0.3,
            )
        
        ax.set_xlabel(f"{method_name} 1", fontsize=11)
        ax.set_ylabel(f"{method_name} 2", fontsize=11)
        ax.set_title(f"{method_name} Visualization", fontsize=13, fontweight='bold')
        ax.grid(True, alpha=0.3)
    
    plt.suptitle("Isomer Discrimination: Multi-Method Comparison\n(Color = InChIKey, Shape = Collision Energy)", 
                 fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(output_path / "isomer_multi_method_comparison.png", dpi=200, bbox_inches='tight')
    plt.close()
    print(f"Saved: isomer_multi_method_comparison.png")
    
    # ===================== 为每个分子式单独画对比图 =====================
    for formula, _, isomers in selected[:3]:
        # 收集该分子式的数据
        f_indices = []
        f_iks = []
        f_ces = []
        
        for ik, indices in isomers.items():
            for idx in indices:
                f_indices.append(idx)
                f_iks.append(ik)
                f_ces.append(collision_energies[idx])
        
        if len(f_indices) < 10:
            continue
        
        f_emb = embeddings[f_indices]
        f_unique_iks = list(set(f_iks))
        f_ik_colors = {ik: plt.cm.Set1(i % 9) for i, ik in enumerate(f_unique_iks)}
        
        # 降维
        f_methods = {}
        
        # PCA
        f_methods['PCA'] = PCA(n_components=2, random_state=42).fit_transform(f_emb)
        
        # t-SNE
        perp = min(30, len(f_emb) // 3)
        if perp >= 5:
            try:
                f_methods['t-SNE'] = TSNE(n_components=2, perplexity=perp, random_state=42).fit_transform(f_emb)
            except Exception:
                pass
        
        # UMAP
        if HAS_UMAP and len(f_emb) > 15:
            try:
                f_methods['UMAP'] = umap.UMAP(n_components=2, n_neighbors=min(15, len(f_emb)//2), 
                                               min_dist=0.1, random_state=42).fit_transform(f_emb)
            except Exception:
                pass
        
        # 绘图
        n_m = len(f_methods)
        fig2, axes2 = plt.subplots(1, n_m, figsize=(5 * n_m, 5))
        if n_m == 1:
            axes2 = [axes2]
        
        for ax, (method_name, coords) in zip(axes2, f_methods.items()):
            for i in range(len(f_indices)):
                ik = f_iks[i]
                ce = f_ces[i]
                color = f_ik_colors[ik]
                marker = ce_markers[get_ce_category(ce)]
                
                ax.scatter(
                    coords[i, 0], coords[i, 1],
                    c=[color], s=80, marker=marker, alpha=0.8,
                    edgecolors='black', linewidths=0.5,
                )
            
            ax.set_xlabel(f"{method_name} 1")
            ax.set_ylabel(f"{method_name} 2")
            ax.set_title(method_name, fontsize=12, fontweight='bold')
            ax.grid(True, alpha=0.3)
        
        # 添加图例
        ik_legend = [plt.Line2D([0], [0], marker='o', color=f_ik_colors[ik], 
                                 label=f"{ik[:12]}...", markersize=8, linestyle='None')
                     for ik in f_unique_iks[:8]]  # 最多显示8个
        ce_legend = [plt.Line2D([0], [0], marker=m, color='gray', 
                                 label=ce_labels[cat], markersize=8, linestyle='None')
                     for cat, m in ce_markers.items()]
        
        fig2.legend(handles=ik_legend + ce_legend, loc='center left', 
                   bbox_to_anchor=(1.02, 0.5), fontsize=8, title="Legend")
        
        plt.suptitle(f"Isomers of {formula}\n({len(f_unique_iks)} isomers, {len(f_indices)} spectra)", 
                     fontsize=12)
        
        safe_formula = formula.replace('/', '_').replace('\\', '_')[:25]
        plt.tight_layout()
        plt.savefig(output_path / f"isomer_multimethod_{safe_formula}.png", dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  Saved: isomer_multimethod_{safe_formula}.png")
    
    # ===================== 量化分析：类内/类间距离 =====================
    print("\nQuantitative Analysis per Method:")
    print("-" * 50)
    
    for method_name, coords in reduction_methods.items():
        # 归一化坐标
        coords_norm = coords / (np.linalg.norm(coords, axis=1, keepdims=True) + 1e-8)
        
        # 计算类内距离 (同一InChIKey)
        intra_dists = []
        inter_dists = []
        
        for ik in unique_iks:
            ik_mask = [i for i, k in enumerate(selected_inchikeys) if k == ik]
            if len(ik_mask) > 1:
                ik_coords = coords_norm[ik_mask]
                for i in range(len(ik_mask)):
                    for j in range(i + 1, len(ik_mask)):
                        dist = np.linalg.norm(ik_coords[i] - ik_coords[j])
                        intra_dists.append(dist)
        
        # 计算类间距离 (不同InChIKey，同一分子式)
        for formula, _, isomers in selected:
            iks = list(isomers.keys())
            for i, ik1 in enumerate(iks):
                for j, ik2 in enumerate(iks):
                    if i >= j:
                        continue
                    idx1 = [k for k, ik in enumerate(selected_inchikeys) if ik == ik1]
                    idx2 = [k for k, ik in enumerate(selected_inchikeys) if ik == ik2]
                    if idx1 and idx2:
                        center1 = coords_norm[idx1].mean(axis=0)
                        center2 = coords_norm[idx2].mean(axis=0)
                        dist = np.linalg.norm(center1 - center2)
                        inter_dists.append(dist)
        
        avg_intra = np.mean(intra_dists) if intra_dists else 0
        avg_inter = np.mean(inter_dists) if inter_dists else 0
        ratio = avg_inter / (avg_intra + 1e-8)
        
        print(f"{method_name:8s} | Intra: {avg_intra:.4f} | Inter: {avg_inter:.4f} | Ratio: {ratio:.2f}")
    
    print("-" * 50)
    print("Higher ratio indicates better isomer discrimination")
    
    # 保存分析结果
    analysis_results = {
        'n_formulas': len(selected),
        'n_samples': n_samples,
        'n_unique_inchikeys': len(unique_iks),
        'methods': list(reduction_methods.keys()),
    }
    
    with open(output_path / "multimethod_analysis.json", 'w') as f:
        json.dump(analysis_results, f, indent=2)
    
    print(f"\nAnalysis saved to {output_path / 'multimethod_analysis.json'}")



# =============================================================================
# CE不变性评估
# =============================================================================

def evaluate_ce_invariance(
    embeddings: np.ndarray,
    inchikeys: List[str],
    collision_energies: List[float],
) -> Dict[str, float]:
    """
    评估CE不变性：同InChIKey不同CE的embedding应该相近
    """
    # 按InChIKey分组
    ik_to_indices = defaultdict(list)
    for i, ik in enumerate(inchikeys):
        ik_to_indices[ik].append(i)
    
    # 只评估有多个CE的化合物
    intra_distances = []
    
    for ik, indices in ik_to_indices.items():
        if len(indices) < 2:
            continue
        
        # 计算该化合物内所有样本对的距离
        emb = embeddings[indices]
        emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8)
        
        for i in range(len(indices)):
            for j in range(i + 1, len(indices)):
                dist = 1 - np.dot(emb[i], emb[j])
                intra_distances.append(dist)
    
    return {
        "ce_invariance_avg_distance": np.mean(intra_distances) if intra_distances else 0.0,
        "ce_invariance_std_distance": np.std(intra_distances) if intra_distances else 0.0,
        "n_compounds_with_multiple_ce": sum(1 for indices in ik_to_indices.values() if len(indices) > 1),
    }


# =============================================================================
# 主评估流程
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="PiST v2 Evaluation")
    
    # 输入
    parser.add_argument("--checkpoint", type=str, required=True, help="Model checkpoint path")
    parser.add_argument("--hdf5", type=str, required=True, help="HDF5 file path")
    parser.add_argument("--labels", type=str, required=True, help="Labels file path")
    
    # 输出
    parser.add_argument("--output-dir", type=str, default="./eval", help="Output directory")
    
    # 参数
    parser.add_argument("--split", type=str, default="test", help="Split to evaluate")
    parser.add_argument("--batch-size", type=int, default=256, help="Batch size")
    parser.add_argument("--num-workers", type=int, default=8, help="DataLoader workers")
    parser.add_argument("--max-peaks", type=int, default=60, help="Maximum number of peaks")
    parser.add_argument("--save-embeddings", action="store_true", help="Save embeddings to file")
    parser.add_argument("--visualize", action="store_true", help="Generate t-SNE visualization")
    
    args = parser.parse_args()
    
    # 设置日志
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    
    # 创建输出目录
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"Using device: {device}")
    
    # 加载模型
    logging.info(f"Loading checkpoint from {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    
    # 创建模型配置 (从checkpoint中读取或使用默认)
    config = get_default_config()
    if "config" in checkpoint:
        config.model.embed_dim = checkpoint["config"].get("model_embed_dim", 512)
        config.model.num_layers = checkpoint["config"].get("model_num_layers", 6)
    
    config.data.max_peaks = args.max_peaks
    
    # 创建模型
    model = create_model(config.model)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()
    
    logging.info(f"Model loaded (epoch {checkpoint.get('epoch', 'unknown')})")
    
    # 创建数据集
    from pist_dataset import PiSTDataset, pist_collate_fn
    from config import DataConfig
    
    data_config = DataConfig()
    data_config.max_peaks = args.max_peaks
    
    dataset = PiSTDataset(
        hdf5_path=args.hdf5,
        labels_path=args.labels,
        split=args.split,
        config=data_config,
        cache_fingerprints=False,  # 评估时不需要指纹
        augment=False,
    )
    
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=pist_collate_fn,
        num_workers=args.num_workers,
    )
    
    logging.info(f"Dataset: {len(dataset)} samples")
    
    # 提取Embedding
    embeddings, spec_ids, inchikeys, formulas = extract_embeddings(model, dataloader, device)
    logging.info(f"Extracted {len(embeddings)} embeddings")
    
    # 获取collision_energies用于CE不变性评估
    collision_energies = [dataset.collision_energies[dataset.indices[i]] for i in range(len(dataset))]
    
    # 保存Embedding
    if args.save_embeddings:
        np.save(output_dir / "embeddings.npy", embeddings)
        pd.DataFrame({
            "spec_id": spec_ids,
            "inchikey": inchikeys,
            "formula": formulas,
        }).to_csv(output_dir / "embedding_metadata.csv", index=False)
        logging.info(f"Embeddings saved to {output_dir}")
    
    # 评估指标
    results = {}
    
    # 1. 检索评估 (使用自身作为gallery)
    logging.info("Computing retrieval metrics...")
    retrieval_metrics = compute_retrieval_metrics(
        query_embeddings=embeddings,
        query_inchikeys=inchikeys,
        gallery_embeddings=embeddings,
        gallery_inchikeys=inchikeys,
    )
    results.update(retrieval_metrics)
    logging.info(f"Retrieval: Recall@1={retrieval_metrics['recall@1']:.4f}, MRR={retrieval_metrics['mrr']:.4f}")
    
    # 2. 同分异构体区分评估
    logging.info("Evaluating isomer discrimination...")
    isomer_metrics = evaluate_isomer_discrimination(embeddings, inchikeys, formulas)
    results.update(isomer_metrics)
    logging.info(f"Isomer discrimination ratio: {isomer_metrics['isomer_discrimination_ratio']:.4f}")
    
    # 3. CE不变性评估
    logging.info("Evaluating CE invariance...")
    ce_metrics = evaluate_ce_invariance(embeddings, inchikeys, collision_energies)
    results.update(ce_metrics)
    logging.info(f"CE invariance avg distance: {ce_metrics['ce_invariance_avg_distance']:.4f}")
    
    # 保存结果
    with open(output_dir / "metrics.json", 'w') as f:
        json.dump(results, f, indent=2)
    logging.info(f"Metrics saved to {output_dir / 'metrics.json'}")
    
    # 打印结果表格
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"{'Metric':<35} {'Value':>15}")
    print("-" * 60)
    for key, value in sorted(results.items()):
        if isinstance(value, float):
            print(f"{key:<35} {value:>15.4f}")
        else:
            print(f"{key:<35} {value:>15}")
    print("=" * 60)
    
    # 可视化
    if args.visualize:
        logging.info("Generating t-SNE visualization...")
        visualize_embeddings(embeddings, formulas, inchikeys, output_dir)
        
        # 精细异构体可视化
        logging.info("Generating detailed isomer visualization...")
        visualize_specific_isomers(
            embeddings=embeddings,
            formulas=formulas,
            inchikeys=inchikeys,
            collision_energies=collision_energies,
            output_path=output_dir,
            n_formulas=5,
            random_select=False,
        )
        
        # 多方法对比可视化 (PCA, t-SNE, UMAP)
        logging.info("Generating multi-method comparison visualization...")
        visualize_isomers_multi_method(
            embeddings=embeddings,
            formulas=formulas,
            inchikeys=inchikeys,
            collision_energies=collision_energies,
            output_path=output_dir,
            n_formulas=5,
        )
    
    # 关闭数据集
    dataset.close()
    
    logging.info("Evaluation complete!")


if __name__ == "__main__":
    main()
