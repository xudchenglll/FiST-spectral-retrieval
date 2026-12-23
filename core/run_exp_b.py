import fist_paths as _fp
"""
run_exp_b.py - Exp-B: 消融实验

训练 + 评估三个消融变体:
  A1: 移除质量差偏置 (use_mass_diff_bias = False)
  A2: 移除全局条件嵌入 (跳过 ConditionEmbedding)
  A4: 移除异构体采样 (随机 BatchSampler 替代 IsomerBatchSampler)

控制变量: 除被消融的组件外, 所有超参数、训练轮次、学习率、数据划分、随机种子一致

使用方法:
    # 训练全部三个变体
    python run_exp_b.py train \
        --hdf5 /path/to/nist20_processed.hdf5 \
        --labels /path/to/labels_with_split.tsv \
        --output-dir ./experiments/exp_b \
        --epochs 100 --batch-size 256

    # 只训练指定变体
    python run_exp_b.py train \
        --hdf5 /path/to/nist20_processed.hdf5 \
        --labels /path/to/labels_with_split.tsv \
        --output-dir ./experiments/exp_b \
        --variants A1,A2

    # 评估所有变体 (含 Full baseline)
    python run_exp_b.py eval \
        --hdf5 /path/to/nist20_processed.hdf5 \
        --labels /path/to/labels_with_split.tsv \
        --output-dir ./experiments/exp_b \
        --full-checkpoint ./experiments/pist_v2/best.pt

    # 一键训练 + 评估
    python run_exp_b.py all \
        --hdf5 /path/to/nist20_processed.hdf5 \
        --labels /path/to/labels_with_split.tsv \
        --output-dir ./experiments/exp_b \
        --full-checkpoint ./experiments/pist_v2/best.pt \
        --epochs 100 --batch-size 256


        nohup python run_exp_b.py all --hdf5 ${FIST_LEGACY_ROOT}/SpectralVec/spectral_encoder_v3/data/nist20_processed.hdf5 --labels ${FIST_LEGACY_ROOT}/SpectralVec/spectral_encoder_v3/data/labels_with_split.tsv --output-dir ${FIST_LEGACY_ROOT}/SpectralVec/spectral_encoder_v3/experiments/exp_b --full-checkpoint ${FIST_LEGACY_ROOT}/SpectralVec/spectral_encoder_v3/experiments/pist_v2/best.pt --epochs 100 --batch-size 256 &
"""

import os
import sys
import argparse
import json
import time
import logging
import gc
import copy
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Tuple, Optional
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

# 本地模块
from config import (
    PiSTConfig, get_default_config,
    DataConfig, ModelConfig, TrainConfig,
)
from models import PiSTModel, create_model
from loss import (
    PiSTLoss, FingerprintWeightScheduler,
    compute_contrastive_accuracy, compute_fingerprint_metrics,
)
from pist_dataset import (
    PiSTDataset, IsomerBatchSampler, pist_collate_fn, create_dataloader,
)


# =============================================================================
# 消融变体定义
# =============================================================================

VARIANT_DESCRIPTIONS = {
    "A1": "移除质量差偏置 (No Mass Difference Bias)",
    "A2": "移除全局条件嵌入 (No Condition Embedding)",
    "A4": "移除异构体采样 (No Isomer Batch Sampler)",
}


def apply_variant_config(config: PiSTConfig, variant: str) -> PiSTConfig:
    """
    根据消融变体修改配置

    A1: use_mass_diff_bias = False
    A2: 通过标志位在模型中跳过 ConditionEmbedding (需修改模型)
    A4: 不修改模型配置, 而是在创建 DataLoader 时使用随机采样器
    """
    config = copy.deepcopy(config)

    if variant == "A1":
        config.model.use_mass_diff_bias = False

    elif variant == "A2":
        # 标记: 在模型前向传播中跳过 condition embedding
        # 通过自定义属性传递
        pass  # 模型修改在 create_ablation_model() 中处理

    elif variant == "A4":
        # DataLoader 配置: 不使用 IsomerBatchSampler
        # 通过参数控制, 不修改 config 本身
        pass

    return config


# =============================================================================
# A2 消融模型: 移除全局条件嵌入
# =============================================================================

class PiSTModel_NoCondition(PiSTModel):
    """
    A2 变体: 移除 ConditionEmbedding

    encode() 中跳过 ConditionEmbedding 的广播加法,
    即 peak_emb 不再加上 cond_emb
    """

    def encode(
        self,
        mzs, log_intensities, neutral_losses, ranks, masks,
        collision_energies, precursor_mzs, adduct_types, instruments,
    ) -> torch.Tensor:
        # 1. Peak Embedding (保留)
        peak_emb = self.peak_embedding(mzs, log_intensities, neutral_losses, ranks)

        # 2. 跳过 Condition Embedding — 这是 A2 的核心消融
        # 不执行: peak_emb = peak_emb + cond_emb.unsqueeze(1)

        # 3. Transformer Encoding
        encoded = self.encoder(peak_emb, mzs, masks)

        # 4. Pooling
        embedding = self.pooling(encoded, masks)

        return embedding


def create_ablation_model(config: ModelConfig, variant: str) -> PiSTModel:
    """
    根据消融变体创建模型

    A1: 标准 PiSTModel, use_mass_diff_bias=False (已在 config 中设置)
    A2: PiSTModel_NoCondition (跳过条件嵌入)
    A4: 标准 PiSTModel (模型不变, 采样策略变)
    """
    if variant == "A2":
        model = PiSTModel_NoCondition(config)
    else:
        model = PiSTModel(config)

    # 权重初始化 (与 create_model 一致)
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


# =============================================================================
# 学习率调度器 (与 train.py 一致)
# =============================================================================

class WarmupCosineScheduler:
    def __init__(self, optimizer, warmup_epochs, total_epochs, min_lr=1e-6, base_lr=1e-4):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.min_lr = min_lr
        self.base_lr = base_lr

    def step(self, epoch):
        if epoch < self.warmup_epochs:
            lr = self.base_lr * (epoch + 1) / self.warmup_epochs
        else:
            progress = (epoch - self.warmup_epochs) / max(self.total_epochs - self.warmup_epochs, 1)
            lr = self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (1 + np.cos(np.pi * progress))

        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr
        return lr

    def get_lr(self):
        return self.optimizer.param_groups[0]['lr']


# =============================================================================
# 消融训练器
# =============================================================================

class AblationTrainer:
    """
    消融实验训练器

    与 train.py 中的 PiSTTrainer 功能一致,
    但支持根据消融变体修改训练流程
    """

    def __init__(
        self,
        variant: str,
        config: PiSTConfig,
        model: PiSTModel,
        train_loader: DataLoader,
        val_loader: DataLoader,
        output_dir: Path,
    ):
        self.variant = variant
        self.config = config
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.device = torch.device(config.train.device)
        self.model = self.model.to(self.device)

        # 优化器
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config.train.learning_rate,
            weight_decay=config.train.weight_decay,
            betas=config.train.betas,
        )

        # 学习率调度
        self.lr_scheduler = WarmupCosineScheduler(
            self.optimizer,
            warmup_epochs=config.train.warmup_epochs,
            total_epochs=config.train.epochs,
            min_lr=config.train.min_lr,
            base_lr=config.train.learning_rate,
        )

        # 损失函数
        self.criterion = PiSTLoss(
            supcon_weight=config.train.supcon_weight,
            fingerprint_weight=config.train.fingerprint_weight,
            fingerprint_pos_weight=8.0,
        )

        # Fingerprint 权重调度
        self.fp_weight_scheduler = FingerprintWeightScheduler(
            init_weight=config.train.fingerprint_weight_init,
            final_weight=config.train.fingerprint_weight_final,
            total_epochs=config.train.epochs,
        )

        # 混合精度
        self.use_amp = config.train.use_amp
        self.scaler = GradScaler() if self.use_amp else None

        # 状态
        self.current_epoch = 0
        self.global_step = 0
        self.best_val_loss = float('inf')

        # 训练历史
        self.history = {
            "train_loss": [],
            "val_loss": [],
            "val_recall_proxy": [],
            "val_fp_f1": [],
            "lr": [],
        }

        # 保存配置
        self._save_config()

    def _save_config(self):
        config_dict = {
            "variant": self.variant,
            "description": VARIANT_DESCRIPTIONS.get(self.variant, ""),
            "model": {
                "embed_dim": self.config.model.embed_dim,
                "num_layers": self.config.model.num_layers,
                "num_heads": self.config.model.num_heads,
                "use_mass_diff_bias": self.config.model.use_mass_diff_bias,
            },
            "train": {
                "epochs": self.config.train.epochs,
                "batch_size": self.config.train.batch_size,
                "learning_rate": self.config.train.learning_rate,
                "warmup_epochs": self.config.train.warmup_epochs,
            },
        }
        with open(self.output_dir / "config.json", 'w') as f:
            json.dump(config_dict, f, indent=2)

    def _move_to_device(self, batch):
        return {
            k: v.to(self.device) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()
        }

    def train_epoch(self) -> Dict:
        self.model.train()

        total_loss = 0.0
        total_supcon = 0.0
        total_fp = 0.0
        num_batches = 0

        fp_weight = (
            self.fp_weight_scheduler.get_weight(self.current_epoch)
            if self.config.train.use_dynamic_fp_weight
            else self.config.train.fingerprint_weight
        )

        pbar = tqdm(self.train_loader, desc=f"[{self.variant}] Epoch {self.current_epoch}", leave=False)

        for batch in pbar:
            batch = self._move_to_device(batch)
            self.optimizer.zero_grad()

            if self.use_amp:
                with autocast():
                    outputs = self.model(
                        mzs=batch["mzs"],
                        log_intensities=batch["log_intensities"],
                        neutral_losses=batch["neutral_losses"],
                        ranks=batch["ranks"],
                        masks=batch["masks"],
                        collision_energies=batch["collision_energies"],
                        precursor_mzs=batch["precursor_mzs"],
                        adduct_types=batch["adduct_types"],
                        instruments=batch["instruments"],
                    )
                    loss, loss_dict = self.criterion(
                        projections=outputs["projection"],
                        compound_labels=batch["compound_ids"],
                        fingerprint_logits=outputs["fingerprint_logits"],
                        fingerprint_targets=batch["fingerprints"],
                        temperature=outputs["temperature"],
                        fingerprint_weight=fp_weight,
                    )

                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.config.train.gradient_clip_val
                )
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = self.model(
                    mzs=batch["mzs"],
                    log_intensities=batch["log_intensities"],
                    neutral_losses=batch["neutral_losses"],
                    ranks=batch["ranks"],
                    masks=batch["masks"],
                    collision_energies=batch["collision_energies"],
                    precursor_mzs=batch["precursor_mzs"],
                    adduct_types=batch["adduct_types"],
                    instruments=batch["instruments"],
                )
                loss, loss_dict = self.criterion(
                    projections=outputs["projection"],
                    compound_labels=batch["compound_ids"],
                    fingerprint_logits=outputs["fingerprint_logits"],
                    fingerprint_targets=batch["fingerprints"],
                    temperature=outputs["temperature"],
                    fingerprint_weight=fp_weight,
                )

                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.config.train.gradient_clip_val
                )
                self.optimizer.step()

            total_loss += loss_dict["total"].item()
            total_supcon += loss_dict["supcon"].item()
            total_fp += loss_dict["fingerprint"].item()
            num_batches += 1
            self.global_step += 1

            pbar.set_postfix({
                "loss": f"{loss_dict['total'].item():.4f}",
                "supcon": f"{loss_dict['supcon'].item():.4f}",
            })

        return {
            "loss": total_loss / max(num_batches, 1),
            "supcon": total_supcon / max(num_batches, 1),
            "fingerprint": total_fp / max(num_batches, 1),
        }

    @torch.no_grad()
    def validate(self) -> Dict:
        self.model.eval()

        total_loss = 0.0
        total_supcon = 0.0
        total_fp = 0.0
        num_batches = 0

        all_embeddings = []
        all_labels = []
        all_fp_logits = []
        all_fp_targets = []

        for batch in tqdm(self.val_loader, desc=f"[{self.variant}] Val", leave=False):
            batch = self._move_to_device(batch)
            outputs = self.model(
                mzs=batch["mzs"],
                log_intensities=batch["log_intensities"],
                neutral_losses=batch["neutral_losses"],
                ranks=batch["ranks"],
                masks=batch["masks"],
                collision_energies=batch["collision_energies"],
                precursor_mzs=batch["precursor_mzs"],
                adduct_types=batch["adduct_types"],
                instruments=batch["instruments"],
            )
            loss, loss_dict = self.criterion(
                projections=outputs["projection"],
                compound_labels=batch["compound_ids"],
                fingerprint_logits=outputs["fingerprint_logits"],
                fingerprint_targets=batch["fingerprints"],
                temperature=outputs["temperature"],
            )

            total_loss += loss_dict["total"].item()
            total_supcon += loss_dict["supcon"].item()
            total_fp += loss_dict["fingerprint"].item()
            num_batches += 1

            all_embeddings.append(outputs["projection"].cpu())
            all_labels.append(batch["compound_ids"].cpu())
            all_fp_logits.append(outputs["fingerprint_logits"].cpu())
            all_fp_targets.append(batch["fingerprints"].cpu())

        all_embeddings = torch.cat(all_embeddings, dim=0)
        all_labels = torch.cat(all_labels, dim=0)
        all_fp_logits = torch.cat(all_fp_logits, dim=0)
        all_fp_targets = torch.cat(all_fp_targets, dim=0)

        # 采样计算对比学习准确率
        sample_size = min(1000, len(all_embeddings))
        sample_idx = torch.randperm(len(all_embeddings))[:sample_size]
        contrastive_acc = compute_contrastive_accuracy(
            all_embeddings[sample_idx], all_labels[sample_idx]
        )
        fp_metrics = compute_fingerprint_metrics(all_fp_logits, all_fp_targets)

        return {
            "loss": total_loss / max(num_batches, 1),
            "supcon": total_supcon / max(num_batches, 1),
            "fingerprint": total_fp / max(num_batches, 1),
            "contrastive_acc": contrastive_acc,
            **fp_metrics,
        }

    def train(self):
        logging.info(f"[{self.variant}] 开始训练 ({self.config.train.epochs} epochs)")
        logging.info(f"[{self.variant}] 描述: {VARIANT_DESCRIPTIONS.get(self.variant, '')}")
        logging.info(f"[{self.variant}] 输出: {self.output_dir}")

        for epoch in range(self.config.train.epochs):
            self.current_epoch = epoch
            lr = self.lr_scheduler.step(epoch)

            train_metrics = self.train_epoch()
            val_metrics = self.validate()

            # 记录历史
            self.history["train_loss"].append(train_metrics["loss"])
            self.history["val_loss"].append(val_metrics["loss"])
            self.history["val_recall_proxy"].append(val_metrics["contrastive_acc"])
            self.history["val_fp_f1"].append(val_metrics["fp_f1"])
            self.history["lr"].append(lr)

            logging.info(
                f"[{self.variant}] Epoch {epoch}: "
                f"Train={train_metrics['loss']:.4f}, "
                f"Val={val_metrics['loss']:.4f}, "
                f"ContrAcc={val_metrics['contrastive_acc']:.4f}, "
                f"FP_F1={val_metrics['fp_f1']:.4f}, "
                f"LR={lr:.6f}"
            )

            # 保存最佳模型
            if val_metrics["loss"] < self.best_val_loss:
                self.best_val_loss = val_metrics["loss"]
                self.save_checkpoint("best.pt")
                logging.info(f"[{self.variant}] ★ 新最佳模型 (val_loss={val_metrics['loss']:.4f})")

            # 定期保存
            if (epoch + 1) % self.config.train.save_every_epochs == 0:
                self.save_checkpoint(f"epoch_{epoch}.pt")

        # 最终保存
        self.save_checkpoint("final.pt")

        # 保存训练历史
        history_path = self.output_dir / "training_history.json"
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=2)

        logging.info(f"[{self.variant}] 训练完成! Best val_loss={self.best_val_loss:.4f}")

    def save_checkpoint(self, filename: str):
        checkpoint = {
            "epoch": self.current_epoch,
            "global_step": self.global_step,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "best_val_loss": self.best_val_loss,
            "variant": self.variant,
            "config": {
                "model_embed_dim": self.config.model.embed_dim,
                "model_num_layers": self.config.model.num_layers,
                "use_mass_diff_bias": self.config.model.use_mass_diff_bias,
            },
        }
        torch.save(checkpoint, self.output_dir / filename)


# =============================================================================
# 评估器 (与 Exp-A 保持一致的指标)
# =============================================================================

def safe_torch_load(path, map_location=None):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


@torch.no_grad()
def extract_embeddings(
    model: PiSTModel,
    dataloader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, List[str], List[str], List[str]]:
    model.eval()

    all_embeddings = []
    all_spec_ids = []
    all_inchikeys = []
    all_formulas = []

    for batch in tqdm(dataloader, desc="Extracting embeddings", leave=False):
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
        all_spec_ids.extend(batch["spec_ids"])
        all_inchikeys.extend(batch["inchikeys"])
        all_formulas.extend(batch["formulas"])

    return np.concatenate(all_embeddings, axis=0), all_spec_ids, all_inchikeys, all_formulas


def compute_retrieval_metrics(
    query_embeddings: np.ndarray,
    query_inchikeys: List[str],
    gallery_embeddings: np.ndarray,
    gallery_inchikeys: List[str],
    top_k: List[int] = [1, 5, 10, 20],
    exclude_self: bool = True,
) -> Dict:
    """与 evaluate.py 中的函数一致"""
    query_embeddings = query_embeddings / (np.linalg.norm(query_embeddings, axis=1, keepdims=True) + 1e-8)
    gallery_embeddings = gallery_embeddings / (np.linalg.norm(gallery_embeddings, axis=1, keepdims=True) + 1e-8)

    similarity = np.dot(query_embeddings, gallery_embeddings.T)

    if exclude_self and len(query_embeddings) == len(gallery_embeddings):
        np.fill_diagonal(similarity, float('-inf'))

    sorted_indices = np.argsort(-similarity, axis=1)

    recalls = {k: 0.0 for k in top_k}
    reciprocal_ranks = []

    for i in range(len(query_inchikeys)):
        query_ik = query_inchikeys[i]
        ranked_iks = [gallery_inchikeys[j] for j in sorted_indices[i]]

        first_match = None
        for rank, ik in enumerate(ranked_iks):
            if ik == query_ik:
                first_match = rank + 1
                break

        if first_match is not None:
            reciprocal_ranks.append(1.0 / first_match)
            for k in top_k:
                if first_match <= k:
                    recalls[k] += 1
        else:
            reciprocal_ranks.append(0.0)

    n_queries = len(query_inchikeys)
    metrics = {}
    for k in top_k:
        metrics[f"recall@{k}"] = recalls[k] / max(n_queries, 1)
    metrics["mrr"] = float(np.mean(reciprocal_ranks)) if reciprocal_ranks else 0.0

    return metrics


def evaluate_isomer_discrimination(
    embeddings: np.ndarray,
    inchikeys: List[str],
    formulas: List[str],
) -> Dict:
    """与 evaluate.py 中的函数一致"""
    embeddings = embeddings / (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-8)

    formula_structure = defaultdict(lambda: defaultdict(list))
    for i, (formula, ik) in enumerate(zip(formulas, inchikeys)):
        formula_structure[formula][ik].append(i)

    intra_distances = []
    inter_distances = []

    for formula, isomers in formula_structure.items():
        if len(isomers) < 2:
            continue

        iks = list(isomers.keys())
        for i_idx, ik1 in enumerate(iks):
            indices1 = isomers[ik1]
            emb1 = embeddings[indices1].mean(axis=0, keepdims=True)

            if len(indices1) > 1:
                for idx in indices1:
                    dist = 1 - np.dot(emb1.flatten(), embeddings[idx])
                    intra_distances.append(dist)

            for j_idx, ik2 in enumerate(iks):
                if i_idx >= j_idx:
                    continue
                indices2 = isomers[ik2]
                emb2 = embeddings[indices2].mean(axis=0, keepdims=True)
                dist = 1 - np.dot(emb1.flatten(), emb2.flatten())
                inter_distances.append(dist)

    avg_intra = float(np.mean(intra_distances)) if intra_distances else 0.0
    avg_inter = float(np.mean(inter_distances)) if inter_distances else 0.0

    return {
        "intra_class_distance": avg_intra,
        "inter_class_distance": avg_inter,
        "isomer_discrimination_ratio": avg_inter / (avg_intra + 1e-8),
        "n_isomer_formulas": sum(1 for isomers in formula_structure.values() if len(isomers) > 1),
    }


def evaluate_single_variant(
    variant_name: str,
    checkpoint_path: str,
    hdf5_path: str,
    labels_path: str,
    split: str,
    device: torch.device,
    max_peaks: int = 60,
    batch_size: int = 256,
    num_workers: int = 4,
) -> Dict:
    """评估单个变体"""
    logging.info(f"\n评估变体: {variant_name}")

    # 加载检查点
    checkpoint = safe_torch_load(checkpoint_path, map_location='cpu')

    # 从检查点还原模型配置
    config = get_default_config()
    if "config" in checkpoint:
        ckpt_cfg = checkpoint["config"]
        config.model.embed_dim = ckpt_cfg.get("model_embed_dim", config.model.embed_dim)
        config.model.num_layers = ckpt_cfg.get("model_num_layers", config.model.num_layers)
        config.model.use_mass_diff_bias = ckpt_cfg.get("use_mass_diff_bias", config.model.use_mass_diff_bias)

    config.data.max_peaks = max_peaks

    # 创建对应变体的模型
    ckpt_variant = checkpoint.get("variant", "Full")
    model = create_ablation_model(config.model, ckpt_variant)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    del checkpoint
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()

    # 创建数据集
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

    logging.info(f"  数据集: {len(dataset)} samples (split={split})")

    # 提取 Embedding
    embeddings, spec_ids, inchikeys, formulas = extract_embeddings(model, dataloader, device)
    logging.info(f"  嵌入维度: {embeddings.shape}")

    # 计算检索指标
    retrieval_metrics = compute_retrieval_metrics(
        query_embeddings=embeddings,
        query_inchikeys=inchikeys,
        gallery_embeddings=embeddings,
        gallery_inchikeys=inchikeys,
        exclude_self=True,
    )
    logging.info(f"  Recall@1={retrieval_metrics['recall@1']:.4f}, MRR={retrieval_metrics['mrr']:.4f}")

    # 同分异构体区分
    isomer_metrics = evaluate_isomer_discrimination(embeddings, inchikeys, formulas)
    logging.info(f"  Isomer Discrimination={isomer_metrics['isomer_discrimination_ratio']:.4f}")

    # 合并结果
    results = {
        "variant": variant_name,
        "description": VARIANT_DESCRIPTIONS.get(variant_name, "Full model"),
        **retrieval_metrics,
        **isomer_metrics,
    }

    # 清理
    dataset.close()
    del model
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()

    return results


# =============================================================================
# 结果报告
# =============================================================================

def print_ablation_table(all_results: Dict[str, Dict], output_dir: Path):
    """打印消融实验结果表格"""
    variants = list(all_results.keys())
    metric_keys = ["recall@1", "recall@5", "recall@10", "recall@20", "mrr", "isomer_discrimination_ratio"]
    display_names = {
        "recall@1": "R@1",
        "recall@5": "R@5",
        "recall@10": "R@10",
        "recall@20": "R@20",
        "mrr": "MRR",
        "isomer_discrimination_ratio": "Iso.Disc.",
    }

    header = f"{'Variant':<12} {'Description':<40}"
    for mk in metric_keys:
        header += f" {display_names.get(mk, mk):>10}"

    sep = "=" * len(header)

    print(f"\n{sep}")
    print("EXPERIMENT B - ABLATION STUDY RESULTS")
    print(sep)
    print(header)
    print("-" * len(header))

    # Full baseline 排第一
    ordered = []
    if "Full" in variants:
        ordered.append("Full")
    for v in variants:
        if v != "Full":
            ordered.append(v)

    for variant in ordered:
        m = all_results[variant]
        desc = m.get("description", "")[:38]
        row = f"{variant:<12} {desc:<40}"
        for mk in metric_keys:
            val = m.get(mk, 0.0)
            row += f" {val:>10.4f}"
        print(row)

    print(sep)

    # 与 Full 的对比
    if "Full" in all_results:
        print("\n相对于 Full 的变化 (Δ):")
        full = all_results["Full"]
        for variant in ordered:
            if variant == "Full":
                continue
            m = all_results[variant]
            deltas = []
            for mk in ["recall@1", "recall@10", "mrr"]:
                delta = m.get(mk, 0) - full.get(mk, 0)
                deltas.append(f"{mk}: {delta:+.4f}")
            print(f"  {variant}: {', '.join(deltas)}")

    # JSON
    json_path = output_dir / "exp_b_results.json"
    with open(json_path, 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    logging.info(f"结果: {json_path}")

    # CSV
    csv_path = output_dir / "exp_b_results.csv"
    rows = []
    for variant, m in all_results.items():
        row = {"variant": variant}
        row.update(m)
        rows.append(row)
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    logging.info(f"结果: {csv_path}")

    # LaTeX
    latex_path = output_dir / "exp_b_table.tex"
    with open(latex_path, 'w') as f:
        cols = ["recall@1", "recall@10", "mrr", "isomer_discrimination_ratio"]
        col_names = ["R@1", "R@10", "MRR", "Iso.Disc."]
        f.write("\\begin{table}[htbp]\n\\centering\n")
        f.write("\\caption{Ablation Study Results (Exp-B)}\n")
        f.write("\\label{tab:exp_b}\n")
        f.write("\\begin{tabular}{ll%s}\n" % ("c" * len(cols)))
        f.write("\\toprule\n")
        f.write("Variant & Description & " + " & ".join(col_names) + " \\\\\n")
        f.write("\\midrule\n")
        for variant in ordered:
            m = all_results[variant]
            desc = m.get("description", "").replace("_", "\\_")[:30]
            vname = "\\textbf{Full}" if variant == "Full" else variant
            vals = [f"{m.get(c, 0):.4f}" for c in cols]
            f.write(f"{vname} & {desc} & " + " & ".join(vals) + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    logging.info(f"LaTeX: {latex_path}")


# =============================================================================
# 命令: train
# =============================================================================

def cmd_train(args):
    """训练消融变体"""
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    logging.info(f"待训练变体: {variants}")

    for variant in variants:
        if variant not in VARIANT_DESCRIPTIONS:
            logging.error(f"未知变体: {variant}, 可选: {list(VARIANT_DESCRIPTIONS.keys())}")
            continue

        logging.info(f"\n{'='*70}")
        logging.info(f"  训练变体: {variant} — {VARIANT_DESCRIPTIONS[variant]}")
        logging.info(f"{'='*70}")

        variant_dir = Path(args.output_dir) / variant
        variant_dir.mkdir(parents=True, exist_ok=True)

        # 已训练过则跳过
        if (variant_dir / "best.pt").exists() and not args.force:
            logging.info(f"[{variant}] 已存在 best.pt, 跳过 (使用 --force 强制��训)")
            continue

        # 创建配置
        config = get_default_config()
        config.data.hdf5_path = args.hdf5
        config.data.labels_path = args.labels
        config.data.max_peaks = args.max_peaks
        config.data.num_workers = args.num_workers
        config.model.embed_dim = args.embed_dim
        config.model.num_layers = args.num_layers
        config.train.epochs = args.epochs
        config.train.batch_size = args.batch_size
        config.train.learning_rate = args.lr
        config.train.warmup_epochs = args.warmup_epochs
        config.train.use_amp = not args.no_amp

        # 设置随机种子 (所有变体一致)
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)

        # 应用消融修改
        config = apply_variant_config(config, variant)

        # 创建模型
        model = create_ablation_model(config.model, variant)
        num_params = sum(p.numel() for p in model.parameters())
        logging.info(f"[{variant}] 模型参数: {num_params:,}")

        # 创建 DataLoader
        # A4: 不使用 IsomerBatchSampler
        use_isomer_sampler = (variant != "A4")

        logging.info(f"[{variant}] 异构体采样: {'IsomerBatchSampler' if use_isomer_sampler else 'Random'}")

        train_loader = create_dataloader(
            hdf5_path=args.hdf5,
            labels_path=args.labels,
            split="train",
            config=config.data,
            batch_size=args.batch_size,
            use_isomer_sampler=use_isomer_sampler,
            num_workers=args.num_workers,
        )

        val_loader = create_dataloader(
            hdf5_path=args.hdf5,
            labels_path=args.labels,
            split="val",
            config=config.data,
            batch_size=args.batch_size,
            use_isomer_sampler=False,
            num_workers=args.num_workers,
            shuffle=False,
        )

        # 训练
        trainer = AblationTrainer(
            variant=variant,
            config=config,
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            output_dir=variant_dir,
        )
        trainer.train()

        # 清理 GPU
        del trainer, model, train_loader, val_loader
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    logging.info("\n所有变体训练完成!")


# =============================================================================
# 命令: eval
# =============================================================================

def cmd_eval(args):
    """评估所有变体"""
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    output_dir = Path(args.output_dir)

    all_results = {}

    # 1. Full baseline
    if args.full_checkpoint and os.path.isfile(args.full_checkpoint):
        logging.info("评估 Full baseline...")
        try:
            full_result = evaluate_single_variant(
                variant_name="Full",
                checkpoint_path=args.full_checkpoint,
                hdf5_path=args.hdf5,
                labels_path=args.labels,
                split=args.eval_split,
                device=device,
                max_peaks=args.max_peaks,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
            )
            full_result["description"] = "完整模型 (Full PiST)"
            all_results["Full"] = full_result
        except Exception as e:
            logging.error(f"Full baseline 评估失败: {e}")
            import traceback
            traceback.print_exc()

    # 2. 各消融变体
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]

    for variant in variants:
        ckpt_path = output_dir / variant / "best.pt"
        if not ckpt_path.exists():
            logging.warning(f"[{variant}] 检查点不存在: {ckpt_path}, 跳过")
            continue

        try:
            result = evaluate_single_variant(
                variant_name=variant,
                checkpoint_path=str(ckpt_path),
                hdf5_path=args.hdf5,
                labels_path=args.labels,
                split=args.eval_split,
                device=device,
                max_peaks=args.max_peaks,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
            )
            all_results[variant] = result
        except Exception as e:
            logging.error(f"[{variant}] 评估失败: {e}")
            import traceback
            traceback.print_exc()

    # 输出
    if all_results:
        print_ablation_table(all_results, output_dir)
    else:
        logging.error("没有任何变体评估成功!")


# =============================================================================
# 命令: all (训练 + 评估)
# =============================================================================

def cmd_all(args):
    cmd_train(args)
    cmd_eval(args)


# =============================================================================
# 主函数
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Exp-B: Ablation Study")
    subparsers = parser.add_subparsers(dest="command", help="子命令")

    # --- 公共参数 ---
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--hdf5", type=str, required=True)
    common.add_argument("--labels", type=str, required=True)
    common.add_argument("--output-dir", type=str, default=_fp.LEGACY_ROOT + '/SpectralVec/spectral_encoder_v3/experiments/exp_b')
    common.add_argument("--variants", type=str, default="A1,A2,A4")
    common.add_argument("--max-peaks", type=int, default=60)
    common.add_argument("--batch-size", type=int, default=256)
    common.add_argument("--num-workers", type=int, default=8)
    common.add_argument("--seed", type=int, default=42)
    common.add_argument("--device", type=str, default="cuda")

    # --- train ---
    p_train = subparsers.add_parser("train", parents=[common])
    p_train.add_argument("--epochs", type=int, default=100)
    p_train.add_argument("--lr", type=float, default=1e-4)
    p_train.add_argument("--warmup-epochs", type=int, default=10)
    p_train.add_argument("--embed-dim", type=int, default=512)
    p_train.add_argument("--num-layers", type=int, default=6)
    p_train.add_argument("--no-amp", action="store_true")
    p_train.add_argument("--force", action="store_true", help="强制重新训练")

    # --- eval ---
    p_eval = subparsers.add_parser("eval", parents=[common])
    p_eval.add_argument("--full-checkpoint", type=str, default=None,
                        help="Full model checkpoint for baseline comparison")
    p_eval.add_argument("--eval-split", type=str, default="test")

    # --- all (训练 + 评估) ---
    p_all = subparsers.add_parser("all", parents=[common])
    p_all.add_argument("--epochs", type=int, default=100)
    p_all.add_argument("--lr", type=float, default=1e-4)
    p_all.add_argument("--warmup-epochs", type=int, default=10)
    p_all.add_argument("--embed-dim", type=int, default=512)
    p_all.add_argument("--num-layers", type=int, default=6)
    p_all.add_argument("--no-amp", action="store_true")
    p_all.add_argument("--force", action="store_true")
    p_all.add_argument("--full-checkpoint", type=str, default=None)
    p_all.add_argument("--eval-split", type=str, default="test")

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(1)

    # 创建输出目录
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    # 日志
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(Path(args.output_dir) / "exp_b.log", mode='a'),
        ],
    )
    logging.info(f"Exp-B 消融实验 | 命令: {args.command}")
    logging.info(f"时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    if args.command == "train":
        cmd_train(args)
    elif args.command == "eval":
        cmd_eval(args)
    elif args.command == "all":
        cmd_all(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()