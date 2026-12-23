"""
train.py - PiST v2 训练脚本

端到端训练，包含:
1. SupCon + Fingerprint 联合损失
2. IsomerBatchSampler
3. Warmup + Cosine Annealing 学习率调度
4. 动态Fingerprint权重调度
5. 混合精度训练 (AMP)
6. TensorBoard 日志
7. 模型检查点保存

使用方法:
    python train.py --hdf5 ${FIST_LEGACY_ROOT}/SpectralVec/spectral_encoder_v3/data/nist20_processed.hdf5 --labels ${FIST_LEGACY_ROOT}/SpectralVec/spectral_encoder_v3/data/labels_with_split.tsv --output-dir ${FIST_LEGACY_ROOT}/SpectralVec/spectral_encoder_v3/experiments/pist_v2 --epochs 100 --batch-size 256
"""

import os
import sys
import argparse
import time
import json
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

# 本地模块
from config import PiSTConfig, get_default_config, DataConfig, ModelConfig, TrainConfig
from models import PiSTModel, create_model
from loss import PiSTLoss, FingerprintWeightScheduler, compute_contrastive_accuracy, compute_fingerprint_metrics
from pist_dataset import PiSTDataset, IsomerBatchSampler, pist_collate_fn, create_dataloader


# =============================================================================
# 学习率调度器
# =============================================================================

class WarmupCosineScheduler:
    """
    Warmup + Cosine Annealing 学习率调度
    """
    
    def __init__(
        self,
        optimizer,
        warmup_epochs: int,
        total_epochs: int,
        min_lr: float = 1e-6,
        base_lr: float = 1e-4,
    ):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.min_lr = min_lr
        self.base_lr = base_lr
        self.current_epoch = 0
    
    def step(self, epoch: int):
        self.current_epoch = epoch
        
        if epoch < self.warmup_epochs:
            # 线性warmup
            lr = self.base_lr * (epoch + 1) / self.warmup_epochs
        else:
            # Cosine annealing
            progress = (epoch - self.warmup_epochs) / (self.total_epochs - self.warmup_epochs)
            lr = self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (1 + np.cos(np.pi * progress))
        
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr
        
        return lr
    
    def get_lr(self) -> float:
        return self.optimizer.param_groups[0]['lr']


# =============================================================================
# 训练器
# =============================================================================

class PiSTTrainer:
    """
    PiST v2 训练器
    """
    
    def __init__(
        self,
        config: PiSTConfig,
        model: PiSTModel,
        train_loader: DataLoader,
        val_loader: DataLoader,
        output_dir: str,
    ):
        self.config = config
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 设备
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
        # Morgan Fingerprint是稀疏的(~2-5%的1)，需要pos_weight平衡
        # 经验值: pos_weight=8.0通常效果很好
        fingerprint_pos_weight = 8.0
        
        self.criterion = PiSTLoss(
            supcon_weight=config.train.supcon_weight,
            fingerprint_weight=config.train.fingerprint_weight,
            fingerprint_pos_weight=fingerprint_pos_weight,
        )
        
        # Fingerprint权重调度
        self.fp_weight_scheduler = FingerprintWeightScheduler(
            init_weight=config.train.fingerprint_weight_init,
            final_weight=config.train.fingerprint_weight_final,
            total_epochs=config.train.epochs,
        )
        
        # 混合精度
        self.use_amp = config.train.use_amp
        self.scaler = GradScaler() if self.use_amp else None
        
        # TensorBoard
        self.writer = SummaryWriter(log_dir=self.output_dir / "tensorboard")
        
        # 状态
        self.current_epoch = 0
        self.global_step = 0
        self.best_val_loss = float('inf')
        
        # 保存配置
        self._save_config()
    
    def _save_config(self):
        """保存配置到文件"""
        config_path = self.output_dir / "config.json"
        
        config_dict = {
            "data": {
                "hdf5_path": self.config.data.hdf5_path,
                "max_peaks": self.config.data.max_peaks,
                "fingerprint_nbits": self.config.data.fingerprint_nbits,
            },
            "model": {
                "embed_dim": self.config.model.embed_dim,
                "num_layers": self.config.model.num_layers,
                "num_heads": self.config.model.num_heads,
            },
            "train": {
                "epochs": self.config.train.epochs,
                "batch_size": self.config.train.batch_size,
                "learning_rate": self.config.train.learning_rate,
            },
        }
        
        with open(config_path, 'w') as f:
            json.dump(config_dict, f, indent=2)
    
    def train_epoch(self) -> Dict:
        """训练一个epoch"""
        self.model.train()
        
        total_loss = 0.0
        total_supcon = 0.0
        total_fp = 0.0
        num_batches = 0
        
        # 获取当前Fingerprint权重
        fp_weight = self.fp_weight_scheduler.get_weight(self.current_epoch) \
            if self.config.train.use_dynamic_fp_weight else self.config.train.fingerprint_weight
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch}")
        
        for batch in pbar:
            # 移动数据到设备
            batch = self._move_to_device(batch)
            
            # 前向传播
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
                
                # 反向传播
                self.scaler.scale(loss).backward()
                
                # 梯度裁剪
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), 
                    self.config.train.gradient_clip_val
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
                    self.model.parameters(),
                    self.config.train.gradient_clip_val
                )
                
                self.optimizer.step()
            
            # 累计统计
            total_loss += loss_dict["total"].item()
            total_supcon += loss_dict["supcon"].item()
            total_fp += loss_dict["fingerprint"].item()
            num_batches += 1
            self.global_step += 1
            
            # 更新进度条
            pbar.set_postfix({
                "loss": f"{loss_dict['total'].item():.4f}",
                "supcon": f"{loss_dict['supcon'].item():.4f}",
                "temp": f"{outputs['temperature'].item():.4f}",
            })
            
            # 记录到TensorBoard
            if self.global_step % self.config.train.log_every_steps == 0:
                self.writer.add_scalar("train/loss", loss_dict["total"].item(), self.global_step)
                self.writer.add_scalar("train/supcon", loss_dict["supcon"].item(), self.global_step)
                self.writer.add_scalar("train/fingerprint", loss_dict["fingerprint"].item(), self.global_step)
                self.writer.add_scalar("train/temperature", outputs["temperature"].item(), self.global_step)
                self.writer.add_scalar("train/lr", self.lr_scheduler.get_lr(), self.global_step)
        
        return {
            "loss": total_loss / num_batches,
            "supcon": total_supcon / num_batches,
            "fingerprint": total_fp / num_batches,
        }
    
    @torch.no_grad()
    def validate(self) -> Dict:
        """验证"""
        self.model.eval()
        
        total_loss = 0.0
        total_supcon = 0.0
        total_fp = 0.0
        num_batches = 0
        
        all_embeddings = []
        all_labels = []
        all_fp_logits = []
        all_fp_targets = []
        
        for batch in tqdm(self.val_loader, desc="Validation"):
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
            
            # 收集用于指标计算
            all_embeddings.append(outputs["projection"].cpu())
            all_labels.append(batch["compound_ids"].cpu())
            all_fp_logits.append(outputs["fingerprint_logits"].cpu())
            all_fp_targets.append(batch["fingerprints"].cpu())
        
        # 计算指标
        all_embeddings = torch.cat(all_embeddings, dim=0)
        all_labels = torch.cat(all_labels, dim=0)
        all_fp_logits = torch.cat(all_fp_logits, dim=0)
        all_fp_targets = torch.cat(all_fp_targets, dim=0)
        
        # 采样计算对比学习准确率 (避免OOM)
        sample_size = min(1000, len(all_embeddings))
        sample_idx = torch.randperm(len(all_embeddings))[:sample_size]
        contrastive_acc = compute_contrastive_accuracy(
            all_embeddings[sample_idx],
            all_labels[sample_idx]
        )
        
        fp_metrics = compute_fingerprint_metrics(all_fp_logits, all_fp_targets)
        
        return {
            "loss": total_loss / num_batches,
            "supcon": total_supcon / num_batches,
            "fingerprint": total_fp / num_batches,
            "contrastive_acc": contrastive_acc,
            **fp_metrics,
        }
    
    def train(self):
        """完整训练流程"""
        logging.info(f"Starting training for {self.config.train.epochs} epochs")
        logging.info(f"Output directory: {self.output_dir}")
        
        for epoch in range(self.config.train.epochs):
            self.current_epoch = epoch
            
            # 更新学习率
            lr = self.lr_scheduler.step(epoch)
            
            # 训练
            train_metrics = self.train_epoch()
            
            # 验证
            val_metrics = self.validate()
            
            # 日志
            logging.info(
                f"Epoch {epoch}: "
                f"Train Loss={train_metrics['loss']:.4f}, "
                f"Val Loss={val_metrics['loss']:.4f}, "
                f"Contrastive Acc={val_metrics['contrastive_acc']:.4f}, "
                f"FP F1={val_metrics['fp_f1']:.4f}, "
                f"LR={lr:.6f}"
            )
            
            # TensorBoard
            self.writer.add_scalar("val/loss", val_metrics["loss"], epoch)
            self.writer.add_scalar("val/supcon", val_metrics["supcon"], epoch)
            self.writer.add_scalar("val/contrastive_acc", val_metrics["contrastive_acc"], epoch)
            self.writer.add_scalar("val/fp_f1", val_metrics["fp_f1"], epoch)
            
            # 保存最佳模型
            if val_metrics["loss"] < self.best_val_loss:
                self.best_val_loss = val_metrics["loss"]
                self.save_checkpoint("best.pt")
                logging.info(f"New best model saved (val_loss={val_metrics['loss']:.4f})")
            
            # 定期保存检查点
            if (epoch + 1) % self.config.train.save_every_epochs == 0:
                self.save_checkpoint(f"epoch_{epoch}.pt")
        
        # 保存最终模型
        self.save_checkpoint("final.pt")
        self.writer.close()
        
        logging.info("Training complete!")
    
    def save_checkpoint(self, filename: str):
        """保存检查点"""
        checkpoint = {
            "epoch": self.current_epoch,
            "global_step": self.global_step,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "best_val_loss": self.best_val_loss,
            "config": {
                "model_embed_dim": self.config.model.embed_dim,
                "model_num_layers": self.config.model.num_layers,
            },
        }
        
        path = self.output_dir / filename
        torch.save(checkpoint, path)
    
    def load_checkpoint(self, path: str):
        """加载检查点"""
        checkpoint = torch.load(path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.current_epoch = checkpoint["epoch"]
        self.global_step = checkpoint["global_step"]
        self.best_val_loss = checkpoint["best_val_loss"]
        
        logging.info(f"Loaded checkpoint from {path} (epoch {self.current_epoch})")
    
    def _move_to_device(self, batch: Dict) -> Dict:
        """将batch移动到设备"""
        device_batch = {}
        for key, value in batch.items():
            if isinstance(value, torch.Tensor):
                device_batch[key] = value.to(self.device)
            else:
                device_batch[key] = value
        return device_batch




# =============================================================================
# 主函数
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="PiST v2 Training")
    
    # 数据
    parser.add_argument("--hdf5", type=str, required=True, help="HDF5 file path")
    parser.add_argument("--labels", type=str, required=True, help="Labels file path")
    
    # 输出
    parser.add_argument("--output-dir", type=str, default="./experiments/pist_v2", help="Output directory")
    
    # 训练参数
    parser.add_argument("--epochs", type=int, default=100, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=256, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--warmup-epochs", type=int, default=10, help="Warmup epochs")
    
    # 模型参数
    parser.add_argument("--embed-dim", type=int, default=512, help="Embedding dimension")
    parser.add_argument("--num-layers", type=int, default=6, help="Number of transformer layers")
    parser.add_argument("--max-peaks", type=int, default=60, help="Maximum number of peaks")
    
    # 其他
    parser.add_argument("--num-workers", type=int, default=8, help="DataLoader workers")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--resume", type=str, default=None, help="Resume from checkpoint")
    parser.add_argument("--no-amp", action="store_true", help="Disable mixed precision")
    
    args = parser.parse_args()
    
    # 设置随机种子
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    # 设置日志
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(Path(args.output_dir) / "train.log", mode='a'),
        ],
    )
    
    # 创建输出目录
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    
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
    
    # 创建数据加载器
    logging.info("Creating data loaders...")
    
    train_loader = create_dataloader(
        hdf5_path=args.hdf5,
        labels_path=args.labels,
        split="train",
        config=config.data,
        batch_size=args.batch_size,
        use_isomer_sampler=True,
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
    
    # 创建模型
    logging.info("Creating model...")
    model = create_model(config.model)
    num_params = sum(p.numel() for p in model.parameters())
    logging.info(f"Model created with {num_params:,} parameters")
    
    # 创建训练器
    trainer = PiSTTrainer(
        config=config,
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        output_dir=args.output_dir,
    )
    
    # 恢复训练
    if args.resume:
        trainer.load_checkpoint(args.resume)
    
    # 开始训练
    trainer.train()


if __name__ == "__main__":
    main()
