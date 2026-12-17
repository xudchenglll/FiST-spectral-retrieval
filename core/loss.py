"""
loss.py - PiST v2 损失函数

包含:
1. SupConLoss - 监督对比学习损失 (主损失)
2. FingerprintLoss - 分子指纹预测损失 (辅助损失)
3. PiSTLoss - 组合损失函数
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Tuple
import numpy as np


# =============================================================================
# Supervised Contrastive Loss (SupCon)
# =============================================================================

class SupConLoss(nn.Module):
    """
    Supervised Contrastive Learning Loss
    
    核心思想:
    - Anchor的所有同InChIKey样本都是Positives
    - 不同InChIKey的样本是Negatives
    
    同时实现:
    - CE Invariance: 同化合物不同条件聚合
    - Isomer Discrimination: 同分异构体分离
    
    Reference: https://arxiv.org/abs/2004.11362
    """
    
    def __init__(
        self,
        temperature: float = 0.07,
        base_temperature: float = 0.07,
        contrast_mode: str = "all",
    ):
        super().__init__()
        self.temperature = temperature
        self.base_temperature = base_temperature
        self.contrast_mode = contrast_mode  # "all" or "one"
    
    def forward(
        self,
        features: torch.Tensor,
        labels: torch.Tensor,
        temperature: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            features: [B, D] L2-normalized embeddings
            labels: [B] 化合物ID (同InChIKey的样本应有相同label)
            temperature: 可学习温度 (可选，覆盖默认值)
            mask: [B, B] 自定义positive mask (可选)
        
        Returns:
            scalar loss
        """
        device = features.device
        batch_size = features.shape[0]
        
        if batch_size <= 1:
            return torch.tensor(0.0, device=device, requires_grad=True)
        
        # 使用传入的温度或默认温度
        temp = temperature if temperature is not None else self.temperature
        
        # 确保features已归一化
        features = F.normalize(features, dim=-1)
        
        # 计算相似度矩阵 [B, B]
        contrast_feature = features
        anchor_feature = features
        
        # 相似度 = 点积 / 温度
        anchor_dot_contrast = torch.div(
            torch.matmul(anchor_feature, contrast_feature.T),
            temp
        )
        
        # 数值稳定性: 减去最大值
        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()
        
        # 构建positive mask
        if mask is None:
            # 同label为positive
            labels = labels.view(-1, 1)
            mask = torch.eq(labels, labels.T).float().to(device)
        
        # 移除对角线 (self-contrast)
        logits_mask = torch.ones_like(mask) - torch.eye(batch_size, device=device)
        mask = mask * logits_mask
        
        # 检查是否有有效的positive pairs
        pos_per_anchor = mask.sum(1)
        valid_anchors = pos_per_anchor > 0
        
        if valid_anchors.sum() == 0:
            # 没有有效的positive pairs, 返回0
            return torch.tensor(0.0, device=device, requires_grad=True)
        
        # 计算log_prob
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-12)
        
        # 计算每个anchor的loss: mean of log-prob over positives
        # 避免除以0
        pos_per_anchor = torch.clamp(pos_per_anchor, min=1.0)
        mean_log_prob_pos = (mask * log_prob).sum(1) / pos_per_anchor
        
        # 只计算有效anchor的loss
        loss = -(temp / self.base_temperature) * mean_log_prob_pos
        loss = loss[valid_anchors].mean()
        
        return loss


# =============================================================================
# Fingerprint Prediction Loss
# =============================================================================

class FingerprintLoss(nn.Module):
    """
    分子指纹预测损失 (Binary Cross Entropy)
    
    目的: 强制Embedding保留分子结构信息
    """
    
    def __init__(self, pos_weight: Optional[float] = None):
        super().__init__()
        # 指纹通常是稀疏的，可以使用pos_weight平衡
        self.pos_weight = pos_weight
    
    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            logits: [B, fp_dim] 模型预测的logits
            targets: [B, fp_dim] 真实指纹 (0/1)
        
        Returns:
            scalar loss
        """
        if self.pos_weight is not None:
            pos_weight = torch.full_like(targets[0], self.pos_weight)
            loss = F.binary_cross_entropy_with_logits(
                logits, targets.float(), pos_weight=pos_weight
            )
        else:
            loss = F.binary_cross_entropy_with_logits(logits, targets.float())
        
        return loss


# =============================================================================
# Combined PiST Loss
# =============================================================================

class PiSTLoss(nn.Module):
    """
    PiST v2 组合损失函数
    
    Total Loss = supcon_weight * SupConLoss + fp_weight * FingerprintLoss
    
    支持:
    - 可学习温度
    - 动态Fingerprint权重 (Cosine Annealing)
    """
    
    def __init__(
        self,
        supcon_weight: float = 1.0,
        fingerprint_weight: float = 0.3,
        base_temperature: float = 0.07,
        fingerprint_pos_weight: Optional[float] = None,
    ):
        super().__init__()
        
        self.supcon_weight = supcon_weight
        self.fingerprint_weight = fingerprint_weight
        
        self.supcon_loss = SupConLoss(base_temperature=base_temperature)
        self.fingerprint_loss = FingerprintLoss(pos_weight=fingerprint_pos_weight)
    
    def forward(
        self,
        projections: torch.Tensor,       # [B, proj_dim] L2-normalized
        compound_labels: torch.Tensor,   # [B] 化合物ID
        fingerprint_logits: torch.Tensor,# [B, fp_dim]
        fingerprint_targets: torch.Tensor,# [B, fp_dim]
        temperature: Optional[torch.Tensor] = None,
        fingerprint_weight: Optional[float] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Args:
            projections: 投影后的embedding (用于对比学习)
            compound_labels: 化合物ID (同InChIKey相同)
            fingerprint_logits: 指纹预测logits
            fingerprint_targets: 真实指纹
            temperature: 可学习温度 (可选)
            fingerprint_weight: 动态权重 (可选，覆盖默认值)
        
        Returns:
            total_loss: scalar
            loss_dict: 各分量loss
        """
        device = projections.device
        
        # 1. SupCon Loss
        loss_supcon = self.supcon_loss(
            projections, compound_labels, temperature=temperature
        )
        
        # 2. Fingerprint Loss
        loss_fp = self.fingerprint_loss(fingerprint_logits, fingerprint_targets)
        
        # 3. 使用动态权重或默认权重
        fp_weight = fingerprint_weight if fingerprint_weight is not None else self.fingerprint_weight
        
        # 4. 总损失
        total_loss = self.supcon_weight * loss_supcon + fp_weight * loss_fp
        
        # 5. 返回详细信息
        loss_dict = {
            "total": total_loss.detach(),
            "supcon": loss_supcon.detach(),
            "fingerprint": loss_fp.detach(),
            "temperature": temperature.detach() if temperature is not None else torch.tensor(0.07),
            "fp_weight": torch.tensor(fp_weight),
        }
        
        return total_loss, loss_dict


# =============================================================================
# Dynamic Weight Scheduler
# =============================================================================

class FingerprintWeightScheduler:
    """
    Fingerprint Loss权重的动态调度器
    
    使用Cosine Annealing: 从init_weight逐渐降到final_weight
    """
    
    def __init__(
        self,
        init_weight: float = 0.5,
        final_weight: float = 0.1,
        total_epochs: int = 100,
    ):
        self.init_weight = init_weight
        self.final_weight = final_weight
        self.total_epochs = total_epochs
    
    def get_weight(self, epoch: int) -> float:
        """获取当前epoch的权重"""
        if epoch >= self.total_epochs:
            return self.final_weight
        
        # Cosine annealing
        weight = self.final_weight + 0.5 * (self.init_weight - self.final_weight) * \
                 (1 + np.cos(np.pi * epoch / self.total_epochs))
        
        return weight


# =============================================================================
# Additional Utilities
# =============================================================================

def compute_contrastive_accuracy(
    features: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 0.07,
) -> float:
    """
    计算对比学习的Top-1准确率
    
    对于每个样本，检查其最近邻是否是同label的样本
    """
    device = features.device
    batch_size = features.shape[0]
    
    if batch_size <= 1:
        return 0.0
    
    features = F.normalize(features, dim=-1)
    
    # 相似度矩阵
    sim_matrix = torch.matmul(features, features.T)
    
    # 移除自身
    sim_matrix.fill_diagonal_(-float('inf'))
    
    # 找最近邻
    _, nearest_indices = sim_matrix.max(dim=1)
    
    # 检查最近邻是否同label
    correct = (labels[nearest_indices] == labels).float().sum().item()
    
    return correct / batch_size


def compute_fingerprint_metrics(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """
    计算指纹预测的评估指标
    """
    preds = (torch.sigmoid(predictions) > threshold).float()
    targets = targets.float()
    
    # True Positives, False Positives, False Negatives
    tp = (preds * targets).sum().item()
    fp = (preds * (1 - targets)).sum().item()
    fn = ((1 - preds) * targets).sum().item()
    
    # Precision, Recall, F1
    precision = tp / (tp + fp + 1e-12)
    recall = tp / (tp + fn + 1e-12)
    f1 = 2 * precision * recall / (precision + recall + 1e-12)
    
    # Accuracy
    accuracy = (preds == targets).float().mean().item()
    
    return {
        "fp_precision": precision,
        "fp_recall": recall,
        "fp_f1": f1,
        "fp_accuracy": accuracy,
    }


# =============================================================================
# 测试
# =============================================================================

if __name__ == "__main__":
    # 测试SupConLoss
    B, D = 16, 256
    features = F.normalize(torch.randn(B, D), dim=-1)
    labels = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6])
    
    supcon = SupConLoss()
    loss = supcon(features, labels)
    print(f"SupCon Loss: {loss.item():.4f}")
    
    # 测试完整PiSTLoss
    fp_logits = torch.randn(B, 2048)
    fp_targets = torch.randint(0, 2, (B, 2048)).float()
    temperature = torch.tensor(0.1)
    
    pist_loss = PiSTLoss()
    total_loss, loss_dict = pist_loss(
        features, labels, fp_logits, fp_targets, temperature
    )
    
    print(f"Total Loss: {total_loss.item():.4f}")
    print(f"Loss components: {', '.join(f'{k}={v.item():.4f}' for k, v in loss_dict.items())}")
    
    # 测试权重调度
    scheduler = FingerprintWeightScheduler()
    for epoch in [0, 25, 50, 75, 100]:
        weight = scheduler.get_weight(epoch)
        print(f"Epoch {epoch}: FP weight = {weight:.4f}")
    
    # 测试指标计算
    acc = compute_contrastive_accuracy(features, labels)
    print(f"Contrastive Accuracy: {acc:.4f}")
    
    metrics = compute_fingerprint_metrics(fp_logits, fp_targets)
    print(f"Fingerprint Metrics: {metrics}")
