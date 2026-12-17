"""
models.py - PiST v2 模型架构

Physics-informed Spectral Transformer
核心特点:
1. Sinusoidal Encoding for m/z and Neutral Loss
2. Mass Difference Bias in Attention
3. Attentive Pooling
4. Learnable Temperature
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict

from config import ModelConfig, MAX_MZ_WAVELENGTH, MAX_NL_WAVELENGTH


# =============================================================================
# 正弦位置编码 (Sinusoidal Positional Encoding)
# =============================================================================

class SinusoidalEncoding(nn.Module):
    """
    正弦编码用于连续物理量 (m/z, Neutral Loss)
    
    与离散的Positional Encoding不同，这里直接对连续值编码
    """
    
    def __init__(self, embed_dim: int, max_wavelength: float = 2000.0):
        super().__init__()
        self.embed_dim = embed_dim
        self.max_wavelength = max_wavelength
        
        # 预计算频率
        # freq_i = 1 / (max_wavelength ^ (2i / embed_dim))
        half_dim = embed_dim // 2
        freqs = torch.exp(
            -math.log(max_wavelength) * torch.arange(half_dim) / half_dim
        )
        self.register_buffer("freqs", freqs)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, N] 或 [B, N, 1] 连续值
        
        Returns:
            [B, N, embed_dim] 编码后的特征
        """
        if x.dim() == 2:
            x = x.unsqueeze(-1)
        
        # [B, N, 1] * [half_dim] -> [B, N, half_dim]
        angles = x * self.freqs
        
        # 拼接sin和cos
        encoding = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        
        return encoding


# =============================================================================
# Peak Embedding Layer
# =============================================================================

class PeakEmbedding(nn.Module):
    """
    将每个峰的物理属性编码为向量
    
    输入: mzs, intensities, neutral_losses, ranks, relative_mzs
    输出: [B, N, embed_dim]
    """
    
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        
        # m/z 正弦编码
        self.mz_encoder = SinusoidalEncoding(
            embed_dim=config.mz_embed_dim,
            max_wavelength=MAX_MZ_WAVELENGTH
        )
        
        # Neutral Loss 正弦编码
        self.nl_encoder = SinusoidalEncoding(
            embed_dim=config.nl_embed_dim,
            max_wavelength=MAX_NL_WAVELENGTH
        )
        
        # Intensity MLP (log-transformed)
        self.intensity_mlp = nn.Sequential(
            nn.Linear(1, config.intensity_embed_dim),
            nn.GELU(),
            nn.Linear(config.intensity_embed_dim, config.intensity_embed_dim),
        )
        
        # Rank Embedding
        self.rank_embedding = nn.Embedding(
            num_embeddings=config.max_rank + 1,
            embedding_dim=config.rank_embed_dim
        )
        
        # 融合层
        total_dim = (
            config.mz_embed_dim + 
            config.nl_embed_dim + 
            config.intensity_embed_dim + 
            config.rank_embed_dim
        )
        self.fusion = nn.Sequential(
            nn.Linear(total_dim, config.embed_dim),
            nn.LayerNorm(config.embed_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
        )
    
    def forward(
        self,
        mzs: torch.Tensor,           # [B, N]
        intensities: torch.Tensor,    # [B, N] log-transformed
        neutral_losses: torch.Tensor, # [B, N]
        ranks: torch.Tensor,          # [B, N] int
    ) -> torch.Tensor:
        """
        Returns:
            [B, N, embed_dim]
        """
        # 编码各个特征
        mz_emb = self.mz_encoder(mzs)  # [B, N, mz_embed_dim]
        nl_emb = self.nl_encoder(neutral_losses)  # [B, N, nl_embed_dim]
        
        intensity_emb = self.intensity_mlp(intensities.unsqueeze(-1))  # [B, N, intensity_embed_dim]
        
        # Rank需要clamp到有效范围
        ranks_clamped = ranks.clamp(0, self.config.max_rank)
        rank_emb = self.rank_embedding(ranks_clamped)  # [B, N, rank_embed_dim]
        
        # 拼接
        combined = torch.cat([mz_emb, nl_emb, intensity_emb, rank_emb], dim=-1)
        
        # 融合
        peak_embeddings = self.fusion(combined)
        
        return peak_embeddings


# =============================================================================
# Global Condition Embedding
# =============================================================================

class ConditionEmbedding(nn.Module):
    """
    全局实验条件编码
    
    包含: collision_energy, precursor_mz, adduct_type, instrument
    """
    
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        
        # Collision Energy MLP
        self.ce_mlp = nn.Sequential(
            nn.Linear(1, config.ce_embed_dim),
            nn.GELU(),
            nn.Linear(config.ce_embed_dim, config.ce_embed_dim),
        )
        
        # Precursor m/z 正弦编码
        self.precursor_encoder = SinusoidalEncoding(
            embed_dim=config.precursor_embed_dim,
            max_wavelength=MAX_MZ_WAVELENGTH
        )
        
        # Adduct Type Embedding
        self.adduct_embedding = nn.Embedding(
            num_embeddings=config.num_adducts,
            embedding_dim=config.adduct_embed_dim
        )
        
        # Instrument Embedding
        self.instrument_embedding = nn.Embedding(
            num_embeddings=config.num_instruments,
            embedding_dim=config.instrument_embed_dim
        )
        
        # 融合到embed_dim
        total_dim = (
            config.ce_embed_dim +
            config.precursor_embed_dim +
            config.adduct_embed_dim +
            config.instrument_embed_dim
        )
        self.fusion = nn.Sequential(
            nn.Linear(total_dim, config.embed_dim),
            nn.LayerNorm(config.embed_dim),
            nn.GELU(),
        )
    
    def forward(
        self,
        collision_energies: torch.Tensor,  # [B]
        precursor_mzs: torch.Tensor,       # [B]
        adduct_types: torch.Tensor,        # [B] int
        instruments: torch.Tensor,         # [B] int
    ) -> torch.Tensor:
        """
        Returns:
            [B, embed_dim]
        """
        # CE编码 (归一化到0-1范围)
        ce_normalized = (collision_energies / 100.0).unsqueeze(-1)
        ce_emb = self.ce_mlp(ce_normalized)  # [B, ce_embed_dim]
        
        # Precursor编码
        precursor_emb = self.precursor_encoder(precursor_mzs.unsqueeze(-1))
        precursor_emb = precursor_emb.squeeze(1)  # [B, precursor_embed_dim]
        
        # 离散类型编码
        adduct_emb = self.adduct_embedding(adduct_types)  # [B, adduct_embed_dim]
        instrument_emb = self.instrument_embedding(instruments)  # [B, instrument_embed_dim]
        
        # 拼接融合
        combined = torch.cat([ce_emb, precursor_emb, adduct_emb, instrument_emb], dim=-1)
        condition_emb = self.fusion(combined)
        
        return condition_emb


# =============================================================================
# Mass Difference Bias
# =============================================================================

class MassDifferenceBias(nn.Module):
    """
    计算峰之间的质量差，并映射为Attention Bias
    
    核心思想: 如果两个峰的质量差等于某个常见中性丢失(如18.01 for H2O)，
    它们之间应该有更强的关联
    """
    
    def __init__(self, config: ModelConfig, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        
        # 质量差 -> Bias 的MLP
        self.bias_mlp = nn.Sequential(
            nn.Linear(1, config.mass_diff_hidden_dim),
            nn.GELU(),
            nn.Linear(config.mass_diff_hidden_dim, num_heads),
        )
    
    def forward(self, mzs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            mzs: [B, N] m/z values
            mask: [B, N] bool, True表示有效峰
        
        Returns:
            [B, num_heads, N, N] attention bias
        """
        B, N = mzs.shape
        
        # 处理padding的m/z值，避免0-0=0干扰
        mzs_masked = mzs.clone()
        if mask is not None:
            mzs_masked[~mask] = -1000.0  # 设为不可能的值
        
        # 计算质量差矩阵 [B, N, N]
        mass_diff = mzs_masked.unsqueeze(-1) - mzs_masked.unsqueeze(-2)  # mz_i - mz_j
        mass_diff = mass_diff.abs()  # 取绝对值
        
        # 映射为bias [B, N, N, num_heads]
        bias = self.bias_mlp(mass_diff.unsqueeze(-1))
        
        # 转置为 [B, num_heads, N, N]
        bias = bias.permute(0, 3, 1, 2)
        
        # 应用mask: 无效位置的bias设为0（不是-inf，因为会加到attention scores上）
        if mask is not None:
            # 创建2D mask [B, N, N]
            mask_2d = mask.unsqueeze(-1) & mask.unsqueeze(-2)
            mask_2d = mask_2d.unsqueeze(1)  # [B, 1, N, N]
            bias = bias.masked_fill(~mask_2d, 0.0)
        
        return bias


# =============================================================================
# Physics-Aware Self Attention (支持 attn_bias)
# =============================================================================

class PhysicsAwareSelfAttention(nn.Module):
    """
    自定义Multi-Head Self-Attention，支持Mass Difference Bias
    
    PyTorch原生的nn.MultiheadAttention不支持加法bias，
    这里手动实现以正确注入物理感知偏置
    """
    
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.num_heads = config.num_heads
        self.embed_dim = config.embed_dim
        self.head_dim = config.embed_dim // config.num_heads
        self.dropout_p = config.attention_dropout
        
        assert self.head_dim * self.num_heads == self.embed_dim, \
            "embed_dim must be divisible by num_heads"
        
        # QKV投影
        self.qkv = nn.Linear(config.embed_dim, config.embed_dim * 3)
        self.proj = nn.Linear(config.embed_dim, config.embed_dim)
        self.dropout = nn.Dropout(config.attention_dropout)
    
    def forward(
        self,
        x: torch.Tensor,                              # [B, N, D]
        attn_bias: Optional[torch.Tensor] = None,     # [B, H, N, N]
        key_padding_mask: Optional[torch.Tensor] = None,  # [B, N] True表示忽略
    ) -> torch.Tensor:
        """
        Returns:
            [B, N, D]
        """
        B, N, C = x.shape
        
        # QKV投影
        # [B, N, 3*C] -> [B, N, 3, H, D] -> [3, B, H, N, D]
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # 每个: [B, H, N, D]
        
        # 1. 计算Attention Scores
        # [B, H, N, D] @ [B, H, D, N] -> [B, H, N, N]
        scale = self.head_dim ** -0.5
        attn = (q @ k.transpose(-2, -1)) * scale
        
        # 2. 注入Mass Difference Bias (物理感知核心!)
        if attn_bias is not None:
            # attn_bias: [B, H, N, N]
            attn = attn + attn_bias
        
        # 3. 处理Padding Mask (忽略无效峰)
        if key_padding_mask is not None:
            # key_padding_mask: [B, N] (True means ignore)
            # 扩展为 [B, 1, 1, N] 以广播到 [B, H, N, N]
            mask = key_padding_mask.unsqueeze(1).unsqueeze(2)
            attn = attn.masked_fill(mask, float('-inf'))
        
        # 4. Softmax & Dropout
        attn = attn.softmax(dim=-1)
        attn = self.dropout(attn)
        
        # 5. 计算输出
        # [B, H, N, N] @ [B, H, N, D] -> [B, H, N, D]
        out = attn @ v
        
        # 6. 重组并投影
        # [B, H, N, D] -> [B, N, H, D] -> [B, N, C]
        out = out.transpose(1, 2).reshape(B, N, C)
        out = self.proj(out)
        
        return out


# =============================================================================
# Transformer Encoder Layer with Mass Difference Bias
# =============================================================================

class PhysicsAwareTransformerLayer(nn.Module):
    """
    带有Mass Difference Bias的Transformer编码层
    使用自定义的PhysicsAwareSelfAttention
    """
    
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        
        # 使用自定义Attention (支持attn_bias)
        self.self_attn = PhysicsAwareSelfAttention(config)
        
        # Layer Norm
        self.norm1 = nn.LayerNorm(config.embed_dim)
        self.norm2 = nn.LayerNorm(config.embed_dim)
        
        # Feed Forward
        self.ff = nn.Sequential(
            nn.Linear(config.embed_dim, config.ff_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.ff_dim, config.embed_dim),
            nn.Dropout(config.dropout),
        )
    
    def forward(
        self,
        x: torch.Tensor,                    # [B, N, D]
        attn_bias: Optional[torch.Tensor] = None,  # [B, num_heads, N, N]
        key_padding_mask: Optional[torch.Tensor] = None,  # [B, N] True表示忽略
    ) -> torch.Tensor:
        """
        Pre-Norm Transformer Layer
        """
        # Self-Attention with residual
        x_norm = self.norm1(x)
        
        attn_output = self.self_attn(
            x_norm,
            attn_bias=attn_bias,
            key_padding_mask=key_padding_mask,
        )
        x = x + attn_output
        
        # Feed Forward with residual
        x = x + self.ff(self.norm2(x))
        
        return x


class PhysicsAwareEncoder(nn.Module):
    """
    完整的Physics-Aware Transformer Encoder
    """
    
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        
        # Mass Difference Bias
        if config.use_mass_diff_bias:
            self.mass_diff_bias = MassDifferenceBias(config, config.num_heads)
        else:
            self.mass_diff_bias = None
        
        # Transformer Layers
        self.layers = nn.ModuleList([
            PhysicsAwareTransformerLayer(config)
            for _ in range(config.num_layers)
        ])
        
        # Final Layer Norm
        self.final_norm = nn.LayerNorm(config.embed_dim)
    
    def forward(
        self,
        x: torch.Tensor,           # [B, N, D]
        mzs: torch.Tensor,         # [B, N] for mass diff bias
        mask: torch.Tensor,        # [B, N] True表示有效
    ) -> torch.Tensor:
        """
        Returns:
            [B, N, D]
        """
        # 计算Mass Difference Bias
        attn_bias = None
        if self.mass_diff_bias is not None:
            attn_bias = self.mass_diff_bias(mzs, mask)
        
        # Key padding mask (True表示忽略)
        key_padding_mask = ~mask
        
        # 通过所有层
        for layer in self.layers:
            x = layer(x, attn_bias=attn_bias, key_padding_mask=key_padding_mask)
        
        x = self.final_norm(x)
        
        return x


# =============================================================================
# Attentive Pooling
# =============================================================================

class AttentivePooling(nn.Module):
    """
    使用可学习Query的Attention Pooling
    
    比简单的CLS token更能捕获关键峰的信息
    """
    
    def __init__(self, embed_dim: int, num_heads: int = 4):
        super().__init__()
        
        # 可学习的Query向量
        self.query = nn.Parameter(torch.randn(1, 1, embed_dim))
        
        # Multi-Head Attention
        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            batch_first=True,
        )
        
        self.norm = nn.LayerNorm(embed_dim)
    
    def forward(
        self,
        x: torch.Tensor,    # [B, N, D]
        mask: torch.Tensor, # [B, N] True表示有效
    ) -> torch.Tensor:
        """
        Returns:
            [B, D]
        """
        B = x.shape[0]
        
        # 扩展Query到batch size
        query = self.query.expand(B, -1, -1)  # [B, 1, D]
        
        # Key padding mask
        key_padding_mask = ~mask  # True表示忽略
        
        # Attention: Query attends to all peaks
        pooled, _ = self.attn(
            query, x, x,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        
        # [B, 1, D] -> [B, D]
        pooled = pooled.squeeze(1)
        pooled = self.norm(pooled)
        
        return pooled


# =============================================================================
# Projector and Prediction Heads
# =============================================================================

class Projector(nn.Module):
    """
    将Embedding投影到对比学习空间
    
    用于SupCon Loss
    """
    
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, output_dim),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, input_dim]
        Returns:
            [B, output_dim] L2-normalized
        """
        z = self.net(x)
        z = F.normalize(z, dim=-1)
        return z


class FingerprintHead(nn.Module):
    """
    预测分子指纹
    
    用于辅助损失
    """
    
    def __init__(self, input_dim: int, fingerprint_dim: int, hidden_dim: int = 1024):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, fingerprint_dim),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, input_dim]
        Returns:
            [B, fingerprint_dim] logits (需要sigmoid for prediction)
        """
        return self.net(x)


# =============================================================================
# Complete PiST v2 Model
# =============================================================================

class PiSTModel(nn.Module):
    """
    Physics-informed Spectral Transformer v2
    
    完整模型，包含:
    - Peak Embedding
    - Condition Embedding  
    - Physics-Aware Transformer Encoder
    - Attentive Pooling
    - Projector (for contrastive learning)
    - Fingerprint Head (for auxiliary task)
    """
    
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        
        # Embedding Layers
        self.peak_embedding = PeakEmbedding(config)
        self.condition_embedding = ConditionEmbedding(config)
        
        # Transformer Encoder
        self.encoder = PhysicsAwareEncoder(config)
        
        # Pooling
        if config.pooling_type == "attention":
            self.pooling = AttentivePooling(config.embed_dim)
        else:
            raise ValueError(f"Unknown pooling type: {config.pooling_type}")
        
        # Projector for contrastive learning
        self.projector = Projector(
            input_dim=config.embed_dim,
            hidden_dim=config.projector_hidden_dim,
            output_dim=config.projector_output_dim,
        )
        
        # Fingerprint prediction head
        self.fingerprint_head = FingerprintHead(
            input_dim=config.embed_dim,
            fingerprint_dim=config.fingerprint_dim,
        )
        
        # Learnable temperature for contrastive learning
        self.log_temperature = nn.Parameter(torch.log(torch.tensor(0.07)))
    
    @property
    def temperature(self) -> torch.Tensor:
        """可学习温度参数"""
        return self.log_temperature.exp().clamp(min=0.01, max=1.0)
    
    def encode(
        self,
        mzs: torch.Tensor,               # [B, N]
        log_intensities: torch.Tensor,   # [B, N]
        neutral_losses: torch.Tensor,    # [B, N]
        ranks: torch.Tensor,             # [B, N]
        masks: torch.Tensor,             # [B, N]
        collision_energies: torch.Tensor,# [B]
        precursor_mzs: torch.Tensor,     # [B]
        adduct_types: torch.Tensor,      # [B]
        instruments: torch.Tensor,       # [B]
    ) -> torch.Tensor:
        """
        编码谱图为向量
        
        Returns:
            [B, embed_dim]
        """
        # 1. Peak Embedding
        peak_emb = self.peak_embedding(mzs, log_intensities, neutral_losses, ranks)
        # [B, N, embed_dim]
        
        # 2. Condition Embedding
        cond_emb = self.condition_embedding(
            collision_energies, precursor_mzs, adduct_types, instruments
        )
        # [B, embed_dim]
        
        # 3. 将Condition注入到每个Peak (Broadcasting)
        peak_emb = peak_emb + cond_emb.unsqueeze(1)
        
        # 4. Transformer Encoding
        encoded = self.encoder(peak_emb, mzs, masks)
        # [B, N, embed_dim]
        
        # 5. Pooling
        embedding = self.pooling(encoded, masks)
        # [B, embed_dim]
        
        return embedding
    
    def forward(
        self,
        mzs: torch.Tensor,
        log_intensities: torch.Tensor,
        neutral_losses: torch.Tensor,
        ranks: torch.Tensor,
        masks: torch.Tensor,
        collision_energies: torch.Tensor,
        precursor_mzs: torch.Tensor,
        adduct_types: torch.Tensor,
        instruments: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        完整前向传播
        
        Returns:
            dict with:
                - embedding: [B, embed_dim] 原始embedding
                - projection: [B, proj_dim] 投影后的embedding (用于对比学习)
                - fingerprint_logits: [B, fp_dim] 指纹预测logits
                - temperature: scalar 当前温度
        """
        # 编码
        embedding = self.encode(
            mzs, log_intensities, neutral_losses, ranks, masks,
            collision_energies, precursor_mzs, adduct_types, instruments
        )
        
        # 投影 (用于对比学习)
        projection = self.projector(embedding)
        
        # 指纹预测
        fingerprint_logits = self.fingerprint_head(embedding)
        
        return {
            "embedding": embedding,
            "projection": projection,
            "fingerprint_logits": fingerprint_logits,
            "temperature": self.temperature,
        }
    
    def get_embedding(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        便捷方法：从batch字典获取embedding
        """
        return self.encode(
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


# =============================================================================
# Model Factory
# =============================================================================

def create_model(config: ModelConfig) -> PiSTModel:
    """创建模型实例"""
    model = PiSTModel(config)
    
    # 初始化权重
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
# 测试
# =============================================================================

if __name__ == "__main__":
    from config import get_debug_config
    
    config = get_debug_config()
    model = create_model(config.model)
    
    print(f"Model created with {sum(p.numel() for p in model.parameters()):,} parameters")
    
    # 测试前向传播
    B, N = 4, 30
    batch = {
        "mzs": torch.randn(B, N).abs() * 500,
        "log_intensities": torch.randn(B, N).abs(),
        "neutral_losses": torch.randn(B, N).abs() * 200,
        "ranks": torch.randint(1, 30, (B, N)),
        "masks": torch.ones(B, N, dtype=torch.bool),
        "collision_energies": torch.tensor([20.0, 30.0, 40.0, 50.0]),
        "precursor_mzs": torch.randn(B).abs() * 500 + 100,
        "adduct_types": torch.randint(0, 5, (B,)),
        "instruments": torch.randint(0, 2, (B,)),
    }
    
    outputs = model(
        batch["mzs"], batch["log_intensities"], batch["neutral_losses"],
        batch["ranks"], batch["masks"], batch["collision_energies"],
        batch["precursor_mzs"], batch["adduct_types"], batch["instruments"]
    )
    
    print(f"Embedding shape: {outputs['embedding'].shape}")
    print(f"Projection shape: {outputs['projection'].shape}")
    print(f"Fingerprint logits shape: {outputs['fingerprint_logits'].shape}")
    print(f"Temperature: {outputs['temperature'].item():.4f}")
