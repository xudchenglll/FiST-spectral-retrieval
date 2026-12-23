import fist_paths as _fp
"""
config.py - PiST v2 模型配置

Physics-informed Spectral Transformer 配置文件
"""

from dataclasses import dataclass, field
from typing import List, Optional
import torch


@dataclass
class DataConfig:
    """数据配置"""
    # 路径
    hdf5_path: str = _fp.LEGACY_ROOT + '/SpectralVec/spectral_encoder_v3/data/nist20_processed.hdf5'
    labels_path: str = _fp.LEGACY_ROOT + '/SpectralVec/spectral_encoder_v3/data/labels_with_split.tsv'
    
    # 谱图参数
    max_peaks: int = 60  # 最大峰数量
    intensity_threshold: float = 0.001  # 强度阈值 (0.1%)
    
    # Fingerprint
    fingerprint_nbits: int = 2048
    fingerprint_radius: int = 2
    
    # 数据增强
    peak_mask_ratio: float = 0.1  # 随机mask 10%的峰
    intensity_noise_std: float = 0.05  # 强度高斯噪声
    
    # DataLoader
    num_workers: int = 8
    pin_memory: bool = True


@dataclass
class ModelConfig:
    """模型架构配置"""
    # Embedding维度
    embed_dim: int = 512
    
    # Peak Embedding
    mz_embed_dim: int = 128  # m/z正弦编码维度
    intensity_embed_dim: int = 64  # 强度MLP维度
    nl_embed_dim: int = 128  # 中性丢失正弦编码维度
    rank_embed_dim: int = 32  # Rank embedding维度
    max_rank: int = 100  # 最大Rank值
    
    # Global Condition Embedding
    ce_embed_dim: int = 64  # 碰撞能量维度
    precursor_embed_dim: int = 64  # 前体m/z维度
    adduct_embed_dim: int = 32  # 加合物类型维度
    instrument_embed_dim: int = 16  # 仪器类型维度
    num_adducts: int = 15  # 加合物类别数 (与data_utils.ADDUCT_TO_INDEX一致)
    num_instruments: int = 2  # 仪器类别数
    
    # Transformer
    num_layers: int = 6
    num_heads: int = 8
    ff_dim: int = 2048
    dropout: float = 0.1
    attention_dropout: float = 0.1
    
    # Mass Difference Bias
    use_mass_diff_bias: bool = True
    mass_diff_hidden_dim: int = 64
    
    # Pooling
    pooling_type: str = "attention"  # "attention" or "cls"
    
    # Projector (for contrastive learning)
    projector_hidden_dim: int = 512
    projector_output_dim: int = 256
    
    # Fingerprint Head
    fingerprint_dim: int = 2048


@dataclass
class TrainConfig:
    """训练配置"""
    # 基本参数
    epochs: int = 100
    batch_size: int = 256
    
    # 优化器
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    betas: tuple = (0.9, 0.999)
    
    # 学习率调度
    warmup_epochs: int = 10
    min_lr: float = 1e-6
    
    # 损失函数权重
    supcon_weight: float = 1.0
    fingerprint_weight: float = 0.3
    fingerprint_weight_init: float = 0.5  # 初始权重
    fingerprint_weight_final: float = 0.1  # 最终权重
    use_dynamic_fp_weight: bool = True  # 是否使用动态权重
    
    # SupCon参数
    temperature_init: float = 0.07
    learnable_temperature: bool = True
    
    # IsomerBatchSampler参数
    n_formulas_per_batch: int = 16  # 每batch采样的分子式数量
    samples_per_inchikey: int = 4  # 每个InChIKey采样的谱图数量
    max_isomers_per_formula: int = 8  # 每个分子式最多采样的异构体数量
    
    # 梯度裁剪
    gradient_clip_val: float = 1.0
    
    # 检查点
    save_every_epochs: int = 10
    checkpoint_dir: str = "./checkpoints"
    
    # 日志
    log_every_steps: int = 100
    
    # 混合精度
    use_amp: bool = True
    
    # 设备
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


@dataclass
class PiSTConfig:
    """PiST v2 完整配置"""
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    
    # 实验名称
    experiment_name: str = "pist_v2_nist20"
    
    # 随机种子
    seed: int = 42
    
    def __post_init__(self):
        # 验证配置一致性
        assert self.model.fingerprint_dim == self.data.fingerprint_nbits, \
            "Model fingerprint_dim must match data fingerprint_nbits"


# 预定义配置
def get_default_config() -> PiSTConfig:
    """获取默认配置"""
    return PiSTConfig()


def get_debug_config() -> PiSTConfig:
    """调试用小配置"""
    config = PiSTConfig()
    config.model.num_layers = 2
    config.model.embed_dim = 256
    config.model.ff_dim = 512
    config.train.batch_size = 32
    config.train.epochs = 5
    config.data.max_peaks = 30
    return config


def get_large_config() -> PiSTConfig:
    """大模型配置"""
    config = PiSTConfig()
    config.model.num_layers = 8
    config.model.embed_dim = 768
    config.model.num_heads = 12
    config.model.ff_dim = 3072
    config.train.batch_size = 128  # 显存限制
    return config


# =============================================================================
# 常量定义
# =============================================================================

# 重要中性丢失 (用于Mass Difference Bias的离散化)
IMPORTANT_NEUTRAL_LOSSES = {
    "H2O": 18.010565,
    "NH3": 17.026549,
    "CO": 27.994915,
    "C2H4": 28.031300,
    "CH2O": 30.010565,
    "CH3OH": 32.026215,
    "H2S": 33.987721,
    "CO2": 43.989829,
    "HCOOH": 46.005479,
    "C2H2O": 42.010565,
    "CH3NO": 45.021464,
    "SO": 47.966986,
    "SO2": 63.961901,
    "HPO3": 79.966331,
    "H3PO4": 97.976896,
    "C5H10O5": 150.052824,  # 戊糖
    "C6H10O5": 162.052824,  # 己糖
}

# 正弦编码的最大波长
MAX_MZ_WAVELENGTH = 2000.0  # 覆盖 0-2000 Da
MAX_NL_WAVELENGTH = 500.0   # 中性丢失通常 < 500 Da

# 加合物映射 (与data_utils保持一致)
ADDUCT_MAPPING = {
    "[M+H]+": 0,
    "[M-H]-": 1,
    "[M+Na]+": 2,
    "[M+K]+": 3,
    "[M-H2O+H]+": 4,
    "[M+NH4]+": 5,
    "[M+H3N+H]+": 5,
    "[M-H4O2+H]+": 6,
    "[M+H-2H2O]+": 6,
    "[M+Cl]-": 7,
    "[M-H2O-H]-": 8,
    "[M-H-H2O]-": 8,
    "[M-H-CO2]-": 9,
    "[M]+": 10,
}

INSTRUMENT_MAPPING = {
    "HCD": 0,
    "QTOF": 1,
}
