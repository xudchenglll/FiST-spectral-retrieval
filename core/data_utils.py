"""
data_utils.py - NIST20数据处理工具函数

核心功能:
1. 结构标准化 (保留立体信息)
2. 谱图清洗与物理特征计算
3. 化学常量与加合物处理
"""

import re
import numpy as np
from typing import Optional, Dict, List, Set, Tuple
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from rdkit.Chem.Descriptors import ExactMolWt
from rdkit.Chem.Scaffolds import MurckoScaffold

# 尝试导入互变异构体规范化模块 (兼容不同RDKit版本)
try:
    from rdkit.Chem.MolStandardize.tautomer import TautomerCanonicalizer, TautomerTransform
    _RD_TAUTOMER_VERSION = 'v1'
    _TAUTOMER_TRANSFORMS = (
        TautomerTransform('1,3 heteroatom H shift',
                          '[#7,S,O,Se,Te;!H0]-[#7X2,#6,#15]=[#7,#16,#8,Se,Te]'),
        TautomerTransform('1,3 (thio)keto/enol r', '[O,S,Se,Te;X2!H0]-[C]=[C]'),
    )
except ModuleNotFoundError:
    from rdkit.Chem.MolStandardize.rdMolStandardize import TautomerEnumerator
    _RD_TAUTOMER_VERSION = 'v2'


# =============================================================================
# 化学常量定义
# =============================================================================

# 有效元素列表 (剔除金属有机物)
VALID_ELEMENTS: Set[str] = {"C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I", "Si"}

# 电子质量
ELECTRON_MASS = 0.00054858

# 元素精确质量表 (单同位素)
ELEMENT_MASSES = {
    "H": 1.00782503207,
    "C": 12.0,
    "N": 14.0030740048,
    "O": 15.99491461956,
    "F": 18.99840322,
    "Si": 27.9769265325,
    "P": 30.97376163,
    "S": 31.97207100,
    "Cl": 34.96885268,
    "Br": 78.9183371,
    "I": 126.904473,
}

# 加合物质量偏移表
ADDUCT_MASS_MAP = {
    # 正离子模式
    "[M+H]+": ELEMENT_MASSES["H"] - ELECTRON_MASS,
    "[M+Na]+": 22.989769 - ELECTRON_MASS,
    "[M+K]+": 38.963707 - ELECTRON_MASS,
    "[M-H2O+H]+": -ELEMENT_MASSES["O"] - ELEMENT_MASSES["H"] - ELECTRON_MASS,
    "[M+H-H2O]+": -ELEMENT_MASSES["O"] - ELEMENT_MASSES["H"] - ELECTRON_MASS,
    "[M+NH4]+": ELEMENT_MASSES["N"] + ELEMENT_MASSES["H"] * 4 - ELECTRON_MASS,
    "[M+H3N+H]+": ELEMENT_MASSES["N"] + ELEMENT_MASSES["H"] * 4 - ELECTRON_MASS,
    "[M]+": -ELECTRON_MASS,
    "[M-H4O2+H]+": -ELEMENT_MASSES["O"] * 2 - ELEMENT_MASSES["H"] * 3 - ELECTRON_MASS,
    "[M+H-2H2O]+": -ELEMENT_MASSES["O"] * 2 - ELEMENT_MASSES["H"] * 3 - ELECTRON_MASS,
    # 负离子模式
    "[M-H]-": -ELEMENT_MASSES["H"] + ELECTRON_MASS,
    "[M+Cl]-": ELEMENT_MASSES["Cl"] + ELECTRON_MASS,
    "[M-H2O-H]-": -ELEMENT_MASSES["O"] - ELEMENT_MASSES["H"] * 3 + ELECTRON_MASS,
    "[M-H-H2O]-": -ELEMENT_MASSES["O"] - ELEMENT_MASSES["H"] * 3 + ELECTRON_MASS,
    "[M-H-CO2]-": -ELEMENT_MASSES["C"] - ELEMENT_MASSES["O"] * 2 - ELEMENT_MASSES["H"] + ELECTRON_MASS,
}

# 加合物到索引的映射
ADDUCT_TO_INDEX = {adduct: idx for idx, adduct in enumerate(ADDUCT_MASS_MAP.keys())}

# 加合物别名映射 (标准化)
ADDUCT_ALIASES = {
    "[M+NH4]+": "[M+H3N+H]+",
    "[M+H-H2O]+": "[M-H2O+H]+",
    "[M+H-2H2O]+": "[M-H4O2+H]+",
    "[M-H-H2O]-": "[M-H2O-H]-",
}

# 有效仪器类型
VALID_INSTRUMENTS = {"HCD", "Q-TOF", "QTOF", "IT-FT/HCD", "HCD/FT", "FT-ICR"}
INSTRUMENT_TO_INDEX = {"HCD": 0, "QTOF": 1}

# 常见中性丢失
COMMON_NEUTRAL_LOSSES = {
    "H2O": 18.010565,
    "CO2": 43.989829,
    "NH3": 17.026549,
    "CO": 27.994915,
    "CH2O": 30.010565,
    "C2H4": 28.031300,
    "CH3OH": 32.026215,
    "HCOOH": 46.005479,
    "H2O_x2": 36.021129,  # 2*H2O
    "C2H2O": 42.010565,
    "C6H10O5": 162.052824,  # 糖基
}

# 化学式解析正则
FORMULA_PATTERN = re.compile(r"([A-Z][a-z]*)(\d*)")
COLLISION_ENERGY_PATTERN = re.compile(r"(\d+\.?\d*)")


# =============================================================================
# 元素与分子式处理
# =============================================================================

def extract_elements(formula: str) -> Set[str]:
    """从分子式中提取元素集合"""
    if not formula:
        return set()
    return {match[0] for match in FORMULA_PATTERN.findall(formula) if match[0]}


def formula_to_mass(formula: str) -> float:
    """从分子式计算精确质量"""
    mass = 0.0
    for element, count in FORMULA_PATTERN.findall(formula):
        if not element:
            continue
        count = int(count) if count else 1
        if element in ELEMENT_MASSES:
            mass += ELEMENT_MASSES[element] * count
    return mass


def normalize_adduct(adduct: str) -> str:
    """标准化加合物类型"""
    # 处理等价形式
    normalized = ADDUCT_ALIASES.get(adduct, adduct)
    # 处理电荷表示: [M]1+ -> [M]+
    if normalized and normalized[-2].isdigit():
        normalized = normalized[:-2] + normalized[-1]
    return normalized


def parse_collision_energy(ce_str: str) -> float:
    """解析碰撞能量字符串，返回eV值"""
    if not ce_str:
        return float('nan')
    
    matches = COLLISION_ENERGY_PATTERN.findall(ce_str)
    if not matches:
        return float('nan')
    
    # 优先取最后一个数值 (通常是eV)
    return float(matches[-1])


# =============================================================================
# 结构标准化
# =============================================================================

def canonical_mol_from_inchi(inchi: str) -> Optional[Chem.Mol]:
    """从InChI创建规范化分子对象，处理互变异构"""
    mol = Chem.MolFromInchi(inchi)
    if mol is None:
        return None
    
    try:
        if _RD_TAUTOMER_VERSION == 'v1':
            canonicalizer = TautomerCanonicalizer(transforms=_TAUTOMER_TRANSFORMS)
            mol = canonicalizer.canonicalize(mol)
        else:
            enumerator = TautomerEnumerator()
            mol = enumerator.Canonicalize(mol)
    except Exception:
        pass  # 保留原mol
    
    return mol


def standardize_structure(mol_block: str) -> Optional[Dict]:
    """
    结构标准化处理，保留立体信息
    
    返回:
        dict: 包含 smiles, inchi, inchikey, inchikey_2d, scaffold, exact_mass, formula
        None: 如果处理失败
    """
    # 1. 读取MolBlock，先不sanitize以保留立体信息
    try:
        mol = Chem.MolFromMolBlock(mol_block, sanitize=False, removeHs=False)
    except Exception:
        return None
    
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    
    # 2. 手动sanitize
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        return None
    
    # 3. 生成带立体信息的SMILES
    try:
        isomeric_smiles = Chem.MolToSmiles(mol, isomericSmiles=True)
        # 通过SMILES重建mol确保一致性
        mol = Chem.MolFromSmiles(isomeric_smiles)
        if mol is None:
            return None
    except Exception:
        return None
    
    # 4. InChI往返验证
    try:
        inchi = Chem.MolToInchi(mol)
        if inchi is None:
            return None
        
        # 规范化mol
        mol_canonical = canonical_mol_from_inchi(inchi)
        if mol_canonical is None:
            mol_canonical = mol  # 回退
        
        # 重新生成SMILES (使用规范化后的mol)
        isomeric_smiles = Chem.MolToSmiles(mol_canonical, isomericSmiles=True)
        
        inchikey = Chem.MolToInchiKey(mol_canonical)
        if inchikey is None:
            return None
        inchikey_2d = inchikey.split("-")[0]  # 骨架层 (前14位)
        
    except Exception:
        return None
    
    # 5. 计算分子式和精确质量
    try:
        formula = CalcMolFormula(mol_canonical)
        # 移除电荷标记
        formula = re.sub(r"[\+\-].*$", "", formula)
        exact_mass = ExactMolWt(mol_canonical)
    except Exception:
        formula = ""
        exact_mass = 0.0
    
    # 6. 提取Murcko Scaffold
    try:
        scaffold = MurckoScaffold.GetScaffoldForMol(mol_canonical)
        scaffold_smiles = Chem.MolToSmiles(scaffold) if scaffold and scaffold.GetNumAtoms() > 0 else ""
    except Exception:
        scaffold_smiles = ""
    
    return {
        "smiles": isomeric_smiles,
        "inchi": inchi,
        "inchikey": inchikey,
        "inchikey_2d": inchikey_2d,
        "scaffold": scaffold_smiles,
        "exact_mass": float(exact_mass),
        "formula": formula,
    }


# =============================================================================
# 谱图处理
# =============================================================================

def process_spectrum(
    peaks: List[List[float]],
    precursor_mz: float,
    intensity_threshold: float = 0.001,  # 0.1% of base peak
    min_peaks: int = 2,
    max_peaks: Optional[int] = None,
) -> Optional[Dict]:
    """
    谱图清洗和物理特征计算
    
    参数:
        peaks: [[mz, intensity], ...] 峰列表
        precursor_mz: 前体离子m/z
        intensity_threshold: 相对强度阈值 (默认0.1%)
        min_peaks: 最少峰数
        max_peaks: 最多峰数 (None表示不限制)
    
    返回:
        dict: 包含所有特征的字典
        None: 如果处理失败
    """
    if not peaks or len(peaks) < min_peaks:
        return None
    
    peaks = np.array(peaks, dtype=np.float64)
    if peaks.shape[1] < 2:
        return None
    
    mzs = peaks[:, 0]
    intensities = peaks[:, 1]
    
    # 1. 强度归一化 (相对于base peak)
    max_intensity = intensities.max()
    if max_intensity <= 0:
        return None
    rel_intensities = intensities / max_intensity
    
    # 2. 强度阈值过滤 (去除噪音峰)
    mask = rel_intensities >= intensity_threshold
    mzs = mzs[mask]
    rel_intensities = rel_intensities[mask]
    
    if len(mzs) < min_peaks:
        return None
    
    # 3. 移除超过precursor_mz的峰 (保留1Da容差以包含precursor)
    valid_mask = mzs <= (precursor_mz + 1.0)
    mzs = mzs[valid_mask]
    rel_intensities = rel_intensities[valid_mask]
    
    if len(mzs) < min_peaks:
        return None
    
    # 4. 按m/z排序
    sort_idx = np.argsort(mzs)
    mzs = mzs[sort_idx]
    rel_intensities = rel_intensities[sort_idx]
    
    # 5. 峰数限制 (保留最强的max_peaks个峰)
    if max_peaks is not None and len(mzs) > max_peaks:
        top_idx = np.argsort(rel_intensities)[-max_peaks:]
        top_idx = np.sort(top_idx)  # 保持m/z顺序
        mzs = mzs[top_idx]
        rel_intensities = rel_intensities[top_idx]
    
    # 6. 计算物理特征
    n_peaks = len(mzs)
    
    # 6.1 中性丢失
    neutral_losses = precursor_mz - mzs
    
    # 6.2 相对质量 (归一化到[0,1])
    relative_mzs = mzs / precursor_mz
    
    # 6.3 强度排名 (1 = 最强)
    ranks = (np.argsort(np.argsort(-rel_intensities)) + 1).astype(np.int32)
    
    # 6.4 Log强度变换
    log_intensities = np.log10(rel_intensities * 1000 + 1)
    
    # 6.5 Sqrt强度变换
    sqrt_intensities = np.sqrt(rel_intensities)
    
    return {
        "mzs": mzs.astype(np.float32),
        "intensities": rel_intensities.astype(np.float32),
        "neutral_losses": neutral_losses.astype(np.float32),
        "relative_mzs": relative_mzs.astype(np.float32),
        "ranks": ranks,
        "log_intensities": log_intensities.astype(np.float32),
        "sqrt_intensities": sqrt_intensities.astype(np.float32),
        "n_peaks": n_peaks,
    }


# =============================================================================
# 样本筛选
# =============================================================================

def sample_filter(
    entry: Dict,
    min_mass: float = 50.0,
    max_mass: float = 1500.0,
    min_peaks: int = 3,
) -> bool:
    """
    样本筛选条件
    
    返回:
        True: 保留样本
        False: 剔除样本
    """
    # 1. 仪器类型检查
    instrument = entry.get("INSTRUMENT TYPE", "").upper()
    # 标准化仪器类型名称
    instrument_valid = False
    for valid_inst in VALID_INSTRUMENTS:
        if valid_inst.upper() in instrument:
            instrument_valid = True
            break
    if not instrument_valid:
        return False
    
    # 2. 加合物类型检查
    adduct = entry.get("PRECURSOR TYPE", "")
    adduct = normalize_adduct(adduct)
    if adduct not in ADDUCT_MASS_MAP:
        return False
    
    # 3. 元素过滤
    formula = entry.get("FORMULA", "")
    formula_elements = extract_elements(formula)
    if not formula_elements:
        return False
    if not formula_elements.issubset(VALID_ELEMENTS):
        return False
    
    # 4. 质量范围
    try:
        mass = float(entry.get("EXACT MASS", 0))
    except (ValueError, TypeError):
        return False
    if mass < min_mass or mass > max_mass:
        return False
    
    # 5. 峰数量检查
    peaks = entry.get("Peaks", [])
    if len(peaks) < min_peaks:
        return False
    
    return True


def normalize_instrument(instrument_str: str) -> str:
    """标准化仪器类型为 HCD 或 QTOF"""
    instrument_upper = instrument_str.upper()
    if "HCD" in instrument_upper or "ORBITRAP" in instrument_upper:
        return "HCD"
    elif "QTOF" in instrument_upper or "Q-TOF" in instrument_upper:
        return "QTOF"
    else:
        return "HCD"  # 默认


# =============================================================================
# Collate函数 (PyTorch DataLoader使用)
# =============================================================================

def collate_spectra(batch: List[Dict]) -> Dict:
    """
    批处理函数，将变长谱图整理为统一格式
    
    用于PyTorch DataLoader的collate_fn
    """
    import torch
    
    batch_size = len(batch)
    max_peaks = max(sample["n_peaks"] for sample in batch)
    
    # 初始化张量
    mzs = torch.zeros(batch_size, max_peaks, dtype=torch.float32)
    intensities = torch.zeros(batch_size, max_peaks, dtype=torch.float32)
    neutral_losses = torch.zeros(batch_size, max_peaks, dtype=torch.float32)
    relative_mzs = torch.zeros(batch_size, max_peaks, dtype=torch.float32)
    ranks = torch.zeros(batch_size, max_peaks, dtype=torch.int32)
    log_intensities = torch.zeros(batch_size, max_peaks, dtype=torch.float32)
    sqrt_intensities = torch.zeros(batch_size, max_peaks, dtype=torch.float32)
    
    # 掩码 (True表示有效峰位置)
    masks = torch.zeros(batch_size, max_peaks, dtype=torch.bool)
    
    # 标量特征
    precursor_mzs = torch.zeros(batch_size, dtype=torch.float32)
    collision_energies = torch.zeros(batch_size, dtype=torch.float32)
    adduct_types = torch.zeros(batch_size, dtype=torch.int64)
    instruments = torch.zeros(batch_size, dtype=torch.int64)
    
    for i, sample in enumerate(batch):
        n = sample["n_peaks"]
        mzs[i, :n] = torch.from_numpy(sample["mzs"])
        intensities[i, :n] = torch.from_numpy(sample["intensities"])
        neutral_losses[i, :n] = torch.from_numpy(sample["neutral_losses"])
        relative_mzs[i, :n] = torch.from_numpy(sample["relative_mzs"])
        ranks[i, :n] = torch.from_numpy(sample["ranks"])
        log_intensities[i, :n] = torch.from_numpy(sample["log_intensities"])
        sqrt_intensities[i, :n] = torch.from_numpy(sample["sqrt_intensities"])
        masks[i, :n] = True
        
        precursor_mzs[i] = sample["precursor_mz"]
        collision_energies[i] = sample["collision_energy"]
        adduct_types[i] = sample["adduct_type"]
        instruments[i] = sample["instrument"]
    
    return {
        "mzs": mzs,
        "intensities": intensities,
        "neutral_losses": neutral_losses,
        "relative_mzs": relative_mzs,
        "ranks": ranks,
        "log_intensities": log_intensities,
        "sqrt_intensities": sqrt_intensities,
        "masks": masks,
        "precursor_mzs": precursor_mzs,
        "collision_energies": collision_energies,
        "adduct_types": adduct_types,
        "instruments": instruments,
        "smiles": [sample["smiles"] for sample in batch],
        "spec_ids": [sample["spec_id"] for sample in batch],
    }
