"""
rag_utils.py - 第五章实验公共工具模块

功能:
    1. Tanimoto 相似度计算 (RDKit Morgan 指纹)
    2. Murcko Scaffold 提取
    3. PubChem 离线索引加载与查找
    4. FAISS 索引 + 元数据加载
    5. m/z 预过滤
    6. 统一评估接口

被 run_exp_a.py (E1), run_rag_e2.py (E2), run_rag_e3.py (E3) 共同依赖。
"""

import os
import sys
import json
import bisect
import pickle
import logging
from typing import Dict, List, Tuple, Optional
from collections import Counter, defaultdict

import numpy as np

try:
    import faiss
except ImportError:
    print("FAISS 未安装。请运行: pip install faiss-cpu (或 faiss-gpu)")
    sys.exit(1)

# RDKit (可选, 用于 Tanimoto 和 Scaffold)
try:
    from rdkit import Chem
    from rdkit.Chem import AllChem, DataStructs
    from rdkit.Chem.Scaffolds import MurckoScaffold
    HAS_RDKIT = True
except ImportError:
    HAS_RDKIT = False
    logging.warning("RDKit 未安装, Tanimoto/Scaffold 分析不可用")


# =============================================================================
# 1. Tanimoto 相似度
# =============================================================================

def compute_tanimoto(smiles_a: str, smiles_b: str,
                     radius: int = 2, nbits: int = 2048) -> float:
    """
    计算两个分子的 Tanimoto 相似度 (Morgan 指纹)。
    返回 [0, 1], 失败返回 0.0。
    """
    if not HAS_RDKIT:
        return 0.0
    try:
        mol_a = Chem.MolFromSmiles(smiles_a)
        mol_b = Chem.MolFromSmiles(smiles_b)
        if mol_a is None or mol_b is None:
            return 0.0
        fp_a = AllChem.GetMorganFingerprintAsBitVect(mol_a, radius, nBits=nbits)
        fp_b = AllChem.GetMorganFingerprintAsBitVect(mol_b, radius, nBits=nbits)
        return DataStructs.TanimotoSimilarity(fp_a, fp_b)
    except Exception:
        return 0.0


def batch_tanimoto(query_smiles: str, candidate_smiles_list: List[str],
                   radius: int = 2, nbits: int = 2048) -> List[float]:
    """批量计算 query 与多个 candidate 之间的 Tanimoto."""
    if not HAS_RDKIT:
        return [0.0] * len(candidate_smiles_list)
    try:
        mol_q = Chem.MolFromSmiles(query_smiles)
        if mol_q is None:
            return [0.0] * len(candidate_smiles_list)
        fp_q = AllChem.GetMorganFingerprintAsBitVect(mol_q, radius, nBits=nbits)
    except Exception:
        return [0.0] * len(candidate_smiles_list)

    results = []
    for smi in candidate_smiles_list:
        try:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                results.append(0.0)
                continue
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=nbits)
            results.append(DataStructs.TanimotoSimilarity(fp_q, fp))
        except Exception:
            results.append(0.0)
    return results


# =============================================================================
# 2. Murcko Scaffold
# =============================================================================

def get_murcko_scaffold(smiles: str) -> str:
    """提取 Murcko 骨架 SMILES. 失败返回空字符串."""
    if not HAS_RDKIT:
        return ""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return ""
        scaffold = MurckoScaffold.GetScaffoldForMol(mol)
        return Chem.MolToSmiles(scaffold)
    except Exception:
        return ""


def same_scaffold(smiles_a: str, smiles_b: str) -> bool:
    """判断两个分子是否具有相同的 Murcko 骨架."""
    sa = get_murcko_scaffold(smiles_a)
    sb = get_murcko_scaffold(smiles_b)
    return sa != "" and sa == sb


# =============================================================================
# 3. PubChem 离线索引
# =============================================================================

class PubChemIndex:
    """PubChem 离线查找索引 (由 build_pubchem_index.py 生成)"""

    def __init__(self, index_dir: str):
        self.index_dir = index_dir
        self._cid_to_inchikey = None
        self._inchikey14_to_cids = None
        self._cid_to_mass = None
        self._mass_cid_pairs = None
        self._cid_to_smiles = None

    def _load_pkl(self, filename):
        path = os.path.join(self.index_dir, filename)
        if not os.path.exists(path):
            logging.warning(f"PubChem index file not found: {path}")
            return None
        with open(path, "rb") as f:
            return pickle.load(f)

    @property
    def cid_to_inchikey(self):
        if self._cid_to_inchikey is None:
            self._cid_to_inchikey = self._load_pkl("cid_to_inchikey.pkl") or {}
        return self._cid_to_inchikey

    @property
    def inchikey14_to_cids(self):
        if self._inchikey14_to_cids is None:
            self._inchikey14_to_cids = self._load_pkl("inchikey14_to_cids.pkl") or {}
        return self._inchikey14_to_cids

    @property
    def cid_to_mass(self):
        if self._cid_to_mass is None:
            self._cid_to_mass = self._load_pkl("cid_to_mass.pkl") or {}
        return self._cid_to_mass

    @property
    def mass_cid_pairs(self):
        if self._mass_cid_pairs is None:
            self._mass_cid_pairs = self._load_pkl("mass_cid_pairs_sorted.pkl") or []
        return self._mass_cid_pairs

    @property
    def cid_to_smiles(self):
        if self._cid_to_smiles is None:
            self._cid_to_smiles = self._load_pkl("cid_to_smiles.pkl") or {}
        return self._cid_to_smiles

    def search_by_mass(self, target_mass: float, tolerance_da: float = 0.01) -> List[int]:
        """二分查找: 返回 [target - tol, target + tol] 范围内的所有 CID."""
        pairs = self.mass_cid_pairs
        if not pairs:
            return []
        masses = [p[0] for p in pairs]
        lo = bisect.bisect_left(masses, target_mass - tolerance_da)
        hi = bisect.bisect_right(masses, target_mass + tolerance_da)
        return [pairs[i][1] for i in range(lo, hi)]

    def search_by_mass_ppm(self, target_mass: float, ppm: float = 10.0) -> List[int]:
        """按 ppm 窗口查找."""
        tol = target_mass * ppm * 1e-6
        return self.search_by_mass(target_mass, tol)

    def is_known(self, inchikey: str) -> bool:
        """检查 InChIKey14 是否在 PubChem 中有记录."""
        ik14 = inchikey[:14] if len(inchikey) >= 14 else inchikey
        return ik14 in self.inchikey14_to_cids

    def get_formula_for_cid(self, cid: int) -> str:
        """获取 CID 对应的分子式."""
        info = self.cid_to_mass.get(cid, {})
        return info.get("formula", "")


# =============================================================================
# 4. FAISS 索引加载
# =============================================================================

def load_faiss_index(index_dir: str, config_name: str):
    """
    加载 FAISS 索引 + 元数据 + precursor_mz 数组。

    Args:
        index_dir: 索引目录 (build_multi_index.py 的输出)
        config_name: 配置名 (A/B/C/D/E)

    Returns:
        index: faiss.Index
        metadata: list[dict]
        mz_array: np.ndarray (float32)
    """
    idx_path = os.path.join(index_dir, f"{config_name}_index.faiss")
    meta_path = os.path.join(index_dir, f"{config_name}_meta.json")
    mz_path = os.path.join(index_dir, f"{config_name}_precursor_mz.npy")

    if not os.path.exists(idx_path):
        raise FileNotFoundError(f"FAISS index not found: {idx_path}")

    logging.info(f"Loading FAISS index: {idx_path}")
    index = faiss.read_index(idx_path)
    logging.info(f"  Vectors: {index.ntotal:,}")

    logging.info(f"Loading metadata: {meta_path}")
    with open(meta_path, "r") as f:
        metadata = json.load(f)

    mz_array = None
    if os.path.exists(mz_path):
        mz_array = np.load(mz_path).astype(np.float32)
        logging.info(f"  Precursor m/z array: {mz_array.shape}")

    return index, metadata, mz_array


def reconstruct_embeddings(index) -> np.ndarray:
    """
    从 FAISS 索引中重构所有嵌入向量。

    对 IVF 索引需要先调用 make_direct_map() 才能 reconstruct。
    使用 reconstruct_n() 批量重构比逐个重构快得多。

    Args:
        index: faiss.Index

    Returns:
        np.ndarray (N, D), float32
    """
    n = index.ntotal
    logging.info(f"Reconstructing {n:,} embeddings from FAISS index...")

    # 对 IVF 索引需要先建立 direct map
    if hasattr(index, 'make_direct_map'):
        try:
            index.make_direct_map()
            logging.info("  IVF direct map created")
        except Exception as e:
            logging.warning(f"  make_direct_map failed: {e}")

    try:
        embs = index.reconstruct_n(0, n)
        logging.info(f"  Reconstructed via reconstruct_n: {embs.shape}")
        return embs.astype(np.float32)
    except RuntimeError as e:
        logging.warning(f"  reconstruct_n failed: {e}, falling back to per-vector")

    # 逐个重构 fallback
    d = index.d
    embs = np.zeros((n, d), dtype=np.float32)
    for i in range(n):
        embs[i] = index.reconstruct(i)
    logging.info(f"  Reconstructed per-vector: {embs.shape}")
    return embs


# =============================================================================
# 5. m/z 预过滤
# =============================================================================

def mz_prefilter(query_mz: float, gallery_mzs: np.ndarray,
                 ppm: float = 10.0) -> np.ndarray:
    """
    返回 gallery 中与 query m/z 在 ±ppm 内的索引。

    Args:
        query_mz: 查询 precursor m/z
        gallery_mzs: gallery 的 precursor m/z 数组
        ppm: 容差 (ppm)

    Returns:
        np.ndarray: 匹配索引
    """
    tol = query_mz * ppm * 1e-6
    mask = np.abs(gallery_mzs - query_mz) <= tol
    return np.where(mask)[0]


def build_mz_candidate_map(
    query_mzs: np.ndarray,
    gallery_mzs: np.ndarray,
    ppm: float = 10.0,
) -> List[np.ndarray]:
    """
    批量 m/z 预过滤, 对每个 query 返回候选 gallery 索引。
    """
    sorted_order = np.argsort(gallery_mzs)
    sorted_mzs = gallery_mzs[sorted_order]

    candidates_list = []
    for q_mz in query_mzs:
        tol = q_mz * ppm * 1e-6
        lo = np.searchsorted(sorted_mzs, q_mz - tol, side='left')
        hi = np.searchsorted(sorted_mzs, q_mz + tol, side='right')
        candidates_list.append(sorted_order[lo:hi])

    return candidates_list


# =============================================================================
# 6. 统一评估接口
# =============================================================================

def evaluate_retrieval(
    query_ik14s: List[str],
    query_smiles: List[str],
    gallery_meta: List[dict],
    candidates_list: List[np.ndarray],
    scores_list: List[np.ndarray],
    top_k_list: List[int] = [1, 5, 10, 20],
    compute_tanimoto_flag: bool = True,
) -> Dict:
    """
    统一评估: Recall@K, MRR, Top-1 Tanimoto, Same-Formula Rate.

    Args:
        query_ik14s: 查询 InChIKey14 列表
        query_smiles: 查询 SMILES 列表
        gallery_meta: gallery 元数据列表 (需含 inchikey, smiles, formula)
        candidates_list: 每个 query 的候选索引数组
        scores_list: 每个 query 的候选分数数组
        top_k_list: K 值列表
        compute_tanimoto_flag: 是否计算 Top-1 Tanimoto

    Returns:
        Dict 包含各项指标
    """
    recalls = {k: 0 for k in top_k_list}
    reciprocal_ranks = []
    top1_tanimotos = []
    top1_source_tags = []
    n_total = len(query_ik14s)

    for q_idx in range(n_total):
        cands = candidates_list[q_idx]
        if len(cands) == 0:
            reciprocal_ranks.append(0.0)
            if compute_tanimoto_flag:
                top1_tanimotos.append(0.0)
            continue

        scores = scores_list[q_idx]
        ranked_order = np.argsort(-scores)
        ranked_cands = cands[ranked_order]

        q_ik14 = query_ik14s[q_idx]

        # Top-1 Tanimoto
        if compute_tanimoto_flag:
            top1_idx = ranked_cands[0]
            top1_smi = gallery_meta[top1_idx].get("smiles", "")
            q_smi = query_smiles[q_idx] if q_idx < len(query_smiles) else ""
            top1_tanimotos.append(compute_tanimoto(q_smi, top1_smi))

        # Top-1 source tag
        top1_idx = ranked_cands[0]
        top1_source_tags.append(gallery_meta[top1_idx].get("source_tag", "unknown"))

        # 查找匹配
        match_rank = None
        for rank_pos, g_idx in enumerate(ranked_cands):
            g_ik = gallery_meta[g_idx].get("inchikey", "")
            g_ik14 = g_ik[:14] if len(g_ik) >= 14 else g_ik
            if g_ik14 == q_ik14:
                match_rank = rank_pos + 1
                break

        if match_rank is not None:
            reciprocal_ranks.append(1.0 / match_rank)
            for k in top_k_list:
                if match_rank <= k:
                    recalls[k] += 1
        else:
            reciprocal_ranks.append(0.0)

    metrics = {}
    for k in top_k_list:
        metrics[f"recall@{k}"] = recalls[k] / n_total if n_total > 0 else 0.0
    metrics["mrr"] = float(np.mean(reciprocal_ranks)) if reciprocal_ranks else 0.0
    if compute_tanimoto_flag and top1_tanimotos:
        metrics["top1_tanimoto_mean"] = float(np.mean(top1_tanimotos))
    metrics["n_total"] = n_total
    metrics["n_has_match"] = sum(1 for rr in reciprocal_ranks if rr > 0)
    metrics["coverage"] = metrics["n_has_match"] / n_total if n_total > 0 else 0.0

    # Top-1 来源分布
    source_counts = Counter(top1_source_tags)
    metrics["top1_source_distribution"] = dict(source_counts)

    return metrics


def evaluate_open_set(
    query_smiles: List[str],
    query_formulas: List[str],
    gallery_meta: List[dict],
    candidates_list: List[np.ndarray],
    scores_list: List[np.ndarray],
    top_k: int = 5,
) -> Dict:
    """
    开集评估: Tanimoto, Same-Formula Rate, Same-Scaffold Rate.
    (用于 E3.1, 不期望精确匹配)
    """
    top1_tanimotos = []
    topk_max_tanimotos = []
    same_formula_rates = []
    same_scaffold_rates = []

    for q_idx in range(len(query_smiles)):
        cands = candidates_list[q_idx]
        if len(cands) == 0:
            top1_tanimotos.append(0.0)
            topk_max_tanimotos.append(0.0)
            same_formula_rates.append(0.0)
            same_scaffold_rates.append(0.0)
            continue

        scores = scores_list[q_idx]
        ranked_order = np.argsort(-scores)
        ranked_cands = cands[ranked_order[:top_k]]

        q_smi = query_smiles[q_idx]
        q_formula = query_formulas[q_idx]

        # Tanimoto
        cand_smiles = [gallery_meta[idx].get("smiles", "") for idx in ranked_cands]
        tanimotos = batch_tanimoto(q_smi, cand_smiles)

        top1_tanimotos.append(tanimotos[0] if tanimotos else 0.0)
        topk_max_tanimotos.append(max(tanimotos) if tanimotos else 0.0)

        # Same-Formula
        cand_formulas = [gallery_meta[idx].get("formula", "") for idx in ranked_cands]
        n_same_formula = sum(1 for f in cand_formulas if f == q_formula and f != "")
        same_formula_rates.append(n_same_formula / len(ranked_cands))

        # Same-Scaffold
        n_same_scaffold = sum(1 for smi in cand_smiles if same_scaffold(q_smi, smi))
        same_scaffold_rates.append(n_same_scaffold / len(ranked_cands))

    return {
        "top1_tanimoto_mean": float(np.mean(top1_tanimotos)),
        "top1_tanimoto_median": float(np.median(top1_tanimotos)),
        f"top{top_k}_max_tanimoto_mean": float(np.mean(topk_max_tanimotos)),
        f"top{top_k}_max_tanimoto_median": float(np.median(topk_max_tanimotos)),
        f"same_formula_rate@{top_k}": float(np.mean(same_formula_rates)),
        f"same_scaffold_rate@{top_k}": float(np.mean(same_scaffold_rates)),
        "n_queries": len(query_smiles),
        # 详细分布 (用于画图)
        "_top1_tanimotos": top1_tanimotos,
        f"_top{top_k}_max_tanimotos": topk_max_tanimotos,
    }


# =============================================================================
# 7. 结果输出工具
# =============================================================================

def print_metrics_table(title: str, metrics: Dict):
    """格式化打印指标."""
    logging.info(f"\n{'=' * 60}")
    logging.info(f"  {title}")
    logging.info(f"{'=' * 60}")
    for key, val in metrics.items():
        if key.startswith("_"):
            continue  # 跳过内部数据
        if isinstance(val, float):
            logging.info(f"  {key}: {val:.4f}")
        elif isinstance(val, dict):
            logging.info(f"  {key}: {val}")
        else:
            logging.info(f"  {key}: {val}")


def save_results(results: Dict, output_dir: str, filename: str):
    """保存结果到 JSON (过滤掉不可序列化的列表)."""
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, filename)

    # 清理不可 JSON 序列化的字段
    clean = {}
    for k, v in results.items():
        if isinstance(v, dict):
            clean[k] = {
                kk: (vv if not isinstance(vv, np.ndarray) else vv.tolist())
                for kk, vv in v.items()
                if not (isinstance(vv, list) and len(vv) > 1000 and kk.startswith("_"))
            }
        elif isinstance(v, np.ndarray):
            clean[k] = v.tolist()
        elif isinstance(v, (np.float32, np.float64)):
            clean[k] = float(v)
        elif isinstance(v, (np.int32, np.int64)):
            clean[k] = int(v)
        else:
            clean[k] = v

    with open(path, "w") as f:
        json.dump(clean, f, indent=2, default=str)
    logging.info(f"Results saved: {path}")
