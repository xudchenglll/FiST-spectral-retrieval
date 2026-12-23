import fist_paths as _fp
"""
run_exp_a.py - Exp-A: 主实验 — PiST vs 基线方法的检索性能对比

评估协议:
    查询集: NIST20 test split
    参考库: NIST20 test split (自检索, 排除自身) 或 train split (跨集检索)
    匹配标准: InChIKey 前 14 位相同视为正确匹配
    预过滤: ±10 ppm 前驱体 m/z 预过滤

对比方法:
    1. PiST (本文) - 512 维稠密向量 + 余弦相似度
    2. Binned Cosine - 15,000 维稀疏向量 + 余弦相似度
    3. Modified Cosine - matchms 峰匹配算法
    4. Spec2Vec - Word2Vec 谱图嵌入 (matchms/spec2vec)
    5. MS2DeepScore - 预训练深度学习模型

指标:
    Recall@1 / @5 / @10 / @20, MRR, Top-1 Tanimoto Similarity

使用方法:
    # 评估所有方法 (自检索模式)
    python run_exp_a.py --checkpoint ${FIST_LEGACY_ROOT}/SpectralVec/spectral_encoder_v3/experiments/pist_v2/best.pt --hdf5 ${FIST_LEGACY_ROOT}/SpectralVec/spectral_encoder_v3/data/nist20_processed.hdf5 --labels ${FIST_LEGACY_ROOT}/SpectralVec/spectral_encoder_v3/data/labels_with_split.tsv --output-dir ${FIST_LEGACY_ROOT}/SpectralVec/spectral_encoder_v3/experiments/exp_a --methods pist,binned_cosine,modified_cosine,spec2vec,ms2deepscore

    # 跨集检索模式 (query=test, gallery=train)
    python run_exp_a.py \\
        --checkpoint ${FIST_LEGACY_ROOT}/SpectralVec/spectral_encoder_v3/experiments/pist_v2/best.pt \\
        --hdf5 ${FIST_LEGACY_ROOT}/SpectralVec/spectral_encoder_v3/data/nist20_processed.hdf5 \\
        --labels ${FIST_LEGACY_ROOT}/SpectralVec/spectral_encoder_v3/data/labels_with_split.tsv \\
        --output-dir ./experiments/exp_a_cross \\
        --query-split test --gallery-split train \\
        --methods pist,binned_cosine,spec2vec,ms2deepscore

    # 仅评估 MS2DeepScore (自检索)
    python run_exp_a.py --checkpoint ${FIST_LEGACY_ROOT}/SpectralVec/spectral_encoder_v3/experiments/pist_v2/best.pt --hdf5 ${FIST_LEGACY_ROOT}/SpectralVec/spectral_encoder_v3/data/nist20_processed.hdf5 --labels ${FIST_LEGACY_ROOT}/SpectralVec/spectral_encoder_v3/data/labels_with_split.tsv --output-dir ${FIST_LEGACY_ROOT}/SpectralVec/spectral_encoder_v3/experiments/exp_a_ms2deepscore --methods ms2deepscore
"""


import os
import sys
import argparse
import json
import time
import logging
import warnings
import gc
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import h5py
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

# 化学信息学
from rdkit import Chem
from rdkit.Chem import AllChem, DataStructs

# =============================================================================
# 兼容性检测: matchms (支持新旧版本 API)
# =============================================================================
HAS_MATCHMS = False
HAS_MODIFIED_COSINE = False
_MatchmsSpectrum = None
_ModifiedCosineClass = None


try:
    from matchms import Spectrum as _MatchmsSpectrum_imported
    _MatchmsSpectrum = _MatchmsSpectrum_imported
    HAS_MATCHMS = True

    try:
        from matchms.similarity import ModifiedCosineGreedy as _MC
        _ModifiedCosineClass = _MC
        HAS_MODIFIED_COSINE = True
    except ImportError:
        pass

    if not HAS_MODIFIED_COSINE:
        try:
            from matchms.similarity import ModifiedCosine as _MC
            _ModifiedCosineClass = _MC
            HAS_MODIFIED_COSINE = True
        except ImportError:
            pass

    if not HAS_MODIFIED_COSINE:
        try:
            from matchms.similarity import CosineGreedy as _MC
            _ModifiedCosineClass = _MC
            HAS_MODIFIED_COSINE = True
            print("[INFO] ModifiedCosine 不可用, 回���到 CosineGreedy")
        except ImportError:
            pass

    if HAS_MODIFIED_COSINE:
        print(f"[INFO] matchms 已加载, 相似度类: {_ModifiedCosineClass.__name__}")
    else:
        print("[WARNING] matchms 已安装但无法导入任何余弦相似度类")
except ImportError:
    print("[WARNING] matchms 未安装。运行: pip install matchms")

# =============================================================================
# 兼容性检测: Spec2Vec
# =============================================================================
HAS_SPEC2VEC = False
try:
    import gensim
    from spec2vec import SpectrumDocument
    from spec2vec.vector_operations import calc_vector
    HAS_SPEC2VEC = True
    print(f"[INFO] spec2vec 已加载 (gensim {gensim.__version__})")
except ImportError:
    print("[WARNING] spec2vec/gensim 未安装。运行: pip install spec2vec gensim")

# =============================================================================
# 兼容性检测: MS2DeepScore
#
# v0.3.1 是 Keras/TensorFlow 版本:
#   - load_model(filename) 接受 .hdf5 文件, 返回 SiameseModel (内含 keras model + SpectrumBinner)
#   - MS2DeepScore(model).calculate_vectors(spectra) 返回嵌入矩阵
#   - MS2DeepScore(model).pair(ref, query) 返回单个相似度分数
#
# v2.x 是 PyTorch 版本:
#   - load_model(filename) 接受 .pt 文件
#   - MS2DeepScore(model).get_embedding_array(spectra) 返回嵌入矩阵
# =============================================================================
HAS_MS2DEEPSCORE = False
_ms2ds_version = "unknown"
_ms2ds_api_style = None  # "keras_031" or "pytorch_2x"

try:
    
    # import tensorflow as tf
    # tf.config.set_visible_devices([], 'GPU')

    import ms2deepscore
    _ms2ds_version = getattr(ms2deepscore, '__version__', 'unknown')
    print(f"[INFO] ms2deepscore 版本: {_ms2ds_version}")

    from ms2deepscore import MS2DeepScore as _MS2DS
    from ms2deepscore.models import load_model as _ms2ds_load_model

    # 判断版本: 0.3.x 用 Keras, 2.x 用 PyTorch
    major_version = 0
    try:
        major_version = int(_ms2ds_version.split('.')[0])
    except (ValueError, IndexError):
        pass

    if major_version >= 2:
        _ms2ds_api_style = "pytorch_2x"
    else:
        _ms2ds_api_style = "keras_031"

    HAS_MS2DEEPSCORE = True
    print(f"[INFO] ms2deepscore API: {_ms2ds_api_style}")

except ImportError:
    print("[WARNING] ms2deepscore 未安装。运行: pip install ms2deepscore")

# 本地模块
from config import PiSTConfig, get_default_config, DataConfig, ModelConfig
from models import PiSTModel, create_model
from pist_dataset import PiSTDataset, pist_collate_fn


# =============================================================================
# 兼容性工具: torch.load
# =============================================================================

def safe_torch_load(path, map_location=None):
    """
    兼容 PyTorch 1.x 和 2.x 的 torch.load
    """
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


# =============================================================================
# 常量
# =============================================================================

TOP_K_LIST = [1, 5, 10, 20]
BINNED_MIN_MZ = 0.0
BINNED_MAX_MZ = 1500.0
BINNED_BIN_SIZE = 0.1
BINNED_NUM_BINS = int((BINNED_MAX_MZ - BINNED_MIN_MZ) / BINNED_BIN_SIZE)

DEFAULT_SPEC2VEC_MODEL = _fp.LEGACY_ROOT + '/SpectralVec/spectral_encoder_v3/spec2vec/spec2vec_AllPositive_ratio05_filtered_201101_iter_15.model'
# MS2DeepScore 0.3.1 需要 .hdf5 格式 (Keras 模型)
# DEFAULT_MS2DS_MODEL = "${FIST_LEGACY_ROOT}/SpectralVec/spectral_encoder_v3/ms2deepscore/ms2deepscore_model.hdf5"
DEFAULT_MS2DS_MODEL = _fp.LEGACY_ROOT + '/SpectralVec/spectral_encoder_v3/ms2deepscore/ms2deepscore_model.pt'

# =============================================================================
# 1. 数据加载工具
# =============================================================================

class SpectraLibrary:
    """从 HDF5 文件加载谱图数据, 统一为各方法提供数据接口"""

    def __init__(
        self,
        hdf5_path: str,
        labels_path: str,
        split: str,
        max_peaks: int = 60,
    ):
        self.hdf5_path = hdf5_path
        self.labels_path = labels_path
        self.split = split
        self.max_peaks = max_peaks

        logging.info(f"加载 {split} 集谱图数据...")

        h5 = h5py.File(hdf5_path, 'r')
        meta = h5["metadata"]

        spec_ids = [s.decode() if isinstance(s, bytes) else s for s in meta["spec_ids"][:]]
        inchikeys = [s.decode() if isinstance(s, bytes) else s for s in meta["inchikeys"][:]]
        smiles_list = [s.decode() if isinstance(s, bytes) else s for s in meta["smiles"][:]]
        formulas = [s.decode() if isinstance(s, bytes) else s for s in meta["formulas"][:]]
        precursor_mzs = meta["precursor_mzs"][:]
        collision_energies = meta["collision_energies"][:]

        labels_df = pd.read_csv(labels_path, sep="\t")
        if "split" in labels_df.columns and split is not None:
            valid_ids = set(labels_df[labels_df["split"] == split]["spec_id"].tolist())
            indices = [i for i, sid in enumerate(spec_ids) if sid in valid_ids]
        else:
            indices = list(range(len(spec_ids)))

        self.indices = indices
        self.n_spectra = len(indices)

        self.spec_ids = [spec_ids[i] for i in indices]
        self.inchikeys_full = [inchikeys[i] for i in indices]
        self.inchikeys_14 = [ik[:14] for ik in self.inchikeys_full]
        self.smiles_list = [smiles_list[i] for i in indices]
        self.formulas = [formulas[i] for i in indices]
        self.precursor_mzs = precursor_mzs[indices].astype(np.float64)
        self.collision_energies = collision_energies[indices].astype(np.float32)

        self._h5 = h5
        self._peaks_loaded = False
        self._mzs_list = None
        self._intensities_list = None

        logging.info(f"  {split} 集: {self.n_spectra} 条谱图, "
                     f"{len(set(self.inchikeys_14))} 个化合物 (InChIKey14)")

    def load_raw_peaks(self):
        if self._peaks_loaded:
            return
        logging.info(f"  加载原始峰数据 ({self.n_spectra} 条)...")
        samples_grp = self._h5["samples"]
        self._mzs_list = []
        self._intensities_list = []
        for real_idx in tqdm(self.indices, desc="Loading peaks", leave=False):
            grp = samples_grp[f"sample_{real_idx}"]
            mzs = grp["mzs"][:]
            ints = grp["intensities"][:]
            if len(mzs) > self.max_peaks:
                top_idx = np.argsort(ints)[-self.max_peaks:]
                top_idx = np.sort(top_idx)
                mzs = mzs[top_idx]
                ints = ints[top_idx]
            self._mzs_list.append(mzs.astype(np.float64))
            self._intensities_list.append(ints.astype(np.float64))
        self._peaks_loaded = True

    @property
    def mzs_list(self):
        self.load_raw_peaks()
        return self._mzs_list

    @property
    def intensities_list(self):
        self.load_raw_peaks()
        return self._intensities_list

    def to_matchms_spectra(self) -> List:
        if not HAS_MATCHMS:
            raise ImportError("matchms 未安装")
        self.load_raw_peaks()
        spectra = []
        for i in range(self.n_spectra):
            mz = self._mzs_list[i].copy()
            ints = self._intensities_list[i].copy()
            if len(mz) == 0:
                mz = np.array([0.0], dtype=np.float64)
                ints = np.array([0.0], dtype=np.float64)

            max_int = ints.max() if len(ints) > 0 and ints.max() > 0 else 1.0
            ints_normalized = ints / max_int

            spec = _MatchmsSpectrum(
                mz=mz,
                intensities=ints_normalized,
                metadata={
                    "precursor_mz": float(self.precursor_mzs[i]),
                    "inchikey": self.inchikeys_full[i],
                    "smiles": self.smiles_list[i],
                    "ionmode": "positive",
                }
            )
            spectra.append(spec)
        return spectra

    def close(self):
        try:
            self._h5.close()
        except Exception:
            pass


# =============================================================================
# 2. m/z 预过滤
# =============================================================================

def build_mz_candidate_map(
    query_mzs: np.ndarray,
    gallery_mzs: np.ndarray,
    tolerance_ppm: float = 10.0,
    self_retrieval: bool = False,
) -> List[np.ndarray]:
    sorted_order = np.argsort(gallery_mzs)
    sorted_mzs = gallery_mzs[sorted_order]

    candidates_list = []
    for q_idx, q_mz in enumerate(query_mzs):
        tol = q_mz * tolerance_ppm * 1e-6
        lo = np.searchsorted(sorted_mzs, q_mz - tol, side='left')
        hi = np.searchsorted(sorted_mzs, q_mz + tol, side='right')
        cand_indices = sorted_order[lo:hi]

        if self_retrieval:
            cand_indices = cand_indices[cand_indices != q_idx]

        candidates_list.append(cand_indices)

    return candidates_list


# =============================================================================
# 3. 指标计算
# =============================================================================

def compute_tanimoto(smiles_a: str, smiles_b: str, radius: int = 2, nbits: int = 2048) -> float:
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


def evaluate_rankings(
    query_iks: List[str],
    gallery_iks: List[str],
    query_smiles: List[str],
    gallery_smiles: List[str],
    candidates_list: List[np.ndarray],
    scores_list: List[np.ndarray],
    top_k: List[int] = TOP_K_LIST,
) -> Dict:
    recalls = {k: 0 for k in top_k}
    reciprocal_ranks = []
    top1_tanimotos = []
    n_valid = 0
    n_has_match = 0

    for q_idx in range(len(query_iks)):
        cands = candidates_list[q_idx]
        if len(cands) == 0:
            reciprocal_ranks.append(0.0)
            top1_tanimotos.append(0.0)
            continue

        n_valid += 1
        q_ik = query_iks[q_idx]
        q_smi = query_smiles[q_idx]

        scores = scores_list[q_idx]
        ranked_order = np.argsort(-scores)
        ranked_cands = cands[ranked_order]

        top1_idx = ranked_cands[0]
        top1_tanimoto = compute_tanimoto(q_smi, gallery_smiles[top1_idx])
        top1_tanimotos.append(top1_tanimoto)

        match_rank = None
        for rank, g_idx in enumerate(ranked_cands):
            if gallery_iks[g_idx] == q_ik:
                match_rank = rank + 1
                break

        if match_rank is not None:
            n_has_match += 1
            reciprocal_ranks.append(1.0 / match_rank)
            for k in top_k:
                if match_rank <= k:
                    recalls[k] += 1
        else:
            reciprocal_ranks.append(0.0)

    n_total = len(query_iks)
    metrics = {}
    for k in top_k:
        metrics[f"recall@{k}"] = recalls[k] / n_total if n_total > 0 else 0.0
    metrics["mrr"] = float(np.mean(reciprocal_ranks)) if reciprocal_ranks else 0.0
    metrics["top1_tanimoto"] = float(np.mean(top1_tanimotos)) if top1_tanimotos else 0.0
    metrics["n_total"] = n_total
    metrics["n_valid_queries"] = n_valid
    metrics["n_has_match"] = n_has_match
    metrics["coverage"] = n_has_match / n_total if n_total > 0 else 0.0

    return metrics


# =============================================================================
# 4. PiST 方法
# =============================================================================

class PiSTBaseline:
    """PiST (本文方法) - 从训练好的模型提取嵌入"""

    def __init__(self, checkpoint_path: str, config: PiSTConfig, device: torch.device):
        self.device = device
        self.config = config

        logging.info(f"加载 PiST 模型: {checkpoint_path}")
        # 关键修复: 先加载到 CPU, 再移动到 GPU, 避免直接在 GPU 上反序列化导致 OOM
        checkpoint = safe_torch_load(checkpoint_path, map_location='cpu')

        if "config" in checkpoint:
            config.model.embed_dim = checkpoint["config"].get("model_embed_dim", config.model.embed_dim)
            config.model.num_layers = checkpoint["config"].get("model_num_layers", config.model.num_layers)

        self.model = create_model(config.model)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model = self.model.to(device)
        self.model.eval()

        # 释放 checkpoint 内存
        del checkpoint
        gc.collect()
        if device.type == 'cuda':
            torch.cuda.empty_cache()

        logging.info(f"  PiST 模型已加载并移至 {device}")

    @torch.no_grad()
    def encode(self, lib: SpectraLibrary, batch_size: int = 256, num_workers: int = 4) -> np.ndarray:
        data_config = DataConfig()
        data_config.max_peaks = lib.max_peaks

        dataset = PiSTDataset(
            hdf5_path=lib.hdf5_path,
            labels_path=lib.labels_path,
            split=lib.split,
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
            pin_memory=True,
        )

        all_embeddings = []
        for batch in tqdm(dataloader, desc="PiST encoding"):
            batch_device = {
                k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                for k, v in batch.items()
            }
            embedding = self.model.encode(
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

        dataset.close()
        embeddings = np.concatenate(all_embeddings, axis=0)
        logging.info(f"  PiST 嵌入: {embeddings.shape}")
        return embeddings


# =============================================================================
# 5. Binned Cosine 方法
# =============================================================================

class BinnedCosineBaseline:
    def __init__(
        self,
        min_mz: float = BINNED_MIN_MZ,
        max_mz: float = BINNED_MAX_MZ,
        bin_size: float = BINNED_BIN_SIZE,
    ):
        self.min_mz = min_mz
        self.max_mz = max_mz
        self.bin_size = bin_size
        self.n_bins = int((max_mz - min_mz) / bin_size)

    def encode(self, lib: SpectraLibrary) -> np.ndarray:
        vectors = np.zeros((lib.n_spectra, self.n_bins), dtype=np.float32)

        for i in tqdm(range(lib.n_spectra), desc="Binned encoding"):
            mzs = lib.mzs_list[i]
            ints = lib.intensities_list[i]
            for mz, intensity in zip(mzs, ints):
                if self.min_mz <= mz < self.max_mz:
                    bin_idx = int((mz - self.min_mz) / self.bin_size)
                    vectors[i, bin_idx] = max(vectors[i, bin_idx], intensity)

        logging.info(f"  Binned 向量: {vectors.shape}, 稀疏度: {(vectors == 0).mean():.2%}")
        return vectors


# =============================================================================
# 6. Modified Cosine 方法
# =============================================================================

class ModifiedCosineBaseline:
    def __init__(self, tolerance: float = 0.1):
        if not HAS_MODIFIED_COSINE:
            raise ImportError("matchms 的余弦相似度模块不可用")
        self.similarity_func = _ModifiedCosineClass(tolerance=tolerance)
        logging.info(f"  ModifiedCosine: 使用 {_ModifiedCosineClass.__name__}")

    @staticmethod
    def _extract_score(result) -> float:
        if result is None:
            return 0.0
        if isinstance(result, tuple):
            return float(result[0])
        if hasattr(result, 'dtype') and hasattr(result.dtype, 'names') and result.dtype.names:
            if 'score' in result.dtype.names:
                return float(result['score'])
        try:
            val = float(result)
            if np.isnan(val):
                return 0.0
            return val
        except (TypeError, ValueError):
            return 0.0

    def compute_scores(
        self,
        query_spectra: List,
        gallery_spectra: List,
        candidates_list: List[np.ndarray],
    ) -> List[np.ndarray]:
        scores_list = []
        n_errors = 0
        for q_idx in tqdm(range(len(query_spectra)), desc="Modified Cosine scoring"):
            cands = candidates_list[q_idx]
            if len(cands) == 0:
                scores_list.append(np.array([], dtype=np.float64))
                continue

            q_spec = query_spectra[q_idx]
            scores = np.zeros(len(cands), dtype=np.float64)
            for j, g_idx in enumerate(cands):
                g_spec = gallery_spectra[g_idx]
                try:
                    result = self.similarity_func.pair(q_spec, g_spec)
                    scores[j] = self._extract_score(result)
                except Exception:
                    scores[j] = 0.0
                    n_errors += 1

            scores_list.append(scores)

        if n_errors > 0:
            logging.warning(f"  ModifiedCosine: {n_errors} 对计算失败")

        return scores_list


# =============================================================================
# 7. Spec2Vec 方法
# =============================================================================

class Spec2VecBaseline:
    def __init__(
        self,
        model_path: str,
        intensity_weighting_power: float = 0.5,
        allowed_missing_percentage: float = 10.0,
    ):
        if not HAS_SPEC2VEC:
            raise ImportError("spec2vec/gensim 未安装")

        logging.info(f"加载 Spec2Vec 模型: {model_path}")

        wv_vectors_path = model_path + ".wv.vectors.npy"
        if not os.path.exists(wv_vectors_path):
            raise FileNotFoundError(
                f"Spec2Vec 模型的词向量文件不存在: {wv_vectors_path}\n"
                f"gensim Word2Vec.load() 需要 .model + .model.wv.vectors.npy 等文件"
            )

        self.model = gensim.models.Word2Vec.load(model_path)
        self.intensity_weighting_power = intensity_weighting_power
        self.allowed_missing_percentage = allowed_missing_percentage

        import re
        example_word = next(iter(self.model.wv.key_to_index))
        word_regex = r"[a-z]{4}@[0-9]{1,5}."
        self.n_decimals = len(re.split(word_regex, example_word)[-1])
        self.vector_size = self.model.wv.vector_size

        logging.info(f"  Spec2Vec: vector_size={self.vector_size}, "
                     f"n_decimals={self.n_decimals}, "
                     f"vocab_size={len(self.model.wv)}")

    def encode(self, lib: SpectraLibrary) -> np.ndarray:
        spectra = lib.to_matchms_spectra()
        embeddings = np.zeros((lib.n_spectra, self.vector_size), dtype=np.float32)

        n_failed = 0
        for i in tqdm(range(lib.n_spectra), desc="Spec2Vec encoding"):
            spec = spectra[i]
            try:
                doc = SpectrumDocument(spec, n_decimals=self.n_decimals)
                vec = calc_vector(
                    self.model,
                    doc,
                    intensity_weighting_power=self.intensity_weighting_power,
                    allowed_missing_percentage=self.allowed_missing_percentage,
                )
                if vec is not None and np.any(vec != 0):
                    embeddings[i] = vec.astype(np.float32)
                else:
                    n_failed += 1
            except Exception as e:
                n_failed += 1
                if n_failed <= 3:
                    logging.warning(f"  Spec2Vec 编码失败 #{i}: {e}")

        if n_failed > 0:
            logging.warning(f"  Spec2Vec: {n_failed}/{lib.n_spectra} 编码失败 (返回零向量)")

        logging.info(f"  Spec2Vec 嵌入: {embeddings.shape}")
        return embeddings


# =============================================================================
# 8. MS2DeepScore 方法
#
# 关键: v0.3.1 是 Keras/TensorFlow 实现:
#   - load_model(filename.hdf5) 打开 hdf5, 读取 keras 模型 + SpectrumBinner
#   - MS2DeepScore(model) 构造函数访问 model.base (Keras Model 对象)
#   - calculate_vectors(spectra) 返回 [N, output_dim] 嵌入数组
#   - pair(ref, query) 返回单个余弦相似度 float
# =============================================================================

class MS2DeepScoreBaseline:
    """
    MS2DeepScore 基线 - 兼容 v0.3.x (Keras HDF5) 和 v2.x (PyTorch .pt)

    v0.3.1:
      - 模型文件: .hdf5 (Keras 格式, 内含 SpectrumBinner + keras model)
      - load_model(filename) → SiameseModel
      - MS2DeepScore(model).calculate_vectors(spectra) → [N, D] 嵌入
      - MS2DeepScore(model).pair(ref, query) → float 余弦相似度

    v2.x:
      - 模型文件: .pt (PyTorch 格式)
      - load_model(filename) → SiameseSpectralModel
      - MS2DeepScore(model).get_embedding_array(spectra) → [N, D] 嵌入
    """

    def __init__(self, model_path: str):
        if not HAS_MS2DEEPSCORE:
            raise ImportError("ms2deepscore 未安装或不兼容")

        logging.info(f"加载 MS2DeepScore 模型: {model_path} (版本: {_ms2ds_version}, API: {_ms2ds_api_style})")

        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"MS2DeepScore 模型文件不存在: {model_path}")

        if _ms2ds_api_style == "pytorch_2x":
            try:
                self.model = _ms2ds_load_model(model_path, allow_legacy=True)
            except TypeError:
                # 如果当前版本的 load_model 不支持 allow_legacy 参数, 回退到默认调用
                self.model = _ms2ds_load_model(model_path)
        else:
            self.model = _ms2ds_load_model(model_path)

        # self.model = _ms2ds_load_model(model_path)
        self.ms2ds = _MS2DS(self.model, progress_bar=True)
        self._api_style = _ms2ds_api_style

        # 获取嵌入维度
        if _ms2ds_api_style == "keras_031":
            self.embedding_dim = self.ms2ds.output_vector_dim
        else:
            self.embedding_dim = getattr(self.model, 'model_settings', None)
            if self.embedding_dim is not None:
                self.embedding_dim = self.embedding_dim.embedding_dim
            else:
                self.embedding_dim = "unknown"

        logging.info(f"  MS2DeepScore: embedding_dim={self.embedding_dim}")

    def encode(self, lib: SpectraLibrary) -> np.ndarray:
        """
        提取 MS2DeepScore 嵌入

        v0.3.1: calculate_vectors(spectra) — 内部自动 SpectrumBinner.transform + model.base.predict
        v2.x: get_embedding_array(spectra) — 内部自动 tensorize + model.encoder
        """
        spectra = lib.to_matchms_spectra()
        logging.info(f"  开始 MS2DeepScore 编码 ({lib.n_spectra} 条)...")

        if self._api_style == "keras_031":
            # v0.3.1: calculate_vectors 返回 [N, output_dim] ndarray
            embeddings = self.ms2ds.calculate_vectors(spectra)
        else:
            # v2.x: get_embedding_array
            embeddings = self.ms2ds.get_embedding_array(spectra)

        logging.info(f"  MS2DeepScore 嵌入: {embeddings.shape}")
        return embeddings.astype(np.float32)

    def compute_pairwise_scores(
        self,
        query_spectra: List,
        gallery_spectra: List,
        candidates_list: List[np.ndarray],
    ) -> List[np.ndarray]:
        """备用: 逐对计算 MS2DeepScore (当 embedding 提取失败时)"""
        scores_list = []
        for q_idx in tqdm(range(len(query_spectra)), desc="MS2DeepScore pairwise"):
            cands = candidates_list[q_idx]
            if len(cands) == 0:
                scores_list.append(np.array([], dtype=np.float64))
                continue

            q_spec = query_spectra[q_idx]
            scores = np.zeros(len(cands), dtype=np.float64)
            for j, g_idx in enumerate(cands):
                try:
                    result = self.ms2ds.pair(q_spec, gallery_spectra[g_idx])
                    scores[j] = float(result) if not np.isnan(float(result)) else 0.0
                except Exception:
                    scores[j] = 0.0

            scores_list.append(scores)

        return scores_list


# =============================================================================
# 9. 嵌入方法的统一检索接口
# =============================================================================

def embedding_based_retrieval(
    query_embeddings: np.ndarray,
    gallery_embeddings: np.ndarray,
    candidates_list: List[np.ndarray],
) -> List[np.ndarray]:
    q_norm = np.linalg.norm(query_embeddings, axis=1, keepdims=True)
    q_norm = np.maximum(q_norm, 1e-8)
    query_normalized = query_embeddings / q_norm

    g_norm = np.linalg.norm(gallery_embeddings, axis=1, keepdims=True)
    g_norm = np.maximum(g_norm, 1e-8)
    gallery_normalized = gallery_embeddings / g_norm

    scores_list = []
    for q_idx in range(len(query_embeddings)):
        cands = candidates_list[q_idx]
        if len(cands) == 0:
            scores_list.append(np.array([], dtype=np.float64))
            continue
        q_vec = query_normalized[q_idx]
        g_vecs = gallery_normalized[cands]
        scores = g_vecs @ q_vec
        scores_list.append(scores.astype(np.float64))

    return scores_list


# =============================================================================
# 10. 主评估流程
# =============================================================================

def run_single_method(
    method_name: str,
    query_lib: SpectraLibrary,
    gallery_lib: SpectraLibrary,
    candidates_list: List[np.ndarray],
    self_retrieval: bool,
    args: argparse.Namespace,
    device: torch.device,
) -> Optional[Dict]:
    logging.info(f"\n{'='*60}")
    logging.info(f"  方法: {method_name}")
    logging.info(f"{'='*60}")

    t_start = time.time()

    # ========== PiST ==========
    if method_name == "pist":
        config = get_default_config()
        config.data.max_peaks = args.max_peaks
        pist = PiSTBaseline(args.checkpoint, config, device)

        query_emb = pist.encode(query_lib, batch_size=args.batch_size, num_workers=args.num_workers)
        if self_retrieval:
            gallery_emb = query_emb
        else:
            gallery_emb = pist.encode(gallery_lib, batch_size=args.batch_size, num_workers=args.num_workers)

        scores_list = embedding_based_retrieval(query_emb, gallery_emb, candidates_list)

        # 释放 GPU 内存
        del pist
        gc.collect()
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    # ========== Binned Cosine ==========
    elif method_name == "binned_cosine":
        binned = BinnedCosineBaseline()
        query_vec = binned.encode(query_lib)
        if self_retrieval:
            gallery_vec = query_vec
        else:
            gallery_vec = binned.encode(gallery_lib)

        scores_list = embedding_based_retrieval(query_vec, gallery_vec, candidates_list)

    # ========== Modified Cosine ==========
    elif method_name == "modified_cosine":
        if not HAS_MODIFIED_COSINE:
            logging.error("matchms 余弦相似度模块不可用, 跳过 Modified Cosine")
            return None

        mod_cos = ModifiedCosineBaseline(tolerance=0.1)
        query_spectra = query_lib.to_matchms_spectra()
        if self_retrieval:
            gallery_spectra = query_spectra
        else:
            gallery_spectra = gallery_lib.to_matchms_spectra()

        scores_list = mod_cos.compute_scores(query_spectra, gallery_spectra, candidates_list)

    # ========== Spec2Vec ==========
    elif method_name == "spec2vec":
        if not HAS_SPEC2VEC:
            logging.error("spec2vec 未安装, 跳过")
            return None

        spec2vec_model_path = args.spec2vec_model or DEFAULT_SPEC2VEC_MODEL
        s2v = Spec2VecBaseline(
            model_path=spec2vec_model_path,
            intensity_weighting_power=0.5,
            allowed_missing_percentage=10.0,
        )

        query_emb = s2v.encode(query_lib)
        if self_retrieval:
            gallery_emb = query_emb
        else:
            gallery_emb = s2v.encode(gallery_lib)

        scores_list = embedding_based_retrieval(query_emb, gallery_emb, candidates_list)

    # ========== MS2DeepScore ==========
    elif method_name == "ms2deepscore":
        if not HAS_MS2DEEPSCORE:
            logging.error("ms2deepscore 不可用, 跳过")
            return None

        ms2ds_model_path = args.ms2ds_model or DEFAULT_MS2DS_MODEL

        # 检查文件格式
        if not os.path.isfile(ms2ds_model_path):
            logging.error(f"MS2DeepScore 模型文件不存在: {ms2ds_model_path}")
            if _ms2ds_api_style == "keras_031":
                logging.error(
                    "  ms2deepscore v0.3.1 需要 .hdf5 格式的 Keras 模型。\n"
                    "  请下载: https://zenodo.org/record/4699356\n"
                    "  或指定 --ms2ds-model /path/to/model.hdf5"
                )
            return None

        if _ms2ds_api_style == "keras_031" and ms2ds_model_path.endswith('.pt'):
            logging.error(
                f"  ms2deepscore v{_ms2ds_version} 是 Keras/TensorFlow 版本,\n"
                f"  需要 .hdf5 模型文件, 但提供的是 .pt (PyTorch 格式)。\n"
                f"  请下载 v0.3.x 兼容的 .hdf5 模型:\n"
                f"    https://zenodo.org/record/4699356\n"
                f"  或升级 ms2deepscore 到 v2.x: pip install --upgrade ms2deepscore"
            )
            return None

        ms2ds = MS2DeepScoreBaseline(model_path=ms2ds_model_path)

        try:
            query_emb = ms2ds.encode(query_lib)
            if self_retrieval:
                gallery_emb = query_emb
            else:
                gallery_emb = ms2ds.encode(gallery_lib)
            scores_list = embedding_based_retrieval(query_emb, gallery_emb, candidates_list)
        except Exception as e:
            logging.warning(f"  MS2DeepScore embedding 提取失败: {e}")
            logging.info("  回退到逐对计算模式")
            query_spectra = query_lib.to_matchms_spectra()
            if self_retrieval:
                gallery_spectra = query_spectra
            else:
                gallery_spectra = gallery_lib.to_matchms_spectra()
            scores_list = ms2ds.compute_pairwise_scores(
                query_spectra, gallery_spectra, candidates_list
            )

    else:
        logging.error(f"未知方法: {method_name}")
        return None

    t_encode = time.time()

    # 计算指标
    metrics = evaluate_rankings(
        query_iks=query_lib.inchikeys_14,
        gallery_iks=gallery_lib.inchikeys_14,
        query_smiles=query_lib.smiles_list,
        gallery_smiles=gallery_lib.smiles_list,
        candidates_list=candidates_list,
        scores_list=scores_list,
        top_k=TOP_K_LIST,
    )

    t_end = time.time()
    metrics["time_encode_sec"] = round(t_encode - t_start, 1)
    metrics["time_total_sec"] = round(t_end - t_start, 1)

    return metrics


# =============================================================================
# 11. 结果报告
# =============================================================================

def print_results_table(all_results: Dict[str, Dict], output_dir: Path):
    methods = list(all_results.keys())
    metric_keys = [f"recall@{k}" for k in TOP_K_LIST] + ["mrr", "top1_tanimoto"]

    header = f"{'Method':<20}"
    for mk in metric_keys:
        header += f" {mk:>12}"
    header += f" {'Time(s)':>10}"

    print("\n" + "=" * len(header))
    print("EXPERIMENT A - RETRIEVAL RESULTS")
    print("=" * len(header))
    print(header)
    print("-" * len(header))

    for method in methods:
        m = all_results[method]
        row = f"{method:<20}"
        for mk in metric_keys:
            val = m.get(mk, 0.0)
            row += f" {val:>12.4f}"
        row += f" {m.get('time_total_sec', 0):>10.1f}"
        print(row)

    print("=" * len(header))

    for method in methods:
        m = all_results[method]
        print(f"  {method}: "
              f"n_total={m.get('n_total', 0)}, "
              f"n_valid={m.get('n_valid_queries', 0)}, "
              f"coverage={m.get('coverage', 0):.4f}")

    # JSON
    json_path = output_dir / "exp_a_results.json"
    with open(json_path, 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    logging.info(f"结果已保存: {json_path}")

    # CSV
    csv_path = output_dir / "exp_a_results.csv"
    rows = []
    for method, m in all_results.items():
        row = {"method": method}
        row.update(m)
        rows.append(row)
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    logging.info(f"结果已保存: {csv_path}")

    # LaTeX
    latex_path = output_dir / "exp_a_table.tex"
    with open(latex_path, 'w') as f:
        n_cols = len(metric_keys)
        f.write("\\begin{table}[htbp]\n")
        f.write("\\centering\n")
        f.write("\\caption{Exp-A: Retrieval Performance Comparison}\n")
        f.write("\\label{tab:exp_a}\n")
        col_spec = "l" + "c" * n_cols
        f.write("\\begin{tabular}{%s}\n" % col_spec)
        f.write("\\toprule\n")
        header_items = ["Method"] + [mk.replace("@", "@").replace("_", "\\_") for mk in metric_keys]
        f.write(" & ".join(header_items) + " \\\\\n")
        f.write("\\midrule\n")
        for method in methods:
            m = all_results[method]
            display_name = {
                "pist": "\\textbf{PiST (Ours)}",
                "binned_cosine": "Binned Cosine",
                "modified_cosine": "Modified Cosine",
                "spec2vec": "Spec2Vec",
                "ms2deepscore": "MS2DeepScore",
            }.get(method, method)
            vals = [display_name]
            for mk in metric_keys:
                v = m.get(mk, 0.0)
                vals.append(f"{v:.4f}")
            f.write(" & ".join(vals) + " \\\\\n")
        f.write("\\bottomrule\n")
        f.write("\\end{tabular}\n")
        f.write("\\end{table}\n")
    logging.info(f"LaTeX 表格已保存: {latex_path}")


# =============================================================================
# 12. 主函数
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Exp-A: PiST vs Baselines Retrieval Evaluation")

    parser.add_argument("--hdf5", type=str, required=True)
    parser.add_argument("--labels", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default="./experiments/exp_a")

    parser.add_argument("--query-split", type=str, default="test")
    parser.add_argument("--gallery-split", type=str, default=None)
    parser.add_argument("--methods", type=str,
                        default="pist,binned_cosine,modified_cosine,spec2vec,ms2deepscore")
    parser.add_argument("--tolerance-ppm", type=float, default=10.0)
    parser.add_argument("--no-prefilter", action="store_true")

    parser.add_argument("--spec2vec-model", type=str, default=None)
    parser.add_argument("--ms2ds-model", type=str, default=None)

    parser.add_argument("--max-peaks", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="cuda")

    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(output_dir / "exp_a.log", mode='a'),
        ],
    )

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    logging.info(f"设备: {device}")
    logging.info(f"PyTorch 版本: {torch.__version__}")

    # 启动前清理 GPU
    if device.type == 'cuda':
        torch.cuda.empty_cache()
        gc.collect()

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    logging.info(f"评估方法: {methods}")

    logging.info(f"matchms: {'可用' if HAS_MATCHMS else '不可用'}")
    logging.info(f"ModifiedCosine: {'可用 (' + _ModifiedCosineClass.__name__ + ')' if HAS_MODIFIED_COSINE else '不可用'}")
    logging.info(f"spec2vec: {'可用' if HAS_SPEC2VEC else '不可用'}")
    logging.info(f"ms2deepscore: {'可用 (v' + _ms2ds_version + ', ' + str(_ms2ds_api_style) + ')' if HAS_MS2DEEPSCORE else '不可用'}")

    query_split = args.query_split
    gallery_split = args.gallery_split or query_split
    self_retrieval = (query_split == gallery_split)

    logging.info(f"查询集: {query_split}")
    logging.info(f"参考库: {gallery_split}")
    logging.info(f"模式: {'自检索 (排除自身)' if self_retrieval else '跨集检索'}")

    query_lib = SpectraLibrary(
        hdf5_path=args.hdf5,
        labels_path=args.labels,
        split=query_split,
        max_peaks=args.max_peaks,
    )

    if self_retrieval:
        gallery_lib = query_lib
    else:
        gallery_lib = SpectraLibrary(
            hdf5_path=args.hdf5,
            labels_path=args.labels,
            split=gallery_split,
            max_peaks=args.max_peaks,
        )

    if args.no_prefilter:
        logging.info("m/z 预过滤: 已禁用")
        if self_retrieval:
            candidates_list = [
                np.array([j for j in range(gallery_lib.n_spectra) if j != i])
                for i in range(query_lib.n_spectra)
            ]
        else:
            candidates_list = [
                np.arange(gallery_lib.n_spectra) for _ in range(query_lib.n_spectra)
            ]
    else:
        logging.info(f"m/z 预过滤: ±{args.tolerance_ppm} ppm")
        candidates_list = build_mz_candidate_map(
            query_mzs=query_lib.precursor_mzs,
            gallery_mzs=gallery_lib.precursor_mzs,
            tolerance_ppm=args.tolerance_ppm,
            self_retrieval=self_retrieval,
        )
        n_cands = [len(c) for c in candidates_list]
        logging.info(f"  候选数统计: mean={np.mean(n_cands):.1f}, "
                     f"median={np.median(n_cands):.1f}, "
                     f"min={np.min(n_cands)}, max={np.max(n_cands)}, "
                     f"zero_cands={sum(1 for c in n_cands if c == 0)}")

    exp_config = {
        "query_split": query_split,
        "gallery_split": gallery_split,
        "self_retrieval": self_retrieval,
        "n_queries": query_lib.n_spectra,
        "n_gallery": gallery_lib.n_spectra,
        "n_query_compounds": len(set(query_lib.inchikeys_14)),
        "n_gallery_compounds": len(set(gallery_lib.inchikeys_14)),
        "tolerance_ppm": args.tolerance_ppm if not args.no_prefilter else None,
        "max_peaks": args.max_peaks,
        "methods": methods,
        "pytorch_version": torch.__version__,
        "matchms_available": HAS_MATCHMS,
        "spec2vec_available": HAS_SPEC2VEC,
        "ms2deepscore_available": HAS_MS2DEEPSCORE,
        "ms2deepscore_version": _ms2ds_version,
        "ms2deepscore_api": _ms2ds_api_style,
    }
    with open(output_dir / "exp_config.json", 'w') as f:
        json.dump(exp_config, f, indent=2)

    all_results = {}
    for method in methods:
        try:
            result = run_single_method(
                method_name=method,
                query_lib=query_lib,
                gallery_lib=gallery_lib,
                candidates_list=candidates_list,
                self_retrieval=self_retrieval,
                args=args,
                device=device,
            )
            if result is not None:
                all_results[method] = result
                with open(output_dir / "exp_a_results_partial.json", 'w') as f:
                    json.dump(all_results, f, indent=2, default=str)
                logging.info(f"  => {method} 完成: R@1={result.get('recall@1',0):.4f}, "
                             f"MRR={result.get('mrr',0):.4f}")
        except Exception as e:
            logging.error(f"方法 {method} 失败: {e}")
            import traceback
            traceback.print_exc()

    if all_results:
        print_results_table(all_results, output_dir)
    else:
        logging.error("没有任何方法成功运行!")

    query_lib.close()
    if not self_retrieval:
        gallery_lib.close()

    logging.info("\nExp-A 评估完成!")


if __name__ == "__main__":
    main()