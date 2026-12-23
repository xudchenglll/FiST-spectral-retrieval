import fist_paths as _fp
"""
rag_retrieval.py - PiST-RAG 检索管线

功能:
    1. SpectralRAG: 端到端谱图检索系统 (PiST v2 Encoder + FAISS 索引)
    2. Baseline 方法: Binned Cosine, Modified Cosine, Spec2Vec
    3. 支持 Precursor m/z 预过滤 + 向量检索

Author: PiST-RAG
"""

import os
import sys
import pickle
import logging
import time
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union
from dataclasses import dataclass

import numpy as np
import h5py
import torch
from tqdm import tqdm

try:
    import faiss
except ImportError:
    print("请安装 faiss: pip install faiss-cpu")
    sys.exit(1)


# =============================================================================
# 配置
# =============================================================================

@dataclass
class RAGConfig:
    """RAG 检索系统配置"""
    # 索引文件路径
    index_dir: str = _fp.LEGACY_ROOT + '/SpectralVec/spectral_encoder_v3/rag'
    index_file: str = "unified_index.faiss"
    metadata_file: str = "metadata.pkl"
    mz_index_file: str = "precursor_mz_index.npy"
    embeddings_file: str = "embeddings.npy"
    
    # PiST v2 模型路径
    checkpoint: str = _fp.LEGACY_ROOT + '/SpectralVec/spectral_encoder_v3/experiments/pist_v2/best.pt'
    
    # 检索参数
    top_k: int = 20
    ppm_tolerance: float = 10.0      # precursor m/z 预过滤 (±ppm)
    use_mz_prefilter: bool = True
    
    # 设备
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp: bool = True
    max_peaks: int = 60


# =============================================================================
# 加合物常量 (与 config.py 保持一致)
# =============================================================================

ADDUCT_MAPPING = {
    "[M+H]+": 0, "[M-H]-": 1, "[M+Na]+": 2, "[M+K]+": 3,
    "[M-H2O+H]+": 4, "[M+NH4]+": 5, "[M+H3N+H]+": 5,
    "[M-H4O2+H]+": 6, "[M+H-2H2O]+": 6, "[M+Cl]-": 7,
    "[M-H2O-H]-": 8, "[M-H-H2O]-": 8, "[M-H-CO2]-": 9, "[M]+": 10,
}

INSTRUMENT_MAPPING = {"HCD": 0, "Orbitrap": 0, "QTOF": 1, "Q-TOF": 1}


# =============================================================================
# PiST-RAG 检索系统
# =============================================================================

class SpectralRAG:
    """
    PiST-RAG 谱图检索系统
    
    流程:
        1. 加载 FAISS 索引 + 元数据
        2. 加载 PiST v2 模型
        3. 编码查询谱图 → 512D embedding
        4. (可选) Precursor m/z 预过滤
        5. FAISS 向量检索 → Top-K 结果
    """
    
    def __init__(self, config: RAGConfig = None):
        self.config = config or RAGConfig()
        self.model = None
        self.faiss_index = None
        self.metadata = None
        self.mz_array = None
        self.embeddings = None
        self._initialized = False
    
    def initialize(self):
        """加载所有组件"""
        if self._initialized:
            return
        
        index_dir = Path(self.config.index_dir)
        device = torch.device(self.config.device)
        
        # 1. 加载 FAISS 索引
        index_path = index_dir / self.config.index_file
        logging.info(f"加载 FAISS 索引: {index_path}")
        self.faiss_index = faiss.read_index(str(index_path))
        logging.info(f"  向量数: {self.faiss_index.ntotal:,}")
        
        # 2. 加载元数据
        metadata_path = index_dir / self.config.metadata_file
        logging.info(f"加载元数据: {metadata_path}")
        with open(metadata_path, "rb") as f:
            self.metadata = pickle.load(f)
        
        # 3. 加载 precursor m/z 索引
        mz_path = index_dir / self.config.mz_index_file
        logging.info(f"加载 m/z 索引: {mz_path}")
        self.mz_array = np.load(str(mz_path))
        
        # 4. 加载 embeddings (用于 m/z 预过滤后的子集检索)
        emb_path = index_dir / self.config.embeddings_file
        if emb_path.exists():
            logging.info(f"加载 embeddings: {emb_path}")
            self.embeddings = np.load(str(emb_path))
        
        # 5. 加载 PiST v2 模型
        logging.info(f"加载 PiST v2 模型: {self.config.checkpoint}")
        self._load_model(device)
        
        self._initialized = True
        logging.info("SpectralRAG 初始化完成!")
    
    def _load_model(self, device):
        """加载 PiST v2 Encoder"""
        # 动态导入
        checkpoint_dir = str(Path(self.config.checkpoint).parent.parent)
        if checkpoint_dir not in sys.path:
            sys.path.insert(0, checkpoint_dir)
        
        from config import get_default_config
        from models import create_model
        
        checkpoint = torch.load(self.config.checkpoint, map_location=device)
        
        config = get_default_config()
        if "config" in checkpoint:
            config.model.embed_dim = checkpoint["config"].get("model_embed_dim", 512)
            config.model.num_layers = checkpoint["config"].get("model_num_layers", 6)
        
        self.model = create_model(config.model)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model = self.model.to(device)
        self.model.eval()
        
        self.embed_dim = config.model.embed_dim
        epoch = checkpoint.get("epoch", "unknown")
        logging.info(f"  模型加载完成 (epoch={epoch}, dim={self.embed_dim})")
    
    def encode_spectrum(self, mzs, intensities, precursor_mz, 
                        adduct="[M+H]+", instrument="HCD", ce=35.0):
        """
        编码单条谱图为 embedding 向量
        
        Args:
            mzs: m/z 数组 (numpy)
            intensities: 强度数组 (numpy, 相对或绝对)
            precursor_mz: 前体离子 m/z
            adduct: 加合物类型
            instrument: 仪器类型
            ce: 碰撞能量
        
        Returns:
            (1, embed_dim) numpy 数组, L2 归一化
        """
        device = torch.device(self.config.device)
        
        mzs = np.asarray(mzs, dtype=np.float32)
        intensities = np.asarray(intensities, dtype=np.float32)
        
        # 排序
        sort_idx = np.argsort(mzs)
        mzs = mzs[sort_idx]
        intensities = intensities[sort_idx]
        
        # 归一化强度
        max_int = intensities.max()
        if max_int > 0:
            intensities = intensities / max_int
        
        # 过滤噪音峰
        valid = (intensities >= 0.001) & (mzs > 0) & (mzs <= precursor_mz + 1.0)
        mzs = mzs[valid]
        intensities = intensities[valid]
        
        if len(mzs) == 0:
            return np.zeros((1, self.embed_dim), dtype=np.float32)
        
        # Max peaks 截断
        if len(mzs) > self.config.max_peaks:
            top_idx = np.argsort(intensities)[-self.config.max_peaks:]
            top_idx = np.sort(top_idx)
            mzs = mzs[top_idx]
            intensities = intensities[top_idx]
        
        n_peaks = len(mzs)
        
        # 计算特征
        neutral_losses = precursor_mz - mzs
        log_intensities = np.log10(intensities * 1000 + 1).astype(np.float32)
        ranks = (np.argsort(np.argsort(-intensities)) + 1).astype(np.int64)
        
        # 构建 batch (B=1)
        mzs_t = torch.zeros(1, n_peaks, dtype=torch.float32)
        nl_t = torch.zeros(1, n_peaks, dtype=torch.float32)
        li_t = torch.zeros(1, n_peaks, dtype=torch.float32)
        ranks_t = torch.zeros(1, n_peaks, dtype=torch.long)
        masks_t = torch.ones(1, n_peaks, dtype=torch.bool)
        
        mzs_t[0, :n_peaks] = torch.from_numpy(mzs)
        nl_t[0, :n_peaks] = torch.from_numpy(neutral_losses)
        li_t[0, :n_peaks] = torch.from_numpy(log_intensities)
        ranks_t[0, :n_peaks] = torch.from_numpy(ranks)
        
        adduct_idx = ADDUCT_MAPPING.get(adduct, 0)
        instrument_idx = INSTRUMENT_MAPPING.get(instrument, 0)
        
        with torch.no_grad():
            model_inputs = {
                "mzs": mzs_t.to(device),
                "log_intensities": li_t.to(device),
                "neutral_losses": nl_t.to(device),
                "ranks": ranks_t.to(device),
                "masks": masks_t.to(device),
                "collision_energies": torch.tensor([ce], dtype=torch.float32).to(device),
                "precursor_mzs": torch.tensor([precursor_mz], dtype=torch.float32).to(device),
                "adduct_types": torch.tensor([adduct_idx], dtype=torch.long).to(device),
                "instruments": torch.tensor([instrument_idx], dtype=torch.long).to(device),
            }
            
            if self.config.use_amp and device.type == "cuda":
                with torch.cuda.amp.autocast():
                    emb = self.model.encode(**model_inputs)
            else:
                emb = self.model.encode(**model_inputs)
        
        emb_np = emb.cpu().numpy()  # (1, embed_dim)
        faiss.normalize_L2(emb_np)
        return emb_np
    
    def retrieve(self, mzs, intensities, precursor_mz,
                 adduct="[M+H]+", instrument="HCD", ce=35.0,
                 top_k=None, use_mz_prefilter=None):
        """
        端到端检索
        
        Returns:
            List[Dict]: Top-K 结果, 每个包含
                rank, score, spec_id, inchikey, smiles, formula, 
                precursor_mz, source, collision_energy
        """
        if not self._initialized:
            self.initialize()
        
        top_k = top_k or self.config.top_k
        use_mz_prefilter = use_mz_prefilter if use_mz_prefilter is not None else self.config.use_mz_prefilter
        
        # Step 1: 编码查询谱图
        query_emb = self.encode_spectrum(
            mzs, intensities, precursor_mz, adduct, instrument, ce
        )
        
        # Step 2: 检索
        if use_mz_prefilter and self.embeddings is not None:
            results = self._retrieve_with_mz_filter(
                query_emb, precursor_mz, top_k
            )
        else:
            results = self._retrieve_full(query_emb, top_k)
        
        return results
    
    def _retrieve_full(self, query_emb, top_k):
        """全库 FAISS 检索"""
        scores, indices = self.faiss_index.search(query_emb, top_k)
        
        results = []
        for rank, (idx, score) in enumerate(zip(indices[0], scores[0])):
            if idx < 0:
                continue
            meta = self.metadata[idx]
            results.append({
                "rank": rank + 1,
                "score": float(score),
                "global_idx": int(idx),
                **meta,
            })
        return results
    
    def _retrieve_with_mz_filter(self, query_emb, precursor_mz, top_k):
        """带 m/z 预过滤的检索"""
        ppm = self.config.ppm_tolerance
        mz_tol = precursor_mz * ppm * 1e-6
        
        # 找到 m/z 在容差范围内的候选
        candidate_mask = np.abs(self.mz_array - precursor_mz) <= mz_tol
        candidate_ids = np.where(candidate_mask)[0]
        
        if len(candidate_ids) == 0:
            # 无候选，回退全库检索
            return self._retrieve_full(query_emb, top_k)
        
        # 在候选集中计算相似度
        candidate_embs = self.embeddings[candidate_ids].copy()
        faiss.normalize_L2(candidate_embs)
        
        scores = np.dot(candidate_embs, query_emb.T).flatten()
        n_results = min(top_k, len(scores))
        top_local_idx = np.argsort(-scores)[:n_results]
        
        results = []
        for rank, local_idx in enumerate(top_local_idx):
            global_idx = candidate_ids[local_idx]
            meta = self.metadata[global_idx]
            results.append({
                "rank": rank + 1,
                "score": float(scores[local_idx]),
                "global_idx": int(global_idx),
                **meta,
            })
        return results
    
    def batch_retrieve(self, queries, top_k=None, show_progress=True):
        """
        批量检索
        
        Args:
            queries: List[Dict], 每个包含 mzs, intensities, precursor_mz, 
                     adduct, instrument, ce
            top_k: 返回数量
        
        Returns:
            List[List[Dict]]
        """
        if not self._initialized:
            self.initialize()
        
        top_k = top_k or self.config.top_k
        results = []
        iterator = tqdm(queries, desc="Retrieving") if show_progress else queries
        
        for q in iterator:
            r = self.retrieve(
                mzs=q["mzs"],
                intensities=q["intensities"],
                precursor_mz=q["precursor_mz"],
                adduct=q.get("adduct", "[M+H]+"),
                instrument=q.get("instrument", "HCD"),
                ce=q.get("collision_energy", 35.0),
                top_k=top_k,
            )
            results.append(r)
        
        return results


# =============================================================================
# Baseline 方法
# =============================================================================

class BinnedCosineBaseline:
    """
    Baseline 1: Binned 谱图余弦相似度
    
    将谱图 bin 到固定分辨率 (0.1 Da)，计算余弦相似度
    """
    
    def __init__(self, bin_size=0.1, max_mz=1500.0):
        self.bin_size = bin_size
        self.max_mz = max_mz
        self.n_bins = int(max_mz / bin_size)
    
    def spectrum_to_bins(self, mzs, intensities):
        """将谱图转换为 binned 向量"""
        bins = np.zeros(self.n_bins, dtype=np.float32)
        
        mzs = np.asarray(mzs, dtype=np.float32)
        intensities = np.asarray(intensities, dtype=np.float32)
        
        # 归一化
        max_int = intensities.max()
        if max_int > 0:
            intensities = intensities / max_int
        
        for mz, intensity in zip(mzs, intensities):
            bin_idx = int(mz / self.bin_size)
            if 0 <= bin_idx < self.n_bins:
                bins[bin_idx] = max(bins[bin_idx], intensity)  # 取最大值
        
        return bins
    
    def cosine_similarity(self, vec1, vec2):
        """计算余弦相似度"""
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        if norm1 == 0 or norm2 == 0:
            return 0.0
        return float(np.dot(vec1, vec2) / (norm1 * norm2))
    
    def retrieve(self, query_mzs, query_intensities, 
                 gallery_specs, gallery_metadata,
                 precursor_mz=None, ppm=10.0, top_k=20):
        """
        检索
        
        Args:
            query_mzs, query_intensities: 查询谱图
            gallery_specs: List[Dict] with 'mzs' and 'intensities'
            gallery_metadata: List[Dict] with metadata
            precursor_mz: 用于预过滤
            ppm: m/z 容差
            top_k: 返回数量
        """
        query_binned = self.spectrum_to_bins(query_mzs, query_intensities)
        
        scores = []
        for i, spec in enumerate(gallery_specs):
            # 可选的 m/z 预过滤
            if precursor_mz is not None and "precursor_mz" in gallery_metadata[i]:
                gal_mz = gallery_metadata[i]["precursor_mz"]
                mz_tol = precursor_mz * ppm * 1e-6
                if abs(gal_mz - precursor_mz) > mz_tol:
                    scores.append(-1.0)
                    continue
            
            gal_binned = self.spectrum_to_bins(spec["mzs"], spec["intensities"])
            score = self.cosine_similarity(query_binned, gal_binned)
            scores.append(score)
        
        scores = np.array(scores)
        top_idx = np.argsort(-scores)[:top_k]
        
        results = []
        for rank, idx in enumerate(top_idx):
            if scores[idx] < 0:
                continue
            results.append({
                "rank": rank + 1,
                "score": float(scores[idx]),
                "global_idx": idx,
                **gallery_metadata[idx],
            })
        return results


class ModifiedCosineBaseline:
    """
    Baseline 2: Modified Cosine Similarity
    
    考虑前体离子差异的谱图余弦相似度:
    对 gallery 谱图中的 m/z 值按 precursor 差异进行偏移，
    然后 bin 后计算余弦
    """
    
    def __init__(self, bin_size=0.1, max_mz=1500.0, fragment_tol=0.05):
        self.bin_size = bin_size
        self.max_mz = max_mz
        self.n_bins = int(max_mz / bin_size)
        self.fragment_tol = fragment_tol
    
    def modified_cosine(self, query_mzs, query_ints, query_pmz,
                        gallery_mzs, gallery_ints, gallery_pmz):
        """
        计算 Modified Cosine Similarity
        
        从 gallery 的每个峰中减去 precursor 差异，
        然后与 query 做峰匹配
        """
        q_mzs = np.asarray(query_mzs, dtype=np.float32)
        q_ints = np.asarray(query_ints, dtype=np.float32)
        g_mzs = np.asarray(gallery_mzs, dtype=np.float32)
        g_ints = np.asarray(gallery_ints, dtype=np.float32)
        
        # 归一化
        if q_ints.max() > 0:
            q_ints = q_ints / q_ints.max()
        if g_ints.max() > 0:
            g_ints = g_ints / g_ints.max()
        
        delta_mz = query_pmz - gallery_pmz
        
        score = 0.0
        matched_q = set()
        matched_g = set()
        
        # 直接匹配 (不考虑 precursor shift)
        for i, (qm, qi) in enumerate(zip(q_mzs, q_ints)):
            for j, (gm, gi) in enumerate(zip(g_mzs, g_ints)):
                if j in matched_g:
                    continue
                if abs(qm - gm) <= self.fragment_tol:
                    score += qi * gi
                    matched_q.add(i)
                    matched_g.add(j)
                    break
        
        # Shifted 匹配 (考虑 precursor shift)
        for i, (qm, qi) in enumerate(zip(q_mzs, q_ints)):
            if i in matched_q:
                continue
            for j, (gm, gi) in enumerate(zip(g_mzs, g_ints)):
                if j in matched_g:
                    continue
                if abs(qm - (gm + delta_mz)) <= self.fragment_tol:
                    score += qi * gi
                    matched_q.add(i)
                    matched_g.add(j)
                    break
        
        # 归一化
        norm_q = np.sqrt(np.sum(q_ints ** 2))
        norm_g = np.sqrt(np.sum(g_ints ** 2))
        
        if norm_q == 0 or norm_g == 0:
            return 0.0
        
        return float(score / (norm_q * norm_g))
    
    def retrieve(self, query_mzs, query_intensities, query_pmz,
                 gallery_specs, gallery_metadata,
                 ppm=10.0, top_k=20):
        """检索"""
        scores = []
        for i, spec in enumerate(gallery_specs):
            gal_pmz = gallery_metadata[i].get("precursor_mz", 0)
            mz_tol = query_pmz * ppm * 1e-6
            
            if abs(gal_pmz - query_pmz) > mz_tol:
                scores.append(-1.0)
                continue
            
            score = self.modified_cosine(
                query_mzs, query_intensities, query_pmz,
                spec["mzs"], spec["intensities"], gal_pmz
            )
            scores.append(score)
        
        scores = np.array(scores)
        top_idx = np.argsort(-scores)[:top_k]
        
        results = []
        for rank, idx in enumerate(top_idx):
            if scores[idx] < 0:
                continue
            results.append({
                "rank": rank + 1,
                "score": float(scores[idx]),
                "global_idx": idx,
                **gallery_metadata[idx],
            })
        return results


class Spec2VecBaseline:
    """
    Baseline 3: Spec2Vec
    
    将谱图视为"文档"，m/z 值 (binned) 视为"词"，
    用 Word2Vec 训练得到谱图向量。
    
    注意: 需要安装 gensim。如果不可用，退化为 TF-IDF 模式。
    """
    
    def __init__(self, bin_size=1.0, max_mz=1500.0, vector_size=300,
                 window=500, min_count=1, workers=4):
        self.bin_size = bin_size
        self.max_mz = max_mz
        self.vector_size = vector_size
        self.window = window
        self.min_count = min_count
        self.workers = workers
        self.model = None
        self._use_gensim = True
        
        try:
            from gensim.models import Word2Vec
            self._w2v_class = Word2Vec
        except ImportError:
            logging.warning("gensim 不可用, Spec2Vec 退化为 TF-IDF 模式")
            self._use_gensim = False
    
    def spectrum_to_words(self, mzs, intensities):
        """将谱图转换为 '词' 列表"""
        mzs = np.asarray(mzs, dtype=np.float32)
        intensities = np.asarray(intensities, dtype=np.float32)
        
        max_int = intensities.max()
        if max_int > 0:
            intensities = intensities / max_int
        
        words = []
        for mz, intensity in zip(mzs, intensities):
            bin_idx = int(mz / self.bin_size)
            # 按强度重复 "词" (强度越高重复越多)
            n_repeat = max(1, int(intensity * 10))
            word = f"peak_{bin_idx}"
            words.extend([word] * n_repeat)
        
        return words
    
    def train(self, gallery_specs):
        """训练 Word2Vec 模型"""
        if not self._use_gensim:
            return
        
        logging.info("训练 Spec2Vec 模型...")
        sentences = []
        for spec in tqdm(gallery_specs, desc="Preparing Spec2Vec"):
            words = self.spectrum_to_words(spec["mzs"], spec["intensities"])
            if words:
                sentences.append(words)
        
        self.model = self._w2v_class(
            sentences=sentences,
            vector_size=self.vector_size,
            window=self.window,
            min_count=self.min_count,
            workers=self.workers,
            epochs=10,
        )
        logging.info(f"  Spec2Vec 训练完成, 词汇量: {len(self.model.wv)}")
    
    def spectrum_to_vector(self, mzs, intensities):
        """将谱图转换为向量"""
        words = self.spectrum_to_words(mzs, intensities)
        
        if not words:
            return np.zeros(self.vector_size, dtype=np.float32)
        
        if self._use_gensim and self.model is not None:
            vectors = []
            for word in words:
                if word in self.model.wv:
                    vectors.append(self.model.wv[word])
            
            if not vectors:
                return np.zeros(self.vector_size, dtype=np.float32)
            
            return np.mean(vectors, axis=0).astype(np.float32)
        else:
            # TF-IDF 退化模式
            n_bins = int(self.max_mz / self.bin_size)
            vec = np.zeros(n_bins, dtype=np.float32)
            mzs = np.asarray(mzs, dtype=np.float32)
            intensities = np.asarray(intensities, dtype=np.float32)
            max_int = intensities.max()
            if max_int > 0:
                intensities = intensities / max_int
            for mz, intensity in zip(mzs, intensities):
                bin_idx = int(mz / self.bin_size)
                if 0 <= bin_idx < n_bins:
                    vec[bin_idx] = max(vec[bin_idx], intensity)
            return vec
    
    def retrieve(self, query_mzs, query_intensities,
                 gallery_specs, gallery_metadata,
                 precursor_mz=None, ppm=10.0, top_k=20):
        """检索"""
        query_vec = self.spectrum_to_vector(query_mzs, query_intensities)
        query_norm = np.linalg.norm(query_vec)
        
        scores = []
        for i, spec in enumerate(gallery_specs):
            if precursor_mz is not None and "precursor_mz" in gallery_metadata[i]:
                gal_mz = gallery_metadata[i]["precursor_mz"]
                mz_tol = precursor_mz * ppm * 1e-6
                if abs(gal_mz - precursor_mz) > mz_tol:
                    scores.append(-1.0)
                    continue
            
            gal_vec = self.spectrum_to_vector(spec["mzs"], spec["intensities"])
            gal_norm = np.linalg.norm(gal_vec)
            
            if query_norm == 0 or gal_norm == 0:
                scores.append(0.0)
            else:
                scores.append(float(np.dot(query_vec, gal_vec) / (query_norm * gal_norm)))
        
        scores = np.array(scores)
        top_idx = np.argsort(-scores)[:top_k]
        
        results = []
        for rank, idx in enumerate(top_idx):
            if scores[idx] < 0:
                continue
            results.append({
                "rank": rank + 1,
                "score": float(scores[idx]),
                "global_idx": idx,
                **gallery_metadata[idx],
            })
        return results


# =============================================================================
# 评估指标计算
# =============================================================================

def compute_retrieval_metrics(all_results, all_query_inchikeys, k_list=[1, 5, 10, 20]):
    """
    计算检索评估指标
    
    Args:
        all_results: List[List[Dict]], 每个查询的 Top-K 结果
        all_query_inchikeys: List[str], 每个查询的 ground truth InChIKey
        k_list: 要计算的 K 值列表
    
    Returns:
        Dict: 包含 recall@K, mrr, hit_rate 等指标
    """
    n_queries = len(all_results)
    
    recalls = {k: 0 for k in k_list}
    reciprocal_ranks = []
    
    for results, true_ik in zip(all_results, all_query_inchikeys):
        # 获取 top-K 结果的 InChIKey (前14位)
        true_ik14 = true_ik[:14] if len(true_ik) >= 14 else true_ik
        
        found_rank = None
        for r in results:
            r_ik = r.get("inchikey", "")
            r_ik14 = r_ik[:14] if len(r_ik) >= 14 else r_ik
            
            if r_ik14 == true_ik14:
                found_rank = r["rank"]
                break
        
        # Recall@K
        for k in k_list:
            if found_rank is not None and found_rank <= k:
                recalls[k] += 1
        
        # MRR
        if found_rank is not None:
            reciprocal_ranks.append(1.0 / found_rank)
        else:
            reciprocal_ranks.append(0.0)
    
    metrics = {}
    for k in k_list:
        metrics[f"recall@{k}"] = recalls[k] / n_queries if n_queries > 0 else 0.0
    
    metrics["mrr"] = float(np.mean(reciprocal_ranks)) if reciprocal_ranks else 0.0
    metrics["hit_rate"] = float(np.mean([1 if rr > 0 else 0 for rr in reciprocal_ranks]))
    metrics["n_queries"] = n_queries
    
    return metrics


# =============================================================================
# 工具函数
# =============================================================================

def load_gallery_from_hdf5(hdf5_path, labels_path, split=None, max_samples=None):
    """
    从 HDF5 加载 gallery 谱图数据 (用于 baseline 方法)
    
    Returns:
        gallery_specs: List[Dict] with mzs, intensities
        gallery_metadata: List[Dict] with inchikey, formula, precursor_mz, ...
    """
    import pandas as pd
    
    h5 = h5py.File(hdf5_path, "r")
    samples_grp = h5["samples"]
    meta_grp = h5["metadata"]
    
    spec_ids = [s.decode() if isinstance(s, bytes) else s 
                for s in meta_grp["spec_ids"][:]]
    
    # 确定索引
    if split is not None:
        labels_df = pd.read_csv(labels_path, sep="\t")
        if "split" in labels_df.columns:
            valid_ids = set(labels_df[labels_df["split"] == split]["spec_id"].tolist())
            indices = [i for i, sid in enumerate(spec_ids) if sid in valid_ids]
        else:
            indices = list(range(len(spec_ids)))
    else:
        indices = list(range(len(spec_ids)))
    
    if max_samples and len(indices) > max_samples:
        indices = indices[:max_samples]
    
    # 加载元数据
    smiles_arr = [s.decode() if isinstance(s, bytes) else s 
                  for s in meta_grp["smiles"][:]]
    inchikeys_arr = [s.decode() if isinstance(s, bytes) else s 
                     for s in meta_grp["inchikeys"][:]]
    formulas_arr = [s.decode() if isinstance(s, bytes) else s 
                    for s in meta_grp["formulas"][:]]
    precursor_mzs = meta_grp["precursor_mzs"][:]
    collision_energies = meta_grp["collision_energies"][:]
    adduct_types = meta_grp["adduct_types"][:]
    instruments = meta_grp["instruments"][:]
    
    gallery_specs = []
    gallery_metadata = []
    
    for idx in tqdm(indices, desc=f"Loading gallery ({split or 'all'})"):
        grp = samples_grp[f"sample_{idx}"]
        mzs = grp["mzs"][:]
        intensities = grp["intensities"][:]
        
        gallery_specs.append({
            "mzs": mzs,
            "intensities": intensities,
        })
        gallery_metadata.append({
            "spec_id": spec_ids[idx],
            "smiles": smiles_arr[idx],
            "inchikey": inchikeys_arr[idx],
            "formula": formulas_arr[idx],
            "precursor_mz": float(precursor_mzs[idx]),
            "collision_energy": float(collision_energies[idx]),
            "adduct_type": int(adduct_types[idx]),
            "instrument": int(instruments[idx]),
        })
    
    h5.close()
    return gallery_specs, gallery_metadata
