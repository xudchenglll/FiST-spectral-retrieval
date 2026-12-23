import fist_paths as _fp
"""
build_pubchem_index.py - 构建 PubChem 离线查找索引

功能:
    解析 PubChem 的 CID-InChI-Key、CID-Mass、CID-SMILES 文件，
    构建快速查找的 pickle 索引。

注意:
    PubChem 数据量巨大 (>100M CID)，本脚本使用流式处理 +
    分段写入以控制内存。对于超大文件建议使用 --max-entries 限制。

使用方法:
    python build_pubchem_index.py --pubchem-dir ${FIST_LEGACY_ROOT}/code/code/data/PubChem --output-dir ${FIST_LEGACY_ROOT}/SpectralVec/spectral_encoder_v3/PubChem_index
"""

import os
import sys
import bisect
import pickle
import argparse
import logging
from collections import defaultdict

from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)


def count_lines(filepath):
    """快速统计文件行数"""
    n = 0
    with open(filepath, "rb") as f:
        for _ in f:
            n += 1
    return n


def parse_cid_inchikey(filepath, max_entries=None):
    """
    解析 CID-InChI-Key 文件。
    格式: CID \\t InChI \\t InChIKey

    Returns:
        cid_to_inchikey: dict[int, str]  CID → full InChIKey
        inchikey14_to_cids: dict[str, list[int]]  InChIKey14 → [CID, ...]
    """
    logging.info(f"Parsing CID-InChI-Key: {filepath}")
    if not os.path.exists(filepath):
        logging.warning(f"File not found: {filepath}")
        return {}, {}

    cid_to_inchikey = {}
    inchikey14_to_cids = defaultdict(list)

    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        for i, line in enumerate(tqdm(f, desc="CID-InChI-Key")):
            if max_entries and i >= max_entries:
                break
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                continue
            try:
                cid = int(parts[0])
                inchikey = parts[2].strip()
            except (ValueError, IndexError):
                continue

            cid_to_inchikey[cid] = inchikey

            # InChIKey14 = 骨架层 (前14位, 第一个 '-' 之前)
            ik14 = inchikey.split("-")[0] if "-" in inchikey else inchikey[:14]
            inchikey14_to_cids[ik14].append(cid)

    logging.info(f"  Loaded {len(cid_to_inchikey):,} CID→InChIKey mappings")
    logging.info(f"  Unique InChIKey14: {len(inchikey14_to_cids):,}")
    return cid_to_inchikey, dict(inchikey14_to_cids)


def parse_cid_mass(filepath, max_entries=None):
    """
    解析 CID-Mass 文件。
    格式: CID \\t Formula \\t MonoisotopicMass \\t ExactMass

    Returns:
        cid_to_mass: dict[int, dict]  CID → {mass, formula}
        mass_cid_pairs: list[(float, int)]  已按 mass 排序，用于二分查找
    """
    logging.info(f"Parsing CID-Mass: {filepath}")
    if not os.path.exists(filepath):
        logging.warning(f"File not found: {filepath}")
        return {}, []

    cid_to_mass = {}
    mass_cid_pairs = []

    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        for i, line in enumerate(tqdm(f, desc="CID-Mass")):
            if max_entries and i >= max_entries:
                break
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 4:
                continue
            try:
                cid = int(parts[0])
                formula = parts[1].strip()
                exact_mass = float(parts[3])
            except (ValueError, IndexError):
                continue

            cid_to_mass[cid] = {"mass": exact_mass, "formula": formula}
            mass_cid_pairs.append((exact_mass, cid))

    # 按 mass 排序，用于后续二分查找
    logging.info(f"  Sorting {len(mass_cid_pairs):,} mass entries...")
    mass_cid_pairs.sort(key=lambda x: x[0])

    logging.info(f"  Loaded {len(cid_to_mass):,} CID→Mass mappings")
    return cid_to_mass, mass_cid_pairs


def parse_cid_smiles(filepath, max_entries=None):
    """
    解析 CID-SMILES 文件。
    格式: CID \\t SMILES
    """
    logging.info(f"Parsing CID-SMILES: {filepath}")
    if not os.path.exists(filepath):
        logging.warning(f"File not found: {filepath}")
        return {}

    cid_to_smiles = {}

    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        for i, line in enumerate(tqdm(f, desc="CID-SMILES")):
            if max_entries and i >= max_entries:
                break
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            try:
                cid = int(parts[0])
                smiles = parts[1].strip()
            except (ValueError, IndexError):
                continue

            cid_to_smiles[cid] = smiles

    logging.info(f"  Loaded {len(cid_to_smiles):,} CID→SMILES mappings")
    return cid_to_smiles


def search_mass_range(mass_cid_pairs, target_mass, tolerance_da=0.01):
    """
    二分查找: 在已排序的 (mass, cid) 列表中查找
    [target_mass - tol, target_mass + tol] 范围内的所有 CID

    Returns:
        list[int]: 匹配的 CID 列表
    """
    if not mass_cid_pairs:
        return []

    masses = [p[0] for p in mass_cid_pairs]
    lo = bisect.bisect_left(masses, target_mass - tolerance_da)
    hi = bisect.bisect_right(masses, target_mass + tolerance_da)

    return [mass_cid_pairs[i][1] for i in range(lo, hi)]


def save_pickle(data, filepath):
    """保存 pickle 文件"""
    with open(filepath, "wb") as f:
        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
    size_mb = os.path.getsize(filepath) / (1024 * 1024)
    logging.info(f"  Saved: {filepath} ({size_mb:.1f} MB)")


def main():
    parser = argparse.ArgumentParser(description="Build PubChem Offline Index")
    parser.add_argument(
        "--pubchem-dir", type=str,
        default=_fp.LEGACY_ROOT + '/code/code/data/PubChem',
        help="Directory containing PubChem raw txt files",
    )
    parser.add_argument(
        "--output-dir", type=str,
        default=_fp.LEGACY_ROOT + '/code/code/data/PubChem_index',
        help="Directory to save parsed pickle files",
    )
    parser.add_argument(
        "--max-entries", type=int, default=None,
        help="Max entries per file (for debugging/memory control)",
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # 1. CID-InChI-Key
    cid_to_inchikey, inchikey14_to_cids = parse_cid_inchikey(
        os.path.join(args.pubchem_dir, "CID-InChI-Key.txt"),
        max_entries=args.max_entries,
    )
    save_pickle(cid_to_inchikey, os.path.join(args.output_dir, "cid_to_inchikey.pkl"))
    save_pickle(inchikey14_to_cids, os.path.join(args.output_dir, "inchikey14_to_cids.pkl"))

    # 释放内存
    del cid_to_inchikey
    import gc; gc.collect()

    # 2. CID-Mass
    cid_to_mass, mass_cid_pairs = parse_cid_mass(
        os.path.join(args.pubchem_dir, "CID-Mass.txt"),
        max_entries=args.max_entries,
    )
    save_pickle(cid_to_mass, os.path.join(args.output_dir, "cid_to_mass.pkl"))
    save_pickle(mass_cid_pairs, os.path.join(args.output_dir, "mass_cid_pairs_sorted.pkl"))

    del cid_to_mass
    gc.collect()

    # 3. CID-SMILES
    cid_to_smiles = parse_cid_smiles(
        os.path.join(args.pubchem_dir, "CID-SMILES.txt"),
        max_entries=args.max_entries,
    )
    save_pickle(cid_to_smiles, os.path.join(args.output_dir, "cid_to_smiles.pkl"))

    # 4. 验证二分查找功能
    if mass_cid_pairs:
        test_mass = mass_cid_pairs[len(mass_cid_pairs) // 2][0]
        results = search_mass_range(mass_cid_pairs, test_mass, tolerance_da=0.01)
        logging.info(f"\nSanity check: mass={test_mass:.4f} ± 0.01 Da → {len(results)} CIDs")

    logging.info("\nPubChem indexing complete!")


if __name__ == "__main__":
    main()