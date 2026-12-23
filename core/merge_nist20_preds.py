import fist_paths as _fp
"""
merge_nist20_preds.py - 合并多个 ICEBERG 预测 HDF5 文件

功能:
    将 train/val/test 的 preds.hdf5 合并为一个统一文件。
    正确处理 ICEBERG 嵌套结构: pred_{spec}/ikey/collision {CE}/spec

使用方法:
    python merge_nist20_preds.py --input ${FIST_LEGACY_ROOT}/SpectralVec/spectral_encoder_v2/predicted_spectra/train/preds.hdf5 ${FIST_LEGACY_ROOT}/SpectralVec/spectral_encoder_v2/predicted_spectra/val/preds.hdf5 ${FIST_LEGACY_ROOT}/SpectralVec/spectral_encoder_v2/predicted_spectra/test/preds.hdf5 --output ${FIST_LEGACY_ROOT}/SpectralVec/spectral_encoder_v3/data/nist20_predicted_merged_preds.hdf5
"""


import os
import sys
import argparse
import logging
import time

import h5py
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)


def merge_hdf5_files(input_files, output_file):
    """
    Merges multiple HDF5 files into a single file.

    Strategy:
      - Phase 1: Scan all files to collect unique top-level keys and detect duplicates.
      - Phase 2: Copy groups using h5py's high-level copy (group.copy) which is
        compatible across all h5py versions.

    Args:
        input_files: list of input HDF5 file paths
        output_file: path to the merged output HDF5 file
    """
    logging.info(f"Merging {len(input_files)} files into {output_file}")

    # Validate input files exist
    for fpath in input_files:
        if not os.path.exists(fpath):
            logging.error(f"Input file not found: {fpath}")
            sys.exit(1)

    # ---- Phase 1: Scan keys ----
    logging.info("Phase 1: Scanning keys across all files...")
    key_to_file = {}  # key -> first file that contains it
    n_duplicates = 0

    for fpath in input_files:
        with h5py.File(fpath, "r") as f:
            for key in f.keys():
                if key in key_to_file:
                    n_duplicates += 1
                else:
                    key_to_file[key] = fpath

    n_unique = len(key_to_file)
    logging.info(f"  Total unique keys: {n_unique:,}")
    logging.info(f"  Duplicate keys (skipped): {n_duplicates:,}")

    # ---- Phase 2: Copy data ----
    logging.info("Phase 2: Copying data...")
    os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)

    t0 = time.time()
    total_copied = 0

    with h5py.File(output_file, "w") as f_out:
        for fpath in input_files:
            fname = os.path.basename(fpath)
            logging.info(f"  Processing: {fpath}")

            with h5py.File(fpath, "r") as f_in:
                keys_in_file = list(f_in.keys())
                keys_to_copy = [k for k in keys_in_file if key_to_file.get(k) == fpath]

                for key in tqdm(keys_to_copy, desc=f"    {fname}"):
                    # Use high-level API: f_in.copy(source, destination_group, name)
                    # This is compatible with all h5py versions
                    f_in.copy(key, f_out, name=key)
                    total_copied += 1

    elapsed = time.time() - t0
    logging.info(f"\nMerge complete!")
    logging.info(f"  Output: {output_file}")
    logging.info(f"  Total groups copied: {total_copied:,}")
    logging.info(f"  Time: {elapsed:.1f}s")

    # ---- Verify ----
    with h5py.File(output_file, "r") as f:
        n_keys = len(f.keys())
        logging.info(f"  Verification: {n_keys:,} top-level keys in output")

    # Print file size
    size_mb = os.path.getsize(output_file) / (1024 * 1024)
    logging.info(f"  File size: {size_mb:.1f} MB")


def main():
    parser = argparse.ArgumentParser(
        description="Merge multiple ICEBERG prediction HDF5 files"
    )
    parser.add_argument(
        "--input",
        type=str,
        nargs="+",
        required=True,
        help="Input HDF5 file paths (space-separated)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=_fp.LEGACY_ROOT + '/SpectralVec/spectral_encoder_v2/predicted_spectra/merged_preds.hdf5',
        help="Path to save the merged HDF5 file",
    )
    args = parser.parse_args()

    merge_hdf5_files(args.input, args.output)


if __name__ == "__main__":
    main()