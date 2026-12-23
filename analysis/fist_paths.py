"""Filesystem roots for running the FiST code outside its original workstation.

The analysis scripts originally used absolute paths from the first author's
workstation.  They now build those paths from the four roots below, which can
be overridden without editing source files:

    FIST_DATA_ROOT   optional base directory (default: <repo>/external_data)
    FIST_REPRO_ROOT  original project root containing bench/, data/, weights/ and 03_Code/
                     (default: $FIST_DATA_ROOT/repro)
    FIST_ZXF_ROOT    original exported data root containing realms_test/ and the NIST20 reproduction folder
                     (default: $FIST_DATA_ROOT/zxf)
    FIST_IHD_ROOT    original IHD data root (default: $FIST_DATA_ROOT/ihdu)
    FIST_LEGACY_ROOT original legacy SegmentalVec root (default: $FIST_DATA_ROOT/zhangxiaofeng)

Example (Linux/macOS):
    export FIST_REPRO_ROOT=/data/fist/repro
    export FIST_ZXF_ROOT=/data/fist/zxf
    python analysis/gastric_eval.py

On Windows set the same variables in PowerShell, for example:
    $env:FIST_ZXF_ROOT = 'D:\fist_data\zxf'

No raw data are bundled in the repository; the default locations are simply
suggestions under <repo>/external_data.
"""
import os
from pathlib import Path


def _project_root() -> Path:
    here = Path(__file__).resolve()
    for p in [here.parent, *here.parents]:
        if (p / "core").is_dir() and (p / "README.md").is_file():
            return p
    return here.parent


_ROOT = _project_root()
_DATA_ROOT = Path(os.environ.get("FIST_DATA_ROOT", str(_ROOT / "external_data")))


def _root(env_name: str, default_child: str) -> str:
    value = os.environ.get(env_name)
    if value:
        return str(value).rstrip("/\\")
    return str(_DATA_ROOT / default_child).rstrip("/\\")


REPRO_ROOT = _root("FIST_REPRO_ROOT", "repro")
ZXF_ROOT = _root("FIST_ZXF_ROOT", "zxf")
IHD_ROOT = _root("FIST_IHD_ROOT", "ihdu")
LEGACY_ROOT = _root("FIST_LEGACY_ROOT", "zhangxiaofeng")
