"""Central path configuration for the repository layout.

    <repo>/data/raw        raw dataset files (not distributed; see data/README.md)
    <repo>/data/processed  intermediate files created by the code (merged UNSW-NB15 CSV)
    <repo>/results         experiment outputs (one folder per experimental arm)

Each location can be overridden with an environment variable:
    NIDS_DATA_DIR, NIDS_PROCESSED_DIR, NIDS_RESULTS_DIR
"""
import os
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent

DATA_DIR = Path(os.environ.get("NIDS_DATA_DIR", REPO_ROOT / "data" / "raw")).resolve()
PROCESSED_DIR = Path(os.environ.get("NIDS_PROCESSED_DIR", REPO_ROOT / "data" / "processed")).resolve()
RESULTS_DIR = Path(os.environ.get("NIDS_RESULTS_DIR", REPO_ROOT / "results")).resolve()
DEFAULT_CIC_DIR = DATA_DIR / "MachineLearningCVE"

MERGED_UNSW_CSV = PROCESSED_DIR / "unsw_nb15_merged.csv"

# Environment variables that describe locations rather than experimental settings.
PATH_ENV_VARS = ("NIDS_DATA_DIR", "NIDS_PROCESSED_DIR", "NIDS_RESULTS_DIR")
