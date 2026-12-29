from pathlib import Path

# Project root
ROOT_DIR = Path(__file__).resolve().parent

# Raw external audio dataset folders (Saarbrucken)
RAW_DATASET_DIR = Path(r"H:\datasets\Saarbrucken_converted")
RAW_HEALTHY_DIR = RAW_DATASET_DIR / "healthy"
RAW_PATHOLOGICAL_DIR = RAW_DATASET_DIR / "pathological"

# Local project data folders
ML_DATA_DIR = ROOT_DIR / "src" / "ml" / "data"
DL_DATA_DIR = ROOT_DIR / "src" / "dl" / "data"

PREPED_DIR = ML_DATA_DIR / "preped"
MFCC_DIR = DL_DATA_DIR / "mfcc_matrices"

# Local CSV files (ML features & metadata)
HEALTHY_CSV = ML_DATA_DIR / "healthy.csv"
PATHOLOGICAL_CSV = ML_DATA_DIR / "pathological.csv"
DEDUPLICATED_PATHOLOGICAL_CSV = ML_DATA_DIR / "deduplicated_pathological.csv"
