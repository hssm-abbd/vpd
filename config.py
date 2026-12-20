from pathlib import Path

# Project root
ROOT_DIR = Path(__file__).resolve().parent

# Local project data folders
DATA_DIR = ROOT_DIR / "data"
PREPED_DIR = DATA_DIR / "preped"

# Local CSV files
HEALTHY_CSV = DATA_DIR / "healthy.csv"
PATHOLOGICAL_CSV = DATA_DIR / "pathological.csv"
DEDUPLICATED_PATHOLOGICAL_CSV = DATA_DIR / "deduplicated_pathological.csv"

# Raw external audio dataset folders (Saarbrucken)
RAW_DATASET_DIR = Path(r"H:\Voice Pathlogy Detection\Dataset\Saarbrucken_converted")
RAW_HEALTHY_DIR = RAW_DATASET_DIR / "healthy"
RAW_PATHOLOGICAL_DIR = RAW_DATASET_DIR / "pathological"
