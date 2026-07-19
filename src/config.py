from pathlib import Path

# Project Root
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Data Paths
DATA_DIR = PROJECT_ROOT / "data"
DATASET_DIR = DATA_DIR / "Dataset"
LABEL_FILE = DATA_DIR / "GH_GT_.csv"

# Output Paths
RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = PROJECT_ROOT / "models"

INDEX_FILE = DATA_DIR / "dataset_index.csv"