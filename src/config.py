"""Configuration settings for RIPENX Model 1."""
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Ensure essential directories exist
DATA_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Dataset paths (primary in data/, fallback to root if not yet moved)
PRIMARY_DATASET_PATH = DATA_DIR / "RIPENX_Ripeness_Synthetic_Dataset_21000.csv"
FALLBACK_DATASET_PATH = BASE_DIR / "RIPENX_Ripeness_Synthetic_Dataset_21000.csv"

def get_dataset_path() -> Path:
    if PRIMARY_DATASET_PATH.exists():
        return PRIMARY_DATASET_PATH
    if FALLBACK_DATASET_PATH.exists():
        return FALLBACK_DATASET_PATH
    raise FileNotFoundError(
        f"Dataset not found at {PRIMARY_DATASET_PATH} or {FALLBACK_DATASET_PATH}"
    )

# Model Artifact Paths
SAVED_MODEL_PATH = MODELS_DIR / "ripeness_model.joblib"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"
MODEL_COMPARISON_PATH = REPORTS_DIR / "model_comparison.csv"
TEST_METRICS_PATH = REPORTS_DIR / "test_metrics.json"
PER_FRUIT_METRICS_PATH = REPORTS_DIR / "per_fruit_metrics.csv"

# Features and Targets
CATEGORICAL_FEATURES = ["fruit_name"]
NUMERICAL_FEATURES = ["ethylene_response"]
INPUT_FEATURES = CATEGORICAL_FEATURES + NUMERICAL_FEATURES
TARGET_FEATURE = "ripeness_percentage"
STAGE_COLUMN = "ripeness_stage"
SPLIT_COLUMN = "split"
ID_COLUMN = "sample_id"

# Allowed Fruits
FRUIT_CLASSES = ["Mango", "Banana", "Apple", "Orange", "Papaya", "Guava"]

# Valid Split Labels
SPLIT_LABELS = ["train", "validation", "test"]

# Ripeness Stage Thresholds
STAGE_UNRIPE_MAX = 40.0
STAGE_RIPE_MAX = 80.0
STAGE_OVERRIPE_MAX = 100.0

STAGE_UNRIPE = "UNRIPE"
STAGE_RIPE = "RIPE"
STAGE_OVERRIPE = "OVERRIPE"

# Reproducibility
RANDOM_STATE = 42

# Metadata & Disclaimers
SYNTHETIC_DATA_WARNING = (
    "This model is a prototype trained on synthetic data and requires "
    "real ME3-C2H4 calibration data before production use."
)
