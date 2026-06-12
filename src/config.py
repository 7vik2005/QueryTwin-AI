"""
config.py

Central configuration for QueryTwin AI.

All directory paths, model hyper-parameters, and runtime
settings are defined here so every other module imports
from a single source of truth.
"""

from pathlib import Path

# ============================================================
# PROJECT META
# ============================================================

VERSION = "2.0.0"

PROJECT_NAME = "QueryTwin AI"

# ============================================================
# PROJECT ROOT
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ============================================================
# DIRECTORY LAYOUT
# ============================================================

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
REPORTS_DIR = PROJECT_ROOT / "reports"
LOGS_DIR = PROJECT_ROOT / "logs"

# ============================================================
# DATA FILES
# ============================================================

TRAIN_DATA_PATH = RAW_DATA_DIR / "train.csv"
TEST_DATA_PATH = RAW_DATA_DIR / "test.csv"

# ============================================================
# MODEL ARTIFACTS
# ============================================================

MODEL_PATH = ARTIFACTS_DIR / "model.pkl"
TFIDF_PATH = ARTIFACTS_DIR / "tfidf.pkl"
QUESTION_COUNTS_PATH = ARTIFACTS_DIR / "question_counts.pkl"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"
TRAINING_CONFIG_PATH = ARTIFACTS_DIR / "training_config.json"
SHAP_VALUES_PATH = ARTIFACTS_DIR / "shap_summary.png"

# ============================================================
# REPORT ARTIFACTS
# ============================================================

CONFUSION_MATRIX_PATH = REPORTS_DIR / "confusion_matrix.png"
ROC_CURVE_PATH = REPORTS_DIR / "roc_curve.png"
PR_CURVE_PATH = REPORTS_DIR / "precision_recall_curve.png"
FEATURE_IMPORTANCE_PATH = REPORTS_DIR / "feature_importance.png"
METRICS_PLOT_PATH = REPORTS_DIR / "metrics_plot.png"
CLASSIFICATION_REPORT_PATH = REPORTS_DIR / "classification_report.txt"
CALIBRATION_CURVE_PATH = REPORTS_DIR / "calibration_curve.png"
THRESHOLD_ANALYSIS_PATH = REPORTS_DIR / "threshold_analysis.png"

# ============================================================
# PROCESSED DATA
# ============================================================

TRAINING_DATA_PATH = PROCESSED_DATA_DIR / "training_data.parquet"
FEATURES_PATH = PROCESSED_DATA_DIR / "features.parquet"

# ============================================================
# RANDOM STATE
# ============================================================

RANDOM_STATE = 42

# ============================================================
# MODEL HYPER-PARAMETERS
# ============================================================

TEST_SIZE = 0.20
TFIDF_MAX_FEATURES = 5000
CV_FOLDS = 5

XGBOOST_PARAMS = {
    "n_estimators": 300,
    "max_depth": 8,
    "learning_rate": 0.08,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 3,
    "gamma": 0.1,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "random_state": RANDOM_STATE,
    "eval_metric": "logloss",
    "n_jobs": -1,
}

# ============================================================
# OPTUNA SETTINGS
# ============================================================

OPTUNA_N_TRIALS = 50
OPTUNA_TIMEOUT = 3600  # seconds

# ============================================================
# SENTENCE-BERT SETTINGS
# ============================================================

SBERT_MODEL_NAME = "all-MiniLM-L6-v2"

# ============================================================
# APP SETTINGS
# ============================================================

APP_TITLE = "QueryTwin AI"
APP_SUBTITLE = "Intelligent Duplicate Question Detection"
APP_ICON = "🧬"

# ============================================================
# FEATURE COUNTS (for SHAP slicing)
# ============================================================

N_HANDCRAFTED_FEATURES = 22
N_FREQUENCY_FEATURES = 3
N_DENSE_FEATURES = N_HANDCRAFTED_FEATURES + N_FREQUENCY_FEATURES

# ============================================================
# CREATE REQUIRED DIRECTORIES
# ============================================================

for _dir in [
    DATA_DIR,
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    ARTIFACTS_DIR,
    REPORTS_DIR,
    LOGS_DIR,
]:
    _dir.mkdir(parents=True, exist_ok=True)

# ============================================================
# DEBUG
# ============================================================

if __name__ == "__main__":
    print(f"QueryTwin AI v{VERSION}")
    print(f"Project Root : {PROJECT_ROOT}")
    print(f"Train Data   : {TRAIN_DATA_PATH}")
    print(f"Model Path   : {MODEL_PATH}")
