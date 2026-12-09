"""Central configuration for the Used Car Market Analysis project.

This module defines shared project paths and specification-driven
constants. Importing it does not create directories, download data,
fit models, or generate runtime artifacts.
"""

from pathlib import Path


# ============================================================
# Project information
# ============================================================

PROJECT_NAME = "Used Car Market Analysis Dashboard"
RANDOM_SEED = 42


# ============================================================
# Project paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
RESULTS_DIR = ARTIFACTS_DIR / "results"
PLOTS_DIR = ARTIFACTS_DIR / "plots"

CONFIG_PATH = ARTIFACTS_DIR / "config.json"

DOCS_DIR = PROJECT_ROOT / "docs"
CHECKS_DIR = PROJECT_ROOT / "checks"


# ============================================================
# Target definition
# ============================================================

TARGET_COLUMN = "price"
TARGET_CURRENCY = "GBP"


# ============================================================
# Data partitioning
# ============================================================

TRAIN_RATIO = 0.60
VALIDATION_RATIO = 0.20
TEST_RATIO = 0.20


# ============================================================
# Statistical analysis
# ============================================================

YEAR_BAND_WIDTH = 5
MILEAGE_BAND_WIDTH = 25_000

BOOTSTRAP_RESAMPLES = 1_000
PERMUTATION_ITERATIONS = 2_000

CONFIDENCE_LEVEL = 0.95

MIN_CORRELATION_GROUPS = 30
MIN_STRATUM_CATEGORY_GROUPS = 5


# ============================================================
# Model evaluation and uncertainty
# ============================================================

PREDICTION_INTERVAL_LEVELS = (0.80, 0.95)

SMALL_EVALUATION_GROUP_THRESHOLD = 30
LARGEST_ERROR_COUNT = 10


# ============================================================
# Dashboard navigation
# ============================================================

DASHBOARD_PAGES = (
    "Data Overview",
    "Statistical Analysis",
    "Inspect One Listing",
    "Compare Models",
    "Inspect Model Behaviour",
)
