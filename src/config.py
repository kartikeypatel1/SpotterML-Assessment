from __future__ import annotations

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
SCORER_DIR = ROOT_DIR / "scorer_results"

TRAIN_PATH = DATA_DIR / "train-test.csv"
VAL_PATH = DATA_DIR / "validation.csv"
TEMPLATE_PATH = DATA_DIR / "validation-predictions-template.csv"
DECEMBER_INPUTS_PATH = DATA_DIR / "december_chart_inputs.csv"
MODEL_PATH = MODELS_DIR / "freight_rate_model.joblib"
PREDICTIONS_OUT_PATH = ROOT_DIR / "validation_predictions.csv"

SPLIT_DATE = "2025-09-01"

EQUIPMENT_MAP = {"Dry Van": 0, "Flatbed": 1, "Reefer": 2}

FEATURE_COLUMNS = [
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "distance",
    "weight",
    "weight_missing",
    "market_index",
    "market_index_missing",
    "month",
    "dayofweek",
    "dayofyear",
    "equipment_code",
]

MIN_RPM = 0.5
MAX_RPM = 10.0
RANDOM_STATE = 42
