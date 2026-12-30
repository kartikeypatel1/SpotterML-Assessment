from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from src.config import FEATURE_COLUMNS, RANDOM_STATE, SPLIT_DATE
from src.model import build_regressor
from src.preprocessing import prepare_features


def compute_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE, RMSE, and MAPE (%) for model predictions."""
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "mape": float(np.mean(np.abs(y_true - y_pred) / y_true) * 100.0),
    }


def run_validation_suite(train_df: pd.DataFrame) -> None:
    """Run chronological split validation, baseline comparison, and unseen-city holdout."""
    tr_raw = train_df[train_df["date"] < SPLIT_DATE]
    va_raw = train_df[train_df["date"] >= SPLIT_DATE]

    tr, w_med, m_med = prepare_features(tr_raw, filter_target_outliers=True)
    va, _, _ = prepare_features(va_raw, weight_median=w_med, market_median=m_med)

    median_rpm = float((tr["posted_rate"] / tr["distance"]).median())
    base_pred = va["distance"].to_numpy() * median_rpm
    base_m = compute_metrics(va["posted_rate"], base_pred)

    model = build_regressor()
    model.fit(tr[FEATURE_COLUMNS], tr["posted_rate"])
    hgbr_m = compute_metrics(va["posted_rate"], model.predict(va[FEATURE_COLUMNS]))

    rng = np.random.default_rng(RANDOM_STATE)
    held_out = set(rng.choice(sorted(tr_raw["pickup"].unique()), size=8, replace=False))
    tr_seen = tr[~tr["pickup"].isin(held_out) & ~tr["delivery"].isin(held_out)]
    va_unseen = va[va["pickup"].isin(held_out) | va["delivery"].isin(held_out)]

    unseen_model = build_regressor()
    unseen_model.fit(tr_seen[FEATURE_COLUMNS], tr_seen["posted_rate"])
    unseen_m = compute_metrics(
        va_unseen["posted_rate"], unseen_model.predict(va_unseen[FEATURE_COLUMNS])
    )

    print("=== Time-Based Validation (Train: Jan-Aug 2025 | Val: Sep-Oct 2025) ===")
    print(f"Train rows (clean): {len(tr):,} | Val rows: {len(va):,}")
    print(
        f"Baseline (median ${median_rpm:.3f}/mi): "
        f"MAE=${base_m['mae']:.2f}, RMSE=${base_m['rmse']:.2f}, MAPE={base_m['mape']:.2f}%"
    )
    print(
        f"HGBR Model:                    "
        f"MAE=${hgbr_m['mae']:.2f}, RMSE=${hgbr_m['rmse']:.2f}, MAPE={hgbr_m['mape']:.2f}%"
    )
    print(
        f"Unseen-City Holdout (n={len(va_unseen):,}): "
        f"MAE=${unseen_m['mae']:.2f}, RMSE=${unseen_m['rmse']:.2f}, MAPE={unseen_m['mape']:.2f}%"
    )
