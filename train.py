from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

from src.config import (
    DECEMBER_INPUTS_PATH,
    FEATURE_COLUMNS,
    MODEL_PATH,
    PREDICTIONS_OUT_PATH,
    TEMPLATE_PATH,
    TRAIN_PATH,
    VAL_PATH,
)
from src.evaluate import run_validation_suite
from src.model import build_regressor
from src.preprocessing import build_december_inputs, prepare_features


def build_city_lookup(train_df: pd.DataFrame, val_df: pd.DataFrame) -> dict[str, tuple[float, float]]:
    """Build city -> (lat, lon) lookup from known training and validation cities."""
    combined = pd.concat(
        [
            train_df[["pickup", "pickup_lat", "pickup_lon"]].rename(columns={"pickup": "city", "pickup_lat": "lat", "pickup_lon": "lon"}),
            train_df[["delivery", "delivery_lat", "delivery_lon"]].rename(columns={"delivery": "city", "delivery_lat": "lat", "delivery_lon": "lon"}),
            val_df[["pickup", "pickup_lat", "pickup_lon"]].rename(columns={"pickup": "city", "pickup_lat": "lat", "pickup_lon": "lon"}),
            val_df[["delivery", "delivery_lat", "delivery_lon"]].rename(columns={"delivery": "city", "delivery_lat": "lat", "delivery_lon": "lon"}),
        ],
        ignore_index=True,
    ).drop_duplicates(subset=["city"])
    return {row["city"]: (float(row["lat"]), float(row["lon"])) for _, row in combined.iterrows()}


def main() -> None:
    train_df = pd.read_csv(TRAIN_PATH)
    val_df = pd.read_csv(VAL_PATH)
    template_df = pd.read_csv(TEMPLATE_PATH)

    run_validation_suite(train_df)

    # Retrain on full Jan-Oct 2025 development set after chronological validation
    full_tr, w_med, m_med = prepare_features(train_df, filter_target_outliers=True)
    full_val, _, _ = prepare_features(val_df, weight_median=w_med, market_median=m_med)

    final_model = build_regressor()
    final_model.fit(full_tr[FEATURE_COLUMNS], full_tr["posted_rate"])

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": final_model,
            "weight_median": w_med,
            "market_median": m_med,
            "city_coords": build_city_lookup(train_df, val_df),
        },
        MODEL_PATH,
    )
    print(f"\nSaved trained model artifact to {MODEL_PATH}")

    val_preds = np.clip(final_model.predict(full_val[FEATURE_COLUMNS]), 1.0, None)
    pred_map = dict(zip(full_val["load_id"], np.round(val_preds, 2)))

    out_val = template_df[["load_id"]].copy()
    out_val["predicted_rate"] = out_val["load_id"].map(pred_map)
    out_val.to_csv(PREDICTIONS_OUT_PATH, index=False)
    print(
        f"\nSaved {PREDICTIONS_OUT_PATH.name} ({len(out_val):,} rows, "
        f"mean=${out_val['predicted_rate'].mean():.2f}, "
        f"median=${out_val['predicted_rate'].median():.2f})"
    )

    dec_raw = build_december_inputs(train_df, val_df, m_med)
    dec_feat, _, _ = prepare_features(dec_raw, weight_median=w_med, market_median=m_med)
    dec_preds = np.clip(final_model.predict(dec_feat[FEATURE_COLUMNS]), 1.0, None)

    dec_out = dec_raw[["pickup", "delivery", "distance", "equipment", "weight", "date"]].copy()
    dec_out["predicted_rate"] = np.round(dec_preds, 2)
    dec_out.to_csv(DECEMBER_INPUTS_PATH, index=False)
    print(
        f"Saved {DECEMBER_INPUTS_PATH} ({len(dec_out)} rows, "
        f"min=${dec_out['predicted_rate'].min():.2f}, "
        f"max=${dec_out['predicted_rate'].max():.2f})"
    )


if __name__ == "__main__":
    main()
