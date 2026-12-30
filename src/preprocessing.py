from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import EQUIPMENT_MAP, MAX_RPM, MIN_RPM


def prepare_features(
    df: pd.DataFrame,
    weight_median: float | None = None,
    market_median: float | None = None,
    filter_target_outliers: bool = False,
) -> tuple[pd.DataFrame, float, float]:
    """Clean load records, impute missing values, and engineer model features."""
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])

    # Negative weights are sign/entry anomalies; treat <= 0 as missing and impute.
    out.loc[out["weight"] <= 0, "weight"] = np.nan
    if weight_median is None:
        weight_median = float(out["weight"].median())
    if market_median is None:
        market_median = float(out["market_index"].median())

    out["weight_missing"] = out["weight"].isna().astype(int)
    out["weight"] = out["weight"].fillna(weight_median)
    out["market_index_missing"] = out["market_index"].isna().astype(int)
    out["market_index"] = out["market_index"].fillna(market_median)

    out["month"] = out["date"].dt.month
    out["dayofweek"] = out["date"].dt.dayofweek
    out["dayofyear"] = out["date"].dt.dayofyear
    out["equipment_code"] = out["equipment"].map(EQUIPMENT_MAP).fillna(-1).astype(int)

    if filter_target_outliers and "posted_rate" in out.columns:
        rpm = out["posted_rate"] / out["distance"]
        out = out[(rpm >= MIN_RPM) & (rpm <= MAX_RPM)].copy()

    return out, weight_median, market_median


def build_december_inputs(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    market_median: float,
) -> pd.DataFrame:
    """Build the 31-row fixed-lane December 2025 table matching score.py constraints."""
    dates = pd.date_range("2025-12-01", "2025-12-31", freq="D")
    dec_daily_mkt = (
        val_df[val_df["date"] >= "2025-12-01"]
        .groupby("date")["market_index"]
        .mean()
        .to_dict()
    )

    lex_row = train_df[train_df["pickup"] == "Lexington"][["pickup_lat", "pickup_lon"]].iloc[0]
    fw_row = train_df[train_df["delivery"] == "Fort Wayne"][["delivery_lat", "delivery_lon"]].iloc[0]

    rows = []
    for d in dates:
        d_str = d.strftime("%Y-%m-%d")
        rows.append(
            {
                "pickup": "Lexington",
                "delivery": "Fort Wayne",
                "distance": 360.0,
                "equipment": "Dry Van",
                "weight": 32000.0,
                "date": d_str,
                "pickup_lat": float(lex_row["pickup_lat"]),
                "pickup_lon": float(lex_row["pickup_lon"]),
                "delivery_lat": float(fw_row["delivery_lat"]),
                "delivery_lon": float(fw_row["delivery_lon"]),
                "market_index": float(dec_daily_mkt.get(d_str, market_median)),
            }
        )
    return pd.DataFrame(rows)
