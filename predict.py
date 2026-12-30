from __future__ import annotations

import argparse

import joblib
import numpy as np
import pandas as pd

from src.config import FEATURE_COLUMNS, MODEL_PATH
from src.preprocessing import prepare_features


def predict_single(
    artifact: dict,
    pickup: str,
    delivery: str,
    distance: float,
    equipment: str,
    weight: float,
    date: str,
    market_index: float | None = None,
    pickup_lat: float | None = None,
    pickup_lon: float | None = None,
    delivery_lat: float | None = None,
    delivery_lon: float | None = None,
) -> float:
    """Predict freight rate ($) for a single new load."""
    city_coords = artifact["city_coords"]
    all_lats = [v[0] for v in city_coords.values()]
    all_lons = [v[1] for v in city_coords.values()]
    default_lat = float(np.median(all_lats))
    default_lon = float(np.median(all_lons))

    p_lat, p_lon = city_coords.get(pickup, (default_lat, default_lon))
    d_lat, d_lon = city_coords.get(delivery, (default_lat, default_lon))

    row = pd.DataFrame(
        [
            {
                "pickup": pickup,
                "delivery": delivery,
                "pickup_lat": pickup_lat if pickup_lat is not None else p_lat,
                "pickup_lon": pickup_lon if pickup_lon is not None else p_lon,
                "delivery_lat": delivery_lat if delivery_lat is not None else d_lat,
                "delivery_lon": delivery_lon if delivery_lon is not None else d_lon,
                "distance": distance,
                "equipment": equipment,
                "weight": weight,
                "date": date,
                "market_index": market_index if market_index is not None else np.nan,
            }
        ]
    )

    feat, _, _ = prepare_features(
        row,
        weight_median=artifact["weight_median"],
        market_median=artifact["market_median"],
    )
    pred = float(np.clip(artifact["model"].predict(feat[FEATURE_COLUMNS])[0], 1.0, None))
    return round(pred, 2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict freight rate for new load inputs.")
    parser.add_argument("--pickup", required=True, help="Pickup city name (e.g. Lexington)")
    parser.add_argument("--delivery", required=True, help="Delivery city name (e.g. Fort Wayne)")
    parser.add_argument("--distance", type=float, required=True, help="Distance in miles")
    parser.add_argument("--equipment", default="Dry Van", choices=["Dry Van", "Flatbed", "Reefer"])
    parser.add_argument("--weight", type=float, default=32000.0, help="Load weight in lb")
    parser.add_argument("--date", required=True, help="Pickup date (YYYY-MM-DD)")
    parser.add_argument("--market-index", type=float, default=None, help="Optional market index")
    parser.add_argument("--pickup-lat", type=float, default=None)
    parser.add_argument("--pickup-lon", type=float, default=None)
    parser.add_argument("--delivery-lat", type=float, default=None)
    parser.add_argument("--delivery-lon", type=float, default=None)
    args = parser.parse_args()

    if not MODEL_PATH.is_file():
        raise SystemExit(f"Model not found at {MODEL_PATH}. Run `python train.py` first.")

    artifact = joblib.load(MODEL_PATH)
    rate = predict_single(
        artifact=artifact,
        pickup=args.pickup,
        delivery=args.delivery,
        distance=args.distance,
        equipment=args.equipment,
        weight=args.weight,
        date=args.date,
        market_index=args.market_index,
        pickup_lat=args.pickup_lat,
        pickup_lon=args.pickup_lon,
        delivery_lat=args.delivery_lat,
        delivery_lon=args.delivery_lon,
    )
    print(f"Predicted Freight Rate: ${rate:.2f}")


if __name__ == "__main__":
    main()
