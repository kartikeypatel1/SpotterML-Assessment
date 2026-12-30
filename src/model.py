from __future__ import annotations

from sklearn.ensemble import HistGradientBoostingRegressor

from src.config import RANDOM_STATE


def build_regressor() -> HistGradientBoostingRegressor:
    """Return the configured HistGradientBoostingRegressor model."""
    return HistGradientBoostingRegressor(
        max_iter=300,
        learning_rate=0.05,
        max_depth=6,
        min_samples_leaf=20,
        random_state=RANDOM_STATE,
    )
