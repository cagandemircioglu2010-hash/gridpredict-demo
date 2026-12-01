"""Forecasting methods: seasonal-naive baselines, 7-day benchmarks and a Random Forest."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from . import config


def previous_day(rows: pd.DataFrame) -> np.ndarray:
    """Same clock hour, 24 hours earlier."""
    return rows["lag_24h"].to_numpy(dtype=float)


def previous_week(rows: pd.DataFrame) -> np.ndarray:
    """Same clock hour, 168 hours (7 days) earlier."""
    return rows["lag_168h"].to_numpy(dtype=float)


def same_hour_mean_7d(rows: pd.DataFrame) -> np.ndarray:
    """Mean of the same clock hour over the 7 days before midnight (>= 4 valid)."""
    return rows["mean_same_hour_7d"].to_numpy(dtype=float)


def same_hour_median_7d(rows: pd.DataFrame) -> np.ndarray:
    """Median of the same clock hour over the 7 days before midnight (>= 4 valid).

    Robust to one unusual day (a party, a holiday) in the past week.
    """
    return rows["median_same_hour_7d"].to_numpy(dtype=float)


NAIVE = {
    "previous_day": previous_day,
    "previous_week": previous_week,
    "same_hour_mean_7d": same_hour_mean_7d,
    "same_hour_median_7d": same_hour_median_7d,
}


def make_forest(max_depth: int) -> RandomForestRegressor:
    return RandomForestRegressor(
        n_estimators=config.N_TREES,
        max_depth=max_depth,
        random_state=config.SEED,
        n_jobs=-1,
    )


def fit_forest(rows: pd.DataFrame, max_depth: int, features=None) -> RandomForestRegressor:
    features = list(features or config.FEATURES)
    model = make_forest(max_depth)
    model.fit(rows[features].to_numpy(dtype=float), rows["target_kw"].to_numpy(dtype=float))
    model.feature_names_used_ = features  # remembered for prediction
    return model


def predict_forest(model: RandomForestRegressor, rows: pd.DataFrame) -> np.ndarray:
    return model.predict(rows[model.feature_names_used_].to_numpy(dtype=float))


def select_depth(train: pd.DataFrame, validation: pd.DataFrame, features=None) -> dict:
    """Fit one forest per candidate depth on train; pick the lowest validation MAE.

    Ties (identical MAE) go to the shallower, simpler forest.
    """
    results = []
    for depth in config.CANDIDATE_DEPTHS:
        model = fit_forest(train, depth, features)
        pred = predict_forest(model, validation)
        mae = float(np.mean(np.abs(validation["target_kw"].to_numpy() - pred)))
        results.append({"max_depth": depth, "validation_mae_kw": mae})
    best = min(results, key=lambda r: (r["validation_mae_kw"], r["max_depth"]))
    return {"candidates": results, "selected_depth": best["max_depth"]}


def conformal_halfwidths(residuals: pd.Series, hours: pd.Series, level: float) -> dict[int, float]:
    """Half-width of an empirical hourly error band, one per clock hour.

    Each half-width is the ceil((n+1)*level)/n quantile of the absolute
    validation residuals at that clock hour. The band *targets* ``level``
    coverage; it carries no formal guarantee for the test period (errors are
    not exchangeable across seasons), so the realised test coverage is always
    reported next to it.
    """
    widths = {}
    for h, res in pd.DataFrame({"r": residuals.abs(), "h": hours}).groupby("h")["r"]:
        n = len(res)
        q = min(1.0, np.ceil((n + 1) * level) / n)
        widths[int(h)] = float(np.quantile(res.to_numpy(), q, method="higher"))
    return widths
