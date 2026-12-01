"""Forecast metrics and day-level bootstrap confidence intervals."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def mae(actual, predicted) -> float:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    return float(np.mean(np.abs(actual - predicted)))


def peak_hour(values24, tol: float = config.TIE_TOLERANCE_KW) -> int:
    """Hour of the daily maximum. Ties (within ``tol``) -> the earliest hour."""
    values24 = np.asarray(values24, dtype=float)
    return int(np.flatnonzero(values24 >= values24.max() - tol)[0])


def peak_hit(predicted24, actual24, window_h: int = config.PEAK_HIT_WINDOW_H) -> bool:
    """Predicted peak within +-``window_h`` clock hours of the actual peak, same date.

    No wrap-around: 23:00 vs 00:00 of the same date are 23 hours apart.
    """
    return abs(peak_hour(predicted24) - peak_hour(actual24)) <= window_h


def daily_frame(rows: pd.DataFrame, methods) -> pd.DataFrame:
    """Per-day sums of absolute error, used by the bootstrap."""
    out = {"n_hours": rows.groupby("date").size()}
    for m in methods:
        err = (rows["target_kw"] - rows[f"pred_{m}"]).abs()
        out[f"abs_err_{m}"] = err.groupby(rows["date"]).sum()
    return pd.DataFrame(out)


def bootstrap_days(per_day: pd.DataFrame, statistic, n_boot: int = config.N_BOOTSTRAP,
                   seed: int = config.SEED) -> dict:
    """Resample whole days with replacement; return a 95 % percentile interval.

    Resampling days (not hours) keeps the strong within-day correlation intact.
    """
    rng = np.random.default_rng(seed)
    n = len(per_day)
    values = np.empty(n_boot)
    for b in range(n_boot):
        sample = per_day.iloc[rng.integers(0, n, n)]
        values[b] = statistic(sample)
    point = float(statistic(per_day))
    return {
        "estimate": point,
        "ci95_low": float(np.percentile(values, 2.5)),
        "ci95_high": float(np.percentile(values, 97.5)),
        "share_of_resamples_below_zero": float(np.mean(values < 0)),
        "n_days": int(n),
        "n_resamples": int(n_boot),
    }


def bootstrap_mean_ci(values, n_boot: int = config.N_BOOTSTRAP, seed: int = config.SEED) -> tuple[float, float]:
    """95 % percentile interval of a mean, resampling days (vectorised)."""
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), (n_boot, len(values)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
