"""Leakage-safe forecast features for a forecast issued at 00:00.

All 24 forecasts for date D are issued together at D 00:00. A feature for
target hour ``t`` on date D may only use measurements from hours that ended
before D 00:00. Every lag here is a whole number of days (24 h ... 168 h), so
its source hour always lies on D-1 or earlier, whatever the target hour.

Two implementations exist on purpose:

* :func:`build_feature_table` - vectorised, used for training and evaluation.
* :func:`features_as_of` - recomputes one day's features from a history that
  has been *cut* at midnight. The verification step checks both agree, which
  proves the vectorised table cannot see the target day.
"""
from __future__ import annotations

import warnings
from datetime import date, timedelta

import numpy as np
import pandas as pd

from . import config
from .data import assert_continuous_hourly


# ------------------------------------------------------------------ holidays
def _easter_sunday(year: int) -> date:
    """Anonymous Gregorian algorithm (Meeus/Jones/Butcher)."""
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month, day = divmod(h + l - 7 * m + 114, 31)
    return date(year, month, day + 1)


def french_public_holidays(years) -> set[date]:
    """The 11 national public holidays in metropolitan France."""
    days: set[date] = set()
    for y in years:
        easter = _easter_sunday(y)
        days |= {
            date(y, 1, 1), date(y, 5, 1), date(y, 5, 8), date(y, 7, 14),
            date(y, 8, 15), date(y, 11, 1), date(y, 11, 11), date(y, 12, 25),
            easter + timedelta(days=1),    # Easter Monday
            easter + timedelta(days=39),   # Ascension Thursday
            easter + timedelta(days=50),   # Whit Monday
        }
    return days


# ------------------------------------------------------------------ vectorised
def _shift_hours(series: pd.Series, hours: int) -> pd.Series:
    """Value recorded ``hours`` clock hours earlier (time-based, not row-based)."""
    return series.shift(hours, freq="h").reindex(series.index)


def build_feature_table(hourly: pd.DataFrame) -> pd.DataFrame:
    """One row per target hour with features, target and eligibility flags."""
    assert_continuous_hourly(hourly.index)
    y = hourly["power_kw"]
    idx = y.index

    table = pd.DataFrame(index=idx)
    table["date"] = idx.normalize()
    table["hour"] = idx.hour
    table["day_of_week"] = idx.day_of_week
    table["month"] = idx.month
    table["target_kw"] = y

    table["lag_24h"] = _shift_hours(y, 24)
    table["lag_168h"] = _shift_hours(y, 168)
    same_hour = pd.concat([_shift_hours(y, 24 * k) for k in range(1, 8)], axis=1)
    n_valid = same_hour.notna().sum(axis=1)
    table["n_valid_same_hour_7d"] = n_valid
    table["mean_same_hour_7d"] = same_hour.mean(axis=1).where(n_valid >= config.MEAN7_MIN_VALID)
    # retrospective benchmark input (v1.2); not a Random Forest feature
    table["median_same_hour_7d"] = same_hour.median(axis=1).where(n_valid >= config.MEAN7_MIN_VALID)

    # ---- exploratory extended features (all known at the midnight issue time)
    holidays = french_public_holidays(range(idx.year.min(), idx.year.max() + 1))
    table["is_holiday"] = np.array([d.date() in holidays for d in table["date"]], dtype=int)
    daily = y.groupby(idx.normalize())
    day_mean = daily.mean().where(daily.count() == 24)      # complete days only
    table["prev_day_mean"] = (table["date"] - pd.Timedelta(days=1)).map(day_mean).to_numpy()
    last_hour_of_prev_day = table["date"] - pd.Timedelta(hours=1)    # D-1 23:00
    table["last_known_kw"] = last_hour_of_prev_day.map(y).to_numpy()

    table["features_complete"] = table[config.FEATURES].notna().all(axis=1)
    table["eligible"] = table["features_complete"] & table["target_kw"].notna()
    table["extended_complete"] = table[config.EXTENDED_FEATURES].notna().all(axis=1)
    return table


def complete_days(rows: pd.DataFrame) -> pd.Index:
    """Dates on which all 24 hours are eligible (needed for peaks and scheduling)."""
    counts = rows.loc[rows["eligible"]].groupby("date").size()
    return counts.index[counts == 24]


# ------------------------------------------------------------------ as-of check
def features_as_of(history: pd.Series, target_date) -> pd.DataFrame:
    """Recompute the main features for one date from data strictly before 00:00.

    ``history`` may contain the future; it is cut here before anything is read.
    """
    issue_time = pd.Timestamp(target_date).normalize()
    past = history[history.index < issue_time]
    hours = pd.date_range(issue_time, periods=24, freq="h")

    def lookup(offsets_h: int) -> np.ndarray:
        return past.reindex(hours - pd.Timedelta(hours=offsets_h)).to_numpy()

    same_hour = np.column_stack([lookup(24 * k) for k in range(1, 8)])
    n_valid = np.sum(~np.isnan(same_hour), axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)   # all-NaN rows
        mean7 = np.where(n_valid >= config.MEAN7_MIN_VALID, np.nanmean(same_hour, axis=1), np.nan)
        median7 = np.where(n_valid >= config.MEAN7_MIN_VALID, np.nanmedian(same_hour, axis=1), np.nan)
    return pd.DataFrame(
        {
            "hour": hours.hour,
            "day_of_week": hours.day_of_week,
            "month": hours.month,
            "lag_24h": lookup(24),
            "lag_168h": lookup(168),
            "mean_same_hour_7d": mean7,
            "median_same_hour_7d": median7,
        },
        index=hours,
    )
