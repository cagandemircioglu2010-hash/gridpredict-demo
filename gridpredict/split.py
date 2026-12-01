"""Chronological train / validation / test split at day boundaries."""
from __future__ import annotations

import pandas as pd

from . import config
from .features import complete_days


def chronological_split(table: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Assign each row to train, validation or test by its calendar date.

    The fractions are applied to the days that contain at least one eligible
    row (so long data gaps do not distort the 70/15/15 proportions). Every
    calendar day belongs to exactly one split, so splits cannot overlap.
    """
    usable_days = pd.Index(sorted(table.loc[table["eligible"], "date"].unique()))
    n = len(usable_days)
    n_train = int(round(config.TRAIN_FRACTION * n))
    n_val = int(round(config.VALIDATION_FRACTION * n))
    train_end = usable_days[n_train - 1]
    val_end = usable_days[n_train + n_val - 1]

    table = table.copy()
    table["split"] = "test"
    table.loc[table["date"] <= val_end, "split"] = "validation"
    table.loc[table["date"] <= train_end, "split"] = "train"

    info = {"usable_days_total": int(n)}
    for name in ("train", "validation", "test"):
        part = table[table["split"] == name]
        eligible = part[part["eligible"]]
        info[name] = {
            "first_date": str(eligible["date"].min().date()),
            "last_date": str(eligible["date"].max().date()),
            "calendar_days": int(part["date"].nunique()),
            "days_with_eligible_rows": int(eligible["date"].nunique()),
            "hours_on_index": int(len(part)),
            "hours_with_valid_target": int(part["target_kw"].notna().sum()),
            "eligible_hours": int(len(eligible)),
            "complete_days": int(len(complete_days(part))),
        }
    info["fractions_of_usable_days"] = {
        name: round(info[name]["days_with_eligible_rows"] / n, 4)
        for name in ("train", "validation", "test")
    }
    return table, info


def assert_no_overlap(table: pd.DataFrame) -> None:
    """Every date is in one split and the splits follow each other in time."""
    per_date = table.groupby("date")["split"].nunique()
    if (per_date > 1).any():
        raise AssertionError("a calendar date appears in more than one split")
    bounds = table.groupby("split")["date"].agg(["min", "max"])
    if not (bounds.loc["train", "max"] < bounds.loc["validation", "min"]
            and bounds.loc["validation", "max"] < bounds.loc["test", "min"]):
        raise AssertionError("splits are not strictly chronological")
