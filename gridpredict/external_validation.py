"""Frozen portable median and flexibility rule on the six OPSD residential imports."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import flexibility, metrics, own_data, scheduling

PLANS = ("usual", "timer", "peak", "flexibility")


def aggregate(store: dict, min_homes: int = 3) -> tuple[dict, pd.DataFrame]:
    """Add the homes of each day together, as a small low-voltage feeder would see them.

    ``store`` maps date -> {home: (actual 24 h kW, {plan: start hour})}. Every home runs the same 1 kW x 2 h
    appliance at the start its plan chose; the summary compares the daily peak of the summed load.
    Added in v1.5 after the per-home results were known; the rule itself was not changed.
    """
    rows, profiles = [], {p: [] for p in PLANS}
    for date, homes in sorted(store.items()):
        if len(homes) < min_homes:
            continue
        row = {"date": date, "homes": len(homes)}
        for plan in PLANS:
            total = sum(a + scheduling.appliance_profile(st[plan], flexibility.SCENARIO) for a, st in homes.values())
            row[f"{plan}_peak_kw"] = float(total.max())
            row[f"{plan}_peak_hour"] = int(total.argmax())
            profiles[plan].append(total)
        rows.append(row)
    days = pd.DataFrame(rows)
    gap = (days["timer_peak_kw"] - days["flexibility_peak_kw"]).to_numpy()
    lo, hi = metrics.bootstrap_mean_ci(gap)
    summary = {
        "note": "Sum of the homes measured on each day (a small group, not a real feeder); same appliance in every "
                "home; metric added after the per-home results were known, rule unchanged.",
        "min_homes": min_homes, "days": int(len(days)), "mean_homes": float(days["homes"].mean()),
        "plans": {plan: {"mean_peak_kw": float(days[f"{plan}_peak_kw"].mean()),
                         "peak_hour_counts": {str(h): int(n) for h, n in
                                              days[f"{plan}_peak_hour"].value_counts().sort_index().items()},
                         "mean_profile_kw": [float(v) for v in np.mean(profiles[plan], axis=0)]}
                  for plan in PLANS},
        "timer_minus_flexibility_kw": float(gap.mean()), "ci95_low_kw": lo, "ci95_high_kw": hi,
        "days_flexibility_lower": int((gap > 1e-6).sum()), "days_flexibility_higher": int((gap < -1e-6).sum()),
    }
    return summary, days


def evaluate(raw_path: Path, out_dir: Path) -> dict:
    data = pd.read_csv(raw_path)
    utc = pd.to_datetime(data["utc_timestamp"], utc=True)
    if utc.duplicated().any() or not utc.diff().iloc[1:].eq(pd.Timedelta(hours=1)).all():
        raise ValueError("Expected continuous hourly UTC meter readings")
    local = utc.dt.tz_convert("Europe/Berlin").dt.tz_localize(None)
    duplicated = local.duplicated(keep=False).to_numpy()
    dates = local.dt.normalize()
    dst = set(dates[duplicated]) | set(dates[dates.map(dates.value_counts()) != 24])
    rows = []
    counts = {}
    store: dict = {}
    for i in range(1, 7):
        col = f"DE_KN_residential{i}_grid_import"
        meter = pd.to_numeric(data[col], errors="coerce")
        flags = data["interpolated"].fillna("").str.contains(col, regex=False)
        # Both boundaries of the cumulative meter interval must be observed.
        diff = (meter.shift(-1) - meter).where(~flags & ~flags.shift(-1, fill_value=True))
        diff = diff.where(diff >= 0)
        clean = pd.Series(diff.to_numpy()[~duplicated], index=pd.DatetimeIndex(local[~duplicated]), name="power_kw")
        clean.loc[clean.index.normalize().isin(dst)] = np.nan
        clean = clean.sort_index()
        n_y = 0
        for day in pd.date_range("2017-01-08", "2017-12-31"):
            idx = pd.date_range(day, periods=24, freq="h")
            actual = clean.reindex(idx).to_numpy()
            yd = clean.reindex(idx - pd.Timedelta(days=1)).to_numpy()
            forecast = own_data.median_forecast(clean, day)
            if not np.isfinite(actual).all() or not np.isfinite(yd).all() or not forecast["complete"]:
                continue
            f = forecast["forecast_kw"]
            row = {"household": i, "date": str(day.date()),
                   "median_mae_kw": float(np.mean(np.abs(f-actual))),
                   "yesterday_mae_kw": float(np.mean(np.abs(yd-actual)))}
            starts = {}
            for p in flexibility.evaluate_day(f, actual, str(day.date())):
                k = p["plan"]
                row[f"{k}_shifted_kwh"] = p["shifted_kwh"]
                row[f"{k}_improvement_kw"] = p["peak_improvement_kw"]
                starts[k] = p["start"]
            store.setdefault(str(day.date()), {})[i] = (actual, starts)
            rows.append(row)
            n_y += 1
        counts[str(i)] = {"scorable_days": n_y, "valid_hourly_import": int(clean.notna().sum()),
                          "missing_hourly_import": int(clean.isna().sum())}
    days = pd.DataFrame(rows)

    def summary(g):
        rec = {"days": int(len(g)), "median_mae_kw": float(g.median_mae_kw.mean()),
               "yesterday_mae_kw": float(g.yesterday_mae_kw.mean())}
        for plan in ("timer", "peak", "flexibility"):
            imp = g[f"{plan}_improvement_kw"]
            rec[plan] = {"shifted_kwh": float(g[f"{plan}_shifted_kwh"].sum()),
                         "mean_peak_improvement_kw": float(imp.mean()),
                         "days_worsened": int((imp < -1e-6).sum()),
                         "days_improved": int((imp > 1e-6).sum())}
        return rec

    result = {"source": "Open Power System Data 2020. Data Package Household Data, 2020-04-15 (CoSSMic); CC BY",
              "source_url": "https://data.open-power-system-data.org/household_data/2020-04-15/",
              "raw_sha256": hashlib.sha256(raw_path.read_bytes()).hexdigest(),
              "unit": "Hourly grid import kW (difference of cumulative kWh). May differ from total demand with PV.",
              "period": "2017-01-08 through 2017-12-31 (local clock), 7 days of warm-up; 23/25-hour days excluded",
              "rule": "Frozen seven-day median (>=4), busy window = tariff peak period (puant) 17–22, 18–24 permission",
              "counts": counts, "households": {str(k): summary(g) for k, g in days.groupby("household")},
              "pooled_household_days": summary(days)}
    result["aggregate"], agg_days = aggregate(store)
    out_dir.mkdir(parents=True, exist_ok=True)
    days.to_csv(out_dir / "external_validation_days.csv", index=False, float_format="%.6f")
    agg_days.to_csv(out_dir / "external_aggregate_days.csv", index=False, float_format="%.6f")
    (out_dir / "external_validation.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    print(json.dumps(evaluate(args.raw, args.out), indent=2, ensure_ascii=False))
