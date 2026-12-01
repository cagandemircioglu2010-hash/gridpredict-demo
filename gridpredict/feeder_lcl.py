"""Feeder test on London smart meters: 10 groups of 100 real homes, with random-staggering baselines.

Data: Low Carbon London smart meter data (refactored), 2013, households on the flat ("Std") tariff,
half-hourly kWh; Tindemans (2023), 4TU.ResearchData, doi:10.4121/fbbe775b-48d8-469f-a39b-b64488bfd6fd.v1,
CC BY 4.0 (data released by UK Power Networks). The raw file is not stored in the repository.

Protocol (written before the first run, not changed afterwards):

* Hourly kW = sum of the two half-hour kWh readings of a clock hour (both must exist). Timestamps are
  GMT and are converted to London local time; the two daylight-saving change days are excluded.
* Homes: households with at least 90 % valid hourly values in 2013. They are shuffled with seed 2026; the
  first 1,000 form 10 "feeders" of 100 homes each (a feeder here is a group of homes, not a mapped
  network).
* Forecast: the same frozen 7-day same-hour median used everywhere else (>= 4 valid values per hour).
* Appliance: 1 kW x 2 h, allowed 18-24, usual start 18.00 (the scenario used in France and Germany).
  Each home uses it on a random 4 of every 7 days (independent draws, seed 7); the same draws are used
  for every plan.
* Plans: usual 18.00; fixed 22.00 timer; GridPredict flexibility rule (unchanged); two random-staggering
  baselines that need no forecast: start drawn uniformly from 18-22 ("random_all") and from 21-22
  ("random_late"), seed 11, independent per home-day.
* A feeder-day counts if at least 90 of its 100 homes have a complete day and a complete forecast; only
  those homes are summed, identically for every plan.
* Measure: the feeder's daily peak of the summed hourly load (kW). Differences between plans are
  averaged over feeder-days with a 95 % bootstrap interval over days (2,000 resamples, seed 3).

    .venv/bin/python -m gridpredict.feeder_lcl PATH/LCL_2013_kWh.csv.zip
"""
from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, flexibility, scheduling

PLANS = ("usual", "timer", "random_all", "random_late", "flexibility")
SOURCE = ("Tindemans, S. (2023). Low Carbon London smart meter data (refactored). 4TU.ResearchData. "
          "https://doi.org/10.4121/fbbe775b-48d8-469f-a39b-b64488bfd6fd.v1 · CC BY 4.0 · data released by UK Power "
          "Networks")
N_FEEDERS, HOMES_PER_FEEDER, MIN_VALID_SHARE, MIN_HOMES_PER_DAY, USE_PROB = 10, 100, 0.90, 90, 4 / 7


def hourly_local(raw: pd.DataFrame) -> pd.DataFrame:
    """Half-hourly kWh (GMT, stamped at the end of each half hour) -> hourly mean kW on the London clock."""
    t = pd.to_datetime(raw.pop("DateTime")) - pd.Timedelta(minutes=30)          # start of each half hour
    raw.index = t.dt.floor("h")
    hourly = raw.groupby(level=0).sum(min_count=2)                                # both halves must exist
    local = hourly.index.tz_localize("UTC").tz_convert("Europe/London").tz_localize(None)
    hourly.index = local
    days = hourly.index.normalize()
    counts = pd.Series(days).value_counts()
    keep = ~hourly.index.duplicated(keep=False) & days.isin(counts[counts == 24].index)
    return hourly[keep]


def to_cube(hourly: pd.DataFrame) -> tuple[np.ndarray, pd.DatetimeIndex]:
    """homes x calendar days x 24 hours; days that are missing (DST changes) stay NaN."""
    cal = pd.date_range(hourly.index.min().normalize(), hourly.index.max().normalize(), freq="D")
    full = hourly.reindex(pd.date_range(cal[0], periods=len(cal) * 24, freq="h"))
    cube = full.to_numpy(dtype=float).T.reshape(hourly.shape[1], len(cal), 24)
    return cube, cal


def median_forecasts(cube: np.ndarray) -> np.ndarray:
    """Same rule as ``own_data.median_forecast``: median of the same hour on the previous 7 days (>= 4 valid)."""
    homes, days, _ = cube.shape
    out = np.full_like(cube, np.nan)
    for d in range(7, days):
        window = cube[:, d - 7:d, :]
        n = np.sum(~np.isnan(window), axis=1)
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                med = np.nanmedian(window, axis=1)
        out[:, d, :] = np.where(n >= config.MEAN7_MIN_VALID, med, np.nan)
    return out


def starts_for(fc: np.ndarray, r_all: int, r_late: int) -> dict:
    p = flexibility.plans(fc)
    return {"usual": p["usual"]["start"], "timer": p["timer"]["start"], "flexibility": p["flexibility"]["start"],
            "random_all": r_all, "random_late": r_late}


def evaluate(cube: np.ndarray, cal: pd.DatetimeIndex, homes: list[str]) -> tuple[dict, pd.DataFrame]:
    fc = median_forecasts(cube)
    use = np.random.default_rng(7).random(cube.shape[:2]) < USE_PROB
    rng = np.random.default_rng(11)
    r_all = rng.integers(18, 23, size=cube.shape[:2])
    r_late = rng.integers(21, 23, size=cube.shape[:2])
    ok = np.isfinite(cube).all(axis=2) & np.isfinite(fc).all(axis=2)
    S = flexibility.SCENARIO
    profiles = {s: scheduling.appliance_profile(s, S) for s in S.valid_starts}
    rows = []
    for f in range(N_FEEDERS):
        idx = np.arange(f * HOMES_PER_FEEDER, (f + 1) * HOMES_PER_FEEDER)
        for d in range(7, len(cal)):
            members = idx[ok[idx, d]]
            if len(members) < MIN_HOMES_PER_DAY:
                continue
            base = cube[members, d, :].sum(axis=0)
            added = {p: np.zeros(24) for p in PLANS}
            shifted = dict.fromkeys(PLANS, 0.0)
            for h in members:
                if not use[h, d]:
                    continue
                st = starts_for(fc[h, d], int(r_all[h, d]), int(r_late[h, d]))
                for p in PLANS:
                    added[p] += profiles[st[p]]
                    shifted[p] += flexibility.busy_energy(18) - flexibility.busy_energy(st[p])
            row = {"feeder": f + 1, "date": str(cal[d].date()), "homes": int(len(members)),
                   "appliance_runs": int(use[members, d].sum())}
            for p in PLANS:
                total = base + added[p]
                row[f"{p}_peak_kw"] = float(total.max())
                row[f"{p}_peak_hour"] = int(total.argmax())
                row[f"{p}_shifted_kwh"] = shifted[p]
            rows.append(row)
    days = pd.DataFrame(rows)
    rng_b = np.random.default_rng(3)

    def ci(x):
        boots = [rng_b.choice(x, size=len(x), replace=True).mean() for _ in range(config.N_BOOTSTRAP)]
        return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))

    comp = {}
    for other in ("usual", "timer", "random_all", "random_late"):
        diff = (days[f"{other}_peak_kw"] - days["flexibility_peak_kw"]).to_numpy()
        lo, hi = ci(diff)
        comp[other] = {"mean_kw": float(diff.mean()), "ci95_low_kw": lo, "ci95_high_kw": hi,
                       "feeder_days_flexibility_lower": int((diff > 1e-6).sum()),
                       "feeder_days_flexibility_higher": int((diff < -1e-6).sum()),
                       "feeders_flexibility_lower_on_average": int(
                           (days.assign(d=diff).groupby("feeder")["d"].mean() > 0).sum())}
    summary = {
        "source": SOURCE, "protocol": __doc__.split("Protocol")[1].split("    .venv")[0].strip(),
        "homes": len(homes), "feeders": N_FEEDERS, "homes_per_feeder": HOMES_PER_FEEDER,
        "feeder_days": int(len(days)), "mean_homes_per_feeder_day": float(days["homes"].mean()),
        "mean_appliance_runs_per_feeder_day": float(days["appliance_runs"].mean()),
        "plans": {p: {"mean_feeder_peak_kw": float(days[f"{p}_peak_kw"].mean()),
                      "mean_shifted_kwh_per_feeder_day": float(days[f"{p}_shifted_kwh"].mean()),
                      "peak_hour_counts": {str(h): int(n) for h, n in
                                           days[f"{p}_peak_hour"].value_counts().sort_index().items()}}
                  for p in PLANS},
        "others_minus_flexibility": comp,
    }
    return summary, days


def run(zip_path: Path, out_dir: Path = config.OUTPUT_DIR) -> dict:
    with zipfile.ZipFile(zip_path) as z, z.open(z.namelist()[0]) as f:
        raw = pd.read_csv(f, dtype={"DateTime": str}, low_memory=False)
    hourly = hourly_local(raw)
    valid = hourly.notna().mean()
    eligible = sorted(valid[valid >= MIN_VALID_SHARE].index)
    order = np.random.default_rng(2026).permutation(len(eligible))
    homes = [eligible[i] for i in order[: N_FEEDERS * HOMES_PER_FEEDER]]
    cube, cal = to_cube(hourly[homes])
    summary, days = evaluate(cube, cal, homes)
    summary["eligible_households"] = len(eligible)
    summary["raw_sha256"] = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    # mean feeder load profile per plan, for the figure
    fc = median_forecasts(cube)
    use = np.random.default_rng(7).random(cube.shape[:2]) < USE_PROB
    rng = np.random.default_rng(11)
    r_all = rng.integers(18, 23, size=cube.shape[:2])
    r_late = rng.integers(21, 23, size=cube.shape[:2])
    S = flexibility.SCENARIO
    prof = {p: np.zeros(24) for p in PLANS}
    n = 0
    ok = np.isfinite(cube).all(axis=2) & np.isfinite(fc).all(axis=2)
    for _, r in days.iterrows():
        f, d = int(r["feeder"]) - 1, int(cal.get_loc(pd.Timestamp(r["date"])))
        idx = np.arange(f * HOMES_PER_FEEDER, (f + 1) * HOMES_PER_FEEDER)
        members = idx[ok[idx, d]]
        base = cube[members, d, :].sum(axis=0)
        for p in PLANS:
            prof[p] += base
        for h in members:
            if use[h, d]:
                st = starts_for(fc[h, d], int(r_all[h, d]), int(r_late[h, d]))
                for p in PLANS:
                    prof[p] += scheduling.appliance_profile(st[p], S)
        n += 1
    summary["mean_feeder_profile_kw"] = {p: [float(v) for v in prof[p] / n] for p in PLANS}
    out_dir.mkdir(parents=True, exist_ok=True)
    days.to_csv(out_dir / "feeder_lcl_days.csv", index=False, float_format="%.4f")
    (out_dir / "feeder_lcl.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("zip_path", type=Path)
    s = run(ap.parse_args().zip_path)
    print(json.dumps({k: v for k, v in s.items() if k not in ("protocol", "mean_feeder_profile_kw")}, indent=1))
