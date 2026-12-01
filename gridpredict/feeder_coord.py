"""Coordinated start slots on 1,000 NEW London homes (holdout), against the plans of feeder_lcl.

Protocol (written and committed before the first run, not changed afterwards):

* Data, hourly conversion, eligibility (>= 90 % valid hours), forecast (7-day same-hour median), appliance
  (1 kW x 2 h, allowed 18-24, usual 18.00, used on a random 4 of 7 days, seed 7) and the group-day rule
  (>= 90 of 100 homes complete) are exactly those of ``feeder_lcl``.
* Homes: the same shuffled list (seed 2026) as ``feeder_lcl``, positions 1,000-1,999. None of these homes was
  used before. They form 10 new groups of 100.
* Plans compared on these homes: usual 18.00; fixed 22.00 timer; random start 18-22 (seed 11); the household
  flexibility rule (unchanged); and the new coordinated rule:
    - each home's safe starts are those whose forecast home peak is not above the forecast peak of its usual
      18.00 start (the same safety rule as the flexibility rule);
    - homes that run the appliance that day are visited in a random order (seed 5); each gets the safe start
      that gives the lowest forecast peak of the group's summed load so far (forecast loads of all homes
      plus the appliance blocks already assigned); ties go to less appliance energy inside the puant
      (17-22), then to the usual start, then to the earlier start;
    - only midnight forecasts are used; actual loads are used for scoring only.
* Primary outcomes: mean group daily peak of the actual summed load (kW) and appliance energy moved out of
  the puant (kWh/day). Success is declared only if the coordinated rule has a lower mean group peak than
  random start 18-22 (95 % bootstrap interval over group-days excludes 0) AND moves more energy out of the
  puant than random start 18-22. Both are reported whatever the outcome.
* Secondary outcome: a line-loss proxy, the daily sum over hours of the squared summed load (kW^2 h),
  relative to the usual 18.00 plan (resistive losses grow with the square of the current).
* Bootstrap: 2,000 resamples over group-days, seed 3.

    .venv/bin/python -m gridpredict.feeder_coord PATH/LCL_2013_kWh.csv.zip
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
from .feeder_lcl import (
    HOMES_PER_FEEDER,
    MIN_HOMES_PER_DAY,
    MIN_VALID_SHARE,
    N_FEEDERS,
    SOURCE,
    USE_PROB,
    hourly_local,
    median_forecasts,
    to_cube,
)

PLANS = ("usual", "timer", "random_all", "flexibility", "coordinated")
OFFSET = N_FEEDERS * HOMES_PER_FEEDER          # holdout starts after the 1,000 homes used by feeder_lcl
TOL = config.TIE_TOLERANCE_KW


def safe_starts(fc: np.ndarray) -> list[int]:
    peaks = scheduling.peaks_by_start(fc, flexibility.SCENARIO)
    usual = flexibility.SCENARIO.fixed_start
    return [s for s, p in peaks.items() if p <= peaks[usual] + TOL]


def coordinate(fcs: dict[int, np.ndarray], users: list[int], base: np.ndarray, rng) -> dict[int, int]:
    """Greedy slot assignment on midnight forecasts (see the protocol)."""
    S = flexibility.SCENARIO
    total = base.copy()
    out = {}
    for h in rng.permutation(users):
        best = None
        for s in safe_starts(fcs[h]):
            cand = total + scheduling.appliance_profile(s, S)
            key = (round(float(cand.max()), 9), flexibility.busy_energy(s), s != S.fixed_start, s)
            if best is None or key < best[0]:
                best = (key, s)
        out[int(h)] = best[1]
        total = total + scheduling.appliance_profile(best[1], S)
    return out


def evaluate(cube, cal, fc):
    S = flexibility.SCENARIO
    use = np.random.default_rng(7).random(cube.shape[:2]) < USE_PROB
    rng = np.random.default_rng(11)
    r_all = rng.integers(18, 23, size=cube.shape[:2])
    order_rng = np.random.default_rng(5)
    ok = np.isfinite(cube).all(axis=2) & np.isfinite(fc).all(axis=2)
    prof = {p: np.zeros(24) for p in PLANS}
    rows = []
    for f in range(N_FEEDERS):
        idx = np.arange(f * HOMES_PER_FEEDER, (f + 1) * HOMES_PER_FEEDER)
        for d in range(7, len(cal)):
            members = idx[ok[idx, d]]
            if len(members) < MIN_HOMES_PER_DAY:
                continue
            users = [int(h) for h in members if use[h, d]]
            starts = {p: {} for p in PLANS}
            for h in users:
                pl = flexibility.plans(fc[h, d])
                starts["usual"][h] = pl["usual"]["start"]
                starts["timer"][h] = pl["timer"]["start"]
                starts["flexibility"][h] = pl["flexibility"]["start"]
                starts["random_all"][h] = int(r_all[h, d])
            starts["coordinated"] = coordinate({h: fc[h, d] for h in users}, users, fc[members, d, :].sum(axis=0),
                                               order_rng)
            base = cube[members, d, :].sum(axis=0)
            row = {"feeder": f + 1, "date": str(cal[d].date()), "homes": int(len(members)), "appliance_runs": len(users)}
            for p in PLANS:
                total = base + sum((scheduling.appliance_profile(s, S) for s in starts[p].values()), np.zeros(24))
                prof[p] += total
                row[f"{p}_peak_kw"] = float(total.max())
                row[f"{p}_peak_hour"] = int(total.argmax())
                row[f"{p}_loss_proxy"] = float((total ** 2).sum())
                row[f"{p}_shifted_kwh"] = float(sum(flexibility.busy_energy(18) - flexibility.busy_energy(s)
                                                    for s in starts[p].values()))
            rows.append(row)
    days = pd.DataFrame(rows)
    rng_b = np.random.default_rng(3)

    def ci(x):
        boots = [rng_b.choice(x, size=len(x), replace=True).mean() for _ in range(config.N_BOOTSTRAP)]
        return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))

    comp = {}
    for other in ("usual", "timer", "random_all", "flexibility"):
        diff = (days[f"{other}_peak_kw"] - days["coordinated_peak_kw"]).to_numpy()
        lo, hi = ci(diff)
        comp[other] = {"mean_kw": float(diff.mean()), "ci95_low_kw": lo, "ci95_high_kw": hi,
                       "group_days_coordinated_lower": int((diff > 1e-6).sum()),
                       "group_days_coordinated_higher": int((diff < -1e-6).sum())}
    base_loss = days["usual_loss_proxy"].mean()
    summary = {
        "source": SOURCE, "protocol": __doc__.split("Protocol")[1].split("    .venv")[0].strip(),
        "homes": N_FEEDERS * HOMES_PER_FEEDER, "holdout_positions": [OFFSET, OFFSET + N_FEEDERS * HOMES_PER_FEEDER - 1],
        "group_days": int(len(days)),
        "plans": {p: {"mean_group_peak_kw": float(days[f"{p}_peak_kw"].mean()),
                      "mean_shifted_kwh_per_group_day": float(days[f"{p}_shifted_kwh"].mean()),
                      "loss_proxy_vs_usual": float(days[f"{p}_loss_proxy"].mean() / base_loss - 1),
                      "mean_group_profile_kw": [float(v) for v in prof[p] / len(days)]}
                  for p in PLANS},
        "others_minus_coordinated": comp,
    }
    r = comp["random_all"]
    summary["success"] = bool(r["ci95_low_kw"] > 0 and summary["plans"]["coordinated"]["mean_shifted_kwh_per_group_day"]
                              > summary["plans"]["random_all"]["mean_shifted_kwh_per_group_day"])
    return summary, days


def run(zip_path: Path, out_dir: Path = config.OUTPUT_DIR) -> dict:
    with zipfile.ZipFile(zip_path) as z, z.open(z.namelist()[0]) as f:
        raw = pd.read_csv(f, dtype={"DateTime": str}, low_memory=False)
    hourly = hourly_local(raw)
    valid = hourly.notna().mean()
    eligible = sorted(valid[valid >= MIN_VALID_SHARE].index)
    order = np.random.default_rng(2026).permutation(len(eligible))
    homes = [eligible[i] for i in order[OFFSET: OFFSET + N_FEEDERS * HOMES_PER_FEEDER]]
    cube, cal = to_cube(hourly[homes])
    summary, days = evaluate(cube, cal, median_forecasts(cube))
    summary["raw_sha256"] = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    out_dir.mkdir(parents=True, exist_ok=True)
    days.to_csv(out_dir / "feeder_coord_days.csv", index=False, float_format="%.4f")
    (out_dir / "feeder_coord.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("zip_path", type=Path)
    s = run(ap.parse_args().zip_path)
    print(json.dumps({k: v for k, v in s.items() if k not in ("protocol",)}, indent=1,
                     default=lambda o: o)[:6000])
