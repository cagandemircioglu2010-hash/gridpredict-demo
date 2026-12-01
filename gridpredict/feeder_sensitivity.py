"""Sensitivity of the coordinated result on the same 1,000 holdout London homes (added AFTER the pre-registered
test in ``feeder_coord``; not pre-registered, the rules themselves are unchanged).

Each variant changes one assumption of the main test and reports the same plans:

* ``base``: the main test, recomputed (must reproduce ``feeder_coord``).
* ``no_intent``: the coordinator does not know which homes will run the appliance tomorrow. Every
  participating home gets a slot; in the greedy step each home's block counts with the usage probability
  (4/7). Only homes that actually run use their slot.
* ``accept_10`` / ``accept_30`` / ``accept_50``: only this share of homes takes part (drawn once per home,
  seed 13). The others keep their usual start in every plan; the coordinator adds their expected usual
  block (4/7 x appliance at the usual start) to the group forecast. Participants declare tomorrow's use
  (an "I will run it tomorrow" button), as in the main test.
* ``varied_usual``: each home's usual start is drawn once from 18, 19, 20 or 21 (seed 17) instead of all
  homes at 18.00. Safety and shifted energy are measured against each home's own usual start.
* ``varied_accept_30`` / ``varied_accept_50``: varied usual starts and 30 % / 50 % participation together.
* ``small_cycle``: a 1 kWh cycle (0.5 kW x 2 h, a typical washing-machine cycle) instead of 2 kWh.

Every variant also reports a forecast-free baseline, ``even_stagger``: participating homes that run the appliance are
spread evenly over the starts 18-22 by home number, rotated by one slot each day (no forecast, no safety check).
Besides the 100-home group peaks, each variant reports the true peak of all 1,000 homes added together
(``combined_1000``), on the days when all ten groups are complete.

Data, homes, forecasts, usage draws (seed 7), random starts (seed 11), greedy order (seed 5) and the bootstrap
(2,000 resamples, seed 3) are those of ``feeder_coord``.

    .venv/bin/python -m gridpredict.feeder_sensitivity PATH/LCL_2013_kWh.csv.zip
"""
from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, flexibility
from .feeder_coord import OFFSET
from .feeder_lcl import (
    HOMES_PER_FEEDER,
    MIN_HOMES_PER_DAY,
    MIN_VALID_SHARE,
    N_FEEDERS,
    USE_PROB,
    hourly_local,
    median_forecasts,
    to_cube,
)

PLANS = ("usual", "timer", "random_all", "even_stagger", "flexibility", "coordinated")
STARTS = tuple(range(18, 23))
TOL = config.TIE_TOLERANCE_KW
B0, B1 = flexibility.BUSY_START, flexibility.BUSY_END
VARIANTS = {
    "base": {},
    "no_intent": {"intent": False},
    "accept_10": {"accept": 0.1},
    "accept_30": {"accept": 0.3},
    "accept_50": {"accept": 0.5},
    "varied_usual": {"varied_usual": True},
    "varied_accept_30": {"varied_usual": True, "accept": 0.3},
    "varied_accept_50": {"varied_usual": True, "accept": 0.5},
    "small_cycle": {"power": 0.5},
}


def block(start: int, power: float) -> np.ndarray:
    out = np.zeros(24)
    out[start:start + 2] = power
    return out


def busy(start: int, power: float) -> float:
    return float(block(start, power)[B0:B1].sum())


def safe(fc: np.ndarray, usual: int, power: float) -> tuple[list[int], dict[int, float]]:
    peaks = {s: float((fc + block(s, power)).max()) for s in STARTS}
    return [s for s in STARTS if peaks[s] <= peaks[usual] + TOL], peaks


def rule_start(fc: np.ndarray, usual: int, power: float) -> int:
    ok, peaks = safe(fc, usual, power)
    return min(ok, key=lambda s: (busy(s, power), peaks[s], s != usual, s))


def greedy(fcs, homes, usual, weight, base, power, rng) -> dict[int, int]:
    total = base.copy()
    out = {}
    for h in rng.permutation(homes):
        best = None
        for s in safe(fcs[h], usual[h], power)[0]:
            cand = total + weight * block(s, power)
            key = (round(float(cand.max()), 9), busy(s, power), s != usual[h], s)
            if best is None or key < best[0]:
                best = (key, s)
        out[int(h)] = best[1]
        total = total + weight * block(best[1], power)
    return out


def run_variant(cube, cal, fc, *, intent=True, accept=1.0, varied_usual=False, power=1.0) -> dict:
    n_homes = cube.shape[0]
    use = np.random.default_rng(7).random(cube.shape[:2]) < USE_PROB
    r_all = np.random.default_rng(11).integers(18, 23, size=cube.shape[:2])
    order_rng = np.random.default_rng(5)
    part = np.random.default_rng(13).random(n_homes) < accept if accept < 1 else np.ones(n_homes, bool)
    usual = np.random.default_rng(17).integers(18, 22, size=n_homes) if varied_usual else np.full(n_homes, 18)
    ok = np.isfinite(cube).all(axis=2) & np.isfinite(fc).all(axis=2)
    rows = []
    prof = {p: np.zeros(24) for p in PLANS}
    comb, n_groups = {}, {}
    for f in range(N_FEEDERS):
        idx = np.arange(f * HOMES_PER_FEEDER, (f + 1) * HOMES_PER_FEEDER)
        for d in range(7, len(cal)):
            members = idx[ok[idx, d]]
            if len(members) < MIN_HOMES_PER_DAY:
                continue
            users = [int(h) for h in members if use[h, d]]
            parts = [int(h) for h in members if part[h]]
            starts = {p: {h: int(usual[h]) for h in users} for p in PLANS}
            for rank, h in enumerate(h for h in users if part[h]):
                starts["even_stagger"][h] = STARTS[(rank + d) % len(STARTS)]
            for h in users:
                if part[h]:
                    starts["timer"][h] = flexibility.TIMER_START
                    starts["random_all"][h] = int(r_all[h, d])
                    starts["flexibility"][h] = rule_start(fc[h, d], int(usual[h]), power)
            base = fc[members, d, :].sum(axis=0)
            for h in members:
                if not part[h]:
                    base = base + USE_PROB * block(int(usual[h]), power)
            if intent:
                todo, weight = [h for h in users if part[h]], 1.0
            else:
                todo, weight = parts, USE_PROB
            assigned = greedy({h: fc[h, d] for h in todo}, todo, usual, weight, base, power, order_rng)
            for h in users:
                if part[h]:
                    starts["coordinated"][h] = assigned[h]
            actual = cube[members, d, :].sum(axis=0)
            row = {"feeder": f + 1, "date": str(cal[d].date())}
            n_groups[d] = n_groups.get(d, 0) + 1
            for p in PLANS:
                total = actual + sum((block(s, power) for s in starts[p].values()), np.zeros(24))
                prof[p] += total
                comb.setdefault(d, {q: np.zeros(24) for q in PLANS})[p] += total
                row[f"{p}_peak_kw"] = float(total.max())
                row[f"{p}_loss"] = float((total ** 2).sum())
                row[f"{p}_shifted_kwh"] = float(sum(busy(int(usual[h]), power) - busy(s, power)
                                                    for h, s in starts[p].items()))
            rows.append(row)
    days = pd.DataFrame(rows)
    rng_b = np.random.default_rng(3)

    def ci(x):
        boots = [rng_b.choice(x, size=len(x), replace=True).mean() for _ in range(config.N_BOOTSTRAP)]
        return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))

    comp = {}
    for other in ("usual", "timer", "random_all", "even_stagger", "flexibility"):
        diff = (days[f"{other}_peak_kw"] - days["coordinated_peak_kw"]).to_numpy()
        lo, hi = ci(diff)
        comp[other] = {"mean_kw": float(diff.mean()), "ci95_low_kw": lo, "ci95_high_kw": hi,
                       "group_days_coordinated_lower": int((diff > 1e-6).sum()),
                       "group_days_coordinated_higher": int((diff < -1e-6).sum())}
    base_loss = days["usual_loss"].mean()
    full = [d for d, n in n_groups.items() if n == N_FEEDERS]
    cpk = {p: np.array([comb[d][p].max() for d in full]) for p in PLANS}
    combined = {"days": len(full), "plans": {p: {"mean_peak_kw": float(cpk[p].mean()),
                                                 "mean_drop_vs_usual_kw": float((cpk["usual"] - cpk[p]).mean())}
                                             for p in PLANS}}
    return {
        "settings": {"intent_known": intent, "acceptance": accept, "varied_usual_start": varied_usual,
                     "power_kw": power, "participating_homes": int(part.sum())},
        "group_days": int(len(days)),
        "plans": {p: {"mean_group_peak_kw": float(days[f"{p}_peak_kw"].mean()),
                      "mean_shifted_kwh_per_group_day": float(days[f"{p}_shifted_kwh"].mean()),
                      "loss_proxy_vs_usual": float(days[f"{p}_loss"].mean() / base_loss - 1),
                      "mean_group_profile_kw": [float(v) for v in prof[p] / len(days)]}
                  for p in PLANS},
        "others_minus_coordinated": comp,
        "combined_1000": combined,
    }


def run(zip_path: Path, out_dir: Path = config.OUTPUT_DIR) -> dict:
    with zipfile.ZipFile(zip_path) as z, z.open(z.namelist()[0]) as f:
        raw = pd.read_csv(f, dtype={"DateTime": str}, low_memory=False)
    hourly = hourly_local(raw)
    valid = hourly.notna().mean()
    eligible = sorted(valid[valid >= MIN_VALID_SHARE].index)
    order = np.random.default_rng(2026).permutation(len(eligible))
    homes = [eligible[i] for i in order[OFFSET: OFFSET + N_FEEDERS * HOMES_PER_FEEDER]]
    cube, cal = to_cube(hourly[homes])
    fc = median_forecasts(cube)
    out = {"note": "Sonradan eklenen duyarlılık analizi; önceden kaydedilmedi. Kurallar değiştirilmedi.",
           "protocol": __doc__.split("    .venv")[0].strip(),
           "variants": {}}
    for name, kw in VARIANTS.items():
        out["variants"][name] = run_variant(cube, cal, fc, **kw)
        v = out["variants"][name]["plans"]
        print(name, {p: round(v[p]["mean_group_peak_kw"], 1) for p in PLANS},
              {p: round(v[p]["mean_shifted_kwh_per_group_day"], 1) for p in PLANS}, flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "feeder_sensitivity.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n",
                                                     encoding="utf-8")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("zip_path", type=Path)
    run(ap.parse_args().zip_path)
