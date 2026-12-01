"""Retrospective demand-response illustration on the common evaluation cohort."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config, metrics, scheduling

SCENARIO = config.ApplianceScenario(power_kw=1.0, duration_h=2, window_start=18, window_end=24, fixed_start=18)
# Busy window = the multi-time tariff peak period (puant) in Türkiye, 17.00-22.00.
# The appliance may only run 18.00-24.00, so 17.00 never overlaps it.
BUSY_START, BUSY_END = 17, 22
TIMER_START = 22
LABELS = {
    "usual": "Her zamanki 18.00",
    "timer": "Sabit 22.00",
    "peak": "Yalnız ev tepesi",
    "flexibility": "Esneklik önerisi",
}


def busy_energy(start: int) -> float:
    """Energy of the extra appliance inside the assumed busy window (kWh)."""
    return float(scheduling.appliance_profile(start, SCENARIO)[BUSY_START:BUSY_END].sum())


def plans(forecast: np.ndarray) -> dict:
    """Shift as much energy as possible while respecting the predicted usual peak."""
    peaks = scheduling.peaks_by_start(forecast, SCENARIO)
    usual = SCENARIO.fixed_start
    feasible = {h: peak for h, peak in peaks.items() if peak <= peaks[usual] + config.TIE_TOLERANCE_KW}
    proposed = min(feasible, key=lambda h: (busy_energy(h), feasible[h], h != usual, h))
    return {
        key: {
            "start": start,
            "shifted_kwh": busy_energy(usual) - busy_energy(start),
            "predicted_peak_kw": peaks[start],
        }
        for key, start in (
            ("usual", usual), ("timer", TIMER_START),
            ("peak", scheduling.household_start(forecast, SCENARIO)), ("flexibility", proposed),
        )
    }


def evaluate_day(forecast: np.ndarray, actual: np.ndarray, date: str) -> list[dict]:
    actual_peaks = scheduling.peaks_by_start(actual, SCENARIO)
    return [
        {"date": date, "plan": key, **p,
         "actual_peak_kw": actual_peaks[p["start"]],
         "peak_improvement_kw": actual_peaks[SCENARIO.fixed_start] - actual_peaks[p["start"]]}
        for key, p in plans(forecast).items()
    ]


def evaluate(predictions: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Use the same complete days as the original experiment; never retune on test."""
    rows = []
    for date, day in predictions.loc[predictions["complete_day"]].groupby("date"):
        day = day.sort_values("hour")
        rows.extend(evaluate_day(day["pred_random_forest"].to_numpy(), day["target_kw"].to_numpy(), str(date)[:10]))
    daily = pd.DataFrame(rows)
    groups = {}
    tol = config.TIE_TOLERANCE_KW
    for key, g in daily.groupby("plan"):
        imp = g["peak_improvement_kw"].to_numpy()
        lo, hi = metrics.bootstrap_mean_ci(imp)
        groups[key] = {
            "n_days": int(len(g)), "shifted_kwh": float(g["shifted_kwh"].sum()),
            "mean_shifted_kwh": float(g["shifted_kwh"].mean()),
            "mean_peak_improvement_kw": float(imp.mean()),
            "ci95_low_kw": lo, "ci95_high_kw": hi,
            "days_worsened": int((imp < -tol).sum()), "days_improved": int((imp > tol).sum()),
            "days_unchanged": int((np.abs(imp) <= tol).sum()),
            "days_moved": int((g["start"] != SCENARIO.fixed_start).sum()),
        }
    by_day = daily.pivot(index="date", columns="plan", values="peak_improvement_kw")
    diff = (by_day["flexibility"] - by_day["timer"]).to_numpy()
    lo, hi = metrics.bootstrap_mean_ci(diff)
    return {
        "note": "Retrospective illustrative demand response; assumed busy interval, not observed grid demand.",
        "window": [BUSY_START, BUSY_END], "appliance_window": [18, 24], "power_kw": 1.0,
        "duration_h": 2, "usual_start": 18, "timer_start": TIMER_START,
        "cycle_energy_kwh": SCENARIO.energy_kwh, "plans": groups,
        "flex_vs_timer_mean_peak_improvement_kw": float(diff.mean()),
        "flex_vs_timer_ci95_low_kw": lo, "flex_vs_timer_ci95_high_kw": hi,
    }, daily
