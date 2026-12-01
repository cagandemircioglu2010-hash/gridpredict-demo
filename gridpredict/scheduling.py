"""Choose when a flexible appliance runs so the day's hourly peak is lowest.

The decision uses forecast values only. The outcome is then evaluated by
adding the same appliance to the *recorded* load (a simulation - no real
household changed its behaviour).
"""
from __future__ import annotations

import numpy as np

from . import config
from .config import ApplianceScenario


def appliance_profile(start: int, scenario: ApplianceScenario) -> np.ndarray:
    """24 hourly values in kW: ``power_kw`` during the run, 0 elsewhere."""
    if start not in scenario.valid_starts:
        raise ValueError(f"start {start}:00 is not allowed; valid starts: {scenario.valid_starts}")
    profile = np.zeros(24)
    profile[start:start + scenario.duration_h] = scenario.power_kw
    return profile


def added_energy_kwh(start: int, scenario: ApplianceScenario) -> float:
    """Each hourly value is a 1-hour average, so kWh = sum of kW over hours."""
    return float(appliance_profile(start, scenario).sum() * 1.0)


def peak_with_appliance(load24: np.ndarray, start: int, scenario: ApplianceScenario) -> float:
    load24 = np.asarray(load24, dtype=float)
    if load24.shape != (24,) or np.isnan(load24).any():
        raise ValueError("need 24 valid hourly values")
    return float(np.max(load24 + appliance_profile(start, scenario)))


def peaks_by_start(load24: np.ndarray, scenario: ApplianceScenario) -> dict[int, float]:
    return {s: peak_with_appliance(load24, s, scenario) for s in scenario.valid_starts}


def best_start(load24: np.ndarray, scenario: ApplianceScenario,
               tol: float = config.TIE_TOLERANCE_KW) -> tuple[int, dict[int, float]]:
    """Start with the lowest daily peak; ties (within ``tol``) -> earliest start."""
    peaks = peaks_by_start(load24, scenario)
    lowest = min(peaks.values())
    start = min(s for s, p in peaks.items() if p <= lowest + tol)
    return start, peaks


def classify(improvement_kw: float, tol: float = config.TIE_TOLERANCE_KW) -> str:
    if improvement_kw > tol:
        return "improved"
    if improvement_kw < -tol:
        return "worsened"
    return "unchanged"


# ------------------------------------------------------------------ exploratory decision rules
# These were added *after* the pre-declared experiment showed that a lower
# forecast error did not give better schedules. Their only parameters are
# chosen on the validation period; the default rule above stays the
# published result.
def threshold_start(forecast24: np.ndarray, scenario: ApplianceScenario, delta_kw: float) -> int:
    """Keep the household's usual start unless the forecast promises > delta kW."""
    rec, peaks = best_start(forecast24, scenario)
    gain = peaks[scenario.fixed_start] - peaks[rec]
    return rec if gain > delta_kw + config.TIE_TOLERANCE_KW else scenario.fixed_start


def scenario_start(forecast24: np.ndarray, residual_days: np.ndarray,
                   scenario: ApplianceScenario, tol: float = config.TIE_TOLERANCE_KW) -> int:
    """Minimise the *expected* daily peak over plausible load scenarios.

    Each scenario is the point forecast plus one whole day of historical
    forecast errors (24 residuals from the same validation day), so the
    within-day shape of real errors - e.g. a sharp evening spike - is kept.
    Because max() is convex, the peak of the mean forecast underestimates the
    mean peak; this rule accounts for that.
    """
    loads = np.clip(np.asarray(forecast24)[None, :] + residual_days, 0.0, None)
    expected = {s: float(np.mean(np.max(loads + appliance_profile(s, scenario)[None, :], axis=1)))
                for s in scenario.valid_starts}
    lowest = min(expected.values())
    return min(s for s, v in expected.items() if v <= lowest + tol)


def household_start(forecast24: np.ndarray, scenario: ApplianceScenario) -> int:
    """Household-facing advice: the zero-threshold rule.

    Move away from the usual start only when the forecast says another start
    gives a strictly lower daily peak (beyond the tie tolerance). When the
    usual start ties for the lowest forecast peak, keep it.
    """
    return threshold_start(forecast24, scenario, delta_kw=0.0)


def policy_start(forecast24: np.ndarray, scenario: ApplianceScenario, policy: str = "published") -> int:
    """Start chosen from the forecast alone under the named advice policy."""
    if policy == "published":
        return best_start(forecast24, scenario)[0]
    if policy == "household":
        return household_start(forecast24, scenario)
    raise ValueError(f"unknown policy {policy!r}; expected one of {config.POLICIES}")


def outcome_for_start(actual24: np.ndarray, start: int, scenario: ApplianceScenario) -> float:
    """Improvement (kW) of ``start`` over the fixed start, on recorded load."""
    return (peak_with_appliance(actual24, scenario.fixed_start, scenario)
            - peak_with_appliance(actual24, start, scenario))


def evaluate_day(forecast24: np.ndarray, actual24: np.ndarray,
                 scenario: ApplianceScenario = config.DEFAULT_SCENARIO, policy: str = "published") -> dict:
    """Decide from the forecast, then score the decision on the measurements.

    improvement_kw = peak(actual + fixed schedule) - peak(actual + recommended).
    Positive = the recommendation lowered the peak. The decision never sees
    ``actual24``; the hindsight-best ("oracle") start is reported separately.
    """
    if not scenario.fixed_start_is_valid():
        raise ValueError("the fixed comparison start must itself be a valid start")
    forecast_peaks = peaks_by_start(forecast24, scenario)
    rec_start = policy_start(forecast24, scenario, policy)
    oracle_start, actual_peaks = best_start(actual24, scenario)
    fixed = scenario.fixed_start
    improvement = actual_peaks[fixed] - actual_peaks[rec_start]
    oracle_improvement = actual_peaks[fixed] - actual_peaks[oracle_start]
    forecast_spread = max(forecast_peaks.values()) - min(forecast_peaks.values())
    actual_spread = max(actual_peaks.values()) - min(actual_peaks.values())
    return {
        "recommended_start": rec_start,
        "fixed_start": fixed,
        "oracle_start": oracle_start,
        "forecast_peak_recommended_kw": forecast_peaks[rec_start],
        "forecast_peak_fixed_kw": forecast_peaks[fixed],
        "actual_peak_without_appliance_kw": float(np.max(actual24)),
        "actual_peak_hour_without_appliance": int(np.argmax(actual24)),
        "actual_peak_recommended_kw": actual_peaks[rec_start],
        "actual_peak_fixed_kw": actual_peaks[fixed],
        "actual_peak_oracle_kw": actual_peaks[oracle_start],
        "improvement_kw": improvement,
        "oracle_improvement_kw": oracle_improvement,
        "outcome": classify(improvement),
        # A legal start existed that would have beaten the usual start on the
        # recorded load. Hindsight only: used for evaluation, never for advice.
        "opportunity": bool(oracle_improvement > config.TIE_TOLERANCE_KW),
        # True when the forecast says every start gives the same peak
        # (typically the day's peak lies outside the window and the
        # appliance never reaches it). The tie rule then picks 10:00.
        "forecast_all_starts_equal": bool(forecast_spread <= config.TIE_TOLERANCE_KW),
        "actual_all_starts_equal": bool(actual_spread <= config.TIE_TOLERANCE_KW),
        "added_energy_recommended_kwh": added_energy_kwh(rec_start, scenario),
        "added_energy_fixed_kwh": added_energy_kwh(fixed, scenario),
    }
