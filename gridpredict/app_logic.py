"""Pure functions behind the Streamlit demo.

Kept separate from the UI so tests and the verification step call exactly
the code the judge sees. Nothing here trains a model: it only reads the
precomputed predictions in ``outputs/``.

Two strict layers per day:

* ``known_at_midnight`` - forecasts, the advice and the predicted comparison.
  Built from forecast columns only; the day's measurements are never read.
* ``revealed`` - everything that needs the day's measurements (realised peak,
  score, hindsight-best start). Shown only after the reveal toggle.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, metrics, scheduling
from .config import ApplianceScenario
from .textfmt import hhmm, saat_de, saat_i, tr_num

STATUS_TR = {
    "complete": "tam gün: tahmin ve puan",
    "forecast_only": "yalnızca tahmin: ölçümler eksik",
    "insufficient_history": "tahmin yok: geçmiş veri eksik",
}
PLAN_LABELS_TR = {"usual": "Her zamanki saat", "advice": "GridPredict önerisi", "judge": "Sizin seçiminiz"}

# Columns that may leave the demo before the reveal: all known at 00:00.
MIDNIGHT_COLUMNS = ["hour", "pred_previous_day", "pred_previous_week", "pred_same_hour_mean_7d",
                    "pred_same_hour_median_7d", "pred_random_forest", "pi_low_kw", "pi_high_kw",
                    "lag_24h", "lag_168h", "mean_same_hour_7d", "median_same_hour_7d", "n_valid_same_hour_7d"]


@dataclass
class Results:
    predictions: pd.DataFrame
    daily: pd.DataFrame
    metrics: dict
    complete_days: list[str]
    day_status: pd.DataFrame = field(default=None)

    def __post_init__(self):
        if self.day_status is None:
            self.day_status = status_from_predictions(self.predictions)

    @property
    def all_days(self) -> list[str]:
        return list(self.day_status["date"])


def status_from_predictions(pred: pd.DataFrame) -> pd.DataFrame:
    """Same rule as ``pipeline.test_day_status``, rebuilt from the saved predictions."""
    g = pred.groupby("date")
    out = pd.DataFrame({
        "n_forecast_hours": g["pred_random_forest"].count(),
        "n_measured_hours": g["target_kw"].count(),
        "n_eligible_hours": g["eligible"].sum(),
        "n_missing_lag_24h": g["lag_24h"].apply(lambda v: int(v.isna().sum())),
        "n_missing_lag_168h": g["lag_168h"].apply(lambda v: int(v.isna().sum())),
        "n_missing_same_hour_7d": g["mean_same_hour_7d"].apply(lambda v: int(v.isna().sum())),
    }).astype(int)
    out["status"] = np.where(out["n_eligible_hours"] == 24, "complete",
                             np.where(out["n_forecast_hours"] == 24, "forecast_only", "insufficient_history"))
    return out.rename_axis("date").reset_index()


def load_results(output_dir: Path = config.OUTPUT_DIR) -> Results:
    pred = pd.read_csv(output_dir / "predictions_test.csv", parse_dates=["timestamp"])
    pred["date"] = pred["date"].astype(str)
    daily = pd.read_csv(output_dir / "daily_test.csv")
    daily["date"] = daily["date"].astype(str)
    m = json.loads((output_dir / "metrics.json").read_text(encoding="utf-8"))
    days = sorted(pred.loc[pred["complete_day"], "date"].unique())
    status_file = output_dir / "test_days.csv"
    status = pd.read_csv(status_file, dtype={"date": str}) if status_file.exists() else None
    return Results(pred, daily, m, days, status)


# ------------------------------------------------------------------ one day
def day_info(res: Results, day: str) -> dict:
    row = res.day_status.loc[res.day_status["date"] == day]
    if row.empty:
        raise ValueError(f"{day} is not in the test period")
    return row.iloc[0].to_dict()


def missing_history_text(info: dict, method: str) -> str:
    """Plain-Turkish reason why some of the day's 24 forecasts cannot be made."""
    parts = []
    if method in ("random_forest", "previous_day") and info["n_missing_lag_24h"]:
        parts.append(f"{info['n_missing_lag_24h']} saat için dünün aynı saatine ait ölçüm")
    if method in ("random_forest", "previous_week") and info["n_missing_lag_168h"]:
        parts.append(f"{info['n_missing_lag_168h']} saat için geçen haftanın aynı saatine ait ölçüm")
    if method in ("random_forest", *config.BENCHMARKS) and info["n_missing_same_hour_7d"]:
        parts.append(f"{info['n_missing_same_hour_7d']} saat için son 7 günde en az 4 geçerli ölçüm")
    missing = "; ".join(parts) if parts else "bazı girdiler"
    return (f"24 saatin yalnızca {info['n_forecast_hours']} tanesi tahmin edilebildi. Eksik olan: {missing}. "
            "Sayaç o günlerde kayıt tutmamış; tahmin uydurmak yerine boş bırakıyoruz.")


def _rows(res: Results, day: str) -> pd.DataFrame:
    rows = res.predictions[res.predictions["date"] == day].sort_values("hour")
    if len(rows) != 24:
        raise ValueError(f"{day}: expected 24 hourly rows")
    return rows


def day_view(res: Results, day: str, method: str = "random_forest",
             scenario: ApplianceScenario = config.DEFAULT_SCENARIO,
             policy: str = config.DEFAULT_POLICY) -> dict:
    """Everything the demo shows for one test date, split by what is known when."""
    if policy not in config.POLICIES:
        raise ValueError(f"unknown policy {policy!r}")
    if not scenario.fixed_start_is_valid():
        raise ValueError("the usual start must be a legal start for this scenario")
    info = day_info(res, day)
    rows = _rows(res, day)
    forecast = rows[f"pred_{method}"].to_numpy(dtype=float)
    n_forecast_hours = int(np.isfinite(forecast).sum())
    forecast_ok = n_forecast_hours == 24
    usual = scenario.fixed_start

    known = {
        "status": "forecast_available" if forecast_ok else "insufficient_history",
        "forecast_available": bool(forecast_ok),
        "forecast_kw": forecast,
        "interval_low_kw": rows["pi_low_kw"].to_numpy(dtype=float),
        "interval_high_kw": rows["pi_high_kw"].to_numpy(dtype=float),
        "usual_start": usual,
        "fixed_start": usual,
        "policy": policy,
        "missing_history_text": None if forecast_ok else missing_history_text({**info, "n_forecast_hours": n_forecast_hours}, method),
    }
    if forecast_ok:
        peaks = scheduling.peaks_by_start(forecast, scenario)
        published = scheduling.policy_start(forecast, scenario, "published")
        household = scheduling.policy_start(forecast, scenario, "household")
        rec = published if policy == "published" else household
        known.update({
            "predicted_peak_hour": metrics.peak_hour(forecast),
            "predicted_peak_kw": float(forecast.max()),
            "forecast_peaks_by_start": peaks,
            "recommended_start": rec,
            "published_start": published,
            "household_start": household,
            "fallback": False,
            "forecast_says_all_equal": bool(max(peaks.values()) - min(peaks.values()) <= config.TIE_TOLERANCE_KW),
            "usual_ties_lowest": bool(peaks[usual] <= min(peaks.values()) + config.TIE_TOLERANCE_KW),
        })
    else:
        known.update({"predicted_peak_hour": None, "predicted_peak_kw": None, "forecast_peaks_by_start": {},
                      "recommended_start": usual, "published_start": None, "household_start": None,
                      "fallback": True, "forecast_says_all_equal": False, "usual_ties_lowest": False})
    known["advice_text"] = advice_sentence(known, scenario)

    actual = rows["target_kw"].to_numpy(dtype=float)
    scorable = forecast_ok and np.isfinite(actual).all()
    revealed = {"actual_kw": actual, "n_measured_hours": int(np.sum(~np.isnan(actual))), "scorable": bool(scorable),
                "common_cohort": day in res.complete_days}
    if scorable:
        rec = known["recommended_start"]
        actual_peaks = scheduling.peaks_by_start(actual, scenario)
        oracle_start, _ = scheduling.best_start(actual, scenario)
        published = known["published_start"]
        revealed.update({
            "actual_peak_hour": metrics.peak_hour(actual),
            "actual_peak_kw": float(actual.max()),
            "daily_mae_kw": metrics.mae(actual, forecast),
            "peak_hour_hit": metrics.peak_hit(forecast, actual),
            "actual_peaks_by_start": actual_peaks,
            "actual_peak_recommended_kw": actual_peaks[rec],
            "actual_peak_fixed_kw": actual_peaks[usual],
            "improvement_kw": actual_peaks[usual] - actual_peaks[rec],
            "outcome": scheduling.classify(actual_peaks[usual] - actual_peaks[rec]),
            "oracle_start": oracle_start,
            "oracle_improvement_kw": actual_peaks[usual] - actual_peaks[oracle_start],
            "opportunity": bool(actual_peaks[usual] - actual_peaks[oracle_start] > config.TIE_TOLERANCE_KW),
            "published_improvement_kw": actual_peaks[usual] - actual_peaks[published],
        })
    return {"hours": rows["hour"].to_numpy(), "date": day, "method": method, "scenario": scenario,
            "known_at_midnight": known, "revealed": revealed}


def _kw(x: float, d: int = 2) -> str:
    return f"{tr_num(x, d)} kW"


def advice_sentence(known: dict, scenario: ApplianceScenario) -> str:
    """The resident-facing sentence, built only from midnight information."""
    usual = known["usual_start"]
    if known["fallback"]:
        return (f"Bu gün için güvenilir bir tahmin yok. Makineyi her zamanki gibi {saat_de(usual)} "
                "çalıştırın (yedek karar: tahmin olmadan saat değiştirmiyoruz).")
    rec, peaks = known["recommended_start"], known["forecast_peaks_by_start"]
    if rec == usual:
        if usual == max(scenario.valid_starts):
            alt = "Daha erken başlatmak"
        elif usual == min(scenario.valid_starts):
            alt = "Daha geç başlatmak"
        else:
            alt = "Başka bir saatte başlatmak"
        return f"Makineyi {saat_de(usual)} çalıştırabilirsiniz. {alt} tahmini tepeyi düşürmüyor."
    if peaks[usual] - peaks[rec] <= config.TIE_TOLERANCE_KW:
        return (f"Yayımlanan deney kuralı {saat_i(rec)} seçiyor: tahmine göre {hhmm(rec)} ve "
                f"{hhmm(usual)} başlangıçları aynı günlük tepeyi veriyor ({_kw(peaks[rec])}); bu kural eşitlikte "
                "en erken saati seçer. Hane kuralı burada her zamanki saati korurdu.")
    return (f"Bugün makineyi {saat_de(rec)} başlatmayı deneyin. Tahmine göre günün en yüksek saatlik "
            f"talebi {_kw(peaks[usual])} yerine {_kw(peaks[rec])} olur.")


# ------------------------------------------------------------------ judge interaction
def legal_starts(scenario: ApplianceScenario) -> list[int]:
    return list(scenario.valid_starts)


def validate_judge_start(choice, scenario: ApplianceScenario):
    """Return the judge's start if it is still legal for ``scenario``, else None."""
    if choice is None:
        return None
    try:
        choice = int(choice)
    except (TypeError, ValueError):
        return None
    return choice if choice in scenario.valid_starts else None


def plans_table(view: dict, judge_start=None, revealed: bool = False) -> pd.DataFrame:
    """One row per *distinct* start among: usual, GridPredict advice, judge's choice.

    Plans that share a start share one row (and therefore one result).
    Realised peaks appear only when ``revealed`` and the day is scorable.
    """
    known, rev = view["known_at_midnight"], view["revealed"]
    plans = [("usual", known["usual_start"]), ("advice", known["recommended_start"])]
    if judge_start is not None:
        plans.append(("judge", int(judge_start)))
    order: list[int] = []
    names: dict[int, list[str]] = {}
    for key, start in plans:
        if start not in names:
            order.append(start)
            names[start] = []
        names[start].append(PLAN_LABELS_TR[key])
    rows = []
    for start in order:
        predicted = known["forecast_peaks_by_start"].get(start)
        row = {"Plan": " + ".join(names[start]), "Başlangıç": hhmm(start),
               "Tahmini günlük tepe (kW)": None if predicted is None else round(predicted, 2)}
        if revealed:
            actual = rev.get("actual_peaks_by_start", {}).get(start) if rev["scorable"] else None
            row["Gerçekleşen günlük tepe (kW)"] = None if actual is None else round(actual, 2)
        rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ exports
def day_export(res: Results, view: dict, revealed: bool) -> pd.DataFrame:
    """CSV for one day. Before the reveal only midnight information leaves the app."""
    rows = _rows(res, view["date"])
    known = view["known_at_midnight"]
    sc = view["scenario"]
    out = rows[MIDNIGHT_COLUMNS].copy()
    out.insert(0, "date", view["date"])
    rec = known["recommended_start"]
    out["policy"] = known["policy"]
    out["usual_start"] = known["usual_start"]
    out["advice_start"] = rec
    out["advice_is_fallback"] = known["fallback"]
    out["appliance_kw_if_advice"] = [sc.power_kw if rec <= h < rec + sc.duration_h else 0.0 for h in out["hour"]]
    for s, p in known["forecast_peaks_by_start"].items():
        out[f"forecast_daily_peak_if_start_{s:02d}_kw"] = p
    if revealed:
        rev = view["revealed"]
        out["actual_kw"] = rows["target_kw"].to_numpy()
        if rev["scorable"]:
            out["realised_daily_peak_advice_kw"] = rev["actual_peak_recommended_kw"]
            out["realised_daily_peak_usual_kw"] = rev["actual_peak_fixed_kw"]
            out["hindsight_best_start"] = rev["oracle_start"]
    return out.reset_index(drop=True)


# ------------------------------------------------------------------ whole period
def period_summary(res: Results, method: str = "random_forest",
                   scenario: ApplianceScenario = config.DEFAULT_SCENARIO,
                   policy: str = "published") -> dict:
    """Recompute test-period results from the saved predictions.

    Used by the demo (any scenario / policy) and by the verification step,
    which checks that the default case reproduces ``metrics.json``.
    """
    pred = res.predictions
    ev = pred[pred["eligible"]]
    hits, imps, opps, moved = [], [], [], []
    for day in res.complete_days:
        v = day_view(res, day, method, scenario, policy)
        hits.append(v["revealed"]["peak_hour_hit"])
        imps.append(v["revealed"]["improvement_kw"])
        opps.append(v["revealed"]["opportunity"])
        moved.append(v["known_at_midnight"]["recommended_start"] != scenario.fixed_start)
    imps, opps, moved = np.array(imps), np.array(opps, dtype=bool), np.array(moved, dtype=bool)
    tol = config.TIE_TOLERANCE_KW

    def counts(x):
        return {"improved": int((x > tol).sum()), "unchanged": int((np.abs(x) <= tol).sum()),
                "worsened": int((x < -tol).sum()), "n": int(len(x))}

    return {
        "mae_kw": metrics.mae(ev["target_kw"], ev[f"pred_{method}"]),
        "peak_hour_hit_rate_pct": 100 * float(np.mean(hits)),
        "peak_hour_hits": int(np.sum(hits)),
        "n_days": len(res.complete_days),
        "mean_improvement_kw": float(imps.mean()),
        "days_improved": int((imps > tol).sum()),
        "days_unchanged": int((np.abs(imps) <= tol).sum()),
        "days_worsened": int((imps < -tol).sum()),
        "opportunity_days": int(opps.sum()),
        "no_opportunity_days": int((~opps).sum()),
        "on_opportunity_days": counts(imps[opps]),
        "on_no_opportunity_days": counts(imps[~opps]),
        "moved_days": int(moved.sum()),
        "kept_usual_days": int((~moved).sum()),
        "when_moved": counts(imps[moved]),
        "improvements_kw": imps,
    }
