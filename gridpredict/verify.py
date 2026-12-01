"""Real-data verification of the published results.

Run with ``python -m gridpredict verify`` after ``run``. Each check prints
PASS/FAIL and the evidence; the report is saved to outputs/verification.json.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import app_logic, config, data, features, flexibility, models, scheduling, split

CHECKS: list[dict] = []


def check(name: str, passed: bool, evidence: str) -> bool:
    CHECKS.append({"check": name, "passed": bool(passed), "evidence": evidence})
    print(f"  [{'PASS' if passed else 'FAIL'}] {name}: {evidence}", flush=True)
    return bool(passed)


def _same(a, b, tol=1e-9) -> bool:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return a.shape == b.shape and bool(np.all((np.isnan(a) & np.isnan(b)) | (np.abs(a - b) <= tol)))


def _fit_final(table: pd.DataFrame):
    val_report = json.loads((config.OUTPUT_DIR / "validation.json").read_text())
    depth = val_report["random_forest"]["selected_depth"]
    eligible = table[table["eligible"]]
    fit_rows = eligible[eligible["split"].isin(["train", "validation"])]
    return models.fit_forest(fit_rows, depth), depth


def _predict_day(model, table: pd.DataFrame, day) -> np.ndarray:
    rows = table[table["date"] == day].sort_index()
    return models.predict_forest(model, rows)


def run_checks() -> bool:
    CHECKS.clear()
    print("[gridpredict] verification on real data")
    hourly = data.load_hourly()
    y = hourly["power_kw"]

    # ---- data rules
    valid = y.notna()
    check("Geçerli her saatte tam 60 geçerli dakika var",
          (hourly.loc[valid, "n_valid_minutes"] == 60).all() and
          (hourly.loc[~valid, "n_valid_minutes"] < 60).all(),
          f"{int(valid.sum())} geçerli saat, hepsi 60/60 dakika; {int((~valid).sum())} saat eksik olarak bırakıldı")
    data.assert_continuous_hourly(hourly.index)
    per_day = hourly.groupby(hourly.index.normalize()).size()
    check("Saatlik indeks kesintisiz, her gün 24 satır", (per_day == 24).all(),
          f"{len(hourly)} saat = {len(per_day)} gün × 24")

    # ---- splits
    table = features.build_feature_table(hourly)
    table, info = split.chronological_split(table)
    try:
        split.assert_no_overlap(table)
        ok = True
    except AssertionError:
        ok = False
    check("Bölmeler çakışmıyor ve zaman sırasında", ok,
          f"eğitim {info['train']['first_date']}..{info['train']['last_date']}, "
          f"doğrulama {info['validation']['first_date']}..{info['validation']['last_date']}, "
          f"test {info['test']['first_date']}..{info['test']['last_date']}")
    saved_splits = json.loads((config.OUTPUT_DIR / "splits.json").read_text())
    check("Bölme tarihleri kayıtlı splits.json ile aynı", saved_splits == json.loads(json.dumps(info)),
          "yeniden hesaplanan bölme bilgisi kayıtlı dosyayla birebir aynı")

    # ---- lag timestamps
    rng = np.random.default_rng(config.SEED)
    sample = table.index[rng.choice(len(table), 2000, replace=False)]
    lag24_ok = _same(table.loc[sample, "lag_24h"], y.reindex(sample - pd.Timedelta(hours=24)))
    lag168_ok = _same(table.loc[sample, "lag_168h"], y.reindex(sample - pd.Timedelta(hours=168)))
    check("lag_24h ve lag_168h tam 24 ve 168 saat önceki değeri okuyor", lag24_ok and lag168_ok,
          "2.000 rastgele saat doğrudan zaman damgasıyla karşılaştırıldı")
    t = pd.Timestamp("2010-04-14 19:00")
    check("Örnek: Çarşamba 14.04.2010 19.00, Salı 19.00'u kullanıyor (Çarşamba 18.00'i değil)",
          _same([table.loc[t, "lag_24h"]], [y[pd.Timestamp("2010-04-13 19:00")]]),
          f"lag_24h = {table.loc[t, 'lag_24h']:.4f} kW = 13.04.2010 19.00 değeri")

    # ---- as-of recomputation: vectorised features never see the target day
    test_days = features.complete_days(table[table["split"] == "test"])
    mismatches = 0
    cols = config.FEATURES + ["median_same_hour_7d"]
    for day in test_days:
        asof = features.features_as_of(y, day)
        vec = table.loc[asof.index, cols]
        if not _same(asof[cols].to_numpy(), vec.to_numpy()):
            mismatches += 1
    check("Gece 00.00'da kesilen geçmişten yeniden hesaplanan girdiler tabloyla aynı",
          mismatches == 0, f"{len(test_days)} test günü, RF girdileri + 7 günlük medyan karşılaştırıldı, "
          f"{mismatches} uyuşmazlık")

    # ---- perturbation test (forecasts + recommendation must not move)
    model, depth = _fit_final(table)
    saved = pd.read_csv(config.OUTPUT_DIR / "predictions_test.csv", parse_dates=["timestamp"],
                        index_col="timestamp")
    test_rows = table[(table["split"] == "test") & table["features_complete"]]
    repro = models.predict_forest(model, test_rows)
    check("Yeniden eğitim kayıtlı Random Forest tahminlerini aynen üretiyor",
          _same(repro, saved.loc[test_rows.index, "pred_random_forest"], tol=1e-5),
          f"{len(test_rows)} test saati, en büyük fark "
          f"{np.nanmax(np.abs(repro - saved.loc[test_rows.index, 'pred_random_forest'])):.2e} kW")

    probe_days = list(test_days[:10]) + list(rng.choice(test_days, 10, replace=False))
    changed = 0
    for day in probe_days:
        before = _predict_day(model, table, day)
        rec_before = scheduling.best_start(before, config.DEFAULT_SCENARIO)[0]
        mutated = hourly.copy()
        on_or_after = mutated.index >= pd.Timestamp(day)
        noise = np.random.default_rng(int(pd.Timestamp(day).strftime("%Y%m%d"))).uniform(0, 8, on_or_after.sum())
        mutated.loc[on_or_after, "power_kw"] = noise          # wipe the day and the future
        t2 = features.build_feature_table(mutated)
        after = _predict_day(model, t2, day)
        rec_after = scheduling.best_start(after, config.DEFAULT_SCENARIO)[0]
        if not _same(before, after) or rec_before != rec_after:
            changed += 1
    check("Hedef günün (ve sonrasının) ölçümlerini değiştirmek hiçbir şeyi değiştirmiyor",
          changed == 0, f"{len(probe_days)} gün 0–8 kW rastgele değerlerle bozuldu; "
          f"{changed} tahmin veya önerilen saat değişti")

    # ---- appliance rules
    sc = config.DEFAULT_SCENARIO
    try:
        scheduling.appliance_profile(17, sc)
        late_ok = False
    except ValueError:
        late_ok = True
    check("Varsayılan cihaz 16.00'dan sonra başlayamıyor", sc.valid_starts == list(range(10, 17)) and late_ok,
          f"geçerli başlangıçlar {sc.valid_starts}; 17.00 reddediliyor")
    energies = {scheduling.added_energy_kwh(s, sc) for s in sc.valid_starts}
    daily = pd.read_csv(config.OUTPUT_DIR / "daily_test.csv")
    stored = {float(v) for v in np.round(
        daily[["added_energy_recommended_kwh", "added_energy_fixed_kwh"]].to_numpy().ravel(), 12)}
    check("Her plan tam 2 kWh ekliyor", energies == {2.0} and stored == {2.0},
          f"başlangıç başına enerji {sorted(energies)} kWh; daily_test.csv değerleri {sorted(stored)}")
    check("Tüm önerilen başlangıçlar geçerli", daily["recommended_start"].isin(sc.valid_starts).all(),
          f"kullanılan başlangıçlar: {sorted(daily['recommended_start'].unique().tolist())}")

    # ---- demo agrees with saved metrics
    res = app_logic.load_results()
    m = res.metrics
    worst = 0.0
    for method in list(config.METHODS) + list(config.BENCHMARKS):
        for policy in config.POLICIES:
            s = app_logic.period_summary(res, method, policy=policy)
            f, sch = m["forecast"][method], m["scheduling"][method]
            ref = sch[f"{policy}_breakdown"]
            diffs = [abs(s["mae_kw"] - f["mae_kw"]), abs(s["peak_hour_hit_rate_pct"] - f["peak_hour_hit_rate_pct"]),
                     abs(s["mean_improvement_kw"] - ref["mean_improvement_kw"])]
            counts_ok = all(s[k] == ref[k] for k in ("opportunity_days", "moved_days", "on_opportunity_days",
                                                     "on_no_opportunity_days", "when_moved"))
            if policy == "published":
                counts_ok &= (s["days_improved"], s["days_unchanged"], s["days_worsened"]) == (
                    sch["days_improved"], sch["days_unchanged"], sch["days_worsened"])
            worst = max(worst, max(diffs) if counts_ok else np.inf)
    check("Demo hesapları metrics.json'u aynen üretiyor (5 yöntem × 2 öneri kuralı)", worst < 1e-5,
          f"MAE / isabet / ortalama düşüş / fırsat ve istek sayılarında en büyük fark: {worst:.2e}")
    demo_day = m["default_demo_date"]
    hh = app_logic.day_view(res, demo_day, policy="household")
    pub = app_logic.day_view(res, demo_day, policy="published")
    check("Varsayılan demo günü ilk tam test günü", demo_day == res.complete_days[0] == res.all_days[0],
          f"{demo_day}: test döneminin ilk takvim günü ve ilk tam günü")
    hk, pk = hh["known_at_midnight"], pub["known_at_midnight"]
    peaks = hk["forecast_peaks_by_start"]
    check("Hane kuralı 14.04.2010'da her zamanki 16.00'yı koruyor (kabul testi)",
          demo_day == "2010-04-14" and hk["recommended_start"] == 16 and pk["recommended_start"] == 14
          and abs(peaks[14] - peaks[16]) <= config.TIE_TOLERANCE_KW
          and abs(pub["revealed"]["improvement_kw"] + 0.869) < 0.001,
          f"hane kuralı {hk['recommended_start']}.00, yayımlanan kural {pk['recommended_start']}.00; tahmini tepe "
          f"14.00 = {peaks[14]:.4f} kW, 16.00 = {peaks[16]:.4f} kW; 14.00'e kaymak gerçekleşen tepeyi "
          f"{-pub['revealed']['improvement_kw']:.3f} kW yükseltirdi")
    ev = res.predictions[res.predictions["eligible"]]
    names = list(config.METHODS) + list(config.BENCHMARKS)
    check("Beş yöntem de aynı uygun saatlerde değerlendiriliyor",
          ev[[f"pred_{k}" for k in names]].notna().all().all(),
          f"{len(ev)} uygun test saati; dünün/geçen haftanın aynı saati, 7 gün ortalaması/medyanı ve RF'de eksik yok")

    # ---- v1.2: day coverage, count denominators, evening timer, midnight-only export
    st_counts = res.day_status["status"].value_counts().to_dict()
    cov = m["coverage"]
    n_fc = int((res.day_status["n_forecast_hours"] == 24).sum())
    check("Takvim, tahmin ve puan günleri ayrı ve tutarlı sayılıyor",
          len(res.day_status) == cov["test_calendar_days"] and n_fc == cov["forecastable_test_days"]
          and st_counts.get("complete", 0) == cov["complete_test_days"] == len(res.complete_days)
          and sum(st_counts.values()) == len(res.day_status),
          f"{len(res.day_status)} takvim günü = {st_counts.get('complete', 0)} tam + {st_counts.get('forecast_only', 0)} "
          f"yalnızca tahmin + {st_counts.get('insufficient_history', 0)} geçmişi eksik; {n_fc} gün tahmin edilebilir")
    sums_ok, notes = True, []
    for policy in config.POLICIES:
        b = m["scheduling"]["random_forest"][f"{policy}_breakdown"]
        on, off, mv = b["on_opportunity_days"], b["on_no_opportunity_days"], b["when_moved"]
        sums_ok &= (on["improved"] + on["unchanged"] + on["worsened"] == on["n"] == b["opportunity_days"]
                    and off["improved"] + off["unchanged"] + off["worsened"] == off["n"] == b["no_opportunity_days"]
                    and off["improved"] == 0
                    and b["opportunity_days"] + b["no_opportunity_days"] == b["n_days"]
                    and mv["improved"] + mv["unchanged"] + mv["worsened"] == mv["n"] == b["moved_days"]
                    and b["moved_days"] + b["kept_usual_days"] == b["n_days"])
        notes.append(f"{policy}: fırsat {b['opportunity_days']} ({on['improved']}/{on['unchanged']}/{on['worsened']}), "
                     f"fırsatsız {b['no_opportunity_days']} ({off['unchanged']}/{off['worsened']}), "
                     f"istek {b['moved_days']} ({mv['improved']}/{mv['unchanged']}/{mv['worsened']})")
    check("Fırsat ve istek sayıları paydalarına eşit", sums_ok, "; ".join(notes))
    sc_e = config.ApplianceScenario(window_start=config.EVENING_WINDOW[0], window_end=config.EVENING_WINDOW[1],
                                    fixed_start=config.EVENING_WINDOW[0])
    val = table[table["split"] == "validation"]
    vdays = features.complete_days(val)
    vmean = {s: np.mean([scheduling.peak_with_appliance(val.loc[val["date"] == d, "target_kw"].sort_index().to_numpy(),
                                                        s, sc_e) for d in vdays]) for s in sc_e.valid_starts}
    timer = min(vmean, key=lambda s: (round(vmean[s], 9), s))
    et = m["evening_timer_exploratory"]["1.0"]
    check("Akşam zamanlayıcısı yalnızca doğrulama döneminden seçildi", timer == et["timer_start"],
          f"{len(vdays)} doğrulama gününde en düşük ortalama tepe {timer}.00 ({vmean[timer]:.3f} kW); "
          f"metrics.json: {et['timer_start']}.00")
    clean, unchanged = True, True
    for d in [demo_day] + list(res.day_status.loc[res.day_status["status"] == "forecast_only", "date"])[:2]:
        v = app_logic.day_view(res, d)
        exp = app_logic.day_export(res, v, revealed=False)
        clean &= not any(c.startswith(("actual", "realised", "target", "hindsight")) for c in exp.columns)
        mutated = app_logic.Results(res.predictions.copy(), res.daily, res.metrics, res.complete_days, res.day_status)
        mask = mutated.predictions["date"] == d
        mutated.predictions.loc[mask, "target_kw"] = 99.0
        v2 = app_logic.day_view(mutated, d)
        exp2 = app_logic.day_export(mutated, v2, revealed=False)
        unchanged &= exp.equals(exp2) and v["known_at_midnight"]["advice_text"] == v2["known_at_midnight"]["advice_text"]
    check("Gece yarısı ekranı ve CSV'si günün ölçümlerini içermiyor", clean and unchanged,
          "açıklamadan önceki CSV'de ölçüm sütunu yok; günün ölçümleri 99 kW yapılınca tavsiye ve CSV birebir aynı")

    flex, flex_days = flexibility.evaluate(res.predictions)
    old = m["flexibility_exploratory"]
    flex_ok = all(
        flex["plans"][key]["n_days"] == len(res.complete_days)
        and flex["plans"][key]["shifted_kwh"] == old["plans"][key]["shifted_kwh"]
        and flex["plans"][key]["days_worsened"] == old["plans"][key]["days_worsened"]
        and abs(flex["plans"][key]["mean_peak_improvement_kw"] - old["plans"][key]["mean_peak_improvement_kw"]) < 2e-6
        for key in flexibility.LABELS
    )
    used = flex_days[flex_days["plan"] == "flexibility"].set_index("date")
    usual = flex_days[flex_days["plan"] == "usual"].set_index("date")
    constraint = (used["predicted_peak_kw"] <= usual["predicted_peak_kw"] + config.TIE_TOLERANCE_KW).all()
    check("Esneklik senaryosu ortak günleri ve tahmin kısıtını koruyor", flex_ok and constraint,
          f"{len(used)} ortak gün; {used['shifted_kwh'].sum():.0f} kWh yoğun pencere dışında; "
          "önerilen başlangıçların tahmini ev tepesi her zamanki saatten yüksek değil")

    passed = all(c["passed"] for c in CHECKS)
    (config.OUTPUT_DIR / "verification.json").write_text(
        json.dumps({"all_passed": passed, "selected_depth": depth, "checks": CHECKS},
                   indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[gridpredict] verification {'PASSED' if passed else 'FAILED'} "
          f"({sum(c['passed'] for c in CHECKS)}/{len(CHECKS)} checks)")
    return passed
