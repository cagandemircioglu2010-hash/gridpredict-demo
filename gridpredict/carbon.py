"""Carbon intensity of Türkiye's electricity by hour, and what moving load out of the puant does to it.

Data: EPİAŞ Şeffaflık Platformu, "Gerçek Zamanlı Üretim" (real-time generation by source, data from TEİAŞ),
1 Dec 2025 - 30 Nov 2026, 8,760 hours. The hourly table was summed in the browser into two small tables
(``samples/epias_uretim_ozeti_2025-12_2026-11.csv``): MWh by hour of day over the whole year, and MWh by month for
three windows (puant 17-22, gece 22-24, gündüz 10-16). Each row was checked against a checksum.

Emission factors: IPCC AR5 WGIII Annex III, Table A.III.2, life-cycle medians (g CO2e/kWh), as transcribed on
Wikipedia ("Life-cycle greenhouse gas emissions of energy sources"); the IPCC PDF itself could not be fetched. The
table has no oil row and no separate lignite row: fuel oil is set to 650 (assumption; share ~0.2 %), lignite and
imported/hard coal use the coal (PC) value. A coal-heavy sensitivity uses the IPCC maximum for coal (910) and the
minimum for gas (410).

Limits: average (not marginal) intensity; licensed generation only (unlicensed solar, a large part of Türkiye's
solar, is not in this table, so midday looks dirtier than it is); net imports excluded.

    .venv/bin/python -m gridpredict.carbon      # writes outputs/turkey_carbon.json
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from . import config

DATA = config.ROOT / "samples" / "epias_uretim_ozeti_2025-12_2026-11.csv"
SOURCES = ("gas", "oil", "lig", "coal", "hyd", "wnd", "sun", "geo", "bio", "wh")
FACTORS = {"gas": 490, "oil": 650, "lig": 820, "coal": 820, "hyd": 24, "wnd": 11, "sun": 48, "geo": 38, "bio": 230,
           "wh": 0}
COAL_HEAVY = {**FACTORS, "lig": 910, "coal": 910, "gas": 410}
NAMES = {"gas": "doğal gaz, LNG, nafta", "oil": "fuel oil", "lig": "linyit", "coal": "ithal kömür, taş kömür, asfaltit",
         "hyd": "barajlı ve akarsu", "wnd": "rüzgâr", "sun": "güneş (lisanslı)", "geo": "jeotermal", "bio": "biyokütle",
         "wh": "atık ısı"}
WINDOWS = {"puant_17_22": (17, 22), "gece_22_24": (22, 24), "gunduz_10_16": (10, 16)}
SOURCE = {
    "data": "EPİAŞ Şeffaflık Platformu · Elektrik · Gerçekleşen Üretim · Gerçek Zamanlı Üretim (veri kaynağı TEİAŞ), "
            "01.12.2025–30.11.2026, 8.760 saat; https://seffaflik.epias.com.tr/electricity/electricity-generation/"
            "ex-post-generation/real-time-generation",
    "factors": "IPCC AR5 WGIII Annex III, Table A.III.2, yaşam döngüsü medyanları (g CO2e/kWh); Wikipedia 'Life-cycle "
               "greenhouse gas emissions of energy sources' sayfasındaki aktarımdan okundu (IPCC PDF'ine erişilemedi).",
}


def intensity(frame: pd.DataFrame, factors: dict) -> pd.Series:
    """Average g CO2e per kWh of domestic generation for each row (net imports excluded)."""
    gen = frame[list(SOURCES)].sum(axis=1)
    return sum(frame[s] * factors[s] for s in SOURCES) / gen


def window_intensity(hours: pd.DataFrame, a: int, b: int, factors: dict) -> float:
    s = hours[(hours["hour"] >= a) & (hours["hour"] < b)]
    return float(sum((s[x] * factors[x]).sum() for x in SOURCES) / s[list(SOURCES)].sum(axis=1).sum())


def build(out_dir: Path = config.OUTPUT_DIR) -> dict:
    d = pd.read_csv(DATA)
    hours = d[d["table"] == "saat"].copy()
    hours["hour"] = hours["hour"].astype(int)
    hours = hours.sort_values("hour")
    months = d[d["table"] == "ay_pencere"].copy()
    months["g_per_kwh"] = intensity(months, FACTORS)
    win = {k: window_intensity(hours, a, b, FACTORS) for k, (a, b) in WINDOWS.items()}
    win_heavy = {k: window_intensity(hours, a, b, COAL_HEAVY) for k, (a, b) in WINDOWS.items()}
    delta = win["gece_22_24"] - win["puant_17_22"]                       # g per kWh moved from puant to 22-24
    pivot = months.pivot(index="month", columns="window", values="g_per_kwh")
    monthly = [{"month": m, **{w: float(pivot.loc[m, w]) for w in WINDOWS}} for m in pivot.index]
    share = {}
    for k, (a, b) in WINDOWS.items():
        s = hours[(hours["hour"] >= a) & (hours["hour"] < b)][list(SOURCES)].sum()
        share[k] = {x: float(s[x] / s.sum()) for x in SOURCES}
    sens = json.loads((out_dir / "feeder_sensitivity.json").read_text(encoding="utf-8"))["variants"]
    scale = {}
    for v in ("base", "varied_usual", "varied_accept_50"):
        kwh = 10 * sens[v]["plans"]["coordinated"]["mean_shifted_kwh_per_group_day"]   # per 1,000 homes and day
        scale[v] = {"shifted_kwh_per_day": kwh, "kg_co2e_per_day": kwh * delta / 1000,
                    "t_co2e_per_year": kwh * delta * 365 / 1e6}
    out = {
        "note": "Ortalama (marjinal değil) karbon yoğunluğu; yalnızca lisanslı üretim (lisanssız güneş tabloda yok, bu "
                "yüzden gündüz olduğundan kirli görünür); net ithalat hariç. Örnek hesap, ölçülmüş azaltım değil.",
        "source": SOURCE,
        "factors_g_per_kwh": FACTORS,
        "factor_assumptions": "Fuel oil 650 (IPCC tablosunda yok; payı ~%0,2). Linyit, ithal kömür, taş kömür ve "
                              "asfaltit: IPCC 'Coal – PC' medyanı 820. Atık ısı 0.",
        "source_names": NAMES,
        "hours": int(hours["n_hours"].iloc[0]) * 24,
        "hourly_g_per_kwh": [float(x) for x in intensity(hours, FACTORS)],
        "windows_g_per_kwh": win,
        "windows_g_per_kwh_coal_heavy": win_heavy,
        "puant_to_gece_delta_g_per_kwh": delta,
        "puant_to_gece_delta_pct": 100 * delta / win["puant_17_22"],
        "puant_to_gece_delta_g_per_kwh_coal_heavy": win_heavy["gece_22_24"] - win_heavy["puant_17_22"],
        "months_gece_dirtier": int(sum(r["gece_22_24"] > r["puant_17_22"] for r in monthly)),
        "monthly_windows_g_per_kwh": monthly,
        "generation_share_by_window": share,
        "scale_1000_homes": scale,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "turkey_carbon.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    r = build()
    print(json.dumps({k: r[k] for k in ("windows_g_per_kwh", "windows_g_per_kwh_coal_heavy",
                                          "puant_to_gece_delta_g_per_kwh", "puant_to_gece_delta_pct",
                                          "months_gece_dirtier", "scale_1000_homes")}, indent=1, ensure_ascii=False))
