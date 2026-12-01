"""Illustrative bill effect of moving appliance energy between multi-time tariff periods.

Prices are EPDK's official tariff table valid from 4 April 2026 (Kurul Kararı 14461, Resmî Gazete
04.04.2026, sayı 33214): low voltage, single-term, residential ("AG Tek Terim, Mesken"), multi-time
("çok zamanlı") active-energy charge plus distribution charge, taxes excluded. Time bands from the same
table: gündüz 06-17, puant 17-22, gece 22-06.

This is an example calculation, not a measured saving: the appliance uses the same energy in every plan,
only households on the multi-time tariff see a price difference, and nobody's bill was observed.

    .venv/bin/python -m gridpredict.tariff     # writes outputs/tariff_illustration.json
"""
from __future__ import annotations

import json
from pathlib import Path

from . import config

SOURCE = {
    "publisher": "EPDK (Enerji Piyasası Düzenleme Kurumu)",
    "title": "4 Nisan 2026 Tarihinden İtibaren Geçerli Tarife Tablosu",
    "decision": "Kurul Kararı 14461 (02.04.2026); Resmî Gazete 04.04.2026, sayı 33214",
    "page": "https://www.epdk.gov.tr/Detay/Icerik/3-1327/elektrik-faturalarina-esas-tarife-tablolari",
    "file_sha256": "0d5c58cdb831cd85fb8c32dedf13801909ef94f0c2ee5d153b1534517897fe43",
    "row": "Dağıtım Sistemi Kullanıcıları · AG Tek Terim · Mesken",
    "note": "Vergiler hariç perakende satış tarifesi = enerji bedeli + dağıtım bedeli (tablonun kendi notu).",
}
ENERGY_KR = {"gunduz": 195.0640, "puant": 374.7551, "gece": 51.3656}   # kr/kWh, çok zamanlı aktif enerji
DISTRIBUTION_KR = 242.49                                                  # kr/kWh, dağıtım bedeli
SINGLE_TIME_ENERGY_KR = {"8_kwh_gun_ve_alti": 49.4065, "8_kwh_gun_ustu": 189.5808}
BANDS = {"gunduz": (6, 17), "puant": (17, 22)}                            # everything else is gece


def band(hour: int) -> str:
    for name, (a, b) in BANDS.items():
        if a <= hour % 24 < b:
            return name
    return "gece"


def price_tl(hour: int) -> float:
    """Tax-excluded retail price (TL/kWh) of the multi-time residential tariff at a clock hour."""
    return (ENERGY_KR[band(hour)] + DISTRIBUTION_KR) / 100


def cycle_cost_tl(start: int, power_kw: float = 1.0, duration_h: int = 2) -> float:
    return sum(power_kw * price_tl(start + k) for k in range(duration_h))


def build(out_dir: Path = config.OUTPUT_DIR) -> dict:
    """Turn the simulated puant shifts (France, Germany) into TL with the official prices."""
    m = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))["flexibility_exploratory"]
    ext = json.loads((out_dir / "external_validation.json").read_text(encoding="utf-8"))["pooled_household_days"]
    diff = price_tl(18) - price_tl(22)        # every shifted kWh leaves 17-22 and lands in 22-24 (gece)
    per_day = {}
    for name, plans, days in (("france", m["plans"], m["plans"]["flexibility"]["n_days"]),
                              ("germany", ext, ext["days"])):
        per_day[name] = {key: plans[key]["shifted_kwh"] * diff / days for key in ("timer", "peak", "flexibility")}
    kwh_per_day = ext["flexibility"]["shifted_kwh"] / ext["days"]
    scenario = [{"homes": 1000, "acceptance": a, "shifted_kwh_per_day": 1000 * a * kwh_per_day,
                 "mean_puant_reduction_kw": 1000 * a * kwh_per_day / 5,
                 "tl_per_day": 1000 * a * kwh_per_day * diff}
                for a in (0.1, 0.3, 0.5)]
    out = {
        "note": "Örnek hesap, ölçülmüş tasarruf değil. Cihaz her planda aynı enerjiyi tüketir; fark yalnızca çok "
                "zamanlı tarifedeki hanelerin faturasında oluşur. Karbon hesaplanmadı (saatlik üretim karışımı "
                "gerekir).",
        "source": SOURCE,
        "prices_tl_per_kwh": {b: (ENERGY_KR[b] + DISTRIBUTION_KR) / 100 for b in ENERGY_KR},
        "single_time_tl_per_kwh": {k: (v + DISTRIBUTION_KR) / 100 for k, v in SINGLE_TIME_ENERGY_KR.items()},
        "bands": {"gunduz": "06-17", "puant": "17-22", "gece": "22-06"},
        "puant_minus_gece_tl_per_kwh": diff,
        "cycle_cost_tl": {"usual_18": cycle_cost_tl(18), "timer_22": cycle_cost_tl(22),
                          "day_scenario_16": cycle_cost_tl(16), "day_scenario_14": cycle_cost_tl(14)},
        "tl_per_household_day": per_day,
        "scenario_1000_homes": scenario,
        "scenario_assumptions": "Almanya'daki esneklik kuralının hane-günü başına ortalama kaydırması "
                                f"({kwh_per_day:.3f} kWh); öneri kabul edilen her hanede günde bir çevrim; "
                                "puant 5 saat. Kabul oranı bilinmiyor.",
    }
    (out_dir / "tariff_illustration.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n",
                                                      encoding="utf-8")
    return out


if __name__ == "__main__":
    print(json.dumps(build(), indent=2, ensure_ascii=False))
