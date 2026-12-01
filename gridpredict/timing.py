"""How long the nightly computation takes, measured on this machine (the source of the "ms per home" figure).

Two steps are timed with ``time.perf_counter`` on the saved French household (``outputs/hourly_context.csv``):

* per home and night: the 7-day same-hour median forecast plus the household flexibility rule, done the simple
  pandas way the "Kendi verinle dene" tab does it (``own_data.median_forecast`` + ``flexibility.plans``);
* per group of 100 homes and night: the coordinated slot assignment (``feeder_coord.coordinate``) on 100
  forecasts taken from 100 different days of the same household.

The median of 7 repeated runs is reported. Results depend on the computer; the processor is recorded.

    .venv/bin/python -m gridpredict.timing      # writes outputs/timing.json
"""
from __future__ import annotations

import json
import platform
import time

import numpy as np
import pandas as pd

from . import config, feeder_coord, flexibility, own_data


def _median_seconds(fn, repeats: int = 7) -> float:
    runs = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        runs.append(time.perf_counter() - t0)
    return float(np.median(runs))


def measure(out_dir=config.OUTPUT_DIR) -> dict:
    ctx = pd.read_csv(out_dir / "hourly_context.csv", parse_dates=["timestamp"], index_col="timestamp")["power_kw"]
    days = pd.date_range(ctx.index.min().normalize() + pd.Timedelta(days=8), ctx.index.max().normalize(), freq="D")
    fcs = [own_data.median_forecast(ctx, d) for d in days]
    fcs = [f["forecast_kw"] for f in fcs if f["complete"]][:100]
    sample = days[:50]

    def per_home():
        for d in sample:
            fc = own_data.median_forecast(ctx, d)
            if fc["complete"]:
                flexibility.plans(fc["forecast_kw"])

    def per_group():
        homes = list(range(len(fcs)))
        feeder_coord.coordinate(dict(enumerate(fcs)), homes, np.sum(fcs, axis=0), np.random.default_rng(5))

    home_s = _median_seconds(per_home) / len(sample)
    group_s = _median_seconds(per_group)
    out = {
        "ms_per_home_night_forecast_and_rule": 1000 * home_s,
        "ms_per_100_home_group_coordination": 1000 * group_s,
        "ms_per_home_night_total": 1000 * (home_s + group_s / len(fcs)),
        "homes_in_group": len(fcs),
        "repeats": 7,
        "machine": f"{platform.machine()} · {platform.processor() or platform.platform()}",
        "python": platform.python_version(),
        "note": "Bu bilgisayarda ölçüldü; başka donanımda farklı olur. Tahmin + hane kuralı her ev için, koordinasyon "
                "100 evlik grup için bir kez çalışır.",
    }
    (out_dir / "timing.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    print(json.dumps(measure(), indent=2, ensure_ascii=False))
