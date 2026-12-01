"""Türkiye's hourly national electricity consumption from EPİAŞ daily reports.

EPİAŞ publishes a daily PDF ("Türkiye Elektrik Piyasası Günlük Raporu") with an
hourly table "Saat | Üretim | İthalat | İhracat | Tüketim" (MWh per hour) and the
day's maximum consumption and its hour. This module

* builds the public URL of a report (``report_url``),
* downloads reports with the system ``curl`` (``fetch``; run only on request),
* parses the hourly consumption column and checks it against the report's own
  "Maksimum Tüketim" line (``parse_report``),
* summarises one weekday per month into ``outputs/turkey_demand_monthly.csv``
  and ``.json`` (``build``).

The raw PDFs are not stored in the repository; only parsed hourly values and
their source links are. Run:

    .venv/bin/python -m gridpredict.turkey_demand PDF_DIR            # parse what is in PDF_DIR
    .venv/bin/python -m gridpredict.turkey_demand PDF_DIR --download # fetch one weekday per month first
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

PEAK_WINDOW = (17, 22)        # multi-time tariff peak period (puant), 17.00-22.00
NAME = "epias-bulten-{d:%d.%m.%Y}.pdf"

# Days that are not ordinary working days in Türkiye are skipped (official holidays, Ramadan and the bayram
# after it, Kurban Bayramı). Ramadan 1447: 19.02.2026-19.03.2026, Ramazan Bayramı 20-22.03.2026 (arife
# 19.03); Kurban Bayramı 27-30.05.2026 (arife 26.05).
_HOLIDAYS = {"2025-12-31": "yılbaşı arifesi", "2026-01-01": "yılbaşı", "2026-04-23": "23 Nisan",
             "2026-05-01": "1 Mayıs", "2026-05-19": "19 Mayıs", "2026-07-15": "15 Temmuz", "2026-08-30": "30 Ağustos",
             "2026-10-28": "29 Ekim arifesi", "2026-10-29": "29 Ekim"}
_RANGES = [(dt.date(2026, 2, 19), dt.date(2026, 3, 22), "Ramazan ve Ramazan Bayramı"),
           (dt.date(2026, 5, 26), dt.date(2026, 5, 30), "Kurban Bayramı")]


def excluded(day: dt.date) -> str | None:
    """Reason a day is not an ordinary working day, or None."""
    if str(day) in _HOLIDAYS:
        return _HOLIDAYS[str(day)]
    for a, b, why in _RANGES:
        if a <= day <= b:
            return why
    return None


def _rank(day: dt.date) -> tuple:
    """Preference within a month: Tue-Thu first, then closest to the 15th."""
    return (day.weekday() not in (1, 2, 3), abs((day - dt.date(day.year, day.month, 15)).days))


def report_url(day: dt.date) -> str:
    return f"https://www.epias.com.tr/wp-content/uploads/{day.year}/{day.month:02d}/{NAME.format(d=day)}"


def _num(tok: str) -> int:
    return int(tok.replace(".", ""))


def parse_report(path: Path) -> dict:
    """Return {'hours_mwh': [24 ints], 'max_mwh': int, 'max_hour': int} from one EPİAŞ daily report."""
    import fitz  # PyMuPDF; only needed when rebuilding the data

    return parse_text("\n".join(page.get_text() for page in fitz.open(path)), path.name)


def parse_text(text: str, name: str = "rapor") -> dict:
    """Parse the hourly consumption table from the text of one report (see ``parse_report``)."""
    path = Path(name)
    tokens = [t.strip() for t in text.split("\n") if t.strip()]
    start = None
    for i in range(len(tokens) - 5):
        if tokens[i:i + 5] == ["Saat", "Üretim", "İthalat", "İhracat", "Tüketim"]:
            start = i + 5
            break
    if start is None:
        raise ValueError(f"{path.name}: hourly consumption table not found")
    hours, j = [], start
    for h in range(24):
        if tokens[j] != str(h):
            raise ValueError(f"{path.name}: expected hour {h}, found {tokens[j]!r}")
        hours.append(_num(tokens[j + 4]))
        j += 5
    m = re.search(r"Maksimum Tüketim\s+([\d.]+)\s+(\d{1,2})", text)
    if not m:
        raise ValueError(f"{path.name}: 'Maksimum Tüketim' line not found")
    max_mwh, max_hour = _num(m.group(1)), int(m.group(2))
    if max(hours) != max_mwh or int(np.argmax(hours)) != max_hour:
        raise ValueError(f"{path.name}: parsed table disagrees with the report's own maximum")
    return {"hours_mwh": hours, "max_mwh": max_mwh, "max_hour": max_hour}


def mid_month_weekdays(first: dt.date, months: int) -> list[list[dt.date]]:
    """For each month, ordinary weekdays near the 15th (Tue-Thu first) to try in order."""
    out, y, m = [], first.year, first.month
    for _ in range(months):
        base = dt.date(y, m, 15)
        days = [base + dt.timedelta(days=k) for k in range(-10, 11)]
        days = [d for d in days if d.weekday() < 5 and d.month == m and not excluded(d)]
        days.sort(key=_rank)
        out.append(days)
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def fetch(pdf_dir: Path, first: dt.date, months: int = 12) -> list[Path]:
    """Download one report per month with the system curl (public files, no login)."""
    pdf_dir.mkdir(parents=True, exist_ok=True)
    got = []
    for candidates in mid_month_weekdays(first, months):
        for day in candidates:
            target = pdf_dir / NAME.format(d=day)
            if target.exists() and target.stat().st_size > 100_000:
                got.append(target)
                break
            r = subprocess.run(["curl", "-fsSL", "--max-time", "60", "-o", str(target), report_url(day)])
            if r.returncode == 0 and target.stat().st_size > 100_000:
                got.append(target)
                break
            target.unlink(missing_ok=True)
    return got


def build(pdf_dir: Path, out_dir: Path = config.OUTPUT_DIR) -> dict:
    rows, days = [], []
    chosen = {}
    for path in sorted(pdf_dir.glob("epias-bulten-*.pdf")):
        day = dt.datetime.strptime(path.stem.replace("epias-bulten-", ""), "%d.%m.%Y").date()
        if excluded(day):
            continue
        key = (day.year, day.month)
        if key not in chosen or _rank(day) < _rank(chosen[key][0]):
            chosen[key] = (day, path)
    for day, path in chosen.values():
        rep = parse_report(path)
        gw = [v / 1000 for v in rep["hours_mwh"]]
        a, b = PEAK_WINDOW
        days.append({
            "date": str(day), "weekday": day.weekday(), "peak_hour": rep["max_hour"], "peak_gw": rep["max_mwh"] / 1000,
            "peak_in_puant": a <= rep["max_hour"] < b, "puant_mean_gw": float(np.mean(gw[a:b])),
            "rest_mean_gw": float(np.mean(gw[:a] + gw[b:])), "late_mean_gw": float(np.mean(gw[22:24])),
            "hours_gw": gw, "source": report_url(day),
        })
        rows += [{"date": str(day), "hour": h, "demand_mwh": v, "source": report_url(day)}
                 for h, v in enumerate(rep["hours_mwh"])]
    days.sort(key=lambda d: d["date"])
    summary = {
        "note": "One ordinary weekday near the 15th of each month (official holidays, Ramadan and bayram days "
                "skipped); EPİAŞ Türkiye Elektrik Piyasası Günlük Raporu, hourly "
                "consumption (Tüketim, MWh per hour). Parsed values are checked against each report's own maximum.",
        "unit": "GW (MWh per hour / 1000)", "puant_window": list(PEAK_WINDOW), "n_days": len(days),
        "first_date": days[0]["date"], "last_date": days[-1]["date"],
        "days_peak_in_puant": sum(d["peak_in_puant"] for d in days),
        "days_peak_daytime": sum(8 <= d["peak_hour"] < 17 for d in days),
        "days_puant_above_rest": sum(d["puant_mean_gw"] > d["rest_mean_gw"] for d in days),
        "days_puant_above_late": sum(d["puant_mean_gw"] > d["late_mean_gw"] for d in days),
        "mean_puant_minus_late_gw": float(np.mean([d["puant_mean_gw"] - d["late_mean_gw"] for d in days])),
        "days": days,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_dir / "turkey_demand_monthly.csv", index=False)
    (out_dir / "turkey_demand_monthly.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
                                                        encoding="utf-8")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pdf_dir", type=Path)
    ap.add_argument("--download", action="store_true", help="fetch one weekday report per month first")
    ap.add_argument("--first", default="2025-12-01", help="first month to fetch (YYYY-MM-DD)")
    args = ap.parse_args()
    if args.download:
        fetch(args.pdf_dir, dt.date.fromisoformat(args.first))
    s = build(args.pdf_dir)
    for d in s["days"]:
        print(d["date"], f"zirve {d['peak_hour']:02d}.00", f"{d['peak_gw']:.1f} GW", "puant" if d["peak_in_puant"] else "")
    print(f"{s['days_peak_in_puant']}/{s['n_days']} günde zirve puant (17-22) içinde")
