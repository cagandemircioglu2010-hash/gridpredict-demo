"""'Kendi verinle dene': tomorrow's advice from someone's own hourly meter file.

Local only. The uploaded bytes are parsed in memory by the Streamlit session;
nothing here writes to disk, and nothing is added to ``outputs/``, the reports
or the submission archive.

File format (documented for users in ``samples/README.md``):

* ``timestamp`` - local clock time, ``YYYY-MM-DD HH:MM`` (seconds optional),
  on the hour. A row stands for the 60 minutes that *start* at that time:
  ``2026-11-21 14:00`` covers 14:00-15:00.
* ``power_kw`` - mean power over that hour in kW (for an hourly interval this
  equals the kWh used in the hour).
* Missing hours: leave the row out or leave ``power_kw`` empty. They stay
  missing; nothing is interpolated.

The forecast is the portable benchmark from the study: for each target hour,
the median of the same clock hour on the 7 days before the forecast midnight,
with at least 4 valid values. Only readings strictly before that midnight are
read. Advice uses the same household rule as the demo.
"""
from __future__ import annotations

import io
import re
import warnings

import numpy as np
import pandas as pd

from . import config, scheduling
from .config import ApplianceScenario

MAX_PLAUSIBLE_KW = 50.0        # a household hourly mean above this is almost surely W, not kW
MAX_ROWS = 24 * 366 * 3        # three years of hourly rows is plenty for a 7-day median
MIN_HISTORY_DAYS = 7
_ISO = re.compile(r"^\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}(?::\d{2})?$")
_OFFSET = re.compile(r"(?:Z|[+-]\d{2}:?\d{2})$")


class MeterDataError(ValueError):
    """A problem with the uploaded file, explained in Turkish for the user."""


def _rows(index_list, limit=3) -> str:
    """Spreadsheet-style row numbers (header = row 1)."""
    shown = [str(int(i) + 2) for i in list(index_list)[:limit]]
    more = len(index_list) - limit
    return ", ".join(shown) + (f" ve {more} satır daha" if more > 0 else "")


def parse_meter_csv(raw: bytes | str) -> tuple[pd.Series, dict]:
    """Validate an hourly meter CSV and return a continuous hourly series (NaN = missing)."""
    if isinstance(raw, bytes):
        try:
            raw = raw.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise MeterDataError("Dosya UTF-8 metin olarak okunamadı. CSV'yi UTF-8 olarak kaydedin.") from exc
    raw = raw.strip()
    if not raw:
        raise MeterDataError("Dosya boş.")
    first_line = raw.splitlines()[0]
    sep = ";" if first_line.count(";") > first_line.count(",") else ","
    try:
        df = pd.read_csv(io.StringIO(raw), sep=sep, dtype=str, keep_default_na=False)
    except Exception as exc:  # noqa: BLE001 - any parser error becomes a user message
        raise MeterDataError(f"CSV okunamadı: {exc}") from exc
    df.columns = [str(c).strip().lower() for c in df.columns]
    if len(df) > MAX_ROWS:
        raise MeterDataError(f"Dosya çok uzun ({len(df)} satır). Son birkaç haftayı yüklemeniz yeterli.")

    if "power_kw" not in df.columns:
        watt = [c for c in df.columns if c in ("power_w", "w", "watt", "watts", "power")]
        energy = [c for c in df.columns if "kwh" in c]
        if watt:
            raise MeterDataError(f"Güç sütunu '{watt[0]}' bulundu ama birimi kW olmalı ve adı 'power_kw' olmalı. "
                                 "Değerler watt ise 1000'e bölün.")
        if energy:
            raise MeterDataError(f"'{energy[0]}' sütunu bulundu. Saatlik veride bir saatte kullanılan kWh, o saatin "
                                 "ortalama gücüne (kW) sayıca eşittir; değerler gerçekten saatlikse sütunun adını "
                                 "'power_kw' yapın.")
    missing_cols = [c for c in ("timestamp", "power_kw") if c not in df.columns]
    if missing_cols:
        raise MeterDataError("Gerekli sütunlar eksik: " + ", ".join(missing_cols)
                             + f". Bulunan sütunlar: {', '.join(df.columns) or 'yok'}. "
                               "Beklenen başlık satırı: timestamp,power_kw")
    if df.empty:
        raise MeterDataError("Dosyada başlık satırından başka satır yok.")

    ts_text = df["timestamp"].str.strip()
    with_offset = ts_text[ts_text.str.contains(_OFFSET)]
    if len(with_offset):
        raise MeterDataError("Zaman damgaları yerel saat olmalı, saat dilimi eki olmadan (ör. '+03:00' ya da 'Z' "
                             f"yok). Sorunlu satırlar: {_rows(with_offset.index)}.")
    not_iso = ts_text[~ts_text.str.match(_ISO)]
    if len(not_iso):
        raise MeterDataError("Tarih biçimi belirsiz ya da tanınmıyor: zaman damgası 'YYYY-AA-GG SS:DD' biçiminde "
                             f"olmalı (ör. 2026-11-21 14:00). '{not_iso.iloc[0]}' gibi biçimlerde gün ile ay "
                             f"karışabilir. Sorunlu satırlar: {_rows(not_iso.index)}.")
    ts = pd.to_datetime(ts_text.str.replace("T", " ", regex=False), format="mixed", errors="coerce")
    bad_ts = ts[ts.isna()]
    if len(bad_ts):
        raise MeterDataError(f"Geçersiz tarih ya da saat (ör. 31 Şubat). Sorunlu satırlar: {_rows(bad_ts.index)}.")
    off_hour = ts[(ts.dt.minute != 0) | (ts.dt.second != 0)]
    if len(off_hour):
        raise MeterDataError("Zaman damgaları saat başı olmalı (ör. 14:00). Saatten kısa aralıklı (ör. 15 dakikalık) "
                             f"veri desteklenmiyor; önce saatlik ortalamaya çevirin. Sorunlu satırlar: "
                             f"{_rows(off_hour.index)}.")
    dup = ts[ts.duplicated(keep=False)]
    if len(dup):
        raise MeterDataError("Aynı saat birden fazla kez var (ör. yaz saatinden kışa geçişte 25 saatlik gün). Her "
                             "saat yalnızca bir kez yer almalı; 23 ya da 25 saatlik günler desteklenmiyor. Tekrar eden "
                             f"satırlar: {_rows(dup.index)}.")

    text = df["power_kw"].str.strip()
    if sep == ";":
        text = text.str.replace(",", ".", regex=False)      # decimal comma in ';'-separated files
    empty = text == ""
    values = pd.to_numeric(text.where(~empty), errors="coerce")
    not_number = values[values.isna() & ~empty]
    if len(not_number):
        raise MeterDataError(f"power_kw sayı olmalı. Sayıya çevrilemeyen satırlar: {_rows(not_number.index)}.")
    nonfinite = values[~np.isfinite(values.fillna(0.0))]
    if len(nonfinite):
        raise MeterDataError(f"power_kw sonlu bir sayı olmalı (inf kabul edilmez). Satırlar: {_rows(nonfinite.index)}.")
    negative = values[values < 0]
    if len(negative):
        raise MeterDataError("Negatif güç kabul edilmez (ör. çatı güneş paneli ihracatı). Yalnızca evin çektiği gücü "
                             f"yükleyin. Sorunlu satırlar: {_rows(negative.index)}.")
    huge = values[values > MAX_PLAUSIBLE_KW]
    if len(huge):
        raise MeterDataError(f"{MAX_PLAUSIBLE_KW:.0f} kW'tan büyük saatlik ortalama var; bu bir ev için olağan değil. "
                             f"Değerler watt (W) olabilir: 1000'e bölüp kW olarak yükleyin. Satırlar: {_rows(huge.index)}.")

    series = pd.Series(values.to_numpy(dtype=float), index=pd.DatetimeIndex(ts), name="power_kw").sort_index()
    start = series.index.min().normalize()
    end = series.index.max().normalize() + pd.Timedelta(hours=23)
    full = series.reindex(pd.date_range(start, end, freq="h", name="timestamp"))
    n_days = len(full) // 24
    report = {
        "rows": int(len(df)),
        "first_timestamp": str(series.index.min()),
        "last_timestamp": str(series.index.max()),
        "calendar_days": int(n_days),
        "hours_on_index": int(len(full)),
        "valid_hours": int(full.notna().sum()),
        "missing_hours": int(full.isna().sum()),
        "empty_cells": int(empty.sum()),
        "separator": sep,
    }
    if n_days < MIN_HISTORY_DAYS:
        raise MeterDataError(f"En az {MIN_HISTORY_DAYS} günlük veri gerekiyor; dosyada {n_days} takvim günü var.")
    return full, report


def forecast_dates(series: pd.Series) -> list[pd.Timestamp]:
    """Forecast midnights that have 7 days of possible history: day 8 ... the day after the last reading."""
    first = series.index.min().normalize()
    last = series.index.max().normalize()
    return list(pd.date_range(first + pd.Timedelta(days=MIN_HISTORY_DAYS), last + pd.Timedelta(days=1), freq="D"))


def median_forecast(series: pd.Series, target_date) -> dict:
    """24 forecasts for ``target_date`` from readings strictly before its midnight."""
    issue = pd.Timestamp(target_date).normalize()
    past = series[series.index < issue]                       # the future is cut away before anything is read
    hours = pd.date_range(issue, periods=24, freq="h")
    same_hour = np.column_stack([past.reindex(hours - pd.Timedelta(days=k)).to_numpy() for k in range(1, 8)])
    n_valid = np.sum(~np.isnan(same_hour), axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        median = np.where(n_valid >= config.MEAN7_MIN_VALID, np.nanmedian(same_hour, axis=1), np.nan)
    short = [int(h) for h in np.flatnonzero(n_valid < config.MEAN7_MIN_VALID)]
    return {"date": issue, "hours": np.arange(24), "forecast_kw": median, "n_valid": n_valid,
            "complete": not short, "short_hours": short}


def advice_for(series: pd.Series, target_date, scenario: ApplianceScenario) -> dict:
    """Household-rule advice for ``target_date`` (or the usual start, with a reason, as a fallback)."""
    from .app_logic import advice_sentence
    from .textfmt import hhmm

    fc = median_forecast(series, target_date)
    known = {"usual_start": scenario.fixed_start, "fallback": not fc["complete"], "forecast_peaks_by_start": {}}
    if fc["complete"]:
        peaks = scheduling.peaks_by_start(fc["forecast_kw"], scenario)
        known.update({"recommended_start": scheduling.household_start(fc["forecast_kw"], scenario),
                      "forecast_peaks_by_start": peaks})
        reason = None
    else:
        known["recommended_start"] = scenario.fixed_start
        listed = ", ".join(hhmm(h) for h in fc["short_hours"][:6]) + ("…" if len(fc["short_hours"]) > 6 else "")
        reason = (f"{len(fc['short_hours'])} saat için son 7 günde en az {config.MEAN7_MIN_VALID} geçerli ölçüm yok "
                  f"({listed}). Tahmin uydurmuyoruz; her zamanki saat yedek karar olarak gösterilir.")
    known["advice_text"] = advice_sentence(known, scenario)
    return {**fc, **known, "fallback_reason": reason}


def sample_text() -> str:
    """The bundled synthetic format example (not a real household)."""
    return (config.ROOT / "samples" / "ornek_sayac_verisi_SENTETIK.csv").read_text(encoding="utf-8")
