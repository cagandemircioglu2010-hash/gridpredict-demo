"""Download, parse and aggregate the UCI household power dataset.

Pipeline:  zip archive -> minute table -> continuous hourly index.

Hourly target rule (version 1): an hour gets a target value only when it
contains 60 distinct minutes with a valid ``Global_active_power`` reading.
Every other hour stays on the index with a missing value, so that shifting by
24 rows always means exactly 24 clock hours.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import ssl
import subprocess
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

from . import config


# ------------------------------------------------------------------ download
def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _archive_is_usable(path: Path) -> bool:
    if not path.exists() or not zipfile.is_zipfile(path):
        return False
    with zipfile.ZipFile(path) as zf:
        return config.RAW_MEMBER in zf.namelist()


def _rel(path: Path) -> str:
    """Project-relative path for reports (never leaks the user's home folder)."""
    try:
        return str(Path(path).resolve().relative_to(config.ROOT))
    except ValueError:
        return Path(path).name


def _ssl_context() -> ssl.SSLContext:
    """Verified TLS context. python.org builds of Python on macOS ship without
    root certificates, so prefer certifi's CA bundle when it is installed."""
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def _fetch(url: str, target: Path) -> None:
    """Download with urllib (certificate-verified); fall back to the system curl."""
    request = urllib.request.Request(url, headers={"User-Agent": "GridPredict/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=120, context=_ssl_context()) as response, \
                open(target, "wb") as fh:
            shutil.copyfileobj(response, fh)
    except Exception:
        if not shutil.which("curl"):
            raise
        subprocess.run(["curl", "-fsSL", "--retry", "2", "-o", str(target), url], check=True, timeout=600)


class ChecksumError(RuntimeError):
    """The archive is not byte-for-byte the published UCI file."""


def download_dataset(dest: Path = config.RAW_ZIP, force: bool = False,
                     expected_sha256: str = config.EXPECTED_SHA256) -> dict:
    """Return a verified copy of the official UCI archive at ``dest``.

    * A cached file is used only if its SHA-256 equals ``expected_sha256``.
    * A fresh download goes to a temporary file next to ``dest``; it replaces
      ``dest`` only after its SHA-256 has been verified, so a failed or
      tampered download can never overwrite a good file.
    * Both official UCI routes serve the same archive (checked 2026-11-30).

    Raises ``RuntimeError`` (or :class:`ChecksumError`) when no verified copy
    can be obtained; the pipeline never falls back to synthetic data.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    cached_note = None
    if dest.exists() and not force:
        digest = sha256_of(dest)
        if digest == expected_sha256 and _archive_is_usable(dest):
            return {"path": _rel(dest), "source": "existing file", "sha256": digest,
                    "sha256_matches_expected": True}
        cached_note = (f"cached file {_rel(dest)} has SHA-256 {digest}, expected {expected_sha256}; "
                       "it was kept unchanged")
        print(f"[gridpredict] {cached_note}. Downloading a fresh copy to verify.", flush=True)

    errors = [cached_note] if cached_note else []
    for url in config.DATA_URLS:
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".part", dir=dest.parent) as tmp:
                tmp_path = Path(tmp.name)
            _fetch(url, tmp_path)
            if not _archive_is_usable(tmp_path):
                errors.append(f"{url}: downloaded file is not the expected zip archive")
                continue
            digest = sha256_of(tmp_path)
            if digest != expected_sha256:
                errors.append(f"{url}: SHA-256 {digest} does not match the expected {expected_sha256}")
                continue
            os.replace(tmp_path, dest)          # atomic: dest is either the old file or the verified one
            tmp_path = None
            return {"path": _rel(dest), "source": url, "sha256": digest, "sha256_matches_expected": True}
        except Exception as exc:  # noqa: BLE001 - report every route's failure
            errors.append(f"{url}: {exc}")
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
    error_cls = ChecksumError if any("SHA-256" in e for e in errors) else RuntimeError
    raise error_cls(
        "Could not obtain a verified copy of the UCI dataset.\n"
        + "\n".join(errors)
        + f"\nDownload it manually from {config.DATA_URLS[0]}, check that its SHA-256 is {expected_sha256}, "
          f"and save it as {_rel(dest)}."
    )


# ------------------------------------------------------------------ parsing
def load_minutes(zip_path: Path = config.RAW_ZIP) -> tuple[pd.DataFrame, dict]:
    """Read Date, Time and Global_active_power straight from the zip archive.

    Returns the minute table (sorted, one row per source line) and a report
    of what was found while parsing.
    """
    if not _archive_is_usable(zip_path):
        raise FileNotFoundError(
            f"{zip_path} is missing or incomplete. Run `.venv/bin/python -m gridpredict download`."
        )
    with zipfile.ZipFile(zip_path) as zf, zf.open(config.RAW_MEMBER) as fh:
        raw = pd.read_csv(
            fh,
            sep=";",
            usecols=["Date", "Time", "Global_active_power"],
            dtype=str,
            keep_default_na=False,
        )

    power_text = raw["Global_active_power"].str.strip()
    missing_marker = power_text.isin(["?", ""])
    power = pd.to_numeric(power_text.where(~missing_marker), errors="coerce")
    unparseable_power = int((power.isna() & ~missing_marker).sum())

    # Day-first dates: 16/12/2006 is 16 December 2006. An explicit format
    # makes the parser fail loudly instead of guessing month-first.
    timestamp = pd.to_datetime(
        raw["Date"].str.strip() + " " + raw["Time"].str.strip(),
        format="%d/%m/%Y %H:%M:%S",
        errors="coerce",
    )
    unparseable_ts = int(timestamp.isna().sum())

    minutes = pd.DataFrame({"timestamp": timestamp, "power_kw": power})
    was_sorted = bool(minutes["timestamp"].dropna().is_monotonic_increasing)
    minutes = minutes.dropna(subset=["timestamp"]).sort_values("timestamp", kind="stable")
    minutes = minutes.reset_index(drop=True)

    dup_mask = minutes["timestamp"].duplicated(keep=False)
    n_dup_rows = int(dup_mask.sum())
    conflicting = 0
    if n_dup_rows:
        spread = minutes[dup_mask].groupby("timestamp")["power_kw"].agg(lambda s: s.nunique())
        conflicting = int((spread > 1).sum())

    first, last = minutes["timestamp"].iloc[0], minutes["timestamp"].iloc[-1]
    expected_minutes = int((last - first) / pd.Timedelta(minutes=1)) + 1
    off_grid = int((minutes["timestamp"].dt.second != 0).sum())

    report = {
        "raw_rows": int(len(raw)),
        "rows_with_missing_marker": int(missing_marker.sum()),
        "rows_with_unparseable_power": unparseable_power,
        "rows_with_unparseable_timestamp": unparseable_ts,
        "source_was_sorted": was_sorted,
        "duplicate_timestamp_rows": n_dup_rows,
        "duplicate_timestamps_with_conflicting_values": conflicting,
        "timestamps_not_on_minute_grid": off_grid,
        "first_timestamp": str(first),
        "last_timestamp": str(last),
        "expected_minutes_between_first_and_last": expected_minutes,
        "minute_grid_is_gap_free": bool(
            expected_minutes == minutes["timestamp"].nunique() and off_grid == 0
        ),
        "valid_minute_readings": int(minutes["power_kw"].notna().sum()),
    }
    return minutes, report


# ------------------------------------------------------------------ hourly
def to_hourly(minutes: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Aggregate minutes to a continuous hourly index of mean active power.

    The index runs from 00:00 on the first recorded day to 23:00 on the last
    recorded day, so every calendar day has exactly 24 rows.
    """
    valid = minutes.dropna(subset=["power_kw"])
    # Duplicated minutes (if any) are averaged and counted once: the rule is
    # about *distinct* valid minutes.
    per_minute = valid.groupby(valid["timestamp"].dt.floor("min"))["power_kw"].mean()
    grouped = per_minute.groupby(per_minute.index.floor("h"))
    stats = pd.DataFrame({"mean_kw": grouped.mean(), "n_valid_minutes": grouped.size()})

    first_day = minutes["timestamp"].min().normalize()
    last_day = minutes["timestamp"].max().normalize()
    index = pd.date_range(first_day, last_day + pd.Timedelta(hours=23), freq="h", name="timestamp")
    hourly = stats.reindex(index)
    hourly["n_valid_minutes"] = hourly["n_valid_minutes"].fillna(0).astype(int)
    complete = hourly["n_valid_minutes"] == config.MINUTES_PER_HOUR
    hourly["power_kw"] = hourly["mean_kw"].where(complete)
    hourly = hourly[["power_kw", "n_valid_minutes"]]

    rec_start = minutes["timestamp"].min().floor("h")
    rec_end = minutes["timestamp"].max().floor("h")
    inside = (hourly.index >= rec_start) & (hourly.index <= rec_end)
    n_valid_by_day = hourly["power_kw"].notna().groupby(hourly.index.normalize()).sum()

    report = {
        "hours_on_index": int(len(hourly)),
        "calendar_days_on_index": int(len(n_valid_by_day)),
        "valid_hourly_targets": int(complete.sum()),
        "excluded_hours_total": int((~complete).sum()),
        "excluded_hours_inside_recording": int((~complete & inside).sum()),
        "excluded_hours_outside_recording_padding": int((~complete & ~inside).sum()),
        "excluded_hours_with_zero_valid_minutes": int(
            ((hourly["n_valid_minutes"] == 0) & inside).sum()
        ),
        "excluded_hours_partially_valid": int(
            ((hourly["n_valid_minutes"] > 0) & ~complete).sum()
        ),
        "days_with_24_valid_hours": int((n_valid_by_day == 24).sum()),
        "first_hour": str(hourly.index[0]),
        "last_hour": str(hourly.index[-1]),
        "mean_hourly_power_kw": float(hourly["power_kw"].mean()),
        "max_hourly_power_kw": float(hourly["power_kw"].max()),
        "max_minute_power_kw": float(minutes["power_kw"].max()),
    }
    return hourly, report


def assert_continuous_hourly(index: pd.DatetimeIndex) -> None:
    # Compare as timedeltas: pandas may store datetimes in s, ms, us or ns.
    diffs = pd.Series(index).diff().iloc[1:]
    if len(index) > 1 and not diffs.eq(pd.Timedelta(hours=1)).all():
        raise ValueError("hourly index is not continuous: lag-by-rows would be wrong")


def save_hourly(hourly: pd.DataFrame, path: Path = config.HOURLY_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # No float_format: pandas writes shortest round-trip repr, so reloading
    # gives bit-identical values (tree split thresholds depend on them).
    hourly.to_csv(path)


def load_hourly(path: Path = config.HOURLY_FILE) -> pd.DataFrame:
    hourly = pd.read_csv(path, parse_dates=["timestamp"], index_col="timestamp")
    hourly.index.freq = "h"
    assert_continuous_hourly(hourly.index)
    return hourly
