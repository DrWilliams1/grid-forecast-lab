"""Acquire and validate the official EIA JEA hourly data without an API key.

The target is reported interval energy in MWh. No function in this module fills
missing targets or replaces reported values with EIA's adjusted/imputed series.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import socket
import tempfile
import time
import urllib.error
import urllib.request
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import openpyxl
import pandas as pd


SOURCE_URL = "https://www.eia.gov/electricity/gridmonitor/knownissues/xls/JEA.xlsx"
MAX_DOWNLOAD_BYTES = 150 * 1024 * 1024
MAX_UNCOMPRESSED_BYTES = 1536 * 1024 * 1024
CANONICAL_COLUMNS = (
    "timestamp_utc",
    "demand_mwh",
    "valid_target",
    "is_imputed",
    "offset_flag",
    "demand_range_error",
    "operator_forecast_mwh",
    "broad_data_issue",
)
BOOL_COLUMNS = (
    "valid_target", "is_imputed", "offset_flag", "demand_range_error", "broad_data_issue"
)
NOTES = [
    "EIA Form EIA-930, JEA balancing authority; public official workbook, no API key required.",
    "Demand is reported MWh over a one-hour interval; timestamp_utc identifies its end.",
    "Reported targets are never filled or replaced with adjusted/imputed demand.",
    "valid_target requires a finite positive reported value, no demand-range flag, and no imputation.",
    "UTC-offset flags describe BA-submitted offsets; they do not automatically invalidate the canonical EIA UTC index.",
    "Broad source issues may concern generation/interchange and do not automatically invalidate demand.",
    "Trailing operator-forecast rows may have no actual demand; use latest_actual_utc for the usable target cutoff.",
    "This is a retrieved, potentially revised historical vintage, not an as-published historical archive.",
    "Operator forecasts are retained for reference only; public availability may be later than a model forecast origin.",
]


class DataError(ValueError):
    """The source or cached data does not satisfy the explicit data contract."""


class AcquisitionError(RuntimeError):
    """A source download failed; the previously saved snapshot is unchanged."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _iso(value: pd.Timestamp | None) -> str | None:
    return None if value is None or pd.isna(value) else value.isoformat().replace("+00:00", "Z")


def _number(value: Any, field: str, row_number: int) -> float:
    if value is None or (isinstance(value, str) and not value.strip()):
        return float("nan")
    if isinstance(value, bool):
        raise DataError(f"Boolean in numeric source field {field!r}, row {row_number}")
    try:
        return float(value)
    except (TypeError, ValueError) as error:
        raise DataError(f"Nonnumeric source field {field!r}, row {row_number}") from error


def _flag(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"", "0", "0.0", "false", "no", "n"}:
            return False
        # A nonempty textual range warning also constitutes a quality flag.
        return True
    if isinstance(value, (float, np.floating)) and math.isnan(value):
        return False
    return bool(value)


def _stamp(value: Any, row_number: int) -> pd.Timestamp:
    if not isinstance(value, (datetime, pd.Timestamp)):
        raise DataError(f"UTC time is not a datetime in source row {row_number}")
    result = pd.Timestamp(value)
    result = result.tz_localize("UTC") if result.tzinfo is None else result.tz_convert("UTC")
    if pd.isna(result) or result != result.floor("h"):
        raise DataError(f"Invalid or non-hourly source timestamp in row {row_number}")
    return result


def _headers(sheet: Any, required: set[str]) -> dict[str, int]:
    names = list(next(sheet.iter_rows(min_row=1, max_row=1, values_only=True)))
    repeated = {name for name in names if name in required and names.count(name) > 1}
    missing = required.difference(names)
    if missing or repeated:
        raise DataError(
            f"Unexpected schema in {sheet.title!r}: missing={sorted(missing)}, "
            f"duplicate={sorted(repeated)}"
        )
    return {name: names.index(name) for name in required}


def _validate_frame(df: pd.DataFrame) -> None:
    if tuple(df.columns) != CANONICAL_COLUMNS:
        raise DataError(f"Canonical columns must be {CANONICAL_COLUMNS}")
    if df.empty:
        raise DataError("The requested interval has no source rows")
    if str(df["timestamp_utc"].dtype) != "datetime64[ns, UTC]":
        raise DataError("Canonical timestamps must be timezone-aware UTC datetimes")
    stamps = df["timestamp_utc"]
    if stamps.isna().any() or stamps.duplicated().any():
        raise DataError("Canonical UTC timestamps contain missing values or duplicates")
    if not stamps.is_monotonic_increasing or not stamps.eq(stamps.dt.floor("h")).all():
        raise DataError("Canonical timestamps must be sorted and exactly on UTC hours")
    for name in BOOL_COLUMNS:
        if df[name].dtype != bool or df[name].isna().any():
            raise DataError(f"Canonical {name} must contain explicit boolean values")
    for name in ("demand_mwh", "operator_forecast_mwh"):
        if not pd.api.types.is_float_dtype(df[name]):
            raise DataError(f"Canonical {name} must be floating-point numeric data")
    expected = (
        np.isfinite(df["demand_mwh"]) & df["demand_mwh"].gt(0)
        & ~df["is_imputed"] & ~df["demand_range_error"]
    )
    if not df["valid_target"].equals(expected.rename("valid_target")):
        raise DataError("valid_target contradicts the documented reported-target policy")
    if not expected.any():
        raise DataError("The source contains no usable reported demand observations")


def _metrics(df: pd.DataFrame) -> dict[str, Any]:
    stamps = df["timestamp_utc"]
    reported = np.isfinite(df["demand_mwh"])
    first_reported = stamps[reported].min()
    latest_reported = stamps[reported].max()
    latest_actual = stamps[df["valid_target"]].max()
    missing = ~reported
    internal = missing & stamps.between(first_reported, latest_reported)
    trailing = missing & stamps.gt(latest_reported)
    expected_grid = pd.date_range(stamps.iloc[0], stamps.iloc[-1], freq="h")
    missing_stamps = expected_grid.difference(pd.DatetimeIndex(stamps))
    return {
        "rows": int(len(df)),
        "reported_observations": int(reported.sum()),
        "valid_observations": int(df["valid_target"].sum()),
        "internal_missing": int(internal.sum()),
        "trailing_forecast_only": int((trailing & np.isfinite(df["operator_forecast_mwh"])).sum()),
        "trailing_unreported_hours": int(trailing.sum()),
        "imputed_observations": int(df["is_imputed"].sum()),
        "offset_flags": int(df["offset_flag"].sum()),
        "demand_range_flags": int(df["demand_range_error"].sum()),
        "broad_data_issues": int(df["broad_data_issue"].sum()),
        "nonpositive_reported": int((reported & df["demand_mwh"].le(0)).sum()),
        "missing_grid_hours": int(len(missing_stamps)),
        "missing_grid_hour_examples": [_iso(v) for v in missing_stamps[:24]],
        "start_utc": _iso(stamps.iloc[0]),
        "end_utc": _iso(stamps.iloc[-1]),
        "latest_reported_utc": _iso(latest_reported),
        "latest_actual_utc": _iso(latest_actual),
        "source_units": "MWh per one-hour interval",
        "timestamp_convention": "hour ending",
        "local_calendar_timezone": "America/New_York",
        "notes": NOTES.copy(),
    }


def extract_workbook(path: Path, start: str = "2022-01-01") -> tuple[pd.DataFrame, dict]:
    """Extract reported hourly values plus quality flags from an official workbook.

    Missing timestamps are reported in metadata, never silently inserted. Source
    datetime cells are interpreted according to EIA's explicit UTC-time column.
    """
    path = Path(path)
    if path.stat().st_size > MAX_DOWNLOAD_BYTES:
        raise DataError("Source workbook exceeds the configured 150 MiB limit")
    try:
        with zipfile.ZipFile(path) as archive:
            if sum(member.file_size for member in archive.infolist()) > MAX_UNCOMPRESSED_BYTES:
                raise DataError("Workbook uncompressed size exceeds the safety limit")
    except zipfile.BadZipFile as error:
        raise DataError("The source is not a valid XLSX ZIP container") from error
    cutoff = pd.Timestamp(start)
    cutoff = cutoff.tz_localize("UTC") if cutoff.tzinfo is None else cutoff.tz_convert("UTC")
    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    records: dict[pd.Timestamp, dict[str, Any]] = {}
    try:
        required_sheets = {"Published Hourly Data", "Known Data Issues"}
        if not required_sheets.issubset(workbook.sheetnames):
            raise DataError(f"Workbook is missing sheets: {sorted(required_sheets.difference(workbook.sheetnames))}")
        sheet = workbook["Published Hourly Data"]
        columns = _headers(sheet, {"BA", "UTC time", "Demand", "Demand forecast", "Imputed demand"})
        for row_number, row in enumerate(sheet.iter_rows(min_row=2, max_col=max(columns.values()) + 1,
                                                        values_only=True), start=2):
            if all(v is None for v in row):
                continue
            stamp = _stamp(row[columns["UTC time"]], row_number)
            if stamp < cutoff:
                continue
            if row[columns["BA"]] != "JEA":
                raise DataError(f"Expected JEA balancing authority in source row {row_number}")
            if stamp in records:
                raise DataError(f"Duplicate source UTC timestamp: {stamp.isoformat()}")
            demand = _number(row[columns["Demand"]], "Demand", row_number)
            imputed = _number(row[columns["Imputed demand"]], "Imputed demand", row_number)
            records[stamp] = {
                "timestamp_utc": stamp,
                "demand_mwh": demand,
                "is_imputed": not math.isnan(imputed),
                "operator_forecast_mwh": _number(row[columns["Demand forecast"]], "Demand forecast", row_number),
            }
        quality = workbook["Known Data Issues"]
        qcols = _headers(quality, {"BA", "UTC time", "D range error", "UTC offset mismatch", "Data issue"})
        seen: set[pd.Timestamp] = set()
        for row_number, row in enumerate(quality.iter_rows(min_row=2, max_col=max(qcols.values()) + 1,
                                                         values_only=True), start=2):
            if all(v is None for v in row):
                continue
            stamp = _stamp(row[qcols["UTC time"]], row_number)
            if stamp not in records:
                continue
            if stamp in seen or row[qcols["BA"]] != "JEA":
                raise DataError(f"Duplicate or non-JEA quality row at {stamp.isoformat()}")
            seen.add(stamp)
            record = records[stamp]
            record["offset_flag"] = _flag(row[qcols["UTC offset mismatch"]])
            record["demand_range_error"] = _flag(row[qcols["D range error"]])
            record["broad_data_issue"] = _flag(row[qcols["Data issue"]])
            record["valid_target"] = (
                math.isfinite(record["demand_mwh"]) and record["demand_mwh"] > 0
                and not record["is_imputed"] and not record["demand_range_error"]
            )
        if len(seen) != len(records):
            raise DataError(f"Quality sheet omitted {len(records) - len(seen)} extracted UTC hours")
    finally:
        workbook.close()
    df = pd.DataFrame([records[k] for k in sorted(records)], columns=CANONICAL_COLUMNS)
    if not df.empty:
        df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True).astype("datetime64[ns, UTC]")
        df[["demand_mwh", "operator_forecast_mwh"]] = df[["demand_mwh", "operator_forecast_mwh"]].astype(float)
        df[list(BOOL_COLUMNS)] = df[list(BOOL_COLUMNS)].astype(bool)
    _validate_frame(df)
    metadata = _metrics(df)
    metadata.update({
        "source_url": SOURCE_URL,
        "source_sha256": _sha256(path),
        "source_bytes": path.stat().st_size,
        "extraction_start": cutoff.date().isoformat(),
    })
    return df, metadata


def _read_json(path: Path) -> dict[str, Any]:
    result = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(result, dict):
        raise DataError(f"Expected a JSON object in {path.name}")
    return result


def load_cached(data_dir: Path) -> tuple[pd.DataFrame, dict]:
    """Load a reproducible canonical snapshot and verify its recorded digest."""
    data_dir = Path(data_dir)
    canonical = data_dir / "hourly.csv"
    manifest = data_dir / "source_manifest.json"
    if not canonical.is_file() or not manifest.is_file():
        raise FileNotFoundError("No complete cached snapshot; acquire real source data first")
    metadata = _read_json(manifest)
    if metadata.get("canonical_sha256") != _sha256(canonical):
        raise DataError("Canonical CSV SHA-256 does not match source_manifest.json")
    df = pd.read_csv(canonical)
    if tuple(df.columns) != CANONICAL_COLUMNS:
        raise DataError("Cached canonical CSV has an unexpected schema")
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True, errors="raise").astype("datetime64[ns, UTC]")
    for name in BOOL_COLUMNS:
        if df[name].dtype != bool:
            values = df[name].astype(str).str.lower()
            if not values.isin({"true", "false"}).all():
                raise DataError(f"Invalid cached boolean column: {name}")
            df[name] = values.map({"true": True, "false": False}).astype(bool)
    for name in ("demand_mwh", "operator_forecast_mwh"):
        df[name] = pd.to_numeric(df[name], errors="raise").astype(float)
    _validate_frame(df)
    actual = _metrics(df)
    for key in ("rows", "reported_observations", "valid_observations", "start_utc", "end_utc", "latest_actual_utc"):
        if metadata.get(key) != actual[key]:
            raise DataError(f"Cached manifest field {key!r} disagrees with its canonical CSV")
    return df, metadata


def _download(raw_dir: Path, conditional: dict[str, Any]) -> tuple[Path | None, dict[str, Any]]:
    headers = {"User-Agent": "GridForecastLab/0.1 (public EIA-930 research data)", "Accept": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"}
    if conditional.get("source_etag"):
        headers["If-None-Match"] = conditional["source_etag"]
    if conditional.get("source_last_modified"):
        headers["If-Modified-Since"] = conditional["source_last_modified"]
    transient = {408, 429, 500, 502, 503, 504}
    last_error: Exception | None = None
    for attempt in range(3):
        descriptor, name = tempfile.mkstemp(prefix=".JEA-download-", suffix=".xlsx", dir=raw_dir)
        os.close(descriptor)
        temporary = Path(name)
        try:
            request = urllib.request.Request(SOURCE_URL, headers=headers)
            with urllib.request.urlopen(request, timeout=45) as response, temporary.open("wb") as output:
                length = response.headers.get("Content-Length")
                if length and int(length) > MAX_DOWNLOAD_BYTES:
                    raise AcquisitionError("Source response exceeds the configured 150 MiB limit")
                total = 0
                digest = hashlib.sha256()
                for block in iter(lambda: response.read(1024 * 1024), b""):
                    total += len(block)
                    if total > MAX_DOWNLOAD_BYTES:
                        raise AcquisitionError("Source download exceeded the configured 150 MiB limit")
                    output.write(block)
                    digest.update(block)
                if length and total != int(length):
                    raise AcquisitionError("Source response ended before its declared Content-Length")
                output.flush()
                os.fsync(output.fileno())
                metadata = {
                    "source_url": SOURCE_URL,
                    "source_sha256": digest.hexdigest(),
                    "source_bytes": total,
                    "source_last_modified": response.headers.get("Last-Modified"),
                    "source_etag": response.headers.get("ETag"),
                    "source_response_date": response.headers.get("Date"),
                    "source_retrieved_at": _now(),
                    "source_checked_at": _now(),
                }
            if not zipfile.is_zipfile(temporary):
                raise AcquisitionError("EIA response was not an XLSX workbook")
            return temporary, metadata
        except urllib.error.HTTPError as error:
            temporary.unlink(missing_ok=True)
            if error.code == 304:
                return None, {**conditional, "source_checked_at": _now()}
            last_error = error
            if error.code not in transient:
                raise AcquisitionError(f"EIA download returned HTTP {error.code}; cached snapshot preserved") from error
            retry_after = error.headers.get("Retry-After", "")
            # Do not ignore a server's requested cooldown or perform a long sleep.
            if retry_after and (not retry_after.isdigit() or int(retry_after) > 4):
                raise AcquisitionError("EIA requested a cooldown; retry on a later run") from error
            delay = max(2 ** attempt, int(retry_after or 0))
        except (urllib.error.URLError, TimeoutError, socket.timeout, ConnectionError) as error:
            temporary.unlink(missing_ok=True)
            last_error = error
            delay = 2 ** attempt
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
        if attempt < 2:
            time.sleep(min(delay, 4))
    raise AcquisitionError("EIA download failed after bounded transient retries; cached snapshot preserved") from last_error


def _commit_files(staged: list[tuple[Path, Path]]) -> None:
    """Replace complete files, rolling back all replacements after an I/O failure.

    A filesystem that also rejects rollback cannot be repaired here. In that
    case retain recovery copies rather than destroying the last good bytes.
    The canonical digest prevents readers accepting a mixed CSV/manifest pair.
    """
    backups: dict[Path, Path | None] = {}
    replaced: list[Path] = []
    preserve_backups = False
    try:
        for _, destination in staged:
            if destination.exists():
                backup = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.backup")
                try:
                    os.link(destination, backup)
                except OSError:
                    shutil.copy2(destination, backup)
                backups[destination] = backup
            else:
                backups[destination] = None
        for source, destination in staged:
            os.replace(source, destination)
            replaced.append(destination)
    except BaseException as original_error:
        rollback_errors: list[str] = []
        for destination in reversed(replaced):
            backup = backups[destination]
            try:
                if backup is None:
                    destination.unlink(missing_ok=True)
                else:
                    os.replace(backup, destination)
            except OSError as rollback_error:
                rollback_errors.append(f"{destination.name}: {rollback_error}")
        if rollback_errors:
            preserve_backups = True
            raise AcquisitionError(
                "Snapshot replacement and rollback failed; recovery backups retained: "
                + "; ".join(rollback_errors)
            ) from original_error
        raise
    finally:
        for source, _ in staged:
            source.unlink(missing_ok=True)
        if not preserve_backups:
            for backup in backups.values():
                if backup is not None:
                    backup.unlink(missing_ok=True)


def _source_provenance(raw: Path, data_dir: Path) -> dict[str, Any]:
    digest = _sha256(raw)
    manifest = data_dir / "source_manifest.json"
    if manifest.exists():
        saved = _read_json(manifest)
        if saved.get("source_sha256") == digest:
            return {k: v for k, v in saved.items() if k.startswith("source_")}
    receipt = raw.with_suffix(".download.json")
    info: dict[str, Any] = {}
    if receipt.exists():
        received = _read_json(receipt)
        if received.get("sha256") != digest:
            raise DataError("Seed workbook SHA-256 does not match its download receipt")
        headers = {k.lower(): v for k, v in received.get("headers", {}).items()}
        info = {
            "source_last_modified": headers.get("last-modified"),
            "source_etag": headers.get("etag"),
            "source_response_date": headers.get("date"),
        }
    return {
        **info,
        "source_url": SOURCE_URL,
        "source_sha256": digest,
        "source_bytes": raw.stat().st_size,
        "source_last_modified": info.get("source_last_modified"),
        "source_retrieved_at": datetime.fromtimestamp(raw.stat().st_mtime, timezone.utc).isoformat().replace("+00:00", "Z"),
        "source_checked_at": _now(),
    }


def _save_snapshot(data_dir: Path, df: pd.DataFrame, metadata: dict, new_raw: Path | None = None) -> dict:
    token = uuid.uuid4().hex
    csv_stage = data_dir / f".hourly-{token}.csv"
    json_stage = data_dir / f".manifest-{token}.json"
    try:
        df.to_csv(csv_stage, index=False, date_format="%Y-%m-%dT%H:%M:%S%z", lineterminator="\n")
        manifest = {**metadata, "canonical_sha256": _sha256(csv_stage), "canonical_bytes": csv_stage.stat().st_size,
                    "manifest_version": 1, "snapshot_written_at": _now()}
        json_stage.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        staged = [] if new_raw is None else [(new_raw, data_dir / "raw" / "JEA.xlsx")]
        staged += [(csv_stage, data_dir / "hourly.csv"), (json_stage, data_dir / "source_manifest.json")]
        _commit_files(staged)
        return manifest
    finally:
        csv_stage.unlink(missing_ok=True)
        json_stage.unlink(missing_ok=True)
        if new_raw is not None:
            new_raw.unlink(missing_ok=True)


def acquire(data_dir: Path, refresh: bool = True) -> tuple[pd.DataFrame, dict]:
    """Refresh from EIA, or reuse a verified canonical/raw cache explicitly.

    A failed refresh raises and preserves the last good files; it never silently
    claims old data were refreshed. With ``refresh=False`` a canonical snapshot
    is preferred. If only the raw workbook is present it is extracted locally.
    """
    data_dir = Path(data_dir)
    raw_dir = data_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    canonical = data_dir / "hourly.csv"
    manifest = data_dir / "source_manifest.json"
    raw = raw_dir / "JEA.xlsx"
    if not refresh and (canonical.exists() or manifest.exists()):
        return load_cached(data_dir)
    previous = _source_provenance(raw, data_dir) if raw.exists() else {}
    candidate: Path | None = None
    if refresh:
        candidate, source_info = _download(raw_dir, previous)
        if candidate is None and canonical.exists() and manifest.exists():
            df, metadata = load_cached(data_dir)
            metadata["source_checked_at"] = source_info["source_checked_at"]
            metadata = _save_snapshot(data_dir, df, metadata)
            return df, metadata
    else:
        if not raw.exists():
            raise FileNotFoundError("No cached canonical data or data/raw/JEA.xlsx; run with refresh=True")
        source_info = previous
    source = candidate if candidate is not None else raw
    try:
        df, metadata = extract_workbook(source)
        metadata.update(source_info)
        metadata = _save_snapshot(data_dir, df, metadata, candidate)
        return df, metadata
    finally:
        if candidate is not None:
            candidate.unlink(missing_ok=True)
