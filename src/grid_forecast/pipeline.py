"""Production training, future forecasts, durable prediction ledger and site build."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import sys

import joblib
import numpy as np
import pandas as pd

from .features import FEATURE_DELAY_HOURS, build_features, feature_contract, utc
from .models import LABELS, fit_estimator, predict, regression_metrics, residual_radius

LIVE_MIN_OBSERVED_FRACTION = .75


class SourceNotReadyError(ValueError):
    """Reported actuals do not reach the unchanged future forecast cutoff."""

    def __init__(self, origin_utc, cutoff_utc, latest_actual_utc, message=None):
        self.origin_utc = utc(origin_utc)
        self.cutoff_utc = utc(cutoff_utc)
        self.latest_actual_utc = utc(latest_actual_utc)
        super().__init__(message or (
            f"Source stale for this forecast: need actuals through {self.cutoff_utc.isoformat()}; "
            f"latest is {self.latest_actual_utc.isoformat()}"
        ))


def now_utc() -> pd.Timestamp:
    return pd.Timestamp(datetime.now(timezone.utc))


def atomic_json(path: Path, value: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)


def frame_hash(data: pd.DataFrame) -> str:
    return hashlib.sha256(data.to_csv(index=False).encode()).hexdigest()


def latest_actual(data: pd.DataFrame) -> pd.Timestamp:
    valid = data.valid_target.astype(bool) & np.isfinite(data.demand_mwh) & (data.demand_mwh > 0)
    if not valid.any():
        raise ValueError("No valid reported actual demand")
    return utc(pd.to_datetime(data.loc[valid, "timestamp_utc"], utc=True).max())


def source_check_diagnostics(data: pd.DataFrame, source: dict, origin_utc, *,
                             acquire_source: bool, source_changed: bool | None) -> dict:
    """Describe the acquisition that returned in this attempt, not the old forecast.

    Required-interval counts include every expected UTC hour after the latest
    valid actual through the unchanged cutoff, inclusive. Missing-reported and
    imputed counts overlap when an imputed value replaces an absent report.
    Cached mode retains the source receipt's old timestamps and explicitly does
    not claim a new network check.
    """
    stamp = lambda value: None if value is None or pd.isna(value) else utc(value).isoformat().replace("+00:00", "Z")
    stamps = pd.DatetimeIndex(pd.to_datetime(data.timestamp_utc, utc=True))
    values = data.demand_mwh.to_numpy(dtype=float)
    reported = np.isfinite(values)
    latest = latest_actual(data)
    origin = utc(origin_utc) if origin_utc is not None else None
    cutoff = origin - pd.Timedelta(hours=FEATURE_DELAY_HOURS) if origin is not None else None
    shortfall = max(0., (cutoff - latest).total_seconds() / 3600) if cutoff is not None else None
    interval = None
    if cutoff is not None:
        needed = pd.date_range(latest + pd.Timedelta(hours=1), cutoff, freq="h") if latest < cutoff else pd.DatetimeIndex([], tz="UTC")
        indexed = data.set_index(stamps).reindex(needed)
        demand = indexed.demand_mwh.to_numpy(dtype=float)
        valid = indexed.valid_target.eq(True).to_numpy() & np.isfinite(demand) & (demand > 0)
        interval = {
            "start_utc": stamp(needed[0]) if len(needed) else None,
            "end_utc": stamp(needed[-1]) if len(needed) else None,
            "hours": int(len(needed)),
            "missing_reported_hours": int((~np.isfinite(demand)).sum()),
            "imputed_hours": int(indexed.is_imputed.eq(True).sum()) if "is_imputed" in indexed else 0,
            "invalid_target_hours": int((~valid).sum()),
        }
    receipt_fields = (
        "source_url", "source_sha256", "canonical_sha256", "source_checked_at",
        "source_retrieved_at", "source_last_modified", "source_response_date",
        "source_etag", "rows", "reported_observations", "valid_observations",
        "imputed_observations", "trailing_unreported_hours", "trailing_forecast_only",
    )
    return {
        "acquired_in_attempt": True,
        "acquisition_mode": "live" if acquire_source else "cached",
        "freshly_checked": bool(acquire_source),
        **{key: source.get(key) for key in receipt_fields},
        "source_changed": source_changed,
        "latest_reported_utc": stamp(stamps[reported].max()) if reported.any() else None,
        "latest_actual_utc": stamp(latest),
        "workbook_end_utc": source.get("end_utc", stamp(stamps.max())),
        "forecast_origin_utc": stamp(origin),
        "required_cutoff_utc": stamp(cutoff),
        "shortfall_hours": shortfall,
        "required_interval": interval,
        "count_note": "Required UTC hours after the latest valid actual through the cutoff, inclusive; missing reported and imputed counts may overlap.",
    }


def train_production(data: pd.DataFrame, selected: str, origin_utc, artifact_dir: Path) -> dict:
    origin = utc(origin_utc)
    if origin != origin.floor("h"):
        raise ValueError("Forecast origin must be a whole UTC hour")
    cutoff = origin - pd.Timedelta(hours=FEATURE_DELAY_HOURS)
    latest = latest_actual(data)
    if latest < cutoff:
        raise SourceNotReadyError(origin, cutoff, latest)
    x = build_features(data, available_through=cutoff)
    d = data.set_index(pd.DatetimeIndex(pd.to_datetime(data.timestamp_utc, utc=True)))
    y = d.demand_mwh.astype(float)
    eligible = d.valid_target.astype(bool) & np.isfinite(y) & (y > 0) & np.isfinite(x).all(axis=1)
    cal_start = (cutoff - pd.Timedelta(days=60)).floor("D")
    fit_end = cal_start - pd.Timedelta(hours=FEATURE_DELAY_HOURS)
    train_mask = eligible & (x.index <= fit_end)
    cal_mask = eligible & (x.index > cal_start) & (x.index <= cutoff)
    if train_mask.sum() < 1000 or cal_mask.sum() < 500:
        raise ValueError("Insufficient chronological training or calibration history")
    estimator = fit_estimator(selected, x.loc[train_mask], y.loc[train_mask])
    calibration_prediction = predict(selected, estimator, x.loc[cal_mask])
    radius = residual_radius(y.loc[cal_mask], calibration_prediction)
    metadata = {
        "model_id": selected, "model_label": LABELS[selected],
        "feature_columns": list(x.columns), "feature_contract": feature_contract(),
        "train_label_start_utc": y.loc[train_mask].index.min().isoformat(),
        "train_label_max_utc": y.loc[train_mask].index.max().isoformat(),
        "calibration_origin_start_utc": cal_start.isoformat(),
        "calibration_label_start_utc": y.loc[cal_mask].index.min().isoformat(),
        "calibration_label_max_utc": y.loc[cal_mask].index.max().isoformat(),
        "availability_cutoff_utc": cutoff.isoformat(),
        "training_rows": int(train_mask.sum()), "calibration_rows": int(cal_mask.sum()),
        "radius_mwh": radius, "band_level": .9,
        "live_quality_gate": {"minimum_observed_fraction": LIVE_MIN_OBSERVED_FRACTION, "windows_hours": [24, 72, 168], "scope": "New live issuance only; the frozen historical benchmark cohort is unchanged."},
        "training_data_sha256": frame_hash(data.loc[pd.to_datetime(data.timestamp_utc, utc=True) <= cutoff]),
        "feature_builder_sha256": hashlib.sha256(Path(__file__).with_name("features.py").read_bytes()).hexdigest(),
        "models_source_sha256": hashlib.sha256(Path(__file__).with_name("models.py").read_bytes()).hexdigest(),
        "software": {name: importlib.metadata.version(name) for name in ("numpy", "pandas", "scikit-learn", "scipy", "joblib")},
        "python": sys.version.split()[0],
    }
    version = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()[:16]
    metadata.update(model_version=version, created_at_utc=now_utc().isoformat())
    bundle = {**metadata, "estimator": estimator}
    artifact_dir.mkdir(parents=True, exist_ok=True)
    temp = artifact_dir / "production_model.joblib.tmp"
    joblib.dump(bundle, temp, compress=3)
    temp.replace(artifact_dir / "production_model.joblib")
    atomic_json(artifact_dir / "production_model.json", metadata)
    return bundle


def build_forecast(data: pd.DataFrame, bundle: dict, origin_utc, issued_at=None) -> dict:
    origin = utc(origin_utc)
    issued = utc(issued_at) if issued_at is not None else now_utc()
    if origin != origin.floor("h"):
        raise ValueError("Forecast origin must be a whole UTC hour")
    if origin < issued:
        raise ValueError("A live forecast must begin at or after its actual issuance time")
    cutoff = origin - pd.Timedelta(hours=FEATURE_DELAY_HOURS)
    latest = latest_actual(data)
    if latest < cutoff:
        raise SourceNotReadyError(origin, cutoff, latest, "Source is too stale for the requested future forecast")
    if utc(bundle["availability_cutoff_utc"]) > cutoff:
        raise ValueError("Model/calibration uses labels unavailable at the requested origin")
    targets = pd.date_range(origin + pd.Timedelta(hours=1), periods=24, freq="h")
    x = build_features(data, targets=targets, available_through=cutoff)
    if list(x.columns) != bundle["feature_columns"]:
        raise ValueError("Model feature schema does not match inference")
    if not np.isfinite(x.to_numpy()).all():
        raise ValueError("Required lagged observations are missing; no forecast was fabricated")
    coverage_columns = [f"observed_fraction_{window}" for window in (24, 72, 168)]
    if (x[coverage_columns] < LIVE_MIN_OBSERVED_FRACTION).any().any():
        raise ValueError("Insufficient raw observation coverage: live forecasts require at least 75% observed inputs in every 24/72/168-hour window")
    values = predict(bundle["model_id"], bundle["estimator"], x)
    radius = float(bundle["radius_mwh"])
    points = [{"t": t.isoformat(), "prediction": float(p), "lower": max(0., float(p - radius)), "upper": float(p + radius), "weekly_baseline": float(base), "horizon": h} for h, (t, p, base) in enumerate(zip(targets, values, x.lag_168), start=1)]
    peak_idx = int(np.argmax(values))
    return {
        "status": "ready", "reason": None, "origin_utc": origin.isoformat(),
        "issued_at_utc": issued.isoformat(), "available_through_utc": cutoff.isoformat(),
        "model": bundle["model_id"], "model_label": bundle["model_label"],
        "model_version": bundle["model_version"], "band_label": "90% empirical prediction band",
        "peak_mwh": float(values[peak_idx]), "peak_time_utc": targets[peak_idx].isoformat(),
        "total_mwh": float(np.sum(values)), "points": points,
    }


def update_ledger(state_dir: Path, forecast: dict, data: pd.DataFrame, source_sha: str) -> dict:
    """Append issued predictions. Never revise an already-issued prediction."""
    state_dir.mkdir(parents=True, exist_ok=True)
    path = state_dir / "forecast_ledger.csv"
    ledger = pd.read_csv(path, float_precision="round_trip") if path.exists() else pd.DataFrame()
    forecast_id = f"{forecast['origin_utc']}__{forecast['model_version']}"
    if ledger.empty or forecast_id not in set(ledger.forecast_id):
        rows = [{"forecast_id": forecast_id, "issued_at_utc": forecast["issued_at_utc"], "origin_utc": forecast["origin_utc"], "timestamp_utc": p["t"], "prediction_mwh": p["prediction"], "lower_mwh": p["lower"], "upper_mwh": p["upper"], "model_id": forecast["model"], "model_version": forecast["model_version"], "source_sha256": source_sha, "actual_mwh": None, "actual_observed_at_utc": None} for p in forecast["points"]]
        ledger = pd.concat([ledger, pd.DataFrame(rows)], ignore_index=True)
    if ledger.duplicated(["forecast_id", "timestamp_utc"]).any():
        raise ValueError("Duplicate issued forecast rows")
    ledger["actual_observed_at_utc"] = ledger["actual_observed_at_utc"].astype(object)
    valid = data.loc[data.valid_target.astype(bool)].copy()
    lookup = {utc(t).isoformat(): float(v) for t, v in zip(valid.timestamp_utc, valid.demand_mwh)}
    observed_at = now_utc().isoformat()
    for idx in ledger.index[ledger.actual_mwh.isna()]:
        target = utc(ledger.at[idx, "timestamp_utc"]).isoformat()
        if target in lookup and utc(ledger.at[idx, "issued_at_utc"]) < utc(target) <= utc(observed_at):
            ledger.at[idx, "actual_mwh"] = lookup[target]
            ledger.at[idx, "actual_observed_at_utc"] = observed_at
    tmp = path.with_suffix(".tmp")
    ledger.to_csv(tmp, index=False)
    tmp.replace(path)
    scored = ledger.loc[ledger.actual_mwh.notna()]
    result = {"issued_forecasts": int(ledger.forecast_id.nunique()), "scored_hours": len(scored), "mae_mwh": None, "wape_pct": None, "note": "Issued predictions are stored before their target intervals begin. Actuals are attached when later source refreshes provide them; historical benchmark scores are separate."}
    if len(scored):
        result.update(regression_metrics(scored.actual_mwh, scored.prediction_mwh, lower=scored.lower_mwh, upper=scored.upper_mwh))
    return result


def append_run(state_dir: Path, record: dict) -> list:
    state_dir.mkdir(parents=True, exist_ok=True)
    path = state_dir / "runs.json"
    previous = json.loads(path.read_text()) if path.exists() else []
    runs = [r for r in previous if r["run_id"] != record["run_id"]] + [record]
    runs = runs[-90:]
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(runs, indent=2))
    tmp.replace(path)
    return runs


def render_site(root: Path, payload: dict):
    template = root / "web/dashboard.template.html"
    if not template.exists():
        raise ValueError("Dashboard template is not ready")
    text = template.read_text()
    if text.count("__GRID_DATA__") != 1:
        raise ValueError("Dashboard template must contain exactly one data token")
    embedded = json.dumps(payload, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    site = root / "site"
    site.mkdir(exist_ok=True)
    temp = site / "index.html.tmp"
    temp.write_text(text.replace("__GRID_DATA__", embedded))
    temp.replace(site / "index.html")
    atomic_json(site / "dashboard.json", payload)
    atomic_json(site / "run_manifest.json", {"run": payload["run"], "data": payload["data"], "forecast": {k: v for k, v in payload["forecast"].items() if k != "points"}})
    responsive_review = root / "web/responsive-review.html"
    if responsive_review.is_file():
        shutil.copy2(responsive_review, site / "responsive-review.html")


def model_card(root: Path, payload: dict, bundle: dict) -> str:
    e, f, d = payload["evaluation"], payload["forecast"], payload["data"]
    selected_metric = next(m for m in e["metrics"] if m["model"] == e["selected_model"])
    rows = "\n".join(f"| {m['label']} | {m['mae_mwh']:.2f} | {m['rmse_mwh']:.2f} | {m['wape_pct']:.2f}% | {m.get('skill_pct', 0):.2f}% |" for m in e["metrics"])
    return f"""# Grid Forecast Lab — model card

Independent research project by Joe B. Williams, PhD. Source: U.S. Energy Information Administration, JEA workbook, retrieved {payload['run']['source_retrieved_at']}.

## Task and status

Forecast 24 future hourly demand intervals for JEA in Jacksonville, Florida. Target is reported demand in **MWh per hour-long interval**, with **UTC hour-ending timestamps**. Public delivery uses daily batch training/inference and a static dashboard. The repository includes a runnable FastAPI service; no always-on Python API is claimed for GitHub Pages.

Current selected model: **{f['model_label']}**, version `{bundle['model_version']}`. Selection used validation MAE only. Original benchmark and selection are frozen after the first experiment; scheduled refreshes do not retune on the holdout.

## Data and availability

Source: https://www.eia.gov/electricity/gridmonitor/knownissues/xls/JEA.xlsx

Source definitions: https://www.eia.gov/electricity/930-content/about.html

Latest reported actual: {d['latest_actual_utc']}. Records: {d['rows']:,}; reported observations: {d['reported_observations']:,}. Internal missing targets: {d['internal_missing']}; trailing forecast-only rows: {d['trailing_forecast_only']}; offset flags: {d['offset_flags']}.

All features use target lags 48/72/168/336 or rolling statistics ending at target−48h. At issuance O, all 24 predictions use data no later than O−24h. Input-only forward fill is capped at 6h and missingness indicators are retained. Targets are never filled. Published operator forecasts and future weather are excluded. Calendar features describe the operating interval start in America/New_York.

New live issuance additionally requires at least 75% raw observed inputs in each 24/72/168-hour rolling window for every forecast target. This conservative operational check was added after the initial benchmark and does not retrospectively change that frozen benchmark cohort or its model selection.

## Frozen evaluation

Training: {e['train_period']}; validation: {e['validation_period']}; calibration: {e['calibration_period']}; test: {e['test_start_utc']} through {e['test_end_utc']}. Exact split timestamps/counts and excluded rows are in evaluation.json. Availability purges apply to training, selection and calibration labels.

| Candidate | MAE (MWh) | RMSE (MWh) | WAPE | Skill vs weekly |
|---|---:|---:|---:|---:|
{rows}

## Current production fit

Training labels end {bundle['train_label_max_utc']}; calibration labels span {bundle['calibration_label_start_utc']} through {bundle['calibration_label_max_utc']}. The latest60days are reserved for calibration, separated from training by24h. The chosen model configuration is retrained daily; this production fit differs from the frozen historical benchmark fit.

Prediction bands use a finite-sample adjusted 90th percentile of absolute residuals from a separate calibration block. They are empirical bands, not a guaranteed coverage claim for a dependent changing time series. The frozen selected-model band covered **{selected_metric['coverage_pct']:.2f}%** of test observations against a 90% target, with a mean width of **{selected_metric['band_width_mwh']:.2f} MWh**. Coverage fell below its target and needs continued monitoring.

## Monitoring and limitations

Each issued forecast is appended to state/forecast_ledger.csv before its target intervals begin. Future refreshes attach newly available actuals without changing the stored predictions. Source failure/staleness publishes a visible failure state and keeps the last successful result for inspection.

""" + "\n".join(f"- {s}" for s in e["limitations"]) + "\n\nNot affiliated with or endorsed by JEA or EIA. Not an operational dispatch tool.\n"


def refresh(root: Path, *, acquire_source=True) -> dict:
    from .data import acquire
    from .evaluation import experiment
    root = Path(root).resolve()
    started = now_utc()
    run_id = started.strftime("%Y%m%dT%H%M%SZ")
    data = source = origin = None
    source_changed = None
    try:
        # Capture the previous digest before acquisition replaces its manifest.
        previous_source_sha = None
        try:
            previous_source = json.loads((root / "data/source_manifest.json").read_text())
            if isinstance(previous_source, dict):
                previous_source_sha = previous_source.get("source_sha256")
        except (OSError, ValueError):
            # A first acquisition or unreadable prior manifest has no known match.
            pass
        data, source = acquire(root / "data", refresh=acquire_source)
        source_changed = source["source_sha256"] != previous_source_sha
        evaluation_dir = root / "artifacts/evaluation"
        frozen_path = evaluation_dir / "evaluation.json"
        if frozen_path.exists():
            evaluation = json.loads(frozen_path.read_text())
            selection = json.loads((evaluation_dir / "selection.json").read_text())
        else:
            evaluation, _, selection = experiment(data, evaluation_dir)
            atomic_json(evaluation_dir / "source_manifest.json", source)
        # Establish a genuinely future origin after ingestion and any benchmark work.
        origin = now_utc().ceil("h")
        bundle = train_production(data, selection["selected_model"], origin, root / "artifacts")
        if now_utc() > origin:
            origin = now_utc().ceil("h")
            bundle = train_production(data, selection["selected_model"], origin, root / "artifacts")
        forecast = build_forecast(data, bundle, origin, issued_at=now_utc())
        monitoring = update_ledger(root / "state", forecast, data, source["source_sha256"])
        record = {"run_id": run_id, "created_at_utc": now_utc().isoformat(), "status": "success", "latest_actual_utc": source["latest_actual_utc"], "forecast_origin_utc": forecast["origin_utc"], "model": forecast["model"], "source_changed": source_changed, "source_sha256": source["source_sha256"], "canonical_sha256": source["canonical_sha256"]}
        monitoring["daily_runs"] = append_run(root / "state", record)
        payload = {
            "project": {"title": "Grid Forecast Lab", "series": "JEA", "region": "Jacksonville, Florida", "author": "Joe B. Williams, PhD", "source_url": source["source_url"], "about_url": "https://www.eia.gov/electricity/930-content/about.html", "repo_url": "https://github.com/DrWilliams1/grid-forecast-lab", "workflow_url": "https://github.com/DrWilliams1/grid-forecast-lab/actions"},
            "run": {"id": run_id, "created_at_utc": record["created_at_utc"], "status": "success", "schedule_utc": "18:37 UTC daily; recovery checks 22:37 / 02:37 UTC", "last_success_utc": record["created_at_utc"], "model_version": bundle["model_version"], "data_sha256": source["canonical_sha256"], "source_sha256": source["source_sha256"], "source_last_modified": source.get("source_last_modified"), "source_retrieved_at": source["source_retrieved_at"], "status_note": "Daily batch forecast from reported EIA demand; publication delay is explicit."},
            "data": {**{k: source[k] for k in ("start_utc", "end_utc", "latest_actual_utc", "rows", "reported_observations", "internal_missing", "trailing_forecast_only", "offset_flags")}, "source_age_hours": float((now_utc() - latest_actual(data)).total_seconds() / 3600), "feature_delay_hours": FEATURE_DELAY_HOURS, "source_note": "Reported demand is preserved. EIA-imputed targets and future forecast-only rows are not treated as observed demand."},
            "forecast": forecast, "evaluation": evaluation, "monitoring": monitoring,
            "downloads": {"forecast_csv": "forecast.csv", "evaluation_csv": "holdout_predictions.csv", "model_card": "model_card.md", "data_quality": "data_quality.json", "manifest": "run_manifest.json"},
        }
        site = root / "site"
        site.mkdir(exist_ok=True)
        pd.DataFrame(forecast["points"]).to_csv(site / "forecast.csv", index=False)
        shutil.copy2(evaluation_dir / "holdout_predictions.csv", site / "holdout_predictions.csv")
        shutil.copy2(root / "state/forecast_ledger.csv", site / "forecast_ledger.csv")
        atomic_json(site / "data_quality.json", source)
        atomic_json(site / "model_metadata.json", {k: v for k, v in bundle.items() if k != "estimator"})
        atomic_json(site / "status.json", {"status": "success", "run_id": run_id, "last_success_utc": record["created_at_utc"], "latest_actual_utc": source["latest_actual_utc"], "forecast_origin_utc": forecast["origin_utc"]})
        # A successful new forecast supersedes the optional failed-attempt file.
        (site / "latest_source_check.json").unlink(missing_ok=True)
        (site / "model_card.md").write_text(model_card(root, payload, bundle))
        render_site(root, payload)
        return payload
    except Exception as exc:
        failure_type = "source_not_ready" if isinstance(exc, SourceNotReadyError) else "pipeline_error"
        record = {"run_id": run_id, "created_at_utc": now_utc().isoformat(), "status": "error", "reason": str(exc)[:500], "failure_type": failure_type}
        check = None
        if data is not None and source is not None:
            check = source_check_diagnostics(data, source, origin, acquire_source=acquire_source, source_changed=source_changed)
            record["latest_source_check"] = check
        runs = append_run(root / "state", record)
        previous = root / "site/dashboard.json"
        status = {"status": "error", "run_id": run_id, "reason": record["reason"], "last_success_utc": None, "failure_type": failure_type}
        if check is not None:
            status["latest_source_check"] = check
            atomic_json(root / "site/latest_source_check.json", check)
        else:
            # Do not label an older attempt's receipt as this failed acquisition.
            (root / "site/latest_source_check.json").unlink(missing_ok=True)
        if previous.exists():
            payload = json.loads(previous.read_text())
            payload.pop("latest_source_check", None)
            payload["run"].pop("source_check_verified", None)
            payload["run"].update(id=run_id, created_at_utc=record["created_at_utc"], status="error", status_note=record["reason"], failure_type=failure_type)
            payload["run"].pop("latest_source_check", None)
            if check is not None:
                payload["run"]["latest_source_check"] = check
            payload["forecast"].update(status="stale", reason="Latest refresh failed. This is the previous successfully issued forecast, not a newly generated forecast.")
            payload["monitoring"]["daily_runs"] = runs
            render_site(root, payload)
            status["last_success_utc"] = payload["run"]["last_success_utc"]
        atomic_json(root / "site/status.json", status)
        raise
