"""Predeclared chronological experiment. Test scores never choose the model."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from .features import build_features, origin_for_target, utc
from .models import CANDIDATES, LABELS, fit_estimator, predict, regression_metrics, residual_radius

# The source was acquired and these periods declared before inspecting any scores.
TRAIN_END = utc("2024-12-31T00:00:00Z")
VALIDATION_START = utc("2025-01-01T01:00:00Z")
VALIDATION_END = utc("2025-06-30T00:00:00Z")
CALIBRATION_START = utc("2025-07-01T01:00:00Z")
CALIBRATION_END = utc("2025-12-31T00:00:00Z")
REFIT_END = utc("2025-06-30T00:00:00Z")
TEST_START = utc("2026-01-01T01:00:00Z")


def experiment(data: pd.DataFrame, output: Path) -> tuple[dict, pd.DataFrame, dict]:
    output.mkdir(parents=True, exist_ok=True)
    x = build_features(data)
    d = data.set_index(pd.DatetimeIndex(pd.to_datetime(data.timestamp_utc, utc=True)))
    y = d.demand_mwh.astype(float)
    eligible = d.valid_target.astype(bool) & np.isfinite(y) & (y > 0) & np.isfinite(x).all(axis=1)
    def block(start=None, end=None):
        mask = eligible.copy()
        if start is not None: mask &= x.index >= start
        if end is not None: mask &= x.index <= end
        return x.loc[mask], y.loc[mask]
    train_x, train_y = block(end=TRAIN_END)
    val_x, val_y = block(VALIDATION_START, VALIDATION_END)
    fit_x, fit_y = block(end=REFIT_END)
    cal_x, cal_y = block(CALIBRATION_START, CALIBRATION_END)
    test_x, test_y = block(TEST_START)
    if min(len(train_y), len(val_y), len(cal_y), len(test_y)) < 500:
        raise ValueError("Insufficient data for the predeclared chronological blocks")
    validation = []
    importance_estimator = None
    for name in CANDIDATES:
        print(f"validation: {name}", flush=True)
        estimator = fit_estimator(name, train_x, train_y)
        prediction = predict(name, estimator, val_x)
        validation.append({"model": name, "label": LABELS[name], **regression_metrics(val_y, prediction)})
    selected = min(validation, key=lambda r: (r["mae_mwh"], CANDIDATES.index(r["model"]))) ["model"]
    # Selection is irrevocably written before calibration/test metrics are computed.
    selection = {"selected_model": selected, "selected_label": LABELS[selected], "selection_metric": "validation MAE", "selection_period": [VALIDATION_START.isoformat(), VALIDATION_END.isoformat()], "validation_metrics": validation, "candidate_ids": list(CANDIDATES)}
    (output / "selection.json").write_text(json.dumps(selection, indent=2))
    test_predictions, radii = {}, {}
    for name in CANDIDATES:
        print(f"calibration and test: {name}", flush=True)
        estimator = fit_estimator(name, fit_x, fit_y)
        radii[name] = residual_radius(cal_y, predict(name, estimator, cal_x))
        test_predictions[name] = predict(name, estimator, test_x)
    weekly = test_predictions["weekly"]
    metrics = []
    for name in CANDIDATES:
        p = test_predictions[name]
        low, high = np.maximum(0, p - radii[name]), p + radii[name]
        metrics.append({"model": name, "label": LABELS[name], "calibration_radius_mwh": radii[name], **regression_metrics(test_y, p, baseline=weekly, lower=low, upper=high)})
    predictions = pd.DataFrame({"timestamp_utc": test_x.index, "actual_mwh": test_y.to_numpy(), **test_predictions})
    predictions["lower"] = np.maximum(0, test_predictions[selected] - radii[selected])
    predictions["upper"] = test_predictions[selected] + radii[selected]
    predictions["offset_flag"] = d.loc[test_x.index, "offset_flag"].to_numpy(dtype=bool)
    predictions["origin_utc"] = origin_for_target(test_x.index)
    predictions["horizon"] = ((test_x.index - origin_for_target(test_x.index)).total_seconds() / 3600).astype(int)
    predictions.to_csv(output / "holdout_predictions.csv", index=False)
    by_month, by_hour, by_horizon = [], [], []
    for key, group in predictions.groupby(predictions.timestamp_utc.dt.strftime("%Y-%m")):
        by_month.append({"month": key, **regression_metrics(group.actual_mwh, group[selected])})
    local_start_hours = (predictions.timestamp_utc.dt.tz_convert("America/New_York") - pd.Timedelta(hours=1)).dt.hour
    for hour, group in predictions.groupby(local_start_hours):
        by_hour.append({"hour": int(hour), **regression_metrics(group.actual_mwh, group[selected])})
    for horizon, group in predictions.groupby("horizon"):
        by_horizon.append({"horizon": int(horizon), **regression_metrics(group.actual_mwh, group[selected])})
    peak_threshold = float(np.quantile(fit_y, .90))
    peaks = predictions.loc[predictions.actual_mwh >= peak_threshold]
    complete = predictions.groupby("origin_utc").filter(lambda g: len(g) == 24 and g.horizon.nunique() == 24)
    daily_peaks = complete.groupby("origin_utc")[["actual_mwh", selected]].max()
    peak_metrics = {"threshold_mwh": peak_threshold, "n": len(peaks), "peak_hour_mae_mwh": float(np.mean(np.abs(peaks.actual_mwh - peaks[selected]))), "daily_peak_mae_mwh": float(np.mean(np.abs(daily_peaks.actual_mwh - daily_peaks[selected]))), "complete_days": len(daily_peaks)}
    flag_rows = predictions.loc[predictions.offset_flag]
    nonflag_rows = predictions.loc[~predictions.offset_flag]
    quality_slice = {"flagged_n": len(flag_rows), "flagged_mae_mwh": float(np.mean(np.abs(flag_rows.actual_mwh - flag_rows[selected]))) if len(flag_rows) else None, "unflagged_n": len(nonflag_rows), "unflagged_mae_mwh": float(np.mean(np.abs(nonflag_rows.actual_mwh - nonflag_rows[selected])))}
    # Interpretation uses validation only, with a model fitted on the original training block.
    importance = []
    if selected not in ("lag48", "weekly", "weekly_blend"):
        print("validation permutation importance", flush=True)
        estimator = fit_estimator(selected, train_x, train_y)
        sample_x, sample_y = val_x.iloc[::4], val_y.iloc[::4]
        imp = permutation_importance(estimator, sample_x, sample_y, scoring="neg_mean_absolute_error", n_repeats=2, random_state=42, n_jobs=1)
        importance = sorted([{"feature": name, "mae_increase_mwh": float(value)} for name, value in zip(x.columns, imp.importances_mean)], key=lambda r: r["mae_increase_mwh"], reverse=True)[:12]
    raw_test = d.loc[d.index >= TEST_START]
    report = {
        **selection,
        "train_period": "2022–2024 (24-hour label purge)",
        "validation_period": "January–June 2025",
        "calibration_period": "July–December 2025 (24-hour label purge)",
        "test_period": "2026 held-out reported demand",
        "test_start_utc": test_x.index.min().isoformat(),
        "test_end_utc": test_x.index.max().isoformat(),
        "train_label_max_utc": train_y.index.max().isoformat(),
        "refit_label_max_utc": fit_y.index.max().isoformat(),
        "calibration_label_max_utc": cal_y.index.max().isoformat(),
        "block_counts": {"training": len(train_y), "validation": len(val_y), "refit": len(fit_y), "calibration": len(cal_y), "test": len(test_y)},
        "test_exclusions": {"source_rows": len(raw_test), "invalid_or_unobserved_targets": int((~raw_test.valid_target.astype(bool)).sum()), "eligible_targets_missing_features": int((raw_test.valid_target.astype(bool) & ~np.isfinite(x.loc[raw_test.index]).all(axis=1)).sum())},
        "selection_note": "Selected on 2025 validation MAE. The candidate list, split dates and selection were fixed before 2026 holdout results were inspected.",
        "metrics": metrics, "by_month": by_month, "by_hour": by_hour, "by_horizon": by_horizon,
        "peak_metrics": peak_metrics, "quality_slice": quality_slice, "feature_importance": importance,
        "limitations": [
            "Historical EIA records may be revised. This is chronological retrospective evaluation, not an as-published data-vintage replay.",
            "The public dashboard refreshes daily from a delayed EIA workbook. It is not a real-time grid telemetry feed.",
            "Features use only calendar information and demand at least 48 hours before each target. No future weather or operator forecast is used.",
            "A 24-hour source-availability buffer is assumed. Original publication timestamps for every historical value are not available.",
            "Prediction bands are calibrated on past residuals. Ninety percent is a target, not a coverage guarantee under changing conditions.",
            "One balancing authority, a small fixed candidate set and one 2026 holdout do not establish general performance across regions.",
            "UTC-offset flags are retained and separately evaluated; published UTC timestamps are used without inventing timestamp corrections.",
        ],
    }
    report["series"] = [{"t": row.timestamp_utc.isoformat(), "actual": float(row.actual_mwh), "predictions": {name: float(getattr(row, name)) for name in CANDIDATES}, "lower": float(row.lower), "upper": float(row.upper), "offset_flag": bool(row.offset_flag)} for row in predictions.itertuples()]
    (output / "evaluation.json").write_text(json.dumps(report, separators=(",", ":"), allow_nan=False))
    return report, predictions, selection
