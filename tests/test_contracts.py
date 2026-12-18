"""Independent forecasting contracts on small, provenance-backed EIA samples.

These are behavior checks, not claims about predictive skill. Deliberately
corrupted copies exercise failure paths; production models use reported data.
Run from the repository: python -m unittest discover -s tests -v
"""
from __future__ import annotations

import asyncio
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from urllib.parse import urlencode

import joblib
import numpy as np
import openpyxl
import pandas as pd
from pandas.testing import assert_frame_equal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
FIXTURES = Path(__file__).with_name("fixtures")

from grid_forecast.api import create_app
from grid_forecast.data import AcquisitionError, DataError, extract_workbook, load_cached
from grid_forecast.evaluation import (
    CALIBRATION_END, CALIBRATION_START, REFIT_END, TEST_START,
    TRAIN_END, VALIDATION_END, VALIDATION_START,
)
from grid_forecast.features import (
    FEATURE_DELAY_HOURS, build_features, origin_for_target, utc,
)
from grid_forecast.models import CANDIDATES, fit_estimator, make_estimator, predict
from grid_forecast.pipeline import build_forecast, refresh, train_production, update_ledger


def real_sample() -> pd.DataFrame:
    frame = pd.read_csv(FIXTURES / "jea_real_hourly.csv")
    frame["timestamp_utc"] = pd.to_datetime(frame.timestamp_utc, utc=True)
    return frame


def save_test_cache(root: Path, frame: pd.DataFrame) -> None:
    """Persist a small real extract, with independently calculated integrity fields."""
    destination = root / "data"
    destination.mkdir(parents=True, exist_ok=True)
    csv = destination / "hourly.csv"
    frame.to_csv(csv, index=False)
    valid = frame.valid_target & np.isfinite(frame.demand_mwh) & frame.demand_mwh.gt(0)
    iso = lambda value: utc(value).isoformat().replace("+00:00", "Z")
    manifest = {
        "canonical_sha256": hashlib.sha256(csv.read_bytes()).hexdigest(),
        "rows": len(frame),
        "reported_observations": int(np.isfinite(frame.demand_mwh).sum()),
        "valid_observations": int(valid.sum()),
        "start_utc": iso(frame.timestamp_utc.min()),
        "end_utc": iso(frame.timestamp_utc.max()),
        "latest_actual_utc": iso(frame.loc[valid, "timestamp_utc"].max()),
        "source_url": json.loads((FIXTURES / "provenance.json").read_text())["source_url"],
        "test_fixture": "Selected real EIA observations; this is not a live retrieval.",
    }
    (destination / "source_manifest.json").write_text(json.dumps(manifest))


async def asgi_get(app, path: str, parameters: dict | None = None):
    """Exercise the actual HTTP application without an optional test-client dependency."""
    messages = []

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        messages.append(message)

    scope = {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
        "method": "GET", "scheme": "http", "path": path,
        "raw_path": path.encode(), "root_path": "", "headers": [],
        "query_string": urlencode(parameters or {}).encode(),
        "server": ("testserver", 80), "client": ("testclient", 12345),
    }
    await app(scope, receive, send)
    status = next(item["status"] for item in messages if item["type"] == "http.response.start")
    body = b"".join(item.get("body", b"") for item in messages if item["type"] == "http.response.body")
    return status, json.loads(body)


def quality_workbook(path: Path, *, duplicate=False, omit_demand=False) -> None:
    """Repackage selected unaltered source cells into a small parser fixture."""
    rows = json.loads((FIXTURES / "jea_real_quality_rows.json").read_text())
    if duplicate:
        rows = rows + [rows[0].copy()]
    workbook = openpyxl.Workbook()
    published = workbook.active
    published.title = "Published Hourly Data"
    fields = ["BA", "UTC time", "Demand", "Demand forecast", "Imputed demand", "Adjusted demand"]
    if omit_demand:
        fields.remove("Demand")
    published.append(fields)
    quality = workbook.create_sheet("Known Data Issues")
    qfields = ["BA", "UTC time", "D range error", "UTC offset mismatch", "Data issue"]
    quality.append(qfields)
    for row in rows:
        row = dict(row)
        row["UTC time"] = utc(row["UTC time"]).tz_localize(None).to_pydatetime()
        published.append([row.get(name) for name in fields])
        quality.append([row.get(name) for name in qfields])
    workbook.save(path)
    workbook.close()


class SourceIntegrityTests(unittest.TestCase):
    def test_fixture_bytes_match_recorded_real_source_extract(self):
        manifest = json.loads((FIXTURES / "provenance.json").read_text())
        self.assertTrue(manifest["source_url"].startswith("https://www.eia.gov/"))
        self.assertEqual(len(manifest["source_sha256"]), 64)
        for name, digest in manifest["files"].items():
            with self.subTest(file=name):
                self.assertEqual(hashlib.sha256((FIXTURES / name).read_bytes()).hexdigest(), digest)

    def test_reported_targets_are_not_replaced_by_imputed_or_forecast_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "real_quality_rows.xlsx"
            quality_workbook(path)
            frame, metadata = extract_workbook(path)
        missing = frame.loc[frame.timestamp_utc.eq(utc("2024-11-04T05:00:00Z"))].iloc[0]
        self.assertTrue(np.isnan(missing.demand_mwh))
        self.assertTrue(missing.is_imputed)
        self.assertFalse(missing.valid_target)
        forecast_only = frame.loc[frame.timestamp_utc.gt(utc("2026-12-17T05:00:00Z"))]
        self.assertEqual(len(forecast_only), 2)
        self.assertTrue(forecast_only.demand_mwh.isna().all())
        self.assertTrue(forecast_only.operator_forecast_mwh.notna().all())
        self.assertFalse(forecast_only.valid_target.any())
        self.assertEqual(utc(metadata["latest_actual_utc"]), utc("2026-12-17T05:00:00Z"))
        self.assertEqual(metadata["trailing_forecast_only"], 2)

    def test_offset_or_broad_source_flags_do_not_automatically_erase_demand(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "real_quality_rows.xlsx"
            quality_workbook(path)
            frame, _ = extract_workbook(path)
        flagged = frame.loc[(frame.offset_flag | frame.broad_data_issue) & frame.demand_mwh.notna()]
        self.assertGreater(len(flagged), 0)
        self.assertFalse(flagged.is_imputed.any())
        self.assertFalse(flagged.demand_range_error.any())
        self.assertTrue(flagged.valid_target.all())

    def test_duplicate_source_hour_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "duplicate.xlsx"
            quality_workbook(path, duplicate=True)
            with self.assertRaisesRegex(DataError, "Duplicate"):
                extract_workbook(path)

    def test_missing_required_source_column_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "schema_error.xlsx"
            quality_workbook(path, omit_demand=True)
            with self.assertRaisesRegex(DataError, "schema"):
                extract_workbook(path)


class CausalFeatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = real_sample()
        cls.origin = utc("2023-04-15T00:00:00Z")
        cls.cutoff = cls.origin - pd.Timedelta(hours=24)
        cls.targets = pd.date_range(cls.origin + pd.Timedelta(hours=1), periods=24, freq="h")
        cls.expected = build_features(cls.data, cls.targets)

    def test_exactly_24_hour_endings_share_one_daily_origin(self):
        origins = origin_for_target(self.targets)
        self.assertTrue((origins == self.origin).all())
        horizons = ((self.targets - origins).total_seconds() / 3600).astype(int)
        self.assertEqual(horizons.tolist(), list(range(1, 25)))
        self.assertEqual(self.targets[-1], utc("2023-04-16T00:00:00Z"))

    def test_mutating_all_values_after_cutoff_cannot_change_any_horizon(self):
        changed = self.data.copy()
        later = changed.timestamp_utc.gt(self.cutoff)
        changed.loc[later, "demand_mwh"] = changed.loc[later, "demand_mwh"] * 1000 + 12345
        changed.loc[later, "valid_target"] = False
        observed = build_features(changed, self.targets)
        assert_frame_equal(self.expected, observed, check_exact=True)

    def test_explicit_availability_truncation_matches_full_history_features(self):
        observed = build_features(self.data, self.targets, available_through=self.cutoff)
        assert_frame_equal(self.expected, observed, check_exact=True)

    def test_operator_forecasts_and_quality_reference_fields_are_not_features(self):
        changed = self.data.copy()
        changed["operator_forecast_mwh"] = np.arange(len(changed)) * 999999.0
        changed["offset_flag"] = ~changed.offset_flag
        changed["broad_data_issue"] = ~changed.broad_data_issue
        observed = build_features(changed, self.targets)
        assert_frame_equal(self.expected, observed, check_exact=True)
        self.assertNotIn("operator_forecast_mwh", observed.columns)

    def test_last_horizon_uses_the_allowed_boundary_not_newer_data(self):
        source = self.data.set_index("timestamp_utc").demand_mwh
        self.assertEqual(self.expected.loc[self.targets[-1], "lag_48"], source.loc[self.cutoff])
        required_latest = self.targets - pd.Timedelta(hours=48)
        self.assertTrue((required_latest <= self.cutoff).all())

    def test_hour_ending_calendars_handle_both_eastern_dst_transitions(self):
        targets = pd.DatetimeIndex(pd.to_datetime([
            "2023-03-12T07:00:00Z", "2023-03-12T08:00:00Z",
            "2023-11-05T06:00:00Z", "2023-11-05T07:00:00Z",
        ], utc=True))
        values = build_features(self.data, targets)
        self.assertEqual(values.hour_local.tolist(), [1, 3, 1, 1])
        self.assertEqual(values.utc_offset_hours.tolist(), [-5, -4, -4, -5])

    def test_input_fill_preserves_missing_ground_truth_and_has_a_limit(self):
        changed = self.data.copy()
        row = changed.timestamp_utc.eq(self.cutoff)
        changed.loc[row, "demand_mwh"] = np.nan
        changed.loc[row, "valid_target"] = False
        source_before = changed.copy(deep=True)
        one_missing = build_features(changed, self.targets)
        previous_actual = self.data.loc[self.data.timestamp_utc.eq(self.cutoff - pd.Timedelta(hours=1)), "demand_mwh"].iloc[0]
        self.assertEqual(one_missing.iloc[-1].lag_48, previous_actual)
        self.assertEqual(one_missing.iloc[-1].lag_48_was_missing, 1.0)
        assert_frame_equal(changed, source_before, check_exact=True)
        gap = changed.timestamp_utc.between(self.cutoff - pd.Timedelta(hours=6), self.cutoff)
        changed.loc[gap, "demand_mwh"] = np.nan
        changed.loc[gap, "valid_target"] = False
        seven_missing = build_features(changed, self.targets)
        self.assertTrue(np.isnan(seven_missing.iloc[-1].lag_48))
        with self.assertRaisesRegex(ValueError, "missing|nonfinite"):
            predict("weekly", None, seven_missing)

    def test_duplicate_unsorted_and_fractional_hours_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            build_features(pd.concat([self.data, self.data.tail(1)], ignore_index=True), self.targets)
        with self.assertRaisesRegex(ValueError, "sorted"):
            build_features(self.data.iloc[::-1], self.targets)
        with self.assertRaisesRegex(ValueError, "whole UTC hours"):
            build_features(self.data, [self.origin + pd.Timedelta(minutes=30)])


class TrainingContractTests(unittest.TestCase):
    def test_all_training_selection_and_calibration_label_boundaries_are_available(self):
        delay = pd.Timedelta(hours=FEATURE_DELAY_HOURS)
        val_origin = origin_for_target(pd.DatetimeIndex([VALIDATION_START]))[0]
        cal_origin = origin_for_target(pd.DatetimeIndex([CALIBRATION_START]))[0]
        test_origin = origin_for_target(pd.DatetimeIndex([TEST_START]))[0]
        self.assertLessEqual(TRAIN_END, val_origin - delay)
        self.assertLessEqual(VALIDATION_END, cal_origin - delay)
        self.assertLessEqual(REFIT_END, cal_origin - delay)
        self.assertLessEqual(CALIBRATION_END, test_origin - delay)

    def test_gradient_boosting_does_not_create_a_hidden_random_validation_split(self):
        for name in ("hgb_small", "hgb_wide"):
            with self.subTest(model=name):
                estimator = make_estimator(name)
                self.assertIs(estimator.early_stopping, False)
                self.assertIsNotNone(estimator.random_state)

    def test_fitted_model_round_trip_preserves_forecast_values(self):
        frame = real_sample()
        features = build_features(frame)
        train_mask = np.isfinite(features).all(axis=1) & (features.index <= utc("2023-04-10T00:00:00Z"))
        x = features.loc[train_mask]
        y = frame.set_index("timestamp_utc").loc[x.index, "demand_mwh"]
        estimator = fit_estimator("ridge", x, y)
        targets = pd.date_range("2023-04-15T01:00:00Z", periods=24, freq="h")
        future_x = build_features(frame, targets, available_through="2023-04-14T00:00:00Z")
        expected = predict("ridge", estimator, future_x)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "own_test_model.joblib"
            joblib.dump(estimator, path)
            recovered = joblib.load(path)
            np.testing.assert_allclose(expected, predict("ridge", recovered, future_x), rtol=0, atol=1e-10)
        self.assertEqual(expected.shape, (24,))
        self.assertTrue(np.isfinite(expected).all())


class ProductionAndAPIContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = real_sample()
        cls.origin = utc("2023-05-01T00:00:00Z")
        cls.issued = cls.origin - pd.Timedelta(minutes=5)
        cls.cutoff = cls.origin - pd.Timedelta(hours=24)
        cls.directory = tempfile.TemporaryDirectory()
        cls.root = Path(cls.directory.name)
        save_test_cache(cls.root, cls.data)
        with patch("grid_forecast.pipeline.now_utc", return_value=cls.issued - pd.Timedelta(minutes=1)):
            cls.bundle = train_production(cls.data, "ridge", cls.origin, cls.root / "artifacts")
        cls.app = create_app(cls.root)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def test_production_calibration_is_separate_and_all_labels_were_available(self):
        metadata = self.bundle
        cal_origin = utc(metadata["calibration_origin_start_utc"])
        self.assertLessEqual(utc(metadata["train_label_max_utc"]), cal_origin - pd.Timedelta(hours=24))
        self.assertGreater(utc(metadata["calibration_label_start_utc"]), cal_origin)
        self.assertLessEqual(utc(metadata["calibration_label_max_utc"]), self.cutoff)
        self.assertEqual(utc(metadata["availability_cutoff_utc"]), self.cutoff)
        self.assertGreaterEqual(metadata["training_rows"], 1000)
        self.assertGreaterEqual(metadata["calibration_rows"], 500)
        self.assertGreater(metadata["radius_mwh"], 0)

    def test_forecast_covers_24_genuinely_future_whole_intervals(self):
        forecast = build_forecast(self.data, self.bundle, self.origin, self.issued)
        targets = pd.DatetimeIndex(pd.to_datetime([p["t"] for p in forecast["points"]], utc=True))
        self.assertEqual(len(targets), 24)
        self.assertEqual(forecast["status"], "ready")
        self.assertEqual([p["horizon"] for p in forecast["points"]], list(range(1, 25)))
        self.assertEqual(targets[0] - pd.Timedelta(hours=1), self.origin)
        self.assertGreaterEqual(targets[0] - pd.Timedelta(hours=1), self.issued)
        self.assertEqual(targets[-1], self.origin + pd.Timedelta(hours=24))
        self.assertTrue((targets[1:] - targets[:-1] == pd.Timedelta(hours=1)).all())
        self.assertEqual(utc(forecast["available_through_utc"]), self.cutoff)
        for point in forecast["points"]:
            self.assertLessEqual(0, point["lower"])
            self.assertLessEqual(point["lower"], point["prediction"])
            self.assertLessEqual(point["prediction"], point["upper"])
        self.assertAlmostEqual(forecast["total_mwh"], sum(p["prediction"] for p in forecast["points"]), places=8)

    def test_future_actuals_and_operator_forecasts_cannot_change_live_predictions(self):
        expected = build_forecast(self.data, self.bundle, self.origin, self.issued)
        changed = self.data.copy()
        after = changed.timestamp_utc.gt(self.cutoff)
        changed.loc[after, "demand_mwh"] *= 1000
        changed.loc[after, "valid_target"] = False
        changed["operator_forecast_mwh"] = 99999999.0
        observed = build_forecast(changed, self.bundle, self.origin, self.issued)
        self.assertEqual(expected, observed)

    def test_stale_sources_past_origins_and_future_trained_models_are_rejected(self):
        stale = self.data.loc[self.data.timestamp_utc.lt(self.cutoff)].copy()
        with self.assertRaisesRegex(ValueError, "stale"):
            build_forecast(stale, self.bundle, self.origin, self.issued)
        with self.assertRaisesRegex(ValueError, "issuance"):
            build_forecast(self.data, self.bundle, self.origin, self.origin + pd.Timedelta(seconds=1))
        unavailable = dict(self.bundle, availability_cutoff_utc=(self.cutoff + pd.Timedelta(hours=1)).isoformat())
        with self.assertRaisesRegex(ValueError, "unavailable"):
            build_forecast(self.data, unavailable, self.origin, self.issued)
        with self.assertRaisesRegex(ValueError, "whole UTC hour"):
            build_forecast(self.data, self.bundle, self.origin + pd.Timedelta(minutes=30), self.issued)

    def test_repeated_missing_inputs_are_rejected_even_when_short_gaps_can_be_filled(self):
        damaged = self.data.copy()
        in_window = damaged.timestamp_utc.between(self.cutoff - pd.Timedelta(days=14), self.cutoff)
        alternating = (damaged.timestamp_utc.dt.hour % 2).eq(1)
        damaged.loc[in_window & alternating, "demand_mwh"] = np.nan
        damaged.loc[in_window & alternating, "valid_target"] = False
        # No gap exceeds the six-hour fill allowance. Raw coverage is still only 50%.
        with self.assertRaisesRegex(ValueError, "coverage|missing|observations"):
            build_forecast(damaged, self.bundle, self.origin, self.issued)

    def test_api_and_batch_use_the_same_persisted_model_and_feature_contract(self):
        batch = build_forecast(self.data, self.bundle, self.origin, self.issued)
        with patch("grid_forecast.api.now_utc", return_value=self.issued):
            status, api = asyncio.run(asgi_get(self.app, "/forecast", {"origin": self.origin.isoformat()}))
        self.assertEqual(status, 200)
        self.assertEqual(api, batch)
        status, metadata = asyncio.run(asgi_get(self.app, "/model"))
        self.assertEqual(status, 200)
        self.assertNotIn("estimator", metadata)
        self.assertEqual(metadata["model_version"], batch["model_version"])

    def test_api_returns_conflict_for_a_stale_snapshot_and_unready_without_model(self):
        later = utc(self.data.timestamp_utc.max()) + pd.Timedelta(hours=25)
        with patch("grid_forecast.api.now_utc", return_value=later - pd.Timedelta(minutes=5)):
            status, response = asyncio.run(asgi_get(self.app, "/forecast", {"origin": later.isoformat()}))
        self.assertEqual(status, 409)
        self.assertIn("stale", response["detail"])
        with tempfile.TemporaryDirectory() as missing:
            status, _ = asyncio.run(asgi_get(create_app(Path(missing)), "/forecast"))
        self.assertEqual(status, 503)

    def test_cache_integrity_rejects_modified_data_before_api_uses_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            save_test_cache(root, self.data)
            path = root / "data/hourly.csv"
            path.write_bytes(path.read_bytes() + b"\n")
            with self.assertRaisesRegex(DataError, "SHA-256"):
                load_cached(root / "data")

    def test_ledger_scores_only_elapsed_real_targets_and_never_rewrites_predictions(self):
        forecast = build_forecast(self.data, self.bundle, self.origin, self.issued)
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp)
            # The copy contains later real observations, but a frozen test clock must
            # still prevent scoring intervals that have not happened at issuance.
            with patch("grid_forecast.pipeline.now_utc", return_value=self.issued):
                before = update_ledger(state, forecast, self.data, "fixture-source")
            self.assertEqual(before["scored_hours"], 0)
            original = pd.read_csv(state / "forecast_ledger.csv")
            later = self.origin + pd.Timedelta(hours=6)
            with patch("grid_forecast.pipeline.now_utc", return_value=later):
                after = update_ledger(state, forecast, self.data, "fixture-source")
            self.assertEqual(after["scored_hours"], 6)
            self.assertEqual(after["issued_forecasts"], 1)
            edited_forecast = copy.deepcopy(forecast)
            for point in edited_forecast["points"]:
                point["prediction"] += 1000
            with patch("grid_forecast.pipeline.now_utc", return_value=later):
                repeat = update_ledger(state, edited_forecast, self.data, "fixture-source")
            saved = pd.read_csv(state / "forecast_ledger.csv")
            self.assertEqual(len(saved), 24)
            self.assertEqual(repeat["issued_forecasts"], 1)
            np.testing.assert_array_equal(original.prediction_mwh, saved.prediction_mwh)
            scored = saved.loc[saved.actual_mwh.notna()].copy()
            actuals = self.data.set_index("timestamp_utc").demand_mwh
            expected = actuals.reindex(pd.to_datetime(scored.timestamp_utc, utc=True)).to_numpy()
            np.testing.assert_array_equal(scored.actual_mwh, expected)

    def test_failed_refresh_displays_failure_and_preserves_the_last_issued_forecast(self):
        forecast = build_forecast(self.data, self.bundle, self.origin, self.issued)
        previous = {
            "run": {"status": "success", "last_success_utc": self.issued.isoformat()},
            "forecast": forecast, "data": {"latest_actual_utc": self.cutoff.isoformat()},
            "monitoring": {"daily_runs": []},
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "site").mkdir()
            (root / "web").mkdir()
            (root / "web/dashboard.template.html").write_text("<script>const snapshot = __GRID_DATA__;</script>")
            (root / "site/dashboard.json").write_text(json.dumps(previous))
            with patch("grid_forecast.data.acquire", side_effect=AcquisitionError("Upstream test outage")), patch("grid_forecast.pipeline.now_utc", return_value=self.issued):
                with self.assertRaisesRegex(AcquisitionError, "outage"):
                    refresh(root)
            visible = json.loads((root / "site/dashboard.json").read_text())
            status = json.loads((root / "site/status.json").read_text())
            self.assertEqual(visible["run"]["status"], "error")
            self.assertEqual(visible["forecast"]["status"], "stale")
            self.assertEqual(visible["forecast"]["points"], forecast["points"])
            self.assertEqual(visible["run"]["last_success_utc"], self.issued.isoformat())
            self.assertEqual(status["status"], "error")
            self.assertIn("outage", status["reason"])
            self.assertFalse((root / "state/forecast_ledger.csv").exists())

    def test_refresh_reports_source_byte_changes_against_the_prior_manifest(self):
        current_sha = json.loads((FIXTURES / "provenance.json").read_text())["source_sha256"]
        cases = (
            ("unchanged", json.dumps({"source_sha256": current_sha}), False),
            ("changed", json.dumps({"source_sha256": "0" * 64}), True),
            ("first_acquisition", None, True),
            ("unreadable_json", "{invalid", True),
            ("nonobject_json", "[]", True),
        )
        observed = self.data.loc[self.data.timestamp_utc.le(self.cutoff)].copy()
        for name, prior_contents, expected in cases:
            with self.subTest(case=name), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                save_test_cache(root, observed)
                manifest = root / "data/source_manifest.json"
                source = json.loads(manifest.read_text())
                source.update(
                    source_sha256=current_sha, source_retrieved_at=self.issued.isoformat(),
                    internal_missing=0, trailing_forecast_only=0,
                    offset_flags=int(observed.offset_flag.sum()),
                )
                if prior_contents is None:
                    manifest.unlink()
                else:
                    manifest.write_text(prior_contents)
                # This focused orchestration check reuses the real fitted fixture
                # model and stubs the unrelated frozen benchmark/model-card work.
                evaluation = root / "artifacts/evaluation"
                evaluation.mkdir(parents=True)
                (evaluation / "evaluation.json").write_text("{}")
                (evaluation / "selection.json").write_text(json.dumps({"selected_model": "ridge"}))
                (evaluation / "holdout_predictions.csv").write_text("timestamp_utc,actual_mwh\n")
                (root / "web").mkdir()
                (root / "web/dashboard.template.html").write_text("<script>const snapshot = __GRID_DATA__;</script>")
                (root / "state").mkdir()
                previous_run = {"run_id": "previous-run", "status": "success", "source_changed": True}
                (root / "state/runs.json").write_text(json.dumps([previous_run]))

                def acquire_fixture(data_dir, *, refresh):
                    self.assertEqual(data_dir, root / "data")
                    self.assertTrue(refresh)
                    # Real acquisition replaces this file. Reading the prior SHA
                    # afterward would incorrectly report every new source unchanged.
                    manifest.write_text(json.dumps(source))
                    return observed, source

                with patch("grid_forecast.data.acquire", side_effect=acquire_fixture), patch("grid_forecast.pipeline.now_utc", return_value=self.issued), patch("grid_forecast.pipeline.train_production", return_value=self.bundle), patch("grid_forecast.pipeline.model_card", return_value="Fixture model card"):
                    payload = refresh(root)
                saved = json.loads((root / "state/runs.json").read_text())
                self.assertEqual(saved[0], previous_run)
                self.assertIs(saved[-1]["source_changed"], expected)
                self.assertEqual(payload["monitoring"]["daily_runs"], saved)


@unittest.skipUnless((ROOT / "artifacts/evaluation/evaluation.json").is_file(), "Frozen benchmark artifacts not present")
class FrozenBenchmarkAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = ROOT / "artifacts/evaluation"
        cls.report = json.loads((directory / "evaluation.json").read_text())
        cls.selection = json.loads((directory / "selection.json").read_text())
        cls.rows = pd.read_csv(directory / "holdout_predictions.csv")
        for name in ("timestamp_utc", "origin_utc"):
            cls.rows[name] = pd.to_datetime(cls.rows[name], utc=True)

    def test_selection_matches_only_predeclared_validation_mae(self):
        scores = self.selection["validation_metrics"]
        winner = min(scores, key=lambda value: (value["mae_mwh"], CANDIDATES.index(value["model"])))
        self.assertEqual(self.selection["selected_model"], winner["model"])
        self.assertEqual(self.report["selected_model"], winner["model"])
        self.assertEqual(self.selection["candidate_ids"], list(CANDIDATES))

    def test_every_candidate_metric_uses_exactly_the_same_finite_target_rows(self):
        rows = self.rows
        self.assertFalse(rows.timestamp_utc.duplicated().any())
        self.assertTrue(rows.timestamp_utc.is_monotonic_increasing)
        self.assertTrue(np.isfinite(rows[["actual_mwh", *CANDIDATES]]).all().all())
        self.assertTrue(rows.actual_mwh.gt(0).all())
        self.assertEqual(self.report["block_counts"]["test"], len(rows))
        baseline_mae = np.abs(rows.actual_mwh - rows.weekly).mean()
        for metric in self.report["metrics"]:
            with self.subTest(model=metric["model"]):
                error = rows[metric["model"]] - rows.actual_mwh
                mae = np.abs(error).mean()
                self.assertEqual(metric["n"], len(rows))
                self.assertAlmostEqual(metric["mae_mwh"], mae, places=8)
                self.assertAlmostEqual(metric["rmse_mwh"], np.sqrt(np.square(error).mean()), places=8)
                self.assertAlmostEqual(metric["wape_pct"], 100 * np.abs(error).sum() / rows.actual_mwh.sum(), places=8)
                self.assertAlmostEqual(metric["skill_pct"], 100 * (1 - mae / baseline_mae), places=8)
        selected = next(m for m in self.report["metrics"] if m["model"] == self.selection["selected_model"])
        coverage = 100 * ((rows.actual_mwh >= rows.lower) & (rows.actual_mwh <= rows.upper)).mean()
        self.assertAlmostEqual(selected["coverage_pct"], coverage, places=8)

    def test_daily_peak_scores_exclude_partial_forecast_blocks(self):
        rows = self.rows
        horizons = ((rows.timestamp_utc - rows.origin_utc).dt.total_seconds() / 3600).astype(int)
        np.testing.assert_array_equal(horizons, rows.horizon)
        self.assertTrue(rows.horizon.between(1, 24).all())
        counts = rows.groupby("origin_utc").horizon.agg(["count", "nunique"])
        complete_origins = counts.index[(counts["count"] == 24) & (counts["nunique"] == 24)]
        complete = rows.loc[rows.origin_utc.isin(complete_origins)]
        model = self.selection["selected_model"]
        peaks = complete.groupby("origin_utc")[["actual_mwh", model]].max()
        self.assertEqual(self.report["peak_metrics"]["complete_days"], len(peaks))
        self.assertAlmostEqual(self.report["peak_metrics"]["daily_peak_mae_mwh"], np.abs(peaks.actual_mwh - peaks[model]).mean(), places=8)


if __name__ == "__main__":
    unittest.main()
