"""Failure-path contracts; constructed missing tails are not model-quality data."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from grid_forecast.data import AcquisitionError
from grid_forecast.features import utc
from grid_forecast.pipeline import SourceNotReadyError, refresh, source_check_diagnostics, train_production


def missing_tail():
    """Construct the missing/imputed pattern observed in the failure, for control tests."""
    stamps = pd.date_range("2026-12-17T05:00:00Z", "2026-12-19T05:00:00Z", freq="h")
    frame = pd.DataFrame({
        "timestamp_utc": stamps, "demand_mwh": [1667.] + [np.nan] * 48,
        "valid_target": [True] + [False] * 48,
        "is_imputed": [False] + [True] * 24 + [False] * 24,
        "offset_flag": False, "demand_range_error": False,
        "operator_forecast_mwh": [1706.] + [1500.] * 24 + [np.nan] * 24,
        "broad_data_issue": True,
    })
    source = {
        "source_url": "https://www.eia.gov/electricity/gridmonitor/knownissues/xls/JEA.xlsx",
        "source_sha256": "b" * 64, "canonical_sha256": "c" * 64,
        "source_checked_at": "2026-12-18T23:02:25Z",
        "source_retrieved_at": "2026-12-18T23:02:25Z",
        "source_last_modified": "Fri, 18 Dec 2026 17:19:49 GMT",
        "source_response_date": "Fri, 18 Dec 2026 23:02:23 GMT",
        "source_etag": '"fixture-vintage"',
        "latest_reported_utc": "2026-12-17T05:00:00Z",
        "latest_actual_utc": "2026-12-17T05:00:00Z",
        "start_utc": "2026-12-17T05:00:00Z", "end_utc": "2026-12-19T05:00:00Z",
        "rows": len(frame), "reported_observations": 1, "valid_observations": 1,
        "imputed_observations": 24, "trailing_unreported_hours": 48,
        "trailing_forecast_only": 24,
        "test_fixture": "Constructed control snapshot, not a production source receipt",
    }
    return frame, source


def prepare_previous(root):
    for name in ("data", "site", "state", "web", "artifacts/evaluation"):
        (root / name).mkdir(parents=True, exist_ok=True)
    previous = {
        "run": {"id": "last-good", "status": "success", "last_success_utc": "2026-12-18T02:41:47Z",
                "source_sha256": "a" * 64, "data_sha256": "d" * 64,
                "source_last_modified": "Thu, 17 Dec 2026 17:19:52 GMT",
                "source_retrieved_at": "2026-12-18T01:53:39Z", "model_version": "preserved-model"},
        "forecast": {"status": "ready", "reason": None, "origin_utc": "2026-12-18T03:00:00Z",
                     "available_through_utc": "2026-12-17T03:00:00Z", "model_version": "preserved-model",
                     "points": [{"t": t.isoformat(), "prediction": 1234., "lower": 1100., "upper": 1400.}
                                for t in pd.date_range("2026-12-18T04:00:00Z", periods=24, freq="h")]},
        "data": {"rows": 43494, "latest_actual_utc": "2026-12-17T05:00:00Z", "end_utc": "2026-12-18T05:00:00Z"},
        "monitoring": {"daily_runs": []},
    }
    (root / "site/dashboard.json").write_text(json.dumps(previous))
    (root / "site/status.json").write_text(json.dumps({"status": "success"}))
    (root / "data/source_manifest.json").write_text(json.dumps({"source_sha256": "a" * 64}))
    (root / "web/dashboard.template.html").write_text('<script id="grid-data" type="application/json">__GRID_DATA__</script>')
    (root / "state/forecast_ledger.csv").write_text("forecast_id,prediction_mwh\nprevious,1234.0\n")
    (root / "state/runs.json").write_text(json.dumps([{"run_id": "last-good", "status": "success"}]))
    (root / "artifacts/evaluation/evaluation.json").write_text('{"frozen": true}')
    (root / "artifacts/evaluation/selection.json").write_text('{"selected_model": "weekly"}')
    (root / "artifacts/evaluation/holdout_predictions.csv").write_text("timestamp_utc,actual_mwh\n")
    return previous


def preserved_hashes(root):
    paths = [root / "state/forecast_ledger.csv", *(root / "artifacts/evaluation").glob("*")]
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


class SourceDiagnosticsTests(unittest.TestCase):
    def test_stale_source_raises_compatible_typed_error_before_training(self):
        frame, _ = missing_tail()
        origin = utc("2026-12-19T00:00:00Z")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            with self.assertRaisesRegex(ValueError, "Source stale for this forecast: need actuals through 2026-12-18T00:00:00\\+00:00; latest is 2026-12-17T05:00:00\\+00:00") as caught:
                train_production(frame, "weekly", origin, path)
            self.assertIsInstance(caught.exception, SourceNotReadyError)
            self.assertEqual(caught.exception.cutoff_utc, utc("2026-12-18T00:00:00Z"))
            self.assertFalse(list(path.iterdir()))

    def test_new_source_diagnostics_survive_failure_without_rewriting_old_forecast_or_evidence(self):
        frame, source = missing_tail()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            previous = prepare_previous(root)
            before = preserved_hashes(root)

            def acquire_fixture(data_dir, *, refresh):
                self.assertTrue(refresh)
                (data_dir / "source_manifest.json").write_text(json.dumps(source))
                return frame, source

            with patch("grid_forecast.data.acquire", side_effect=acquire_fixture), patch("grid_forecast.pipeline.now_utc", return_value=utc("2026-12-18T23:02:59Z")):
                with self.assertRaises(SourceNotReadyError):
                    refresh(root)
            payload = json.loads((root / "site/dashboard.json").read_text())
            status = json.loads((root / "site/status.json").read_text())
            runs = json.loads((root / "state/runs.json").read_text())
            check = status["latest_source_check"]
            self.assertEqual(status["failure_type"], "source_not_ready")
            self.assertEqual(check, payload["run"]["latest_source_check"])
            self.assertEqual(check, runs[-1]["latest_source_check"])
            self.assertEqual(check, json.loads((root / "site/latest_source_check.json").read_text()))
            self.assertEqual(check["acquisition_mode"], "live")
            self.assertIs(check["freshly_checked"], True)
            self.assertEqual(check["source_sha256"], source["source_sha256"])
            self.assertEqual(check["source_retrieved_at"], source["source_retrieved_at"])
            self.assertEqual(check["source_last_modified"], source["source_last_modified"])
            self.assertEqual(check["latest_reported_utc"], "2026-12-17T05:00:00Z")
            self.assertEqual(check["latest_actual_utc"], "2026-12-17T05:00:00Z")
            self.assertEqual(check["workbook_end_utc"], "2026-12-19T05:00:00Z")
            self.assertEqual(check["forecast_origin_utc"], "2026-12-19T00:00:00Z")
            self.assertEqual(check["required_cutoff_utc"], "2026-12-18T00:00:00Z")
            self.assertEqual(check["shortfall_hours"], 19.)
            self.assertEqual(check["required_interval"], {"start_utc": "2026-12-17T06:00:00Z", "end_utc": "2026-12-18T00:00:00Z", "hours": 19, "missing_reported_hours": 19, "imputed_hours": 19, "invalid_target_hours": 19})
            self.assertEqual(payload["data"], previous["data"])
            for field in ("points", "origin_utc", "available_through_utc", "model_version"):
                self.assertEqual(payload["forecast"][field], previous["forecast"][field])
            for field in ("source_sha256", "data_sha256", "source_last_modified", "source_retrieved_at", "last_success_utc", "model_version"):
                self.assertEqual(payload["run"][field], previous["run"][field])
            self.assertEqual(payload["forecast"]["status"], "stale")
            self.assertEqual(before, preserved_hashes(root))
            self.assertEqual(runs[0], {"run_id": "last-good", "status": "success"})

    def test_failed_acquisition_cannot_relabel_an_older_source_check_as_current(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            previous = prepare_previous(root)
            older_check = {"acquisition_mode": "live", "freshly_checked": True, "source_checked_at": "2026-12-18T02:00:00Z"}
            previous["latest_source_check"] = older_check
            previous["run"]["latest_source_check"] = older_check
            previous["run"]["failure_type"] = "source_not_ready"
            previous["run"]["source_check_verified"] = True
            (root / "site/dashboard.json").write_text(json.dumps(previous))
            (root / "site/latest_source_check.json").write_text(json.dumps(older_check))
            before = preserved_hashes(root)
            with patch("grid_forecast.data.acquire", side_effect=AcquisitionError("Controlled upstream outage")), patch("grid_forecast.pipeline.now_utc", return_value=utc("2026-12-18T23:02:59Z")):
                with self.assertRaises(AcquisitionError):
                    refresh(root)
            status = json.loads((root / "site/status.json").read_text())
            payload = json.loads((root / "site/dashboard.json").read_text())
            runs = json.loads((root / "state/runs.json").read_text())
            self.assertEqual(status["failure_type"], "pipeline_error")
            for obj in (status, payload, payload["run"], runs[-1]):
                self.assertNotIn("latest_source_check", obj)
            self.assertNotIn("source_check_verified", payload["run"])
            self.assertFalse((root / "site/latest_source_check.json").exists())
            self.assertEqual(payload["data"], previous["data"])
            self.assertEqual(payload["forecast"]["points"], previous["forecast"]["points"])
            self.assertEqual(before, preserved_hashes(root))

    def test_cached_failure_preserves_receipt_time_without_claiming_a_network_check(self):
        frame, source = missing_tail()
        source["source_checked_at"] = "2026-12-18T02:00:00Z"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prepare_previous(root)
            with patch("grid_forecast.data.acquire", return_value=(frame, source)) as acquire, patch("grid_forecast.pipeline.now_utc", return_value=utc("2026-12-18T23:02:59Z")):
                with self.assertRaises(SourceNotReadyError):
                    refresh(root, acquire_source=False)
            self.assertFalse(acquire.call_args.kwargs["refresh"])
            check = json.loads((root / "site/status.json").read_text())["latest_source_check"]
            self.assertEqual(check["acquisition_mode"], "cached")
            self.assertIs(check["freshly_checked"], False)
            self.assertEqual(check["source_checked_at"], "2026-12-18T02:00:00Z")

    def test_non_source_failure_keeps_successful_acquisition_receipt_but_is_not_retry_class(self):
        frame, source = missing_tail()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prepare_previous(root)
            with patch("grid_forecast.data.acquire", return_value=(frame, source)), patch("grid_forecast.pipeline.train_production", side_effect=RuntimeError("Controlled model failure")), patch("grid_forecast.pipeline.now_utc", return_value=utc("2026-12-18T23:02:59Z")):
                with self.assertRaisesRegex(RuntimeError, "model failure"):
                    refresh(root)
            status = json.loads((root / "site/status.json").read_text())
            self.assertEqual(status["failure_type"], "pipeline_error")
            self.assertEqual(status["latest_source_check"]["source_sha256"], source["source_sha256"])

    def test_missing_grid_hours_are_counted_but_unrequired_trailing_imputations_are_not(self):
        frame, source = missing_tail()
        frame = frame.loc[frame.timestamp_utc.ne(utc("2026-12-17T07:00:00Z"))].copy()
        check = source_check_diagnostics(frame, source, utc("2026-12-19T00:00:00Z"), acquire_source=True, source_changed=True)
        self.assertEqual(check["required_interval"]["hours"], 19)
        self.assertEqual(check["required_interval"]["missing_reported_hours"], 19)
        self.assertEqual(check["required_interval"]["invalid_target_hours"], 19)
        self.assertEqual(check["required_interval"]["imputed_hours"], 18)


if __name__ == "__main__":
    unittest.main()
