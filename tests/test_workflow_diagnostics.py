"""Execute the workflow's real failure finalizer against isolated state fixtures."""
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import textwrap
import unittest

ROOT = Path(__file__).resolve().parents[1]


class FailurePublicationTests(unittest.TestCase):
    def finalize(self, *, verified=True, matching_receipt=True, acquired=True, tests_passed=True, valid_template=True, closed_template=True):
        workflow = (ROOT / ".github/workflows/refresh.yml").read_text()
        block = workflow.split("      - name: Finalize a fresh dashboard or visibly retain the last good result", 1)[1].split("\n      - name:", 1)[0]
        code = textwrap.dedent(re.search(r"python - <<'PY'\n(.*?)\n          PY", block, re.S).group(1))
        now = datetime.now(timezone.utc)
        check = {
            "acquisition_mode": "live", "freshly_checked": True, "source_checked_at": "2026-12-18T23:02:25Z",
            "source_retrieved_at": "2026-12-18T23:02:25Z", "source_last_modified": "Fri, 18 Dec 2026 17:19:49 GMT",
            "source_sha256": "new-source", "canonical_sha256": "new-canonical",
            "latest_actual_utc": "2026-12-17T05:00:00Z", "required_cutoff_utc": "2026-12-18T00:00:00Z",
            "shortfall_hours": 19.0,
        }
        old = {
            "run": {"id": "old-success", "status": "success", "last_success_utc": "2026-12-18T02:41:47Z",
                    "source_sha256": "old-source", "source_retrieved_at": "2026-12-18T01:53:39Z",
                    "latest_source_check": {"source_sha256": "obsolete-check"}},
            "data": {"latest_actual_utc": "2026-12-17T05:00:00Z", "rows": 43494, "source_age_hours": 22},
            "forecast": {"status": "ready", "origin_utc": "2026-12-18T03:00:00Z", "model_version": "original-model",
                         "available_through_utc": "2026-12-17T03:00:00Z", "points": [{"t": "2026-12-18T04:00:00Z", "prediction": 1500.125}]},
            "monitoring": {"daily_runs": []}, "latest_source_check": {"source_sha256": "obsolete-check"},
        }
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            runner = root / "runner"
            backup = runner / "grid-last-good"
            for place in (root, backup):
                for name in ("data", "state", "site", "artifacts"):
                    (place / name).mkdir(parents=True, exist_ok=True)
            (backup / "site/dashboard.json").write_text(json.dumps(old))
            (backup / "site/index.html").write_text('<html><body><div>LAST_GOOD_SHELL</div><script id="grid-data" type="application/json">' + json.dumps(old) + '</script></body></html>')
            (root / "web").mkdir()
            (root / "web/dashboard.template.html").write_text('<html><body><div>REVIEWED_SHELL</div><script id="grid-data" type="application/json">__GRID_DATA__</script>' + ("" if valid_template else "__GRID_DATA__") + '</body></html>')
            if not closed_template:
                template = root / "web/dashboard.template.html"
                template.write_text(template.read_text().replace("</script>", ""))
            (backup / "site/forecast.csv").write_bytes(b"immutable-old-forecast\n")
            (backup / "site/latest_source_check.json").write_text('{"old":true}')
            (backup / "production_model.json").write_text('{"version":"old"}')
            (backup / "attempt_started_utc.txt").write_text((now - timedelta(minutes=1)).isoformat())
            for place, prefix in ((root, "new"), (backup, "old")):
                (place / "data/source_manifest.json").write_text(json.dumps({"source_sha256": prefix + "-source", "canonical_sha256": prefix + "-canonical"}))
                (place / "data/hourly.csv").write_text(prefix + "-snapshot")
                (place / "state/forecast_ledger.csv").write_bytes(b"immutable-ledger\n")
                (place / "state/runs.json").write_text("[]")
            if not matching_receipt:
                check["canonical_sha256"] = "mismatched-candidate"
            failure = {"run_id": "pipeline-attempt", "created_at_utc": now.isoformat(), "status": "error",
                       "reason": "Source stale for this forecast", "failure_type": "source_not_ready" if acquired else "pipeline_error"}
            if acquired:
                failure["latest_source_check"] = check
            (root / "state/runs.json").write_text(json.dumps([failure]))
            frozen = root / "artifacts/frozen-evaluation.json"
            frozen.write_bytes(b"unchanged-frozen-benchmark")
            env = {**os.environ, "RUNNER_TEMP": str(runner), "GITHUB_RUN_ID": "fixture-run", "GITHUB_RUN_ATTEMPT": "1",
                   "GITHUB_REPOSITORY": "example/grid", "GRID_TEST_OUTCOME": "success" if tests_passed else "failure", "GRID_REFRESH_OUTCOME": "failure",
                   "GRID_VERIFY_OUTCOME": "success" if verified else "failure", "GITHUB_OUTPUT": str(root / "outputs")}
            completed = subprocess.run([sys.executable, "-c", code], cwd=root, env=env, text=True, capture_output=True, timeout=15)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            status = json.loads((root / "site/status.json").read_text())
            payload = json.loads((root / "site/dashboard.json").read_text())
            page = (root / "site/index.html").read_text()
            self.assertEqual(payload["forecast"]["points"], old["forecast"]["points"])
            for key in ("origin_utc", "model_version", "available_through_utc"):
                self.assertEqual(payload["forecast"][key], old["forecast"][key])
            for key in ("source_sha256", "source_retrieved_at", "last_success_utc"):
                self.assertEqual(payload["run"][key], old["run"][key])
            self.assertEqual(payload["data"]["rows"], old["data"]["rows"])
            self.assertEqual((root / "site/forecast.csv").read_bytes(), b"immutable-old-forecast\n")
            self.assertEqual((root / "state/forecast_ledger.csv").read_bytes(), b"immutable-ledger\n")
            self.assertEqual(frozen.read_bytes(), b"unchanged-frozen-benchmark")
            self.assertEqual(status["status"], "error")
            self.assertEqual(payload["forecast"]["status"], "stale")
            return status, payload, page, (root / "site/latest_source_check.json").exists()

    def test_verified_new_source_is_shown_separately_from_retained_forecast(self):
        status, payload, page, check_file = self.finalize()
        self.assertTrue(status["source_check_verified"])
        self.assertEqual(status["failure_type"], "source_not_ready")
        self.assertEqual(status["latest_source_check"]["shortfall_hours"], 19)
        self.assertEqual(payload["latest_source_check"]["source_sha256"], "new-source")
        self.assertIn("Waiting for reported JEA data", page)
        self.assertIn("19 hours short", page)
        self.assertIn("REVIEWED_SHELL", page)
        self.assertNotIn("LAST_GOOD_SHELL", page)
        self.assertIn("Waiting for reported JEA demand", payload["forecast"]["reason"])
        self.assertTrue(check_file)

    def test_unverified_or_invalid_template_keeps_the_saved_page_shell(self):
        for args in ({"tests_passed": False}, {"verified": False}, {"valid_template": False}, {"closed_template": False}):
            with self.subTest(args=args):
                _, _, page, _ = self.finalize(**args)
                self.assertIn("LAST_GOOD_SHELL", page)
                self.assertNotIn("REVIEWED_SHELL", page)

    def test_rollback_mismatch_and_failed_acquisition_do_not_publish_verified_checks(self):
        for args in ({"verified": False}, {"matching_receipt": False}, {"acquired": False}):
            with self.subTest(args=args):
                status, payload, page, check_file = self.finalize(**args)
                self.assertFalse(status["source_check_verified"])
                self.assertEqual(status["failure_type"], "pipeline_error")
                self.assertNotIn("latest_source_check", status)
                self.assertNotIn("latest_source_check", payload)
                self.assertNotIn("latest_source_check", payload["run"])
                self.assertNotIn("Waiting for reported JEA data", page)
                self.assertFalse(check_file)


if __name__ == "__main__":
    unittest.main()
