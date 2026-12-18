"""Recovery only requests a normal refresh for verified recent source waits."""
import base64
from copy import deepcopy
from datetime import datetime, timezone
import json
import unittest

from grid_forecast.recovery import recovery_decision, run_recovery


class SourceRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.now = datetime(2026, 12, 18, 23, 30, tzinfo=timezone.utc)
        self.status = {
            "status": "error", "failure_type": "source_not_ready", "source_check_verified": True,
            "run_id": "github-100-2", "latest_source_check": {
                "acquisition_mode": "live", "source_checked_at": "2026-12-18T23:02:25Z",
                "required_cutoff_utc": "2026-12-18T00:00:00Z", "latest_actual_utc": "2026-12-17T05:00:00Z",
            },
        }
        self.runs = [{"id": 100, "run_attempt": 2, "head_branch": "main", "status": "completed", "conclusion": "failure"}]

    def test_matching_latest_failed_attempt_dispatches_exactly_once_to_main(self):
        calls = []
        def request(repo, token, path, payload=None):
            calls.append((path, payload))
            if path.startswith("contents/"):
                return {"encoding": "base64", "content": base64.b64encode(json.dumps(self.status).encode()).decode()}
            if path.endswith("dispatches"):
                return None
            return {"workflow_runs": self.runs}
        before = deepcopy(self.status)
        result = run_recovery("example/grid", "synthetic-test-token", self.now, request)
        posts = [(p, b) for p, b in calls if b is not None]
        self.assertEqual(posts, [("actions/workflows/refresh.yml/dispatches", {"ref": "main"})])
        self.assertEqual(result["dispatch_count"], 1)
        self.assertEqual(self.status, before)

    def test_healthy_and_unrelated_failures_never_dispatch(self):
        for changes in ({"status": "success"}, {"failure_type": "pipeline_error"}, {"source_check_verified": False}):
            with self.subTest(changes=changes):
                status = {**self.status, **changes}
                self.assertFalse(recovery_decision(status, self.runs, self.now)[0])

    def test_cached_old_future_or_malformed_receipts_never_dispatch(self):
        for changes in ({"acquisition_mode": "cached"}, {"source_checked_at": "2026-12-17T20:00:00Z"},
                        {"source_checked_at": "2026-12-19T01:00:00Z"}, {"source_checked_at": "bad"},
                        {"latest_actual_utc": "2026-12-18T01:00:00Z"}):
            with self.subTest(changes=changes):
                status = deepcopy(self.status)
                status["latest_source_check"].update(changes)
                self.assertFalse(recovery_decision(status, self.runs, self.now)[0])

    def test_active_production_refresh_suppresses_duplicate_dispatch(self):
        for active in ("queued", "in_progress", "requested", "waiting", "pending"):
            with self.subTest(active=active):
                runs = [{**self.runs[0], "id": 101, "status": active, "conclusion": None}, *self.runs]
                proceed, reason = recovery_decision(self.status, runs, self.now)
                self.assertFalse(proceed)
                self.assertIn("already queued or running", reason)

    def test_newer_run_or_attempt_supersedes_the_saved_source_wait(self):
        for newer in ({**self.runs[0], "id": 101}, {**self.runs[0], "run_attempt": 3}):
            with self.subTest(newer=newer):
                proceed, reason = recovery_decision(self.status, [newer, *self.runs], self.now)
                self.assertFalse(proceed)
                self.assertIn("older workflow run or attempt", reason)

    def test_missing_or_malformed_status_identity_never_dispatches(self):
        for identity in (None, "fixture-source-wait", "github-100", "github-100-0", "github-100-two", 100):
            with self.subTest(identity=identity):
                status = {**self.status, "run_id": identity}
                self.assertFalse(recovery_decision(status, self.runs, self.now)[0])
        status = deepcopy(self.status)
        del status["run_id"]
        self.assertFalse(recovery_decision(status, self.runs, self.now)[0])

    def test_missing_or_malformed_latest_run_identity_never_dispatches(self):
        for key in ("id", "run_attempt"):
            for value in (None, "100", 0, -1, True):
                with self.subTest(key=key, value=value):
                    latest = {**self.runs[0], key: value}
                    self.assertFalse(recovery_decision(self.status, [latest], self.now)[0])
            latest = deepcopy(self.runs[0])
            del latest[key]
            self.assertFalse(recovery_decision(self.status, [latest], self.now)[0])
        for runs in ([], [None], [{**self.runs[0], "head_branch": "development"}]):
            with self.subTest(runs=runs):
                self.assertFalse(recovery_decision(self.status, runs, self.now)[0])

    def test_matching_run_must_have_completed_with_failure(self):
        for changes in ({"status": "unknown"}, {"conclusion": "success"}, {"conclusion": "cancelled"}, {"conclusion": None}):
            with self.subTest(changes=changes):
                self.assertFalse(recovery_decision(self.status, [{**self.runs[0], **changes}], self.now)[0])


if __name__ == "__main__":
    unittest.main()
