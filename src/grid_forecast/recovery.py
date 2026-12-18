"""Bounded recovery dispatch for a verified, recent upstream-data wait.

The scheduler invokes this twice daily. It never changes data or forecasting
rules, and never retries within this invocation. Other failure types need review.
"""
from __future__ import annotations

import base64
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
import urllib.request

ACTIVE_STATUSES = {"queued", "in_progress", "requested", "waiting", "pending"}


def recovery_decision(status: dict, runs: list[dict], now: datetime) -> tuple[bool, str]:
    if status.get("status") != "error" or status.get("failure_type") != "source_not_ready":
        return False, "No verified wait for reported source data; no recovery forecast requested."
    check = status.get("latest_source_check")
    if not isinstance(check, dict) or check.get("acquisition_mode") != "live":
        return False, "The failed attempt has no live-acquisition receipt; review it instead of retrying."
    if status.get("source_check_verified") is not True:
        return False, "The workflow did not verify this source check; automatic recovery is disabled."
    try:
        checked = datetime.fromisoformat(check["source_checked_at"].replace("Z", "+00:00"))
        cutoff = datetime.fromisoformat(check["required_cutoff_utc"].replace("Z", "+00:00"))
        latest = datetime.fromisoformat(check["latest_actual_utc"].replace("Z", "+00:00"))
        if any(value.tzinfo is None for value in (checked, cutoff, latest, now)):
            raise ValueError("Naive timestamp")
    except (KeyError, TypeError, ValueError, AttributeError):
        return False, "Source-check timestamps are incomplete or invalid; no automatic dispatch."
    if not timedelta(0) <= now - checked <= timedelta(hours=24):
        return False, "The failed live source check is outside the 24-hour recovery window."
    if latest >= cutoff:
        return False, "The receipt does not show a source freshness gap; review the failure."
    if any(not isinstance(run, dict) for run in runs):
        return False, "Workflow run metadata is malformed; no automatic dispatch."
    main_runs = [run for run in runs if run.get("head_branch") == "main"]
    if any(run.get("status") in ACTIVE_STATUSES for run in main_runs):
        return False, "A main-branch production refresh is already queued or running."
    # GitHub lists workflow runs newest first. An install/restore failure can
    # leave an older source-wait status on the data branch, so its identity must
    # match the latest run and attempt before that diagnosis can authorize work.
    prior_id = status.get("run_id")
    if not isinstance(prior_id, str) or not re.fullmatch(r"github-[1-9][0-9]*-[1-9][0-9]*", prior_id) or not main_runs:
        return False, "The source-wait status has no verifiable latest workflow identity."
    latest = main_runs[0]
    if any(type(latest.get(key)) is not int or latest[key] <= 0 for key in ("id", "run_attempt")):
        return False, "The latest workflow run identity is incomplete or invalid; no automatic dispatch."
    if prior_id != f"github-{latest['id']}-{latest['run_attempt']}":
        return False, "The source-wait status belongs to an older workflow run or attempt; review the latest run."
    if latest.get("status") != "completed" or latest.get("conclusion") != "failure":
        return False, "The matching latest workflow attempt is not a completed failure; no automatic dispatch."
    return True, "Retry one production refresh for newly available reported JEA demand; all original gates still apply."


def github_request(repository: str, token: str, resource: str, payload: dict | None = None):
    url = f"https://api.github.com/repos/{repository}/{resource}"
    request = urllib.request.Request(
        url, data=None if payload is None else json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json",
                 "Content-Type": "application/json", "X-GitHub-Api-Version": "2022-11-28",
                 "User-Agent": "GridForecastLab-source-recovery"},
        method="GET" if payload is None else "POST",
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        if payload is not None:
            if response.status != 204:
                raise RuntimeError("GitHub did not confirm the requested workflow dispatch")
            return None
        body = response.read(2 * 1024 * 1024 + 1)
        if len(body) > 2 * 1024 * 1024:
            raise ValueError("Unexpectedly large recovery metadata response")
        return json.loads(body)


def run_recovery(repository: str, token: str, now: datetime, request=github_request) -> dict:
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repository):
        raise ValueError("Invalid repository identity")
    content = request(repository, token, "contents/site/status.json?ref=data")
    if content.get("encoding") != "base64":
        raise ValueError("Unexpected status-file encoding")
    status = json.loads(base64.b64decode(content["content"], validate=False))
    if not isinstance(status, dict):
        raise ValueError("Status is not an object")
    recent = request(repository, token, "actions/workflows/refresh.yml/runs?branch=main&per_page=20")
    runs = recent.get("workflow_runs")
    if not isinstance(runs, list):
        raise ValueError("Workflow list is unavailable")
    proceed, reason = recovery_decision(status, runs, now)
    if proceed:
        request(repository, token, "actions/workflows/refresh.yml/dispatches", {"ref": "main"})
    return {"action": "dispatched" if proceed else "skipped", "reason": reason,
            "prior_run_id": status.get("run_id"), "checked_at_utc": now.isoformat(),
            "dispatch_count": int(proceed)}


def main():
    result = run_recovery(os.environ["GITHUB_REPOSITORY"], os.environ["GRID_GITHUB_TOKEN"], datetime.now(timezone.utc))
    print(json.dumps(result))
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with Path(summary).open("a", encoding="utf-8") as stream:
            stream.write("## Source recovery check\n\n" + result["reason"] + "\n\n")
            stream.write("A dispatch is a request to run the normal pipeline, not confirmation of a fresh forecast.\n")


if __name__ == "__main__":
    main()
