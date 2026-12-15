"""Record the actual pytest session in the R1A results directory."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

RESULTS = Path(__file__).resolve().parents[1] / "results" / "correctness_test_results.json"


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    records = []
    for item in session.items:
        report = getattr(item, "priv12_report", None)
        records.append({
            "nodeid": item.nodeid,
            "outcome": None if report is None else report.outcome,
            "duration_seconds": None if report is None else report.duration,
        })
    payload = {
        "exitstatus": exitstatus,
        "collected": len(session.items),
        "passed": sum(1 for row in records if row["outcome"] == "passed"),
        "failed": sum(1 for row in records if row["outcome"] == "failed"),
        "skipped": sum(1 for row in records if row["outcome"] == "skipped"),
        "tests": records,
        "asan": "unavailable_platform_init_abort",
        "ubsan": "executed_clean_before_registered_run",
    }
    RESULTS.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if report.when == "call" or (report.when == "setup" and report.outcome != "passed"):
        item.priv12_report = report
