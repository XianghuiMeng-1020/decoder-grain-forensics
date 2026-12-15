"""Record the actual R1B pytest session."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

RESULTS = Path(__file__).resolve().parents[1] / "results" / "correctness_test_results.json"


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    records = []
    for item in session.items:
        report = getattr(item, "r1b_report", None)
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
        "decoder_wrapper": "reused the frozen R1A dav1d wrapper without modification",
    }
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if report.when == "call" or (report.when == "setup" and report.outcome != "passed"):
        item.r1b_report = report
