"""R6B0 synthetic checks. The full study is executed by python -m r6b0.pipeline."""

from r6b0.checks import synthetic


def test_synthetic_controls():
    failed = [row["name"] for row in synthetic() if not row["passed"]]
    assert failed == []
