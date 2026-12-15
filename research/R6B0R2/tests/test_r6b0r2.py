"""Correctness checks that do not use forensic scores to choose resources."""

from r6b0r2.pipeline import choose_branch


def test_branch_uses_only_resource_counts():
    fifty = {device: 50 for device in ("D02", "D06", "D05", "D14", "D15", "D20")}
    forty = {**fifty, "D20": 40}
    low = {**fifty, "D20": 39}
    assert choose_branch(fifty, True) == "REFERENCE50_ORIGINAL"
    assert choose_branch(forty, True) == "REFERENCE40_RESOURCE_AMENDMENT"
    assert choose_branch(fifty, False) == "REFERENCE50_PARTIAL_COHORT"
    assert choose_branch(low, True) == "REFERENCE50_PARTIAL_COHORT"
    assert choose_branch(low, False) == "REFERENCE50_PARTIAL_COHORT"
