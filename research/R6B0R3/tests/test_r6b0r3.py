"""Accounting tests. They do not claim an empirical Gate D result."""

from r6b0r3.accounting import (
    EXTERNAL,
    FIVE,
    SIX,
    external_pairs,
    five_device_cache_is_six_device_matrix,
    historical_five_pairs,
    image_reference_requires_flat_video,
    matrix_is_complete,
    missing_six_device_pairs,
    video_enrollment_requires_flat_video,
)


def test_image_gate_does_not_require_flat_video():
    assert image_reference_requires_flat_video() is False
    assert video_enrollment_requires_flat_video() is True


def test_missing_calibration_cells_are_the_d20_border():
    missing = missing_six_device_pairs()
    assert len(historical_five_pairs()) == 25
    assert len(missing) == 11
    assert ("D20", "D20") in missing
    assert all(pair[0] == "D20" or pair[1] == "D20" for pair in missing)
    assert ("D02", "D06") not in missing


def test_five_device_cache_cannot_satisfy_six_device_keys():
    assert matrix_is_complete(historical_five_pairs(), FIVE)
    assert matrix_is_complete(historical_five_pairs(), SIX) is False
    assert five_device_cache_is_six_device_matrix(set(FIVE)) is False
    assert five_device_cache_is_six_device_matrix(set(SIX)) is True


def test_external_submatrix_denominator():
    pairs = external_pairs()
    assert len(pairs) == 16
    assert len(EXTERNAL) == 4
    assert len(pairs) * 2 == 32
