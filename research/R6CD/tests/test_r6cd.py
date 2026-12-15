"""Bounded checks that do not encode media."""

from r6cd.correction import _availability, index_from_shift
from r6cd.media import encoder_environment
from r6a2.inference import score_fingerprint
import inspect


def test_shift_convention_roundtrip():
    from pce_scores import signed_shift

    for length in (384, 640, 1080):
        for index in (0, 1, length // 2, length // 2 + 1, length - 1):
            shift = -signed_shift(index, length)
            assert index_from_shift(shift, length) == index


def test_unavailable_estimate_is_not_a_negative_flag():
    assert _availability("") == "UNAVAILABLE"
    assert _availability(None) == "UNAVAILABLE"
    assert _availability("1.5") == "AVAILABLE"


def test_ccev_signature_has_no_seed_argument():
    assert list(inspect.signature(score_fingerprint).parameters) == ["fingerprint", "templates"]


def test_installed_aom_is_not_treated_as_the_historical_build():
    environment = encoder_environment()
    assert environment["historical_aomenc_present"] is False
    assert environment["aom_execution"] == "BLOCKED"
    assert "3.12.1" not in environment["installed_aom_version"]
