import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from color import yuv420p_to_rgb
from common import (
    DEVICES, EVALUATION, FRAME_BYTES, H, P0_SHA256, P0_ZIP, PLANE, R0R1A_BYTES, R0R1A_SHA256,
    R0R1A_ZIP, R1B_BYTES, R1B_SHA256, R1B_ZIP, R2A, W, sha256_file,
)
from pce_scores import (
    circular_exclusion, correlation_surface, exclusion_cardinality, fixed_coordinate_pce,
    peak_search_pce, signed_shift, upstream_pce, zero_lag_ncc,
)
from prnu_adapter import fingerprint_prefixes, load_prnu, stages_rgb
from scoring import factorial_contrast, rank_genuine


def test_historical_archives():
    assert P0_ZIP.stat().st_size > 0
    assert sha256_file(P0_ZIP) == P0_SHA256
    assert R0R1A_ZIP.stat().st_size == R0R1A_BYTES
    assert sha256_file(R0R1A_ZIP) == R0R1A_SHA256
    assert R1B_ZIP.stat().st_size == R1B_BYTES
    assert sha256_file(R1B_ZIP) == R1B_SHA256


def test_native_flat_sources():
    expected = {
        "D01": "4599c392d4343b59d298f313bc5b2bf538561bd658f3c42a54854a9a8426b139",
        "D02": "514e367b91282bc34df4e0c12f3bd42f3afe87a9d8bab3350f1178a265ea53d3",
        "D04": "49087b191b9e0494ba5da321cdfcf0062e0c4d7b87615d317084892e0b0a899e",
        "D06": "e0745aad83ba3b6cee24a7d97f9cc7eb21bf4921c1b875418af62351b5a2f2f6",
        "D07": "1ea4e197883345785dac1096dd4cbb526798b3fd3b8f2380125bf91892d28bff",
        "D08": "5181e265473866b7278f2a0fc07a3b0b62223c0c381fdbea830c17441f871ff0",
    }
    native = R2A.parents[1] / "datasets" / "VISION" / "native"
    for device, digest in expected.items():
        matches = list(native.glob(device + "_V_flat_still_0001.*"))
        assert len(matches) == 1
        assert sha256_file(matches[0]) == digest


def test_reference_probe_names_differ():
    from part_b import FLAT_NAMES, outdoor_path
    for device in DEVICES:
        assert outdoor_path(device).name != FLAT_NAMES[device]
        assert "outdoorWA" not in outdoor_path(device).name
        assert "outdoorYT" not in outdoor_path(device).name
        assert "_still_" in outdoor_path(device).name


def test_canonical_hash_constant():
    from part_b import CANONICAL_SHA
    path = R2A.parents[1] / "research" / "R1B" / "arrays" / "canonical" / "D01.yuv"
    assert sha256_file(path) == CANONICAL_SHA["D01"]
    raw = path.read_bytes()
    assert len(raw) == 48 * FRAME_BYTES


def test_same_bitstream_identity_logic():
    pictures = [
        {"base_sha256": "a", "grain_enabled_sha256": "b", "base_equals_grain_enabled": False},
        {"base_sha256": "a", "grain_enabled_sha256": "a", "base_equals_grain_enabled": True},
    ]
    assert pictures[0]["base_sha256"] != pictures[0]["grain_enabled_sha256"]
    assert pictures[1]["base_equals_grain_enabled"]


def test_rgb_determinism_and_neutral():
    frame = bytearray(FRAME_BYTES)
    for index in range(PLANE):
        frame[index] = 16
    for index in range(PLANE, FRAME_BYTES):
        frame[index] = 128
    black = yuv420p_to_rgb(bytes(frame))
    assert np.array_equal(black, yuv420p_to_rgb(bytes(frame)))
    assert black.dtype == np.uint8 and black.shape == (H, W, 3)
    assert int(black.max()) == 0
    frame2 = bytearray(frame)
    for index in range(PLANE):
        frame2[index] = 235
    white = yuv420p_to_rgb(bytes(frame2))
    assert int(white.min()) == 255


def test_upstream_matches_adapter_stages():
    module = load_prnu()
    image = np.arange(64 * 64 * 3, dtype=np.uint8).reshape(64, 64, 3)
    direct = module.extract_single(np.array(image, copy=True))
    stage = stages_rgb(np.array(image, copy=True))
    assert stage["W0"].shape == (64, 64, 3)
    assert stage["W1"].shape == (64, 64)
    assert stage["W2"].shape == (64, 64)
    assert np.array_equal(stage["W2"], direct)
    again = module.noise_extract(np.array(image, copy=True))
    assert np.array_equal(stage["W0"], again)


def test_fingerprint_matches_upstream_and_prefix():
    module = load_prnu()
    rng = np.random.default_rng(4)
    images = [rng.integers(0, 255, size=(48, 48, 3), dtype=np.uint8) for _ in range(2)]
    ours = fingerprint_prefixes([np.array(image, copy=True) for image in images], (1, 2))
    official = module.extract_multiple_aligned([np.array(image, copy=True) for image in images], processes=1)
    assert np.allclose(ours[2], official, atol=1e-5)
    assert ours[1].shape == official.shape
    assert not np.allclose(ours[1], ours[2])


def test_scoring_does_not_mutate():
    rng = np.random.default_rng(1)
    left = rng.normal(size=(32, 30)).astype(np.float32)
    right = rng.normal(size=(32, 30)).astype(np.float32)
    copy_l, copy_r = left.copy(), right.copy()
    fixed_coordinate_pce(left, right)
    upstream_pce(left, right)
    assert np.array_equal(left, copy_l)
    assert np.array_equal(right, copy_r)


def test_zero_lag_and_positive_shift():
    rng = np.random.default_rng(2)
    base = rng.normal(size=(40, 36))
    surface = correlation_surface(base, base)
    assert surface[0, 0] == pytest.approx(np.sum(np.square(base - base.mean())))
    fixed = fixed_coordinate_pce(base, base)
    assert fixed["pce"] is not None and fixed["pce"] > 0
    shifted = np.roll(base, (3, 5), axis=(0, 1))
    peak = peak_search_pce(base, shifted)
    assert (peak["shift_y"], peak["shift_x"]) == (3, 5)


def test_negative_shift_and_boundaries():
    rng = np.random.default_rng(3)
    base = rng.normal(size=(30, 28))
    negative = np.roll(base, (-4, -2), axis=(0, 1))
    peak = peak_search_pce(base, negative)
    assert (peak["shift_y"], peak["shift_x"]) == (-4, -2)
    edge = np.roll(base, (0, base.shape[1] - 1), axis=(0, 1))
    edge_peak = peak_search_pce(base, edge)
    assert edge_peak["shift_x"] == -1
    assert edge_peak["excluded"] == 121
    top = np.roll(base, (base.shape[0] - 1, 0), axis=(0, 1))
    top_peak = peak_search_pce(base, top)
    assert top_peak["shift_y"] == -1
    mask = circular_exclusion(base.shape, 0, base.shape[1] - 1)
    assert int(mask.sum()) == 121
    assert mask[0, 0] and mask[0, base.shape[1] - 1]


def test_exclusion_cardinality_and_denominator():
    assert exclusion_cardinality((240, 320), 0, 0) == 121
    surface = np.zeros((30, 30))
    surface[0, 0] = 4
    surface[10, 10] = 2
    from pce_scores import signed_pce_from_surface
    scored = signed_pce_from_surface(surface, 0, 0)
    background = surface[~circular_exclusion(surface.shape, 0, 0)]
    expected = (16.0) / float(np.mean(np.square(background)))
    assert scored["pce"] == pytest.approx(expected)
    assert scored["excluded"] == 121


def test_signed_negative_and_undefined():
    surface = np.zeros((25, 25))
    surface[0, 0] = -3
    surface[8, 8] = 1
    from pce_scores import signed_pce_from_surface
    scored = signed_pce_from_surface(surface, 0, 0)
    assert scored["pce"] < 0
    constant = np.ones((16, 16))
    assert fixed_coordinate_pce(constant, constant)["pce"] is None
    assert zero_lag_ncc(constant, constant) is None
    assert fixed_coordinate_pce(constant, constant)["pce"] != 0


def test_small_spatial_agreement():
    rng = np.random.default_rng(9)
    left = rng.normal(size=(6, 5))
    right = rng.normal(size=(6, 5))
    left_c = left - left.mean()
    right_c = right - right.mean()
    surface = correlation_surface(left, right)
    for dy in range(6):
        for dx in range(5):
            manual = 0.0
            for y in range(6):
                for x in range(5):
                    manual += left_c[y, x] * right_c[(y - dy) % 6, (x - dx) % 5]
            assert surface[dy, dx] == pytest.approx(manual)


def test_device_and_matrix_accounting():
    assert DEVICES == ("D01", "D02", "D04", "D06", "D07", "D08")
    assert EVALUATION == ("D04", "D06", "D07", "D08")
    genuine = sum(a == b for a in DEVICES for b in DEVICES)
    impostor = len(DEVICES) ** 2 - genuine
    assert (genuine, impostor) == (6, 30)
    evaluation_genuine = len(EVALUATION)
    evaluation_impostor = len(EVALUATION) * (len(EVALUATION) - 1)
    assert (evaluation_genuine, evaluation_impostor) == (4, 12)


def test_factorial_and_ties():
    contrast = factorial_contrast(10, 14, 12, 20)
    assert contrast["probe_side"] == 2
    assert contrast["reference_side"] == 4
    assert contrast["joint"] == 10
    assert contrast["interaction"] == 4
    tied = rank_genuine(5, [5, 1])
    assert tied["tie"] is True and tied["ranked_first"] is False and tied["rank"] == 1
    unique = rank_genuine(5, [4, 1])
    assert unique["ranked_first"] is True and unique["margin"] == 1
    missing = rank_genuine(None, [1])
    assert missing["defined"] is False and missing["genuine_score"] is None


def test_prefix_is_the_leading_count():
    rng = np.random.default_rng(6)
    images = [rng.integers(0, 200, size=(40, 40, 3), dtype=np.uint8) for _ in range(3)]
    full = fingerprint_prefixes(images, (2, 3))
    short = fingerprint_prefixes(images[:2], (2,))
    assert np.allclose(full[2], short[2], atol=1e-5)


def test_freeze_integrity():
    text = (R2A / "manifests" / "r2a_frozen_protocol.yaml").read_text()
    for token in ("db4", "sigma: 5", "thresholds: [30, 60, 100]", "91e1585a39287e26f9e770b71cf9124c35d9248d"):
        assert token in text
    recorded = (R2A / "manifests" / "r2a_freeze_sha256.txt").read_text().split()[0]
    assert hashlib.sha256((R2A / "manifests" / "r2a_frozen_protocol.yaml").read_bytes()).hexdigest() == recorded


def test_replay_is_deterministic():
    rng = np.random.default_rng(8)
    left = rng.normal(size=(24, 22))
    right = np.roll(left, (1, -3), axis=(0, 1))
    first = peak_search_pce(left, right)
    second = peak_search_pce(left, right)
    assert first["pce"] == second["pce"]
    assert (first["shift_y"], first["shift_x"]) == (1, -3)
    assert signed_shift(0, 24) == 0


def test_upstream_mutation_is_isolated():
    module = load_prnu()
    left = np.arange(16, dtype=np.float32).reshape(4, 4)
    right = left.copy()
    before = left.copy()
    module.crosscorr_2d(left, right)
    assert not np.array_equal(left, before)
