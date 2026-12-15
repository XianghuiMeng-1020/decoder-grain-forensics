"""Small deterministic checks of the preserved numerical conventions."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from decoder_grain_forensics import configure

ROOT = configure()


def test_manifest_has_twelve_checksums() -> None:
    path = ROOT / "data" / "manifests" / "floreview_sources.csv"
    rows = list(csv.DictReader(path.open(newline="", encoding="utf-8")))
    assert len(rows) == 12
    assert len({row["sha256"] for row in rows}) == 12
    assert all(len(row["sha256"]) == 64 for row in rows)
    assert all(row["url"].startswith("https://lesc.dinfo.unifi.it/FloreView/") for row in rows)


def test_signed_shift_and_its_negation() -> None:
    from r7.coordinates import signed_shift

    assert signed_shift(0, 8) == 0
    assert signed_shift(3, 8) == 3
    assert signed_shift(4, 8) == 4
    assert signed_shift(5, 8) == -3
    assert -signed_shift(5, 8) == 3


def test_full_surface_identity() -> None:
    from r4a.metrics import correlation_from_arrays
    from r4a.protocol import ATOL, RTOL

    generator = np.random.default_rng(7)
    base_l = generator.normal(size=(12, 10))
    grain_l = base_l + generator.normal(size=(12, 10))
    base_r = generator.normal(size=(12, 10))
    grain_r = base_r + generator.normal(size=(12, 10))
    delta_l = grain_l - base_l
    delta_r = grain_r - base_r
    gg = correlation_from_arrays(grain_l, grain_r)
    residual = gg - (
        correlation_from_arrays(base_l, base_r)
        + correlation_from_arrays(base_l, delta_r)
        + correlation_from_arrays(delta_l, base_r)
        + correlation_from_arrays(delta_l, delta_r)
    )
    limit = ATOL + RTOL * np.abs(gg)
    assert np.count_nonzero(np.abs(residual) > limit) == 0


def test_support_rule_is_not_a_margin_threshold() -> None:
    from r6a2.inference import score_fingerprint

    generator = np.random.default_rng(3)
    direction = generator.normal(size=(8, 8))
    direction -= direction.mean()
    direction /= np.linalg.norm(direction)
    fingerprint = direction
    primary = 0.2 * direction
    weak = 0.001 * direction
    controls = [weak.copy() for _ in range(30)]
    bundle = {"primary": primary, "wrong": controls[:15], "phase": controls[15:], "empirical": None}
    supported = score_fingerprint(fingerprint, bundle)
    assert supported["status"] == "CODEC_TEMPLATE_SUPPORTED"
    assert supported["primary_score"] >= 0.05
    below = score_fingerprint(fingerprint, {**bundle, "primary": 0.04 * direction})
    assert below["status"] == "TEMPLATE_SUPPORT_NOT_ESTABLISHED"
    assert below["primary_score"] < 0.05
    tied = dict(bundle)
    tied["wrong"] = [primary, *controls[:14]]
    rejected = score_fingerprint(fingerprint, tied)
    assert rejected["status"] == "TEMPLATE_SUPPORT_NOT_ESTABLISHED"


def test_encoder_command_uses_the_registered_grain_profile() -> None:
    from r2b.codec import encode_command
    from r2b.rules import svt_params

    profile = {"id": "E1-Q18-D0", "crf": 18, "film_grain": 8, "denoise": 0, "family": "E1"}
    params = svt_params(profile)
    assert params == "film-grain=8:film-grain-denoise=0:keyint=-1:scd=0:lp=1"
    command = encode_command(Path("in.yuv"), Path("out.mp4"), 1920, 1080, profile)
    assert "libsvtav1" in command
    assert "6" in command
    assert "18" in command
    assert params in command
    assert "film-grain-seed" not in " ".join(command)


def test_phase_control_keeps_the_parent_spectrum() -> None:
    generator = np.random.default_rng(11)
    parent = generator.normal(size=(16, 16))
    spectrum = np.abs(np.fft.fft2(parent))
    phase = np.angle(np.fft.fft2(generator.normal(size=(16, 16))))
    rebuilt = np.fft.ifft2(spectrum * np.exp(1j * phase)).real
    rebuilt_spectrum = np.abs(np.fft.fft2(rebuilt))
    assert np.max(np.abs(rebuilt_spectrum - spectrum) / np.maximum(spectrum, 1e-12)) < 1e-9
