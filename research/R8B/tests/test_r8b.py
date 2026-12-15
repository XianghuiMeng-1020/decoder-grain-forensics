"""Correctness checks that do not use new-device outcomes."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "research" / "R8B" / "src"))

from r8b.media import slice_yuv
from r8b.observe import ObservedStore


def test_reset_slice_is_exact_suffix(tmp_path: Path) -> None:
    source = tmp_path / "long.yuv"
    payload = bytes((index * 17) % 256 for index in range(12 * 8))
    source.write_bytes(payload)
    destination = tmp_path / "reset.yuv"
    slice_yuv(source, destination, 4, 2, 2, 3)
    assert destination.read_bytes() == payload[24:60]


def test_observed_loader_rejects_private_path(tmp_path: Path) -> None:
    allowed = tmp_path / "allowed.npy"
    private = tmp_path / "private.npy"
    np.save(allowed, np.arange(4))
    np.save(private, np.arange(4))
    store = ObservedStore({str(allowed.resolve()): __import__("r8b.common", fromlist=["sha256_file"]).sha256_file(allowed)})
    assert store.load(allowed).shape == (4,)
    try:
        store.load(private)
    except PermissionError:
        return
    raise AssertionError("private path was not rejected")


def test_changed_hash_and_symlink_are_rejected(tmp_path: Path) -> None:
    from r8b.common import sha256_file

    allowed = tmp_path / "allowed.npy"
    private = tmp_path / "private.npy"
    np.save(allowed, np.ones((2, 2)))
    np.save(private, np.zeros((2, 2)))
    store = ObservedStore({str(allowed.resolve()): sha256_file(allowed)})
    try:
        ObservedStore({str(allowed.resolve()): "0" * 64}).load(allowed)
        raise AssertionError("changed hash was accepted")
    except PermissionError:
        pass
    link = tmp_path / "link.npy"
    link.symlink_to(private)
    try:
        store.load(link)
        raise AssertionError("symlink to a private file was accepted")
    except PermissionError:
        pass
    try:
        store.load(tmp_path / "missing.npy")
        raise AssertionError("missing input was accepted")
    except PermissionError:
        pass


def test_correlation_identity_holds_on_every_cell() -> None:
    sys.path.insert(0, str(ROOT / "research" / "R4A" / "src"))
    from r4a.metrics import correlation_from_arrays
    from r4a.protocol import ATOL, RTOL

    generator = np.random.default_rng(12)
    base_l = generator.normal(size=(8, 8))
    grain_l = base_l + generator.normal(size=(8, 8))
    base_r = generator.normal(size=(8, 8))
    grain_r = base_r + generator.normal(size=(8, 8))
    delta_l = grain_l - base_l
    delta_r = grain_r - base_r
    gg = correlation_from_arrays(grain_l, grain_r)
    residual = gg - (
        correlation_from_arrays(base_l, base_r)
        + correlation_from_arrays(base_l, delta_r)
        + correlation_from_arrays(delta_l, base_r)
        + correlation_from_arrays(delta_l, delta_r)
    )
    assert np.max(np.abs(residual)) <= ATOL + RTOL * np.max(np.abs(gg))


def test_packager_does_not_delete_historical_desktop_archives() -> None:
    source = (ROOT / "research" / "R8B" / "src" / "r8b" / "run.py").read_text(encoding="utf-8")
    package = source.split("def _package", 1)[1].split("def main", 1)[0]
    assert "PRIV12_R8A_" not in package
    assert "unlink" not in package
    assert "continuation_budget.json" in (ROOT / "research" / "R8B" / "src" / "r8b" / "common.py").read_text(encoding="utf-8")
