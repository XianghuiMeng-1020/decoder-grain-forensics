"""Batch forensic scores. Surfaces are computed from copies and are not written back."""

from __future__ import annotations

import numpy as np

from pce_scores import (
    EXCLUSION_RADIUS,
    correlation_surface,
    residual_energy,
    signed_pce_from_surface,
    zero_lag_ncc,
)


def _as2d(stack: np.ndarray) -> np.ndarray:
    if stack.ndim == 2:
        return stack[None, ...]
    if stack.ndim == 3:
        return stack
    raise ValueError("expected a frame or a stack")


def surfaces_one_to_many(reference: np.ndarray, probes: np.ndarray) -> np.ndarray:
    ref = np.array(reference, dtype=np.float64, copy=True)
    ref -= ref.mean()
    many = np.array(probes, dtype=np.float64, copy=True)
    many -= many.mean(axis=(1, 2), keepdims=True)
    freq_ref = np.fft.fft2(ref)
    freq_probe = np.fft.fft2(many)
    return np.real(np.fft.ifft2(freq_ref * np.conj(freq_probe)))


def channel_surfaces(reference: np.ndarray, probes: np.ndarray) -> np.ndarray:
    total = None
    for channel in range(reference.shape[-1]):
        part = surfaces_one_to_many(reference[:, :, channel], probes[:, :, :, channel])
        total = part if total is None else total + part
    return total


def summarize_surfaces(surfaces: np.ndarray) -> dict[str, np.ndarray]:
    count, height, width = surfaces.shape
    fixed = np.empty(count, dtype=np.float64)
    peak = np.empty(count, dtype=np.float64)
    shift_y = np.empty(count, dtype=np.int32)
    shift_x = np.empty(count, dtype=np.int32)
    defined_fixed = np.zeros(count, dtype=bool)
    defined_peak = np.zeros(count, dtype=bool)
    for index in range(count):
        surface = surfaces[index]
        fixed_row = signed_pce_from_surface(surface, 0, 0)
        location = int(np.argmax(surface))
        y, x = [int(v) for v in np.unravel_index(location, surface.shape)]
        peak_row = signed_pce_from_surface(surface, y, x)
        if fixed_row["defined"]:
            fixed[index] = fixed_row["pce"]
            defined_fixed[index] = True
        if peak_row["defined"]:
            peak[index] = peak_row["pce"]
            defined_peak[index] = True
        shift_y[index] = peak_row["shift_y"]
        shift_x[index] = peak_row["shift_x"]
    return {
        "pce_fixed": fixed,
        "pce_peak": peak,
        "defined_fixed": defined_fixed,
        "defined_peak": defined_peak,
        "shift_y": shift_y,
        "shift_x": shift_x,
        "zero_lag": surfaces[:, 0, 0].copy(),
    }


def ncc_one_to_many(reference: np.ndarray, probes: np.ndarray) -> list:
    values = []
    for probe in probes:
        values.append(zero_lag_ncc(reference, probe))
    return values


def stack_energy(stack: np.ndarray) -> np.ndarray:
    flat = stack.reshape(stack.shape[0], -1).astype(np.float64)
    return np.sum(np.square(flat), axis=1)


def compare_reference_to_stack(reference: np.ndarray, probes: np.ndarray) -> dict:
    if reference.ndim == 3:
        surfaces = channel_surfaces(reference, probes)
        ncc = ncc_one_to_many(reference, probes)
    else:
        surfaces = surfaces_one_to_many(reference, _as2d(probes) if probes.ndim == 2 else probes)
        ncc = ncc_one_to_many(reference, probes if probes.ndim == 3 else probes[None, ...])
    summary = summarize_surfaces(surfaces)
    summary["ncc"] = ncc
    summary["energy_reference"] = residual_energy(reference)
    summary["energy_probe"] = stack_energy(probes if probes.ndim >= 3 else probes[None, ...])
    return summary


def seed_category(index_a: int, index_b: int, seed_a, seed_b) -> str:
    position = "same_position" if index_a == index_b else "different_position"
    if seed_a is None or seed_b is None:
        seed = "seed_unavailable"
    elif int(seed_a) == int(seed_b):
        seed = "equal_seed"
    else:
        seed = "unequal_seed"
    return f"{position}_{seed}"


def delta_stats(left: np.ndarray, right: np.ndarray) -> dict:
    if left.shape != right.shape:
        raise ValueError("delta arrays differ")
    change = np.asarray(left, dtype=np.float64) - np.asarray(right, dtype=np.float64)
    return {
        "delta_energy": float(np.sum(np.square(change))),
        "delta_mean_abs": float(np.mean(np.abs(change))),
        "delta_ncc": zero_lag_ncc(left, right) if False else None,
        "change": change,
    }


def paired_change_correlation(delta_a: np.ndarray, delta_b: np.ndarray):
    return zero_lag_ncc(delta_a, delta_b)


def median_defined(values) -> float | None:
    usable = [float(value) for value in values if value is not None and np.isfinite(value)]
    if not usable:
        return None
    return float(np.median(usable))


def rank_genuine(genuine, impostors) -> dict:
    """Ties are explicit. An equal impostor is not credited as a unique genuine match."""
    if genuine is None or not np.isfinite(genuine):
        return {
            "genuine_score": None,
            "max_impostor": None,
            "margin": None,
            "rank": None,
            "ranked_first": False,
            "tie": None,
            "defined": False,
        }
    usable = [float(value) for value in impostors if value is not None and np.isfinite(value)]
    greater = sum(value > float(genuine) for value in usable)
    tie = any(value == float(genuine) for value in usable)
    maximum = max(usable) if usable else None
    margin = None if maximum is None else float(genuine) - maximum
    return {
        "genuine_score": float(genuine),
        "max_impostor": maximum,
        "margin": margin,
        "rank": greater + 1,
        "ranked_first": greater == 0 and not tie,
        "tie": tie,
        "defined": True,
    }


def factorial_contrast(bb, gb, bg, gg) -> dict:
    def defined(*values):
        return all(value is not None and np.isfinite(value) for value in values)

    row = {
        "BB": bb,
        "GB": gb,
        "BG": bg,
        "GG": gg,
        "probe_side": None,
        "reference_side": None,
        "joint": None,
        "interaction": None,
        "defined": False,
    }
    if defined(bb, bg):
        row["probe_side"] = float(bg) - float(bb)
    if defined(bb, gb):
        row["reference_side"] = float(gb) - float(bb)
    if defined(bb, gg):
        row["joint"] = float(gg) - float(bb)
    if defined(bb, gb, bg, gg):
        row["interaction"] = float(gg) - float(gb) - float(bg) + float(bb)
        row["defined"] = True
    return row


def upstream_batch(reference: np.ndarray, probes: np.ndarray) -> list[dict]:
    from pce_scores import upstream_pce

    rows = []
    for probe in probes:
        rows.append(upstream_pce(reference, probe))
    return rows
