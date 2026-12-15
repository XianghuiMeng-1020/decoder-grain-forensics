"""Coordinate reconciliation. PCE and NCC values are copied, not recomputed."""

from __future__ import annotations

HEIGHT = 384
WIDTH = 640
ORIENTATION = (
    "correlation_surface is real(ifft2(fft2(left) * conj(fft2(right)))) after mean centering. "
    "A raw FFT index is the array location of that surface. "
    "signed_shift(index, length) equals index when index <= length // 2, otherwise index - length. "
    "The ordinary-peak displacement stored by pce_parts is the negation of signed_shift."
)


def signed_shift(index: int, length: int) -> int:
    if index <= length // 2:
        return int(index)
    return int(index - length)


def displacement_from_raw(index: int, length: int) -> int:
    return int(-signed_shift(int(index), int(length)))


def raw_from_displacement(shift: int, length: int) -> int:
    """Inverse of displacement_from_raw. Defined by that function, not by another table."""
    signed = -int(shift)
    if signed >= 0:
        return int(signed)
    return int(signed + length)


def outside_nonnegative_signed_range(index: int, length: int) -> bool:
    return int(index) < 0 or int(index) > int(length) // 2


def reconcile_row(row: dict, height: int = HEIGHT, width: int = WIDTH) -> dict:
    setting = row["score_setting"]
    stored_y = int(float(row["shift_y"]))
    stored_x = int(float(row["shift_x"]))
    if setting == "ordinary_peak_search":
        raw_y = raw_from_displacement(stored_y, height)
        raw_x = raw_from_displacement(stored_x, width)
        signed_y, signed_x = stored_y, stored_x
        stored_kind = "pce_parts_negated_signed_shift"
        selection = "each_surface_uses_its_own_argmax"
        representation = "stored_shift_is_signed_displacement_from_pce_parts"
    else:
        raw_y, raw_x = stored_y, stored_x
        signed_y = displacement_from_raw(raw_y, height)
        signed_x = displacement_from_raw(raw_x, width)
        stored_kind = "raw_fft_index"
        if setting == "fixed_H0":
            selection = "fixed_origin_0_0"
        elif setting == "common_HGG":
            selection = "GG_argmax_raw_index_applied_to_every_component"
        elif setting == "common_HBB":
            selection = "BB_argmax_raw_index_applied_to_every_component"
        else:
            selection = setting
        representation = "stored_shift_is_raw_fft_index"
    return {
        **row,
        "pce": row.get("pce", ""),
        "ncc": row.get("ncc", ""),
        "stored_shift_y": stored_y,
        "stored_shift_x": stored_x,
        "stored_shift_kind": stored_kind,
        "raw_fft_index_y": raw_y,
        "raw_fft_index_x": raw_x,
        "signed_displacement_y": signed_y,
        "signed_displacement_x": signed_x,
        "correlation_orientation_convention": ORIENTATION,
        "coordinate_selection_rule": selection,
        "coordinate_representation": representation,
        "pce_unchanged": True,
        "ncc_unchanged": True,
    }
