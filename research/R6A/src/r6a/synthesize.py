"""Decoder-backed neutral luma synthesis. Parameters are compiled into the library."""

from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np

from .common import LIBRARY
from .protocol import (
    AR_COEFF_LAG,
    AR_COEFF_SHIFT,
    CLIP_TO_RESTRICTED_RANGE,
    GRAIN_SCALE_SHIFT,
    NEUTRAL_CHROMA,
    NEUTRAL_LUMA,
    NUM_Y_POINTS,
    OVERLAP_FLAG,
    SCALING_SHIFT,
    Y_POINTS,
)


class ImplementationBlocked(RuntimeError):
    """The registered neutral configuration could not be represented."""


class NeutralParams(ctypes.Structure):
    _fields_ = [
        ("bitdepth", ctypes.c_int32),
        ("neutral_luma", ctypes.c_int32),
        ("neutral_chroma", ctypes.c_int32),
        ("num_y_points", ctypes.c_int32),
        ("y_value0", ctypes.c_int32),
        ("y_scaling0", ctypes.c_int32),
        ("y_value1", ctypes.c_int32),
        ("y_scaling1", ctypes.c_int32),
        ("chroma_scaling_from_luma", ctypes.c_int32),
        ("num_uv_points_u", ctypes.c_int32),
        ("num_uv_points_v", ctypes.c_int32),
        ("scaling_shift", ctypes.c_int32),
        ("ar_coeff_lag", ctypes.c_int32),
        ("ar_coeff_shift", ctypes.c_int32),
        ("grain_scale_shift", ctypes.c_int32),
        ("overlap_flag", ctypes.c_int32),
        ("clip_to_restricted_range", ctypes.c_int32),
        ("color_range_full", ctypes.c_int32),
        ("layout_i420", ctypes.c_int32),
    ]


class NeutralSession:
    def __init__(self, library, carrier: Path):
        self._library = library
        self._session = ctypes.c_void_p()
        result = library.priv12_neutral_open(ctypes.byref(self._session), str(carrier).encode())
        if result != 0 or not self._session:
            message = self._error()
            raise ImplementationBlocked(message or f"neutral carrier open failed with status {result}")
        self.width = int(library.priv12_neutral_width(self._session))
        self.height = int(library.priv12_neutral_height(self._session))
        self.carrier_was_constant = bool(library.priv12_neutral_carrier_was_constant(self._session))

    def _error(self) -> str:
        raw = self._library.priv12_neutral_last_error(self._session)
        return raw.decode() if raw else ""

    def luma_difference(self, seed: int) -> np.ndarray:
        count = self.width * self.height
        buffer = np.empty(count, dtype=np.int16)
        result = self._library.priv12_neutral_luma_difference(
            self._session,
            ctypes.c_uint32(int(seed) & 0xFFFFFFFF),
            buffer.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            ctypes.c_int32(count),
        )
        if result != 0:
            raise ImplementationBlocked(self._error() or f"neutral synthesis failed with status {result}")
        return buffer.reshape(self.height, self.width)

    def close(self) -> None:
        if self._session:
            self._library.priv12_neutral_close(self._session)
            self._session = ctypes.c_void_p()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()


def load_library(path: Path = LIBRARY):
    if not path.is_file():
        raise ImplementationBlocked(f"neutral synthesis library is missing: {path}")
    library = ctypes.CDLL(str(path))
    library.priv12_neutral_dav1d_version.restype = ctypes.c_char_p
    library.priv12_neutral_params.argtypes = [ctypes.POINTER(NeutralParams)]
    library.priv12_neutral_last_error.argtypes = [ctypes.c_void_p]
    library.priv12_neutral_last_error.restype = ctypes.c_char_p
    library.priv12_neutral_open.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p]
    library.priv12_neutral_open.restype = ctypes.c_int
    library.priv12_neutral_close.argtypes = [ctypes.c_void_p]
    library.priv12_neutral_width.argtypes = [ctypes.c_void_p]
    library.priv12_neutral_width.restype = ctypes.c_int
    library.priv12_neutral_height.argtypes = [ctypes.c_void_p]
    library.priv12_neutral_height.restype = ctypes.c_int
    library.priv12_neutral_carrier_was_constant.argtypes = [ctypes.c_void_p]
    library.priv12_neutral_carrier_was_constant.restype = ctypes.c_int
    library.priv12_neutral_luma_difference.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_int16),
        ctypes.c_int32,
    ]
    library.priv12_neutral_luma_difference.restype = ctypes.c_int
    return library


def registered_params(library) -> dict:
    params = NeutralParams()
    library.priv12_neutral_params(ctypes.byref(params))
    observed = {
        "bitdepth": int(params.bitdepth),
        "neutral_luma": int(params.neutral_luma),
        "neutral_chroma": int(params.neutral_chroma),
        "num_y_points": int(params.num_y_points),
        "y_value0": int(params.y_value0),
        "y_scaling0": int(params.y_scaling0),
        "y_value1": int(params.y_value1),
        "y_scaling1": int(params.y_scaling1),
        "scaling_shift": int(params.scaling_shift),
        "ar_coeff_lag": int(params.ar_coeff_lag),
        "ar_coeff_shift": int(params.ar_coeff_shift),
        "grain_scale_shift": int(params.grain_scale_shift),
        "overlap_flag": int(params.overlap_flag),
        "clip_to_restricted_range": int(params.clip_to_restricted_range),
        "chroma_scaling_from_luma": int(params.chroma_scaling_from_luma),
        "num_uv_points_u": int(params.num_uv_points_u),
        "num_uv_points_v": int(params.num_uv_points_v),
    }
    expected = {
        "bitdepth": 8,
        "neutral_luma": NEUTRAL_LUMA,
        "neutral_chroma": NEUTRAL_CHROMA,
        "num_y_points": NUM_Y_POINTS,
        "y_value0": Y_POINTS[0][0],
        "y_scaling0": Y_POINTS[0][1],
        "y_value1": Y_POINTS[1][0],
        "y_scaling1": Y_POINTS[1][1],
        "scaling_shift": SCALING_SHIFT,
        "ar_coeff_lag": AR_COEFF_LAG,
        "ar_coeff_shift": AR_COEFF_SHIFT,
        "grain_scale_shift": GRAIN_SCALE_SHIFT,
        "overlap_flag": OVERLAP_FLAG,
        "clip_to_restricted_range": CLIP_TO_RESTRICTED_RANGE,
        "chroma_scaling_from_luma": 0,
        "num_uv_points_u": 0,
        "num_uv_points_v": 0,
    }
    if observed != expected:
        raise ImplementationBlocked(f"decoder parameter mapping does not match the registration: {observed}")
    version = library.priv12_neutral_dav1d_version()
    return {"dav1d_version": version.decode() if version else "", "effective_parameters": observed}


def open_session(library, carrier: Path) -> NeutralSession:
    return NeutralSession(library, carrier)
