"""ctypes binding for the private dav1d film-grain research wrapper."""

from __future__ import annotations

import ctypes
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
LIB_PATH = ROOT / "research" / "R1A" / "build" / "libpriv12grain.dylib"
DIRECT = 0
PRIVATE = 1


class GrainInfo(ctypes.Structure):
    _fields_ = [
        ("width", ctypes.c_int32),
        ("height", ctypes.c_int32),
        ("bpc", ctypes.c_int32),
        ("layout", ctypes.c_int32),
        ("film_grain_present", ctypes.c_int32),
        ("film_grain_update", ctypes.c_int32),
        ("seed", ctypes.c_uint32),
        ("num_y_points", ctypes.c_int32),
        ("y_points", (ctypes.c_uint8 * 2) * 14),
        ("chroma_scaling_from_luma", ctypes.c_int32),
        ("num_uv_points", ctypes.c_int32 * 2),
        ("uv_points", ((ctypes.c_uint8 * 2) * 10) * 2),
        ("scaling_shift", ctypes.c_int32),
        ("ar_coeff_lag", ctypes.c_int32),
        ("ar_coeffs_y", ctypes.c_int8 * 24),
        ("ar_coeffs_uv", (ctypes.c_int8 * 25) * 2),
        ("ar_coeff_shift", ctypes.c_uint64),
        ("grain_scale_shift", ctypes.c_int32),
        ("uv_mult", ctypes.c_int32 * 2),
        ("uv_luma_mult", ctypes.c_int32 * 2),
        ("uv_offset", ctypes.c_int32 * 2),
        ("overlap_flag", ctypes.c_int32),
        ("clip_to_restricted_range", ctypes.c_int32),
        ("show_existing_frame", ctypes.c_int32),
        ("existing_frame_idx", ctypes.c_int32),
        ("frame_id", ctypes.c_uint32),
        ("frame_offset", ctypes.c_int32),
        ("show_frame", ctypes.c_int32),
        ("showable_frame", ctypes.c_int32),
        ("frame_type", ctypes.c_int32),
        ("profile", ctypes.c_int32),
        ("seq_layout", ctypes.c_int32),
        ("pri", ctypes.c_int32),
        ("trc", ctypes.c_int32),
        ("mtrx", ctypes.c_int32),
        ("chr", ctypes.c_int32),
        ("hbd", ctypes.c_int32),
        ("color_range", ctypes.c_int32),
        ("monochrome", ctypes.c_int32),
        ("ss_hor", ctypes.c_int32),
        ("ss_ver", ctypes.c_int32),
        ("seq_film_grain_present", ctypes.c_int32),
        ("color_description_present", ctypes.c_int32),
        ("timestamp", ctypes.c_int64),
        ("duration", ctypes.c_int64),
        ("packet_offset", ctypes.c_int64),
        ("packet_size", ctypes.c_uint64),
        ("apply_grain_setting", ctypes.c_int32),
        ("n_threads", ctypes.c_int32),
    ]


def load_library(path: Path = LIB_PATH) -> ctypes.CDLL:
    library = ctypes.CDLL(str(path))
    library.priv12_info_size.restype = ctypes.c_size_t
    library.priv12_seed_offset.restype = ctypes.c_size_t
    library.priv12_dav1d_version.restype = ctypes.c_char_p
    library.priv12_open.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
    library.priv12_open.restype = ctypes.c_void_p
    library.priv12_close.argtypes = [ctypes.c_void_p]
    library.priv12_frame_count.argtypes = [ctypes.c_void_p]
    library.priv12_frame_count.restype = ctypes.c_int
    library.priv12_frame_bytes.argtypes = [ctypes.c_void_p]
    library.priv12_frame_bytes.restype = ctypes.c_int
    library.priv12_last_error.argtypes = [ctypes.c_void_p]
    library.priv12_last_error.restype = ctypes.c_char_p
    library.priv12_copy_base.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t,
        ctypes.POINTER(GrainInfo),
    ]
    library.priv12_copy_base.restype = ctypes.c_int
    library.priv12_synthesize.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t, ctypes.POINTER(GrainInfo),
    ]
    library.priv12_synthesize.restype = ctypes.c_int
    if library.priv12_info_size() != ctypes.sizeof(GrainInfo):
        raise RuntimeError(f"GrainInfo size {ctypes.sizeof(GrainInfo)} != {library.priv12_info_size()}")
    if library.priv12_seed_offset() != GrainInfo.seed.offset:
        raise RuntimeError("GrainInfo.seed offset does not match the C wrapper")
    return library


def remux_ivf(bitstream: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    completed = subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(bitstream),
         "-c:v", "copy", "-f", "ivf", str(destination)],
        capture_output=True, text=True, check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr[-1000:])


def _points(array, count: int) -> list[list[int]]:
    return [[int(array[index][0]), int(array[index][1])] for index in range(count)]


def canonical_nonseed(info: GrainInfo) -> str:
    """Serialize resolved non-seed parameters. Unused coefficient slots are omitted."""
    lag = int(info.ar_coeff_lag)
    y_positions = 2 * lag * (lag + 1)
    y_coeffs = [int(info.ar_coeffs_y[index]) for index in range(y_positions)] if info.num_y_points else []
    uv_coeffs = []
    for plane in range(2):
        if info.num_uv_points[plane] or info.chroma_scaling_from_luma:
            count = y_positions + (1 if info.num_y_points else 0)
            uv_coeffs.append([int(info.ar_coeffs_uv[plane][index]) for index in range(count)])
        else:
            uv_coeffs.append([])
    payload = {
        "picture": {
            "width": int(info.width), "height": int(info.height),
            "bpc": int(info.bpc), "layout": int(info.layout),
        },
        "sequence": {
            "profile": int(info.profile), "layout": int(info.seq_layout),
            "primaries": int(info.pri), "transfer": int(info.trc), "matrix": int(info.mtrx),
            "chroma_position": int(info.chr), "hbd": int(info.hbd),
            "color_range": int(info.color_range), "monochrome": int(info.monochrome),
            "ss_hor": int(info.ss_hor), "ss_ver": int(info.ss_ver),
            "film_grain_present": int(info.seq_film_grain_present),
            "color_description_present": int(info.color_description_present),
        },
        "frame": {
            "frame_type": int(info.frame_type), "frame_offset": int(info.frame_offset),
            "show_existing_frame": int(info.show_existing_frame),
            "existing_frame_idx": int(info.existing_frame_idx),
            "frame_id": int(info.frame_id), "show_frame": int(info.show_frame),
            "showable_frame": int(info.showable_frame),
        },
        "film_grain": {
            "present": int(info.film_grain_present), "update": int(info.film_grain_update),
            "num_y_points": int(info.num_y_points),
            "y_points": _points(info.y_points, int(info.num_y_points)),
            "chroma_scaling_from_luma": int(info.chroma_scaling_from_luma),
            "num_uv_points": [int(info.num_uv_points[0]), int(info.num_uv_points[1])],
            "uv_points": [
                _points(info.uv_points[0], int(info.num_uv_points[0])),
                _points(info.uv_points[1], int(info.num_uv_points[1])),
            ],
            "scaling_shift": int(info.scaling_shift),
            "ar_coeff_lag": lag,
            "ar_coeffs_y": y_coeffs,
            "ar_coeffs_uv": uv_coeffs,
            "ar_coeff_shift": int(info.ar_coeff_shift),
            "grain_scale_shift": int(info.grain_scale_shift),
            "uv_mult": [int(info.uv_mult[0]), int(info.uv_mult[1])],
            "uv_luma_mult": [int(info.uv_luma_mult[0]), int(info.uv_luma_mult[1])],
            "uv_offset": [int(info.uv_offset[0]), int(info.uv_offset[1])],
            "overlap_flag": int(info.overlap_flag),
            "clip_to_restricted_range": int(info.clip_to_restricted_range),
        },
        "decoder": {
            "apply_grain_setting": int(info.apply_grain_setting),
            "n_threads": int(info.n_threads),
        },
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


class GrainSession:
    def __init__(self, ivf_path: Path, library: ctypes.CDLL | None = None):
        self.library = library or load_library()
        self.ivf_path = Path(ivf_path)
        error = ctypes.create_string_buffer(512)
        self.session = self.library.priv12_open(str(self.ivf_path).encode(), error, len(error))
        if not self.session:
            raise RuntimeError(error.value.decode())
        self.frame_count = int(self.library.priv12_frame_count(self.session))
        self.frame_bytes = int(self.library.priv12_frame_bytes(self.session))
        self.version = self.library.priv12_dav1d_version().decode()

    def close(self) -> None:
        if self.session:
            self.library.priv12_close(self.session)
            self.session = None

    def __enter__(self) -> "GrainSession":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()

    def _buffer(self) -> ctypes.Array:
        return (ctypes.c_uint8 * self.frame_bytes)()

    def _check(self, result: int) -> None:
        if result != 0:
            message = self.library.priv12_last_error(self.session)
            raise RuntimeError(message.decode() if message else f"wrapper status {result}")

    def base(self, index: int) -> tuple[bytes, GrainInfo]:
        info = GrainInfo()
        buffer = self._buffer()
        self._check(self.library.priv12_copy_base(
            self.session, index, buffer, self.frame_bytes, ctypes.byref(info)))
        return bytes(buffer), info

    def synthesize(self, index: int, path: int, use_seed: int, seed: int) -> tuple[bytes, GrainInfo]:
        info = GrainInfo()
        buffer = self._buffer()
        self._check(self.library.priv12_synthesize(
            self.session, index, path, use_seed, seed, buffer, self.frame_bytes, ctypes.byref(info)))
        return bytes(buffer), info
