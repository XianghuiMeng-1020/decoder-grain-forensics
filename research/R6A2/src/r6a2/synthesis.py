"""Synthetic templates. Target fingerprints are not inputs."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

from .common import FIXTURES, ROOT, TEMPLATES, ImplementationBlocked, log, sha256_file
from .protocol import (
    CROP_HEIGHT,
    CROP_WIDTH,
    FULL_GEOMETRIES,
    HALF_HEIGHT,
    HALF_WIDTH,
    HEIGHT,
    PHASE_SEEDS,
    WIDTH,
)

AOMENC = "/opt/homebrew/bin/aomenc"
LIBRARY = ROOT / "research" / "R6A" / "build" / "libpriv12neutral_r6a.dylib"
R6A_TEMPLATES = ROOT / "research" / "R6A" / "templates"
PRECROP = TEMPLATES / "precrop"
FULL = TEMPLATES / "full"
SPECTRUM = TEMPLATES / "spectrum"
EMPIRICAL = TEMPLATES / "empirical"


def center_and_normalize(pattern: np.ndarray) -> np.ndarray:
    values = np.asarray(pattern, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ImplementationBlocked("synthetic pattern is not finite")
    centered = values - values.mean()
    norm = float(np.linalg.norm(centered))
    if norm == 0.0 or not np.isfinite(norm):
        raise ImplementationBlocked("synthetic pattern has zero centered norm")
    return centered / norm


def reduce_plane(plane: np.ndarray) -> np.ndarray:
    height, width = plane.shape
    if height % 2 or width % 2:
        raise ImplementationBlocked("area averaging requires even dimensions")
    view = plane.reshape(height // 2, 2, width // 2, 2).astype(np.float64)
    averaged = np.rint(view.mean(axis=(1, 3)))
    return np.clip(averaged, 0, 255).astype(np.uint8)


def area_mean_signed_difference(rendered: np.ndarray, base: np.ndarray) -> np.ndarray:
    """Average the rendered fixture and the neutral base separately, then subtract."""
    if rendered.shape != base.shape:
        raise ImplementationBlocked("rendered and base shapes differ")
    return reduce_plane(rendered).astype(np.float64) - reduce_plane(base).astype(np.float64)


def averaged_signed_difference(rendered: np.ndarray, base: np.ndarray) -> np.ndarray:
    signed = rendered.astype(np.float64) - base.astype(np.float64)
    height, width = signed.shape
    view = signed.reshape(height // 2, 2, width // 2, 2)
    return np.rint(view.mean(axis=(1, 3)))


def assert_half_nonlinearity() -> None:
    rendered = np.array([[2, 2], [2, 0]], dtype=np.uint8)
    base = np.array([[1, 0], [0, 1]], dtype=np.uint8)
    separate = area_mean_signed_difference(rendered, base)
    combined = averaged_signed_difference(rendered, base)
    if separate.shape != (1, 1) or np.array_equal(separate, combined):
        raise ImplementationBlocked("2x2 rounding nonlinearity check did not separate the two procedures")


def phase_randomized(template: np.ndarray, seed: int) -> tuple[np.ndarray, float, float]:
    generator = np.random.Generator(np.random.PCG64(int(seed)))
    noise = generator.standard_normal(size=template.shape)
    spectrum = np.abs(np.fft.fft2(template)) * np.exp(1j * np.angle(np.fft.fft2(noise)))
    reconstructed = np.fft.ifft2(spectrum)
    imaginary = float(np.max(np.abs(reconstructed.imag)))
    spatial = reconstructed.real
    spatial -= spatial.mean()
    norm = float(np.linalg.norm(spatial))
    if norm == 0.0:
        raise ImplementationBlocked(f"phase control seed {seed} has zero norm")
    spatial = spatial / norm
    amplitude_control = np.abs(np.fft.fft2(spatial))
    amplitude_template = np.abs(np.fft.fft2(np.asarray(template, dtype=np.float64)))
    amplitude_control = amplitude_control.copy()
    amplitude_template = amplitude_template.copy()
    amplitude_control[0, 0] = 0.0
    amplitude_template[0, 0] = 0.0
    scale = float(np.max(amplitude_template))
    relative = float(np.max(np.abs(amplitude_control - amplitude_template)) / max(scale, 1e-30))
    return spatial, imaginary, relative


def assert_phase_construction() -> None:
    template = center_and_normalize(np.arange(64, dtype=np.float64).reshape(8, 8))
    control, imaginary, relative = phase_randomized(template, PHASE_SEEDS[0])
    if control.shape != template.shape or imaginary > 1e-8 or relative > 1e-5:
        raise ImplementationBlocked(f"phase-control construction failed: imag {imaginary} relative {relative}")
    if float(np.max(np.abs(control - template))) < 1e-6:
        raise ImplementationBlocked("phase control reproduced the template")


def copy_precrop_templates() -> list[dict]:
    PRECROP.mkdir(parents=True, exist_ok=True)
    rows = []
    for source in sorted(R6A_TEMPLATES.glob("U_*.npy")):
        destination = PRECROP / source.name
        shutil.copy2(source, destination)
        array = np.load(destination)
        rows.append(
            {
                "template_id": source.stem,
                "geometry": "640x384",
                "support": "precrop",
                "schedule_offset": 0 if "primary" in source.stem else int(source.stem.split("_")[2]),
                "sessions": 2 if source.stem.endswith("_s2") else 1,
                "role": "primary" if "primary" in source.stem else "wrong",
                "relative_path": str(destination.relative_to(ROOT)),
                "sha256": sha256_file(destination),
                "source_sha256": sha256_file(source),
                "shape": f"{array.shape[0]}x{array.shape[1]}",
                "l2_norm": float(np.linalg.norm(array)),
                "spatial_mean": float(array.mean()),
                "alias_of": "",
                "copied_from_r6a": True,
            }
        )
        if rows[-1]["sha256"] != rows[-1]["source_sha256"]:
            raise ImplementationBlocked(f"copied template hash changed for {source.name}")
    if len(rows) != 32:
        raise ImplementationBlocked(f"expected 32 R6A templates, copied {len(rows)}")
    return rows


def write_constant_carrier(width: int, height: int) -> dict:
    if not Path(AOMENC).is_file():
        raise ImplementationBlocked(f"aomenc is missing: {AOMENC}")
    FIXTURES.mkdir(parents=True, exist_ok=True)
    stem = f"neutral_{width}x{height}"
    yuv = FIXTURES / f"{stem}.yuv"
    ivf = FIXTURES / f"{stem}.ivf"
    frame = bytes([128]) * (width * height + 2 * (width // 2) * (height // 2))
    yuv.write_bytes(frame)
    command = [
        AOMENC,
        "--lossless=1",
        "--passes=1",
        "--ivf",
        f"--width={width}",
        f"--height={height}",
        "--fps=15/1",
        "--limit=1",
        "-o",
        str(ivf),
        str(yuv),
    ]
    environment = os.environ.copy()
    environment["PATH"] = "/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin:" + environment.get("PATH", "")
    completed = subprocess.run(command, check=False, text=True, capture_output=True, env=environment)
    if completed.returncode != 0:
        raise ImplementationBlocked(completed.stderr.strip() or f"carrier encode failed for {stem}")
    return {"width": width, "height": height, "ivf": ivf, "command": command, "ivf_sha256": sha256_file(ivf)}


def _crops(width: int, height: int) -> list[dict]:
    x = ((width - CROP_WIDTH) // 2) // 2 * 2
    y = ((height - CROP_HEIGHT) // 2) // 2 * 2
    return [
        {"support": "full_center", "x": x, "y": y, "mode": "crop", "height": CROP_HEIGHT, "width": CROP_WIDTH},
        {"support": "full_common_origin", "x": 128, "y": 128, "mode": "crop", "height": CROP_HEIGHT, "width": CROP_WIDTH},
        {"support": "full_center_half", "x": x, "y": y, "mode": "half", "height": HALF_HEIGHT, "width": HALF_WIDTH},
    ]


def _window(diff: np.ndarray, crop: dict) -> np.ndarray:
    view = diff[crop["y"] : crop["y"] + CROP_HEIGHT, crop["x"] : crop["x"] + CROP_WIDTH]
    if crop["mode"] == "crop":
        return view.astype(np.float64)
    rendered = view.astype(np.int32) + 128
    if int(rendered.min()) < 0 or int(rendered.max()) > 255:
        raise ImplementationBlocked("reconstructed neutral luma left the 8-bit range")
    base = np.full(view.shape, 128, dtype=np.uint8)
    reduced = area_mean_signed_difference(rendered.astype(np.uint8), base)
    if reduced.shape != (HALF_HEIGHT, HALF_WIDTH):
        raise ImplementationBlocked(f"half template shape {reduced.shape} is not {(HALF_HEIGHT, HALF_WIDTH)}")
    return reduced


def generate_full_resolution(blocks: list[dict]) -> tuple[list[dict], list[dict]]:
    from r6a.synthesize import load_library, open_session, registered_params

    library = load_library(LIBRARY)
    params = registered_params(library)
    if not params["dav1d_version"]:
        raise ImplementationBlocked("dav1d version was not reported")
    log(f"dav1d {params['dav1d_version']}")
    template_rows = []
    raw_rows = []
    FULL.mkdir(parents=True, exist_ok=True)
    for width, height in FULL_GEOMETRIES:
        carrier = write_constant_carrier(width, height)
        crops = _crops(width, height)
        geometry = f"{width}x{height}"
        accum = {
            (block["offset"], crop["support"]): np.zeros((crop["height"], crop["width"]), dtype=np.float64)
            for block in blocks
            for crop in crops
        }
        representative = None
        with open_session(library, carrier["ivf"]) as session:
            if session.width != width or session.height != height or not session.carrier_was_constant:
                raise ImplementationBlocked(
                    f"carrier {geometry} decoded as {session.width}x{session.height}, constant {session.carrier_was_constant}"
                )
            for block in blocks:
                for seed in block["seeds"]:
                    diff = session.luma_difference(int(seed))
                    if diff.shape != (height, width):
                        raise ImplementationBlocked(f"synthetic frame shape {diff.shape} is not {(height, width)}")
                    if representative is None and block["offset"] == 0 and int(seed) == int(block["seeds"][0]):
                        representative = diff.copy()
                    for crop in crops:
                        accum[(block["offset"], crop["support"])] += center_and_normalize(_window(diff, crop))
                log(f"synthesized {geometry} offset {block['offset']}")
        if representative is None:
            raise ImplementationBlocked(f"no representative frame for {geometry}")
        raw_path = FIXTURES / f"raw_seed7391_{geometry}.npy"
        np.save(raw_path, representative)
        raw_rows.append(
            {
                "geometry": geometry,
                "seed": int(blocks[0]["seeds"][0]),
                "relative_path": str(raw_path.relative_to(ROOT)),
                "sha256": sha256_file(raw_path),
                "shape": f"{representative.shape[0]}x{representative.shape[1]}",
                "ivf_sha256": carrier["ivf_sha256"],
                "command": " ".join(carrier["command"]),
            }
        )
        for block in blocks:
            for crop in crops:
                average = accum[(block["offset"], crop["support"])] / float(len(block["seeds"]))
                template = center_and_normalize(average)
                stem = f"U_{geometry}_{crop['support']}_{block['template_id']}_s1"
                path = FULL / f"{stem}.npy"
                np.save(path, template)
                template_rows.append(
                    {
                        "template_id": stem,
                        "geometry": geometry,
                        "support": crop["support"],
                        "schedule_offset": int(block["offset"]),
                        "sessions": 1,
                        "role": block["role"],
                        "relative_path": str(path.relative_to(ROOT)),
                        "sha256": sha256_file(path),
                        "source_sha256": "",
                        "shape": f"{template.shape[0]}x{template.shape[1]}",
                        "l2_norm": float(np.linalg.norm(template)),
                        "spatial_mean": float(template.mean()),
                        "alias_of": "",
                        "copied_from_r6a": False,
                        "crop_x": crop["x"],
                        "crop_y": crop["y"],
                    }
                )
        for crop in crops:
            if crop["support"] != "full_center":
                continue
            source = next(
                row
                for row in template_rows
                if row["geometry"] == geometry and row["support"] == "full_center" and row["role"] == "primary"
            )
            template_rows.append(
                {
                    **source,
                    "template_id": f"U_{geometry}_delivery_center_primary_s1",
                    "support": "delivery_center",
                    "alias_of": source["template_id"],
                    "copied_from_r6a": False,
                }
            )
    return template_rows, raw_rows


def spectrum_controls(template_rows: list[dict]) -> list[dict]:
    SPECTRUM.mkdir(parents=True, exist_ok=True)
    rows = []
    primaries = [row for row in template_rows if row["role"] == "primary" and row["support"] != "delivery_center"]
    for parent in primaries:
        template = np.load(ROOT / parent["relative_path"])
        for seed in PHASE_SEEDS:
            control, imaginary, relative = phase_randomized(template, seed)
            if imaginary > 1e-8 or relative > 1e-5:
                raise ImplementationBlocked(
                    f"spectrum control {parent['template_id']} seed {seed} failed imag {imaginary} relative {relative}"
                )
            path = SPECTRUM / f"{parent['template_id']}_phase_{seed}.npy"
            np.save(path, control)
            rows.append(
                {
                    "parent_template_id": parent["template_id"],
                    "geometry": parent["geometry"],
                    "support": parent["support"],
                    "sessions": parent["sessions"],
                    "seed": seed,
                    "generator": "numpy.random.Generator(numpy.random.PCG64(seed))",
                    "numpy_version": np.__version__,
                    "relative_path": str(path.relative_to(ROOT)),
                    "sha256": sha256_file(path),
                    "l2_norm": float(np.linalg.norm(control)),
                    "spatial_mean": float(control.mean()),
                    "imaginary_max": imaginary,
                    "non_dc_amplitude_max_relative": relative,
                    "max_abs_difference_from_parent": float(np.max(np.abs(control - template))),
                }
            )
        log(f"spectrum controls {parent['template_id']}")
    return rows


def empirical_baseline() -> dict:
    """Six previously observed M02 counterfactuals. Evaluation devices are not read."""
    EMPIRICAL.mkdir(parents=True, exist_ok=True)
    stems = (
        ("M02_A", "ref192"),
        ("M02_B", "ref192"),
        ("M02_A_P1", "probe96"),
        ("M02_A_P2", "probe96"),
        ("M02_B_P1", "probe96"),
        ("M02_B_P2", "probe96"),
    )
    directions = []
    sources = []
    for stem, suffix in stems:
        grain = ROOT / "research" / "R3A" / "fingerprints" / "primary" / f"{stem}_G_{suffix}.npy"
        base = ROOT / "research" / "R3A" / "fingerprints" / "primary" / f"{stem}_B_{suffix}.npy"
        for path in (grain, base):
            if "M03" in path.name or "M05" in path.name or "M07" in path.name or "FV_" in path.name:
                raise ImplementationBlocked("empirical baseline attempted to read a non-development fingerprint")
        difference = np.load(grain).astype(np.float64) - np.load(base).astype(np.float64)
        directions.append(center_and_normalize(difference))
        sources.append(str(grain.relative_to(ROOT)))
        sources.append(str(base.relative_to(ROOT)))
    template = center_and_normalize(np.mean(np.stack(directions, axis=0), axis=0))
    if template.shape != (HEIGHT, WIDTH):
        raise ImplementationBlocked(f"empirical baseline shape {template.shape} is not the pre-crop shape")
    path = EMPIRICAL / "U_m02_precrop.npy"
    np.save(path, template)
    return {
        "template_id": "U_m02_precrop",
        "geometry": "640x384",
        "support": "precrop",
        "sources": sources,
        "relative_path": str(path.relative_to(ROOT)),
        "sha256": sha256_file(path),
        "l2_norm": float(np.linalg.norm(template)),
        "spatial_mean": float(template.mean()),
        "uses_evaluation_devices": False,
        "resized": False,
    }


def load_schedule_blocks() -> list[dict]:
    from r6a.schedule import schedule_blocks
    from r6a.schedule import load_historical_recurrence

    recurrence = load_historical_recurrence().recurrence
    return schedule_blocks(recurrence)
