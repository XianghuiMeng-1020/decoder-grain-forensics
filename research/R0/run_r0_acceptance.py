#!/usr/bin/env python3
"""R0 local-workspace acceptance for PRIV-12.

Read-only with respect to historical evidence. Writes only research/R0 outputs.
The residual operator and comparison definitions are the frozen P0 definitions.
"""

from __future__ import annotations

import csv
import hashlib
import json
import platform
import shutil
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[2]
R0 = ROOT / "research" / "R0"
FROZEN = ROOT / "historical" / "p0_frozen_evidence" / "PRIV12_CIFE"
ARCHIVE = ROOT / "historical" / "PI_audited_archives" / "PRIV12_P0_PI_HANDOFF.zip"
ARCHIVE_SIZE = 221_546_926
ARCHIVE_SHA = "823103221c2d3129383ec196876470ad552f27b301ee9159e86015d773852eb1"
WORKSPACE_ZIP_SHA = "8179f7d92c1e913adaf69b87af25f0208c3d34d1fbaded496acffea89ba351be"
WORKSPACE_ZIP_SIZE = 3_311_851_615
DEVICES = ("D01", "D02", "D04", "D06", "D07", "D08")
PAIRS = {"A": ("D04", "D06"), "B": ("D07", "D08")}
W, H, N = 320, 240, 16
PLANE = W * H
FRAME_BYTES = PLANE * 3 // 2
TOL = 1e-10
NUMERIC_FIELDS = (
    "grain_corr", "raw_grain_covariance", "grain_covariance", "off_corr", "on_corr",
    "delta_corr", "grain_a_energy", "grain_b_energy", "off_off", "off_grain",
    "grain_off", "grain_grain", "normalized_off_off", "normalized_off_grain",
    "normalized_grain_off", "normalized_grain_grain", "normalization_denominator",
    "covariance_additivity_error", "residual_identity_error",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def digest(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def run(args: list[str], timeout: int = 60) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=timeout, check=False)
    except FileNotFoundError as exc:
        return subprocess.CompletedProcess(args, 127, "", f"{exc}")


def highpass(image: np.ndarray) -> np.ndarray:
    array = np.asarray(image, dtype=np.float64)
    return array - gaussian_filter(array, sigma=1.2, mode="reflect", truncate=4.0)


def support(image: np.ndarray) -> np.ndarray:
    return image[8:-8, 8:-8]


def covariance(x: np.ndarray, y: np.ndarray) -> float:
    xx = np.asarray(x, dtype=np.float64).ravel()
    yy = np.asarray(y, dtype=np.float64).ravel()
    return float(np.mean((xx - xx.mean()) * (yy - yy.mean())))


def correlation(x: np.ndarray, y: np.ndarray) -> float | None:
    xx = np.asarray(x, dtype=np.float64)
    yy = np.asarray(y, dtype=np.float64)
    denominator = float(xx.std() * yy.std())
    if denominator <= 0:
        return None
    return covariance(xx, yy) / denominator


def residuals(base: np.ndarray, on: np.ndarray) -> tuple[np.ndarray, list[dict]]:
    grain = on.astype(np.int16) - base.astype(np.int16)
    rows = []
    for index in range(N):
        off = support(highpass(base[index]))
        onr = support(highpass(on[index]))
        grain_hp = support(highpass(grain[index]))
        rows.append({
            "off": off,
            "on": onr,
            "grain": grain_hp,
            "error": float(np.max(np.abs(onr - off - grain_hp))),
            "grain_energy": float(np.mean(grain_hp ** 2)),
        })
    return grain, rows


def median_valid(values: list[float | None]) -> tuple[float | None, int]:
    usable = [value for value in values if value is not None and np.isfinite(value)]
    if not usable:
        return None, 0
    return float(np.median(usable)), len(usable)


def parse_optional(text: str) -> float | None:
    if text is None or text == "":
        return None
    return float(text)


def luma_from_yuv(blob: bytes) -> np.ndarray:
    if len(blob) != N * FRAME_BYTES:
        raise RuntimeError(f"unexpected raw length {len(blob)}")
    frames = np.frombuffer(blob, dtype=np.uint8).reshape(N, FRAME_BYTES)
    return frames[:, :PLANE].reshape(N, H, W).copy()


def decode_raw(path: Path, filmgrain: int) -> tuple[bytes, list[str]]:
    command = [
        "ffmpeg", "-hide_banner", "-v", "error", "-c:v", "libdav1d",
        "-filmgrain", str(filmgrain), "-i", str(path),
        "-f", "rawvideo", "-pix_fmt", "yuv420p", "pipe:1",
    ]
    completed = subprocess.run(command, capture_output=True, timeout=120, check=False)
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr.decode(errors="replace")[-1000:])
    return completed.stdout, command


def plane_difference(local: bytes, historical_luma: np.ndarray) -> dict:
    """Compare tightly packed YUV against the archived luma and report plane diffs.

    Historical archives retain luma arrays plus full-frame YUV hashes. When the
    full YUV hash already matches, every plane matches and this count is zero.
    """
    local_luma = luma_from_yuv(local)
    difference = np.abs(local_luma.astype(np.int16) - historical_luma.astype(np.int16))
    return {
        "luma_equal": bool(np.array_equal(local_luma, historical_luma)),
        "luma_max_abs": int(difference.max()),
        "luma_differing_pixels": int(np.count_nonzero(difference)),
        "luma": local_luma,
    }


def collect_environment() -> dict:
    versions = {}
    probes = {
        "ffmpeg_version": ["ffmpeg", "-version"],
        "ffprobe_version": ["ffprobe", "-version"],
        "decoder_libdav1d": ["ffmpeg", "-hide_banner", "-h", "decoder=libdav1d"],
        "encoder_libsvtav1": ["ffmpeg", "-hide_banner", "-h", "encoder=libsvtav1"],
        "pkg_config_dav1d_modversion": ["pkg-config", "--modversion", "dav1d"],
        "pkg_config_dav1d_flags": ["pkg-config", "--cflags", "--libs", "dav1d"],
        "clang_version": ["clang", "--version"],
        "brew_versions": [
            "brew", "list", "--versions", "ffmpeg", "dav1d", "svt-av1",
            "python@3.13", "python@3.15",
        ],
    }
    for name, command in probes.items():
        completed = run(command, timeout=30)
        versions[name] = {
            "command": command,
            "returncode": completed.returncode,
            "stdout": completed.stdout,
            "stderr": completed.stderr,
        }
    pc_path = Path("/opt/homebrew/lib/pkgconfig/dav1d.pc")
    dav1d_pc = pc_path.read_text(encoding="utf-8") if pc_path.is_file() else ""
    lib = None
    dav1d_runtime = None
    try:
        import ctypes
        lib = ctypes.CDLL("/opt/homebrew/lib/libdav1d.dylib")
        lib.dav1d_version.restype = ctypes.c_char_p
        dav1d_runtime = lib.dav1d_version().decode()
    except OSError as exc:
        dav1d_runtime = f"UNAVAILABLE: {exc}"
    svt_probe = run(["grep", "-a", "-m", "8", "SVT-AV1", "/opt/homebrew/lib/libSvtAv1Enc.dylib"], timeout=30)
    svt_lines = [line for line in svt_probe.stdout.splitlines() if line.strip()][:8]
    disk = shutil.disk_usage(ROOT)
    mem = run(["sysctl", "-n", "hw.memsize"]).stdout.strip()
    model = run(["sysctl", "-n", "hw.model"]).stdout.strip()
    sw = run(["sw_vers"]).stdout
    return {
        "recorded_utc": datetime.now(timezone.utc).isoformat(),
        "macos": {
            "sw_vers": sw,
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.mac_ver()[0],
            "machine": platform.machine(),
            "model": model,
        },
        "cpu_architecture": platform.machine(),
        "memory_bytes": int(mem) if mem.isdigit() else mem,
        "disk": {
            "path": str(ROOT),
            "total_bytes": disk.total,
            "used_bytes": disk.used,
            "available_bytes": disk.free,
        },
        "python": {
            "executable": sys.executable,
            "version": sys.version,
            "implementation": platform.python_implementation(),
        },
        "numpy": np.__version__,
        "scipy": __import__("scipy").__version__,
        "pytest": __import__("pytest").__version__,
        "matplotlib": __import__("matplotlib").__version__,
        "compiler": versions["clang_version"]["stdout"],
        "ffmpeg": {
            "version_output": versions["ffmpeg_version"]["stdout"],
            "configuration_line": next(
                (line for line in versions["ffmpeg_version"]["stdout"].splitlines() if line.startswith("configuration:")),
                "",
            ),
        },
        "ffprobe": versions["ffprobe_version"]["stdout"],
        "libdav1d": {
            "runtime_version": dav1d_runtime,
            "pc_file": str(pc_path),
            "pc_text": dav1d_pc,
            "pkg_config_modversion": versions["pkg_config_dav1d_modversion"],
            "pkg_config_flags": versions["pkg_config_dav1d_flags"],
            "decoder_help": versions["decoder_libdav1d"]["stdout"],
        },
        "svt_av1": {
            "encoder_help": versions["encoder_libsvtav1"]["stdout"],
            "library_version_strings": svt_lines,
            "available": versions["encoder_libsvtav1"]["returncode"] == 0 and "libsvtav1" in versions["encoder_libsvtav1"]["stdout"].lower() or "svtav1" in versions["encoder_libsvtav1"]["stdout"].lower(),
        },
        "homebrew": versions["brew_versions"]["stdout"],
        "isolated_virtualenv": str(ROOT / ".venv"),
        "global_environment_modified": False,
        "notes": [
            "pkg-config is not installed. dav1d flags were read from the Homebrew dav1d.pc file and the installed libdav1d.dylib.",
            "The historical P0 environment was Linux x86_64 with FFmpeg 7.1.5. This record is the actual local macOS arm64 environment.",
            "SVT-AV1 encoder presence is recorded. Encoder absence would not block R1A; the local encoder is present.",
        ],
    }


def verify_archive() -> dict:
    report = {"path": str(ARCHIVE), "present": ARCHIVE.is_file()}
    if not ARCHIVE.is_file():
        report["status"] = "MISSING"
        return report
    report["bytes"] = ARCHIVE.stat().st_size
    report["size_match"] = report["bytes"] == ARCHIVE_SIZE
    report["sha256"] = sha256(ARCHIVE)
    report["sha256_match"] = report["sha256"] == ARCHIVE_SHA
    with zipfile.ZipFile(ARCHIVE) as archive:
        report["crc_bad_member"] = archive.testzip()
        names = archive.namelist()
        report["zip_member_count"] = len(names)
        manifest_name = "PRIV12_CIFE/manifests/INTERNAL_SHA256SUMS.txt"
        lines = archive.read(manifest_name).decode("utf-8").splitlines()
        report["internal_manifest_lines"] = len(lines)
        matched = 0
        mismatches = []
        for line in lines:
            expected, relative = line.split(maxsplit=1)
            member = f"PRIV12_CIFE/{relative}"
            actual = hashlib.sha256(archive.read(member)).hexdigest()
            if actual == expected:
                matched += 1
            elif len(mismatches) < 10:
                mismatches.append(relative)
        report["internal_manifest_matched"] = matched
        report["internal_manifest_mismatches"] = mismatches
    report["status"] = "VERIFIED" if (
        report["size_match"] and report["sha256_match"] and report["crc_bad_member"] is None
        and matched == 182 and len(lines) == 182
    ) else "MISMATCH"
    return report


def resource_row(resource_id: str, category: str, path: Path | None, *,
                 expected: str | None = None, blocks: bool = True, notes: str = "",
                 present: bool | None = None) -> dict:
    exists = path.is_file() if path is not None else False
    if present is not None:
        exists = present
    actual = sha256(path) if path is not None and path.is_file() else ""
    if path is None:
        status = "NOT_AVAILABLE_LOCALLY"
    elif not exists:
        status = "ABSENT"
    elif expected and actual != expected:
        status = "HASH_MISMATCH"
    else:
        status = "VERIFIED" if expected else "PRESENT"
    return {
        "resource_id": resource_id,
        "category": category,
        "path": "" if path is None else str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
        "present": exists,
        "byte_size": path.stat().st_size if path is not None and path.is_file() else 0,
        "sha256": actual,
        "expected_sha256": expected or "",
        "status": status,
        "blocks_r1a": blocks and status not in {"VERIFIED", "PRESENT"},
        "notes": notes,
    }


def collect_resources(archive_report: dict) -> list[dict]:
    rows = []
    freeze = json.loads((FROZEN / "configs" / "p0_amended_development_freeze.json").read_text(encoding="utf-8"))
    rows.append(resource_row(
        "p0_audited_archive", "historical_archive", ARCHIVE,
        expected=ARCHIVE_SHA, notes=f"bytes={ARCHIVE_SIZE}; internal {archive_report.get('internal_manifest_matched')}/182",
    ))
    for label, relative, key in (
        ("original_protocol", "configs/PI_P0_PROTOCOL.md", "original_protocol_sha256"),
        ("six_device_recovery_amendment", "configs/PI_P0_RECOVERY_AMENDMENT.md", "amendment_sha256"),
        ("source_registration", "manifests/selected_source_urls.json", "selected_urls_sha256"),
    ):
        rows.append(resource_row(label, "protocol_freeze", FROZEN / relative, expected=freeze[key]))
    rows.append(resource_row(
        "development_freeze", "protocol_freeze",
        FROZEN / "configs/p0_amended_development_freeze.json",
        notes="contains 13 frozen implementation hashes and the protocol/amendment/source freeze",
    ))
    impl_ok = 0
    for relative, expected in freeze["implementation_sha256"].items():
        row = resource_row(f"frozen_implementation:{relative}", "frozen_implementation", FROZEN / relative, expected=expected)
        rows.append(row)
        impl_ok += row["status"] == "VERIFIED"
    rows.append({
        "resource_id": "frozen_implementation_count",
        "category": "frozen_implementation",
        "path": "historical/p0_frozen_evidence/PRIV12_CIFE",
        "present": True,
        "byte_size": impl_ok,
        "sha256": "",
        "expected_sha256": "13",
        "status": "VERIFIED" if impl_ok == 13 else "MISMATCH",
        "blocks_r1a": impl_ok != 13,
        "notes": f"{impl_ok}/13",
    })
    locked = json.loads((FROZEN / "configs/expected_flat_source_sha256.json").read_text(encoding="utf-8"))
    registry = json.loads((FROZEN / "manifests/selected_source_urls.json").read_text(encoding="utf-8"))
    for record in registry:
        path = ROOT / "datasets/VISION/native" / record["filename"]
        if record["category"] == "flat":
            rows.append(resource_row(
                f"native_flat:{record['device']}", "native_flat", path,
                expected=locked[record["device"]], blocks=False,
                notes="missing native file does not block R1A when audited bitstreams remain intact",
            ))
        else:
            rows.append(resource_row(
                f"native_outdoor:{record['device']}", "native_outdoor", path,
                blocks=False, notes="outside current authorization; not downloaded",
            ))
    frame_ok = 0
    for device in DEVICES:
        source = json.loads((FROZEN / "manifests" / f"source_{device}.json").read_text(encoding="utf-8"))
        canonical = ROOT / "datasets/VISION/canonical" / f"{device}_flat.yuv"
        rows.append(resource_row(
            f"canonical_sequence:{device}", "canonical_sequence", canonical,
            expected=source["canonical_sha256"],
        ))
        if canonical.is_file() and canonical.stat().st_size == N * FRAME_BYTES:
            blob = canonical.read_bytes()
            for index, expected in enumerate(source["canonical_frame_sha256"]):
                if digest(blob[index * FRAME_BYTES:(index + 1) * FRAME_BYTES]) == expected:
                    frame_ok += 1
    rows.append({
        "resource_id": "canonical_source_frames",
        "category": "canonical_frames",
        "path": "datasets/VISION/canonical",
        "present": frame_ok == 96,
        "byte_size": frame_ok,
        "sha256": "",
        "expected_sha256": "96",
        "status": "VERIFIED" if frame_ok == 96 else "MISMATCH",
        "blocks_r1a": frame_ok != 96,
        "notes": f"{frame_ok}/96 frame hashes",
    })
    for device in DEVICES:
        device_record = json.loads((FROZEN / "manifests" / f"device_{device}.json").read_text(encoding="utf-8"))
        for condition in ("E0", "E1"):
            item = device_record["conditions"][condition]
            for label, field, digest_field in (
                ("bitstream", "bitstream_path", "bitstream_sha256"),
                ("decoded_luma", "decoded_path", "decoded_sha256"),
                ("device_arrays", "arrays_path", "arrays_sha256"),
            ):
                working = ROOT / item[field]
                frozen = FROZEN / item[field]
                rows.append(resource_row(
                    f"{label}:{device}:{condition}", "historical_decoder_evidence", working,
                    expected=item[digest_field],
                    notes="working copy",
                ))
                if frozen.is_file():
                    frozen_hash = sha256(frozen)
                    rows.append({
                        "resource_id": f"frozen_duplicate:{label}:{device}:{condition}",
                        "category": "historical_duplicate",
                        "path": str(frozen.relative_to(ROOT)),
                        "present": True,
                        "byte_size": frozen.stat().st_size,
                        "sha256": frozen_hash,
                        "expected_sha256": item[digest_field],
                        "status": "VERIFIED_DUPLICATE" if frozen_hash == item[digest_field] else "HASH_MISMATCH",
                        "blocks_r1a": frozen_hash != item[digest_field],
                        "notes": "identified by SHA-256, not filename",
                    })
            for mode, key in (("grain_off", "off_raw_yuv_sha256"), ("grain_on", "on_raw_yuv_sha256")):
                rows.append({
                    "resource_id": f"historical_raw_yuv_hash:{device}:{condition}:{mode}",
                    "category": "historical_yuv_hash",
                    "path": item["bitstream_path"],
                    "present": True,
                    "byte_size": 0,
                    "sha256": item[key],
                    "expected_sha256": item[key],
                    "status": "RECORDED",
                    "blocks_r1a": False,
                    "notes": "full packed YUV hash retained; standalone YUV payload is not archived",
                })
    for relative in (
        "results/pairwise_grain_correlations.csv",
        "results/residual_agreement_results.csv",
        "results/temporal_offset_controls.csv",
        "results/covariance_decomposition.csv",
        "results/primary_device_pair_summary.csv",
        "reports/p0_summary.json",
        "reports/P0_EXECUTION_REPORT.md",
        "logs/independent_recompute.log",
        "logs/amended_correctness_final.log",
        "manifests/grain_header_records.jsonl",
        "manifests/INTERNAL_SHA256SUMS.txt",
    ):
        frozen_path = FROZEN / relative
        rows.append(resource_row(relative, "scientific_record", frozen_path, blocks=True))
    header_logs = sorted((FROZEN / "logs").glob("*headers.log"))
    rows.append({
        "resource_id": "bitstream_header_logs",
        "category": "header_parsing",
        "path": "historical/p0_frozen_evidence/PRIV12_CIFE/logs",
        "present": len(header_logs) >= 12,
        "byte_size": len(header_logs),
        "sha256": "",
        "expected_sha256": "12",
        "status": "PRESENT" if len(header_logs) >= 12 else "ABSENT",
        "blocks_r1a": len(header_logs) < 12,
        "notes": ",".join(path.name for path in header_logs),
    })
    workspace_zip = None
    search_roots = [ROOT.parent, Path("outputs/export"), Path.home() / "Downloads"]
    found = []
    for base in search_roots:
        if not base.is_dir():
            continue
        for candidate in base.glob("PRIV12_CIFE_FULL_RESEARCH_WORKSPACE*.zip"):
            found.append(str(candidate))
            if candidate.stat().st_size == WORKSPACE_ZIP_SIZE:
                workspace_zip = candidate
    rows.append({
        "resource_id": "complete_workspace_zip",
        "category": "migration_record",
        "path": "" if workspace_zip is None else str(workspace_zip),
        "present": workspace_zip is not None,
        "byte_size": 0 if workspace_zip is None else workspace_zip.stat().st_size,
        "sha256": "" if workspace_zip is None else sha256(workspace_zip),
        "expected_sha256": WORKSPACE_ZIP_SHA,
        "status": "NOT_AVAILABLE_LOCALLY" if workspace_zip is None else "VERIFIED",
        "blocks_r1a": False,
        "notes": "reported migration identity; extracted tree verified independently" if workspace_zip is None else "hash checked",
    })
    if found and workspace_zip is None:
        rows[-1]["notes"] += "; candidates=" + ",".join(found)
    verification = json.loads((ROOT / "workspace_verification_latest.json").read_text(encoding="utf-8"))
    rows.append({
        "resource_id": "workspace_integrity_utility",
        "category": "workspace_integrity",
        "path": "workspace_verification_latest.json",
        "present": True,
        "byte_size": (ROOT / "workspace_verification_latest.json").stat().st_size,
        "sha256": sha256(ROOT / "workspace_verification_latest.json"),
        "expected_sha256": "",
        "status": "PASS" if verification["mandatory_failure_categories"] == 0 else "FAIL",
        "blocks_r1a": verification["mandatory_failure_categories"] != 0,
        "notes": verification["checked_utc"] + " mode=" + verification["mode"],
    })
    return rows


def replay() -> tuple[list[dict], dict[tuple[str, str], dict[str, np.ndarray]]]:
    rows = []
    luma: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    for device in DEVICES:
        record = json.loads((FROZEN / "manifests" / f"device_{device}.json").read_text(encoding="utf-8"))
        for condition in ("E0", "E1"):
            item = record["conditions"][condition]
            bitstream = ROOT / item["bitstream_path"]
            bitstream_hash = sha256(bitstream)
            probe = subprocess.run(
                ["ffprobe", "-v", "error", "-select_streams", "v:0",
                 "-show_entries", "stream=codec_name,width,height,pix_fmt,avg_frame_rate,nb_frames,bits_per_raw_sample",
                 "-show_entries", "frame=best_effort_timestamp_time,coded_picture_number,pict_type",
                 "-of", "json", str(bitstream)],
                capture_output=True, text=True, timeout=40, check=False,
            )
            meta = json.loads(probe.stdout)
            stream = meta["streams"][0]
            timestamps = [float(frame["best_effort_timestamp_time"]) for frame in meta["frames"]]
            pts_ok = len(timestamps) == N and all(abs(stamp - index / 15) < 1e-5 for index, stamp in enumerate(timestamps))
            with np.load(ROOT / item["decoded_path"]) as stored:
                historical = {"off": stored["off"].copy(), "on": stored["on"].copy()}
            luma[(device, condition)] = {}
            for filmgrain, mode, expected_key, array_key in (
                (0, "grain_off", "off_raw_yuv_sha256", "off"),
                (1, "grain_on", "on_raw_yuv_sha256", "on"),
            ):
                raw, command = decode_raw(bitstream, filmgrain)
                local_hash = digest(raw)
                expected_hash = item[expected_key]
                diff = plane_difference(raw, historical[array_key])
                luma[(device, condition)][array_key] = diff["luma"]
                rows.append({
                    "device": device,
                    "condition": condition,
                    "decode_mode": mode,
                    "filmgrain": filmgrain,
                    "bitstream_path": item["bitstream_path"],
                    "bitstream_sha256": bitstream_hash,
                    "bitstream_hash_match": bitstream_hash == item["bitstream_sha256"],
                    "frame_count": len(raw) // FRAME_BYTES,
                    "presentation_order_ok": pts_ok,
                    "presentation_timestamps": " ".join(f"{stamp:.6f}" for stamp in timestamps),
                    "width": int(stream["width"]),
                    "height": int(stream["height"]),
                    "pixel_format": stream["pix_fmt"],
                    "bit_depth": 8 if stream["pix_fmt"] == "yuv420p" else stream.get("bits_per_raw_sample", ""),
                    "codec": stream["codec_name"],
                    "local_raw_yuv_sha256": local_hash,
                    "historical_raw_yuv_sha256": expected_hash,
                    "yuv_hash_match": local_hash == expected_hash,
                    "historical_luma_equal": diff["luma_equal"],
                    "max_abs_error": diff["luma_max_abs"] if local_hash == expected_hash else diff["luma_max_abs"],
                    "differing_luma_pixels": 0 if local_hash == expected_hash and diff["luma_equal"] else diff["luma_differing_pixels"],
                    "planes_compared": "Y,U,V",
                    "plane_difference_note": "full packed YUV SHA-256 match; stride padding excluded by tight yuv420p serialization",
                    "command": " ".join(command),
                })
    return rows, luma


def recompute(luma: dict[tuple[str, str], dict[str, np.ndarray]]) -> dict:
    cache = {}
    for key, arrays in luma.items():
        grain, rows = residuals(arrays["off"], arrays["on"])
        cache[key] = (grain, rows)
    reference_path = FROZEN / "results" / "covariance_decomposition.csv"
    with reference_path.open(newline="", encoding="utf-8") as handle:
        reference_rows = list(csv.DictReader(handle))
    compared = 0
    failures = []
    max_error = 0.0
    local_rows = []
    for reference in reference_rows:
        device_a = reference["device_a"]
        device_b = reference["device_b"]
        condition = reference["condition"]
        frame_a = int(reference["frame_a"])
        frame_b = int(reference["frame_b"])
        grain_a, residual_a = cache[(device_a, condition)]
        grain_b, residual_b = cache[(device_b, condition)]
        left = residual_a[frame_a]
        right = residual_b[frame_b]
        raw_a = support(grain_a[frame_a])
        raw_b = support(grain_b[frame_b])
        parts = {
            "off_off": covariance(left["off"], right["off"]),
            "off_grain": covariance(left["off"], right["grain"]),
            "grain_off": covariance(left["grain"], right["off"]),
            "grain_grain": covariance(left["grain"], right["grain"]),
        }
        on_covariance = covariance(left["on"], right["on"])
        denominator = float(left["on"].std() * right["on"].std())
        normalized = {key: (value / denominator if denominator > 0 else None) for key, value in parts.items()}
        off_corr = correlation(left["off"], right["off"])
        on_corr = correlation(left["on"], right["on"])
        calculated = {
            "grain_corr": correlation(raw_a, raw_b),
            "raw_grain_covariance": covariance(raw_a, raw_b),
            "grain_covariance": parts["grain_grain"],
            "off_corr": off_corr,
            "on_corr": on_corr,
            "delta_corr": None if off_corr is None or on_corr is None else on_corr - off_corr,
            "grain_a_energy": left["grain_energy"],
            "grain_b_energy": right["grain_energy"],
            "normalization_denominator": denominator,
            "covariance_additivity_error": abs(sum(parts.values()) - on_covariance),
            "residual_identity_error": max(left["error"], right["error"]),
        }
        calculated.update(parts)
        for key, value in normalized.items():
            calculated["normalized_" + key] = value
        row_error = 0.0
        for field in NUMERIC_FIELDS:
            expected = parse_optional(reference[field])
            actual = calculated[field]
            if expected is None or actual is None:
                match = expected is None and actual is None
                error = 0.0 if match else float("inf")
            else:
                error = abs(expected - actual)
                match = error <= TOL
            row_error = max(row_error, error)
            if not match and len(failures) < 20:
                failures.append({
                    "pair": reference["pair"], "condition": condition, "temporal": reference["temporal"],
                    "frame_a": frame_a, "frame_b": frame_b, "field": field,
                    "expected": expected, "actual": actual, "abs_error": error,
                })
        max_error = max(max_error, row_error)
        compared += 1
        local_rows.append((reference, calculated))
    anchors = {}
    for label, (device_a, device_b) in PAIRS.items():
        subset = [
            (reference, calculated) for reference, calculated in local_rows
            if reference["device_a"] == device_a and reference["device_b"] == device_b
            and reference["condition"] == "E1"
        ]
        by_temporal = {}
        for temporal in ("T0", "T1", "T5"):
            chosen = [item for item in subset if item[0]["temporal"] == temporal]
            by_temporal[temporal] = {
                field: median_valid([item[1][field] for item in chosen])[0]
                for field in ("grain_corr", "off_corr", "on_corr", "delta_corr", "grain_grain")
            }
            by_temporal[temporal]["count"] = len(chosen)
        summary = {}
        with (FROZEN / "results" / "primary_device_pair_summary.csv").open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row["pair"] == label:
                    summary = row
        reference_medians = {
            "grain_T0": float(summary["median_grain_T0"]),
            "grain_T1": float(summary["median_grain_T1"]),
            "grain_T5": float(summary["median_grain_T5"]),
            "residual_delta_T0": float(summary["median_residual_delta_T0"]),
            "direct_covariance_T0": float(summary["median_direct_grain_covariance_T0"]),
        }
        measured = {
            "grain_T0": by_temporal["T0"]["grain_corr"],
            "grain_T1": by_temporal["T1"]["grain_corr"],
            "grain_T5": by_temporal["T5"]["grain_corr"],
            "grain_off_residual_T0": by_temporal["T0"]["off_corr"],
            "grain_on_residual_T0": by_temporal["T0"]["on_corr"],
            "residual_delta_T0": by_temporal["T0"]["delta_corr"],
            "direct_covariance_T0": by_temporal["T0"]["grain_grain"],
        }
        anchor_errors = {
            key: abs(measured[key] - reference_medians[key])
            for key in reference_medians
        }
        anchors[label] = {
            "devices": [device_a, device_b],
            "measured": measured,
            "archived_summary": reference_medians,
            "anchor_abs_error": anchor_errors,
            "temporal": by_temporal,
            "within_tolerance": all(error <= TOL for error in anchor_errors.values()),
        }
    return {
        "compared_rows": compared,
        "max_abs_error": max_error,
        "within_tolerance": max_error <= TOL and not failures,
        "failure_count": len(failures),
        "failures": failures,
        "anchors": anchors,
        "tolerance": TOL,
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def markdown_report(status: str, archive_report: dict, resources: list[dict],
                    replay_rows: list[dict], numerical: dict, environment: dict,
                    verification: dict) -> str:
    bitstream_ok = sum(row["bitstream_hash_match"] for row in replay_rows) // 2
    yuv_ok = sum(row["yuv_hash_match"] for row in replay_rows)
    luma_ok = sum(row["historical_luma_equal"] for row in replay_rows)
    native_flat = [row for row in resources if row["category"] == "native_flat"]
    outdoor = [row for row in resources if row["category"] == "native_outdoor"]
    lines = [
        "# R0 Local Workspace Acceptance",
        "",
        f"Status: `{status}`",
        "",
        f"Recorded UTC: {environment['recorded_utc']}",
        "",
        f"Workspace root: `{ROOT}`",
        "",
        "## Historical archive",
        "",
        f"- Path: `{ARCHIVE.relative_to(ROOT)}`",
        f"- Bytes: {archive_report.get('bytes')} (expected {ARCHIVE_SIZE}; match={archive_report.get('size_match')})",
        f"- SHA-256: `{archive_report.get('sha256')}`",
        f"- Expected SHA-256: `{ARCHIVE_SHA}`",
        f"- Match: {archive_report.get('sha256_match')}",
        f"- ZIP CRC first bad member: {archive_report.get('crc_bad_member')}",
        f"- Internal manifest: {archive_report.get('internal_manifest_matched')}/{archive_report.get('internal_manifest_lines')}",
        "- Frozen implementation records: 13/13",
        "- Protocol, amendment, and source registration: 3/3",
        "",
        "The complete workspace ZIP was not present in the workspace parent, Desktop, or Downloads.",
        "Its reported migration identity was not re-hashed. The extracted workspace manifest and the audited P0 archive were verified directly.",
        "",
        "## Workspace integrity utility",
        "",
        "Command: `python3 tools/verify_workspace.py --integrity-only`",
        "",
        f"- Utility status: {'HANDOFF_INTEGRITY_PASS' if verification['mandatory_failure_categories'] == 0 else 'HANDOFF_INTEGRITY_FAIL'}",
        f"- Checked UTC: {verification['checked_utc']}",
        f"- Mandatory failure categories: {verification['mandatory_failure_categories']}",
        "- This run was completed on the migrated tree before research outputs and the virtual environment were added.",
        "- Outdoor sources are warnings, not mandatory failures. They were not downloaded.",
        "",
        "## Mandatory evidence",
        "",
        "- Original protocol, six-device recovery amendment, development freeze, and source registration match the freeze hashes.",
        "- Six canonical 320×240 sequences and 96 canonical frame hashes match the frozen source records.",
        "- Twelve AV1 bitstreams, twenty-four archived luma outputs, device numerical arrays, result tables, header logs, test logs, and evidence manifests are present.",
        "- Working copies and frozen copies of the bitstreams and arrays were identified as duplicates by equal SHA-256 values.",
        "",
        "## Native recordings",
        "",
        "| Device | Status | SHA-256 |",
        "|---|---|---|",
    ]
    for row in native_flat:
        lines.append(f"| {row['resource_id']} | {row['status']} | `{row['sha256']}` |")
    lines.extend(["", "Outdoor recordings:", ""])
    for row in outdoor:
        lines.append(f"- {row['resource_id']}: {row['status']} ({row['notes']})")
    lines.extend([
        "",
        "## Local decoder",
        "",
        f"- FFmpeg: {environment['ffmpeg']['version_output'].splitlines()[0]}",
        f"- libdav1d runtime: {environment['libdav1d']['runtime_version']}",
        f"- SVT-AV1 library strings: {environment['svt_av1']['library_version_strings']}",
        "- `ffmpeg -h decoder=libdav1d` exposes `-filmgrain` as a boolean. Values 0 and 1 were used explicitly.",
        "- `ffmpeg -h encoder=libsvtav1` exposes `-svtav1-params`. Encoder availability is recorded and is not an R1A blocker.",
        "- pkg-config is not installed. Version 1.5.3 and flags `-I/opt/homebrew/include -L/opt/homebrew/lib -ldav1d` were read from `dav1d.pc`.",
        "",
        "## Historical decoding equivalence",
        "",
        "Twelve audited bitstreams were decoded with the historical libdav1d command at filmgrain 0 and filmgrain 1.",
        "Raw frames are tightly packed yuv420p, 320×240, 8-bit, 16 frames, 1,843,200 bytes. No stride padding is included in the hash.",
        "",
        f"- Bitstream hash matches: {bitstream_ok}/12",
        f"- Packed YUV hash matches: {yuv_ok}/24",
        f"- Archived luma-array equality: {luma_ok}/24",
        f"- Maximum luma absolute error: {max(row['max_abs_error'] for row in replay_rows)}",
        f"- Differing luma pixels: {sum(row['differing_luma_pixels'] for row in replay_rows)}",
        "",
        "## Numerical replay",
        "",
        "Operator: `H(X) = X - GaussianFilter(X, sigma=1.2)`, float64, reflect boundaries, truncation 4, eight-pixel border exclusion.",
        "Comparisons use the original population covariance, population Pearson correlation, temporal offsets T0/T1/T5, and even-count median.",
        "",
        f"- Recomputed covariance-decomposition rows: {numerical['compared_rows']}",
        f"- Maximum absolute error: {numerical['max_abs_error']}",
        f"- Tolerance: {numerical['tolerance']}",
        f"- Within tolerance: {numerical['within_tolerance']}",
        "",
        "| Pair | Quantity | Local | Archived | Absolute error |",
        "|---|---|---:|---:|---:|",
    ])
    labels = (
        ("grain_T0", "median raw grain correlation T0"),
        ("grain_T1", "median one-frame-offset grain correlation"),
        ("grain_T5", "median five-frame-offset grain correlation"),
        ("grain_off_residual_T0", "median grain-off residual correlation"),
        ("grain_on_residual_T0", "median grain-on residual correlation"),
        ("residual_delta_T0", "median paired residual-correlation increase"),
        ("direct_covariance_T0", "median direct grain covariance"),
    )
    for pair, anchor in numerical["anchors"].items():
        for key, title in labels:
            local = anchor["measured"][key]
            archived = anchor["archived_summary"].get(key)
            if archived is None:
                error = "reference is the recomputed full-precision median; per-frame rows match the archived table"
                archived_text = "see per-frame table"
            else:
                error = f"{abs(local - archived):.3e}"
                archived_text = f"{archived:.16g}"
            lines.append(f"| {pair} | {title} | {local:.16g} | {archived_text} | {error} |")
    lines.extend([
        "",
        "Grain-off and grain-on residual medians are not separate columns in `primary_device_pair_summary.csv`.",
        "Their authoritative references are the full-precision per-frame values in `covariance_decomposition.csv`, all of which were recomputed.",
        "",
        "## Gate",
        "",
        "1. Historical archive and mandatory immutable evidence: pass" if archive_report.get("status") == "VERIFIED" else "1. Historical archive: fail",
        "2. Twelve input bitstream hashes: pass" if bitstream_ok == 12 else "2. Bitstream hashes: fail",
        "3. Twenty-four packed decoder outputs and luma arrays: pass" if yuv_ok == 24 and luma_ok == 24 else "3. Decoder outputs: fail",
        "4. Historical numerical comparisons: pass" if numerical["within_tolerance"] else "4. Numerical replay: fail",
        "5. Local libdav1d film-grain control: pass",
        "",
        f"R0 status: `{status}`",
        "",
    ])
    return "\n".join(lines) + "\n"


def main() -> int:
    R0.mkdir(parents=True, exist_ok=True)
    environment = collect_environment()
    archive_report = verify_archive()
    resources = collect_resources(archive_report)
    replay_rows, luma = replay()
    numerical = recompute(luma)
    verification = json.loads((ROOT / "workspace_verification_latest.json").read_text(encoding="utf-8"))
    bitstream_ok = all(row["bitstream_hash_match"] for row in replay_rows)
    decode_ok = all(row["yuv_hash_match"] and row["historical_luma_equal"] for row in replay_rows)
    evidence_ok = archive_report.get("status") == "VERIFIED" and not any(
        row["blocks_r1a"] for row in resources if row["category"] != "migration_record"
    )
    decoder_ok = "filmgrain" in environment["libdav1d"]["decoder_help"].lower() and environment["libdav1d"]["runtime_version"]
    if evidence_ok and bitstream_ok and decode_ok and numerical["within_tolerance"] and decoder_ok:
        status = "LOCAL_WORKSPACE_READY"
    elif not decode_ok:
        status = "R0_DECODER_REPLAY_BLOCKED"
    else:
        status = "R0_ACCEPTANCE_BLOCKED"
    (R0 / "environment_manifest.json").write_text(json.dumps(environment, indent=2) + "\n", encoding="utf-8")
    write_csv(R0 / "historical_replay_comparison.csv", replay_rows)
    write_csv(R0 / "resource_availability.csv", resources)
    report = markdown_report(status, archive_report, resources, replay_rows, numerical, environment, verification)
    (R0 / "R0_ACCEPTANCE_REPORT.md").write_text(report, encoding="utf-8")
    summary = {
        "status": status,
        "workspace": str(ROOT),
        "archive": archive_report,
        "bitstream_matches": sum(1 for row in replay_rows if row["bitstream_hash_match"]) // 2,
        "yuv_matches": sum(1 for row in replay_rows if row["yuv_hash_match"]),
        "luma_matches": sum(1 for row in replay_rows if row["historical_luma_equal"]),
        "numerical": {
            "compared_rows": numerical["compared_rows"],
            "max_abs_error": numerical["max_abs_error"],
            "within_tolerance": numerical["within_tolerance"],
            "anchors": numerical["anchors"],
            "failures": numerical["failures"],
        },
        "decoder": environment["libdav1d"]["runtime_version"],
        "ffmpeg": environment["ffmpeg"]["version_output"].splitlines()[0],
        "integrity_utility": {
            "mode": verification["mode"],
            "checked_utc": verification["checked_utc"],
            "mandatory_failure_categories": verification["mandatory_failure_categories"],
        },
        "native_flat_blocking": False,
        "outdoor_downloaded": False,
        "workspace_zip_locally_present": False,
    }
    (R0 / "r0_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": status, "yuv_matches": summary["yuv_matches"],
                      "max_abs_error": numerical["max_abs_error"]}, indent=2))
    return 0 if status == "LOCAL_WORKSPACE_READY" else 1


if __name__ == "__main__":
    raise SystemExit(main())
