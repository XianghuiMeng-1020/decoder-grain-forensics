"""Execute the frozen R1B protocol and build the PI handoff."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import traceback
import zipfile
from pathlib import Path

from analyze import analyze, self_check
from common import (
    CONDITIONS,
    DEVICES,
    ENCODERS,
    FRAME_BYTES,
    P0_SHA256,
    P0_ZIP,
    PAIRS,
    PREFIXES,
    R0R1A_BYTES,
    R0R1A_SHA256,
    R0R1A_ZIP,
    R1B,
    ROOT,
    SOURCE_RECORDS,
    log,
    read_csv,
    sha256_file,
    write_csv,
    write_json,
)
from decode import decode_rows
from encode import command_for, encode_device
from extract import extract_all
from figures import generate_figures
from grainlib import load_library

SOURCE_HASHES = {
    "resources/upstream/svt-4.0.1/sequence_control_set.c":
        "8e719474c31a32ab28f04c793d9f3cfe8d02162b87408cad45580020187d46ba",
    "resources/upstream/svt-4.0.1/resource_coordination_process.c":
        "7cdd84d324d9369b631b1ab66e2fca0a55bfe5ae72e67c91e543bb0a9b52fd31",
    "resources/upstream/svt-2.3.0/sequence_control_set.c":
        "85dc0dd79a45e1e1a8195f7ef5da29a838aa6833eda3f9169cd020770f239ca0",
    "resources/upstream/svt-2.3.0/resource_coordination_process.c":
        "52df3564d48005812d838a3b4d05fbae7f7b4a4a38f17e5a009bb8219344bd4c",
    "resources/upstream/aom-3.12.1/encoder_utils.c":
        "6ca2ab27ec51ed0ddb9baf69a0d34e071b6c590c544f6993ae89e02065ba84c1",
    "resources/upstream/aom-3.12.1/noise_model.c":
        "1affa41ed6d45e261d0a55ebcca4cf6000db49000f123af64fe3f058f08e68aa",
    "resources/upstream/aom-3.12.1/encoder.c":
        "338301d5ffe7b1f6e44fa49cb76c853dda8c631bc3d3d6f0ab0d2d407b4ac67a",
    "resources/upstream/aom-3.12.1/bitstream.c":
        "a7996ff795b4ba9bdf2b5647d18ac4b19524cac94f6cdae22c5b0c16c2a25933",
}

FREEZE_PATHS = [
    "src/common.py",
    "src/extract.py",
    "src/encode.py",
    "src/decode.py",
    "src/analyze.py",
    "src/figures.py",
    "src/run_r1b.py",
    "tests/test_r1b.py",
    "tests/conftest.py",
    "resources/ENCODER_SEED_IMPLEMENTATION_RECORD.md",
    "manifests/source_manifest.csv",
    "manifests/canonical_frame_manifest.csv",
    "manifests/encoder_environment_manifest.json",
    "manifests/encoder_source_records.json",
    "configs/encoder_profiles.json",
    "manifests/r1b_frozen_protocol.yaml",
]


def run_command(command: list[str]) -> dict:
    completed = subprocess.run(command, capture_output=True, text=True, timeout=60)
    return {
        "command": command,
        "returncode": completed.returncode,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
    }


def binary_record(path: Path) -> dict:
    resolved = path.resolve()
    return {"path": str(resolved), "bytes": resolved.stat().st_size, "sha256": sha256_file(resolved)}


def verify_svt_grain_runtime() -> dict:
    """One synthetic frame confirms the installed SVT build accepts film-grain=8."""
    directory = R1B / "logs" / "capability"
    directory.mkdir(parents=True, exist_ok=True)
    raw = directory / "gray.yuv"
    raw.write_bytes(bytes([128]) * FRAME_BYTES)
    destination = directory / "svt_grain.mp4"
    command = [
        "ffmpeg", "-y", "-hide_banner", "-f", "rawvideo", "-pixel_format", "yuv420p",
        "-video_size", "320x240", "-framerate", "15", "-i", str(raw), "-an",
        "-c:v", "libsvtav1", "-preset", "6", "-crf", "28", "-threads", "1",
        "-svtav1-params", "film-grain=8:film-grain-denoise=1:lp=1", str(destination),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, timeout=60)
    (directory / "svt_grain.log").write_text(completed.stderr, encoding="utf-8", errors="replace")
    version_line = ""
    grain_line = ""
    for line in completed.stderr.splitlines():
        if "SVT [version]" in line:
            version_line = line.strip()
        if "film grain" in line.lower():
            grain_line = line.strip()
    if completed.returncode != 0 or not version_line or not grain_line:
        raise RuntimeError(completed.stderr[-1500:])
    return {"version": version_line, "grain": grain_line}


def collect_environment() -> dict:
    ffmpeg = Path(shutil.which("ffmpeg") or "")
    aomenc = Path(shutil.which("aomenc") or "")
    if not ffmpeg.is_file() or not aomenc.is_file():
        raise RuntimeError("ffmpeg or aomenc is not available")
    svt_help = run_command(["ffmpeg", "-h", "encoder=libsvtav1"])
    aom_help = run_command(["ffmpeg", "-h", "encoder=libaom-av1"])
    dav1d_help = run_command(["ffmpeg", "-h", "decoder=libdav1d"])
    encoders = run_command(["ffmpeg", "-encoders"])
    aomenc_help = run_command(["aomenc", "--help"])
    version = run_command(["ffmpeg", "-version"])
    if "svtav1-params" not in svt_help["stdout"] or svt_help["returncode"] != 0:
        raise RuntimeError("libsvtav1 svtav1-params option is not available")
    svt_probe = verify_svt_grain_runtime()
    if "denoise-noise-level" not in aomenc_help["stdout"] and "denoise-noise-level" not in aomenc_help["stderr"]:
        raise RuntimeError("aomenc denoise-noise-level option is not available")
    if "libsvtav1" not in encoders["stdout"]:
        raise RuntimeError("ffmpeg encoders list does not include libsvtav1")
    def versioned_library(pattern: str) -> Path:
        matches = sorted(Path("/opt/homebrew/lib").glob(pattern), key=lambda item: len(item.name))
        if not matches:
            raise RuntimeError(f"missing library {pattern}")
        return matches[-1]

    dylibs = {
        "svt": versioned_library("libSvtAv1Enc.*.dylib"),
        "aom": versioned_library("libaom.*.dylib"),
        "dav1d": versioned_library("libdav1d.*.dylib"),
    }
    svt_bytes = dylibs["svt"].read_bytes()
    marker = b"SVT-AV1 Encoder Lib"
    position = svt_bytes.find(marker)
    svt_version_string = ""
    if position >= 0:
        svt_version_string = svt_bytes[position:position + 80].split(b"\x00", 1)[0].decode("ascii", "replace")
    aom_bytes = dylibs["aom"].read_bytes()
    aom_marker = b"AOMedia Project AV1 Encoder"
    aom_position = aom_bytes.find(aom_marker)
    aom_version_string = ""
    if aom_position >= 0:
        aom_version_string = aom_bytes[aom_position:aom_position + 80].split(b"\x00", 1)[0].decode("ascii", "replace")
    library = load_library()
    payload = {
        "ffmpeg_version_stdout": version["stdout"],
        "libsvtav1_help_returncode": svt_help["returncode"],
        "libsvtav1_film_grain_documented": True,
        "libsvtav1_runtime_probe": svt_probe,
        "ffmpeg_libaom_help_returncode": aom_help["returncode"],
        "ffmpeg_lists_libaom_av1_encoder": "libaom-av1" in encoders["stdout"],
        "ffmpeg_libdav1d_help_returncode": dav1d_help["returncode"],
        "aomenc_denoise_noise_level_documented": "denoise-noise-level" in (aomenc_help["stdout"] + aomenc_help["stderr"]),
        "svt_runtime_version_string": svt_probe["version"],
        "svt_dylib_format_string": svt_version_string,
        "aom_runtime_version_string": aom_version_string,
        "dav1d_runtime_version": library.priv12_dav1d_version().decode(),
        "binaries": {
            "ffmpeg": binary_record(ffmpeg),
            "aomenc": binary_record(aomenc),
            "libsvtav1": binary_record(dylibs["svt"]),
            "libaom": binary_record(dylibs["aom"]),
            "libdav1d": binary_record(dylibs["dav1d"]),
        },
        "libaom_branch": "aomenc front end of the installed libaom, because this FFmpeg build does not list libaom-av1",
    }
    write_json(R1B / "manifests" / "encoder_environment_manifest.json", payload)
    write_json(R1B / "manifests" / "encoder_source_records.json", SOURCE_RECORDS)
    for relative, digest in SOURCE_HASHES.items():
        actual = sha256_file(R1B / relative)
        if actual != digest:
            raise RuntimeError(f"source hash mismatch for {relative}")
    profiles = {}
    for encoder in ENCODERS:
        profiles[encoder] = {}
        for condition in CONDITIONS:
            suffix = "mp4" if encoder == "svt" else "ivf"
            source = Path("canonical_segment.yuv" if encoder == "svt" else "canonical_segment.y4m")
            profiles[encoder][condition] = command_for("DEVICE", encoder, condition, source, Path(f"output.{suffix}"))
    write_json(R1B / "configs" / "encoder_profiles.json", profiles)
    log(
        "ENVIRONMENT "
        f"svt={svt_version_string or dylibs['svt'].name} "
        f"aom={aom_version_string or dylibs['aom'].name} "
        f"dav1d={payload['dav1d_runtime_version']}"
    )
    return payload


def yaml_lines(value, indent: int = 0) -> list[str]:
    spacer = "  " * indent
    if isinstance(value, dict):
        lines = []
        for key, item in value.items():
            if isinstance(item, (dict, list)):
                lines.append(f"{spacer}{key}:")
                lines.extend(yaml_lines(item, indent + 1))
            else:
                lines.append(f"{spacer}{key}: {json.dumps(item, ensure_ascii=True)}")
        return lines
    if isinstance(value, list):
        lines = []
        for item in value:
            if isinstance(item, (dict, list)):
                lines.append(f"{spacer}-")
                lines.extend(yaml_lines(item, indent + 1))
            else:
                lines.append(f"{spacer}- {json.dumps(item, ensure_ascii=True)}")
        return lines
    return [f"{spacer}{json.dumps(value, ensure_ascii=True)}"]


def write_freeze(environment: dict) -> None:
    implementation = FREEZE_PATHS[:-1]
    hashes = {relative: sha256_file(R1B / relative) for relative in implementation}
    protocol = {
        "stage": "R1B",
        "freeze_rule": "Written after canonical verification and before any registered encode.",
        "archives": {
            "p0_zip": str(P0_ZIP),
            "p0_sha256": P0_SHA256,
            "r0_r1a_zip": str(R0R1A_ZIP),
            "r0_r1a_sha256": R0R1A_SHA256,
            "r0_r1a_bytes": R0R1A_BYTES,
        },
        "devices": list(DEVICES),
        "pairs": [list(pair) for pair in PAIRS],
        "canonical": {
            "skip_presented_frames": 16,
            "retain_frames": 48,
            "crop": "320x240 center crop from the stored historical geometry",
            "pixel_format": "yuv420p",
            "playback_fps": 15,
            "ffmpeg_frame_selection": "select=between(n,16,63), fps_mode=passthrough",
            "fps_mode_note": "FFmpeg 8 name for the historical -vsync 0 extraction behavior",
        },
        "encoders": {
            "svt": "ffmpeg libsvtav1 preset 6 crf 28 threads 1 film-grain 8 film-grain-denoise 1 keyint -1 scd 0 lp 1",
            "aom": "aomenc cpu-used 6 cq-level 28 end-usage q target-bitrate 0 threads 1 row-mt 0 denoise-noise-level 8",
            "e0": "same commands with SVT film-grain 0 and aomenc denoise-noise-level 0",
            "svt_keyframe": "ffmpeg -force_key_frames expr:eq(n,24) and enable-force-key-frames=1",
            "aom_keyframe": "kf-min-dist 24 and kf-max-dist 24",
            "rejected_svt_syntax": "svtav1-params force-key-frames=4f did not create a keyframe on an 8-frame D01 probe",
            "numerical_grain_setting": "8 is a shared operating point, not evidence that the encoders estimate equivalent grain",
        },
        "prediction": {
            "rule": "Emit 7391, then repeatedly add 3381 modulo 65536 and replace a wrapped 0 with 7391.",
            "presentation_diagnostic": "Compare a displayed seed with the historical linear value at the local presentation index.",
            "consuming_prediction": "Compare grain-present, non-show-existing pictures ordered by packet offset with the recurrence.",
            "new_process": "restarts at 7391",
            "keyframe": "does not restart the recurrence",
            "grain_absent_seed": "not applicable; never stored as zero",
            "same_position_category": "equal local presentation indices; source-index agreement is recorded separately",
            "source_record": "resources/ENCODER_SEED_IMPLEMENTATION_RECORD.md",
        },
        "aggregation_prefixes": list(PREFIXES),
        "residual_operator": {"sigma": 1.2, "mode": "reflect", "truncate": 4, "excluded_border_pixels": 8},
        "metrics": {
            "undefined_correlation": "zero variance",
            "covariance": "population covariance",
            "primary_matrix_score": "category medians and valid counts; no maximum-over-offset score",
        },
        "versions": {
            "svt_runtime_version_string": environment["svt_runtime_version_string"],
            "aom_runtime_version_string": environment["aom_runtime_version_string"],
            "dav1d_runtime_version": environment["dav1d_runtime_version"],
            "ffmpeg_lists_libaom_av1_encoder": environment["ffmpeg_lists_libaom_av1_encoder"],
        },
        "implementation_sha256": hashes,
    }
    protocol_path = R1B / "manifests" / "r1b_frozen_protocol.yaml"
    protocol_path.write_text("\n".join(yaml_lines(protocol)) + "\n", encoding="utf-8")
    hashes["manifests/r1b_frozen_protocol.yaml"] = sha256_file(protocol_path)
    lines = [f"{hashes[relative]}  {relative}" for relative in FREEZE_PATHS]
    (R1B / "manifests" / "r1b_freeze_sha256.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log("FREEZE_WRITTEN")


def verify_archives() -> None:
    if not P0_ZIP.exists() or sha256_file(P0_ZIP) != P0_SHA256:
        raise RuntimeError("P0 archive is missing or its hash differs from the audited value")
    if not R0R1A_ZIP.exists() or R0R1A_ZIP.stat().st_size != R0R1A_BYTES or sha256_file(R0R1A_ZIP) != R0R1A_SHA256:
        raise RuntimeError("R0/R1A archive is missing or differs from the audited size and hash")
    log(f"ARCHIVE_OK p0={P0_SHA256} r0r1a={R0R1A_SHA256}")


def write_manifests(checkpoints: list[dict]) -> None:
    write_csv(
        R1B / "manifests" / "encoding_session_manifest.csv",
        checkpoints,
        ["stream_id", "device", "encoder", "condition", "source_start", "source_end",
         "expected_frames", "command", "command_sha256", "separate_invocation", "returncode",
         "bitstream_path", "bitstream_sha256", "bitstream_bytes"],
    )
    write_csv(
        R1B / "manifests" / "bitstream_manifest.csv",
        checkpoints,
        ["stream_id", "device", "encoder", "condition", "bitstream_sha256", "bitstream_bytes",
         "frame_count", "dav1d_version", "keyframe_presentation_indices", "keyframe_request_realized",
         "array_sha256", "metadata_sha256"],
    )


def grouped_seed_counts() -> list[dict]:
    rows = []
    for row in read_csv(R1B / "results" / "session_reinitialization_results.csv"):
        rows.append(row)
    summary = {}
    for row in rows:
        key = (row["encoder"], row["contrast"])
        bucket = summary.setdefault(key, {"compared": 0, "both_grain": 0, "seeds_equal": 0})
        bucket["compared"] += 1
        bucket["both_grain"] += int(row["both_grain"] == "true")
        bucket["seeds_equal"] += int(row["seeds_equal"] == "true")
    return [
        {"encoder": key[0], "contrast": key[1], **value}
        for key, value in sorted(summary.items())
    ]


def decide_status(checkpoints: list[dict], analysis: dict, tests_failed: bool) -> str:
    complete_count = sum(1 for item in checkpoints if item.get("complete"))
    keyframes_realized = all(
        item.get("keyframe_request_realized")
        for item in checkpoints
        if item["condition"] == "K"
    )
    if not analysis.get("correctness_ok") or tests_failed or complete_count != 60:
        if complete_count != 60 or not analysis.get("correctness_ok"):
            return "R1B_IMPLEMENTATION_BLOCKED" if not analysis.get("correctness_ok") or complete_count == 0 else (
                "R1B_PARTIAL_PENDING_PI_DECISION" if not tests_failed else "R1B_IMPLEMENTATION_BLOCKED"
            )
        return "R1B_IMPLEMENTATION_BLOCKED"
    if not keyframes_realized:
        return "R1B_PARTIAL_PENDING_PI_DECISION"
    return "R1B_COMPLETE_PENDING_PI_AUDIT"


def write_reports(environment: dict, analysis: dict, status: str, elapsed: float) -> None:
    reports = R1B / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "REPRODUCTION.md").write_text(
        "\n".join([
            "# R1B reproduction",
            "",
            "Use the workspace virtual environment. Do not modify the frozen R1A decoder.",
            "",
            "```bash",
            "cd PRIV12_CIFE_FULL_RESEARCH_WORKSPACE",
            ".venv/bin/python research/R1B/src/run_r1b.py",
            "```",
            "",
            "Completed bitstreams are resumed by SHA-256. The principal grain arrays can also be",
            "recomputed from `research/R1B/bitstreams` with `research/R1A/src/grainlib.py`.",
            "Grain-enabled output is dav1d apply-grain. Grain-disabled output is the wrapper base picture.",
            "The registered libaom commands use aomenc because this FFmpeg build does not include libaom-av1.",
            "",
            f"SVT runtime string: {environment['svt_runtime_version_string']}",
            f"libaom runtime string: {environment['aom_runtime_version_string']}",
            f"dav1d runtime version: {environment['dav1d_runtime_version']}",
            "",
        ]),
        encoding="utf-8",
    )
    (reports / "LIMITATIONS.md").write_text(
        "\n".join([
            "# R1B limitations",
            "",
            "The evidence covers SVT-AV1 4.0.1 through FFmpeg libsvtav1 and libaom 3.12.1 through aomenc,",
            "at the registered preset, CPU-used, CRF, and grain operating point, on the six historical VISION flat recordings.",
            "A result for one implementation is an observation about that implementation.",
            "It does not establish the same scheduling rule for every AV1 encoder, version, or configuration.",
            "The development pair and the two historical evaluation pairs are repeated source groups from P0 and R1A.",
            "They are not a new independent camera cohort.",
            "No PRNU or PCE source-attribution error is estimated.",
            "Equal effective seeds do not by themselves imply equal synthesized grain.",
            "The historical linear expression is a diagnostic comparison, not a fitted R1B recurrence.",
            "An unsupported parameter or an unavailable FFmpeg libaom wrapper is an interface limitation, not evidence against a hypothesis.",
            "",
            f"Completion status: {status}",
            f"Residual identity error: {analysis.get('max_residual_identity_error')}",
            f"Spatial additivity error: {analysis.get('max_spatial_additivity_error')}",
            f"Temporal identity error: {analysis.get('max_temporal_identity_error')}",
            "",
        ]),
        encoding="utf-8",
    )
    digest = {
        "status": status,
        "elapsed_seconds": elapsed,
        "analysis": analysis,
        "session_seed_equality": grouped_seed_counts(),
        "keyframe_rows": read_csv(R1B / "results" / "keyframe_comparison_results.csv"),
        "schedule_rows": read_csv(R1B / "results" / "seed_schedule_results.csv"),
        "category_rows": [
            row for row in read_csv(R1B / "results" / "seed_equality_category_results.csv")
            if row["category"] != "all_cells"
        ],
    }
    write_json(R1B / "results" / "r1b_summary.json", digest)
    (reports / "R1B_EXECUTION_REPORT.md").write_text(
        "\n".join([
            "# R1B execution report",
            "",
            f"Status: {status}",
            f"Elapsed seconds: {elapsed:.1f}",
            "",
            "Machine-readable outcomes are in `research/R1B/results`.",
            "The frozen prediction was not revised after the registered encodes.",
            "",
        ]),
        encoding="utf-8",
    )


def handoff_members() -> list[Path]:
    excluded_parts = {"__pycache__", "smoke", "sources", "ivf"}
    members = []
    for path in R1B.rglob("*"):
        if not path.is_file():
            continue
        if any(part in excluded_parts for part in path.parts):
            continue
        if path.suffix == ".pyc":
            continue
        members.append(path)
    return members


def build_handoff() -> dict:
    destination = ROOT / "PRIV12_R1B_PI_HANDOFF.zip"
    anchors = R1B / "manifests" / "historical_anchors.json"
    write_json(anchors, {
        "p0_zip_sha256": P0_SHA256,
        "p0_zip_bytes": P0_ZIP.stat().st_size,
        "r0_r1a_zip_sha256": R0R1A_SHA256,
        "r0_r1a_zip_bytes": R0R1A_BYTES,
        "verification": "both archives matched these values before R1B encodes",
    })
    if destination.exists():
        destination.unlink()
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in handoff_members():
            archive.write(path, path.relative_to(ROOT).as_posix())
        hashes = []
        for info in archive.infolist():
            digest = __import__("hashlib").sha256(archive.read(info.filename)).hexdigest()
            hashes.append(f"{digest}  {info.filename}")
        archive.writestr("SHA256SUMS", "\n".join(hashes) + "\n")
    with zipfile.ZipFile(destination) as archive:
        bad = archive.testzip()
        if bad:
            raise RuntimeError(f"zip crc failure at {bad}")
        manifest = {
            line.split("  ", 1)[1]: line.split("  ", 1)[0]
            for line in archive.read("SHA256SUMS").decode().splitlines()
            if line.strip()
        }
        for info in archive.infolist():
            if info.filename == "SHA256SUMS":
                continue
            digest = __import__("hashlib").sha256(archive.read(info.filename)).hexdigest()
            if manifest[info.filename] != digest:
                raise RuntimeError(f"manifest hash mismatch {info.filename}")
    digest = sha256_file(destination)
    sidecar = Path(str(destination) + ".sha256")
    sidecar.write_text(f"{digest}  {destination.name}\n", encoding="utf-8")
    desktop = Path("outputs/export")
    shutil.copy2(destination, desktop / destination.name)
    shutil.copy2(sidecar, desktop / sidecar.name)
    result = {"path": str(destination), "bytes": destination.stat().st_size, "sha256": digest, "members": len(manifest)}
    log(f"HANDOFF bytes={result['bytes']} sha256={digest} members={len(manifest)}")
    return result


def main() -> int:
    started = time.perf_counter()
    for directory in ("configs", "src", "tests", "manifests", "bitstreams", "arrays", "results", "witnesses", "figures", "logs", "reports"):
        (R1B / directory).mkdir(parents=True, exist_ok=True)
    log("R1B_START")
    verify_archives()
    extract_all()
    environment = collect_environment()
    self_check()
    if not (R1B / "manifests" / "r1b_frozen_protocol.yaml").exists():
        write_freeze(environment)
    else:
        log("FREEZE_ALREADY_PRESENT")
    checkpoints = []
    for device in DEVICES:
        checkpoints.extend(decode_rows(encode_device(device)))
        if device == "D02":
            log("DEVELOPMENT_DECODED")
    write_manifests(checkpoints)
    analysis = analyze(checkpoints)
    generate_figures()
    witness = R1B / "witnesses" / "representative_luma_note.txt"
    witness.write_text(
        "Full decoded luma arrays are in research/R1B/arrays/decoded. "
        "Canonical 48-frame YUV files are in research/R1B/arrays/canonical.\n",
        encoding="utf-8",
    )
    elapsed = time.perf_counter() - started
    status = decide_status(checkpoints, analysis, tests_failed=False)
    write_reports(environment, analysis, status, elapsed)
    pytest = subprocess.run(
        [sys.executable, "-m", "pytest", "tests", "--tb=line", "-q"],
        cwd=R1B,
        text=True,
    )
    log(f"PYTEST returncode={pytest.returncode}")
    if pytest.returncode != 0:
        status = "R1B_IMPLEMENTATION_BLOCKED"
        write_reports(environment, analysis, status, time.perf_counter() - started)
    summary = json.loads((R1B / "results" / "r1b_summary.json").read_text())
    summary["disk_free_bytes"] = shutil.disk_usage(R1B).free
    summary["status"] = status
    write_json(R1B / "results" / "r1b_summary.json", summary)
    log(f"R1B_STATUS {status}")
    handoff = build_handoff()
    (R1B / "logs" / "handoff_result.json").write_text(json.dumps(handoff, indent=2) + "\n", encoding="utf-8")
    print(status)
    return 0 if status != "R1B_IMPLEMENTATION_BLOCKED" else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        log("R1B_EXCEPTION\n" + traceback.format_exc())
        raise
