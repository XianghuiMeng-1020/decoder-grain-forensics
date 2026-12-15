"""Execute the frozen R2A study. Scientific settings are not revised after scores exist."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from color import CONVERSION
from common import (
    DEVICES, ENCODERS, OUTDOOR_URLS, R1B_BYTES, R1B_SHA256, R1B_ZIP, R2A,
    R0R1A_BYTES, R0R1A_SHA256, R0R1A_ZIP, P0_SHA256, P0_ZIP,
    log, sha256_bytes, sha256_file, write_csv, write_json,
)
from part_b import outdoor_path


def verify_archives() -> dict:
    rows = {
        "p0": {"path": str(P0_ZIP), "sha256": sha256_file(P0_ZIP), "bytes": P0_ZIP.stat().st_size, "expected": P0_SHA256},
        "r0_r1a": {"path": str(R0R1A_ZIP), "sha256": sha256_file(R0R1A_ZIP), "bytes": R0R1A_ZIP.stat().st_size, "expected": R0R1A_SHA256, "expected_bytes": R0R1A_BYTES},
        "r1b": {"path": str(R1B_ZIP), "sha256": sha256_file(R1B_ZIP), "bytes": R1B_ZIP.stat().st_size, "expected": R1B_SHA256, "expected_bytes": R1B_BYTES},
    }
    for name, row in rows.items():
        if row["sha256"] != row["expected"]:
            raise RuntimeError(name + " archive hash mismatch")
        if "expected_bytes" in row and row["bytes"] != row["expected_bytes"]:
            raise RuntimeError(name + " archive size mismatch")
    log("ARCHIVES_VERIFIED")
    return rows


def freeze_hash() -> str:
    return sha256_file(R2A / "manifests" / "r2a_frozen_protocol.yaml")


def write_revision(availability: list[dict]) -> None:
    payload = {
        "note": "Content hashes recorded after download and before Part B scores. Scientific settings remain the initial freeze.",
        "initial_freeze_sha256": freeze_hash(),
        "availability": availability,
    }
    write_json(R2A / "manifests" / "r2a_freeze_revision.json", payload)


def wait_for_probes(deadline_s: int = 3 * 60 * 60, stall_s: int = 15 * 60) -> None:
    partial = R2A.parents[1] / "datasets" / "VISION" / "native" / "partial"
    last = {}
    stall_since = time.time()
    end = time.time() + deadline_s
    while time.time() < end:
        ready = all(outdoor_path(device).exists() for device in DEVICES)
        if ready:
            log("OUTDOOR_FILES_PRESENT")
            return
        sizes = {}
        if partial.exists():
            for path in partial.glob("*.part"):
                sizes[path.name] = path.stat().st_size
        if sizes != last and sizes:
            last = dict(sizes)
            stall_since = time.time()
            log("OUTDOOR_PARTIAL " + json.dumps(sizes))
        elif time.time() - stall_since > stall_s and not sizes:
            log("OUTDOOR_DOWNLOAD_STALLED")
            return
        time.sleep(30)
    log("OUTDOOR_WAIT_DEADLINE")


def collect_manifests(archives: dict, part_b: dict) -> None:
    import prnu_adapter
    write_json(R2A / "manifests" / "third_party_implementation_manifest.json", prnu_adapter.source_manifest())
    write_json(R2A / "manifests" / "rgb_conversion_manifest.json", {
        **CONVERSION,
        "numpy": np.__version__,
        "implementation": "research/R2A/src/color.py",
    })
    availability = part_b.get("availability", [])
    write_csv(R2A / "results" / "source_registration_manifest.csv", availability)
    independence = []
    resource_rows = []
    for row in availability:
        independence.append({
            "device": row["device"],
            "flat_name": row["flat_name"],
            "outdoor_name": row["outdoor_name"],
            "names_differ": row["flat_name"] != row["outdoor_name"],
            "hashes_differ": row.get("distinct_from_flat"),
            "flat_sha256": row["flat_sha256"],
            "outdoor_sha256": row.get("outdoor_sha256"),
        })
        resource_rows.append({
            "device": row["device"],
            "role": "outdoor_probe",
            "available": row["available"],
            "compatible": row.get("compatible"),
            "sha256": row.get("outdoor_sha256"),
            "url": row["outdoor_url"],
        })
    write_csv(R2A / "results" / "reference_probe_independence.csv", independence)
    write_csv(R2A / "results" / "native_resource_availability.csv", resource_rows)
    seeds = []
    decoded = R2A / "results" / "decoded"
    if decoded.exists():
        for path in sorted(decoded.glob("*.json")):
            payload = json.loads(path.read_text())
            for frame in payload.get("frames", []):
                seeds.append({"stream": path.stem, **{key: frame.get(key) for key in ("presentation_index", "effective_seed", "film_grain_present", "base_sha256", "grain_enabled_sha256", "base_equals_grain_enabled")}})
    (R2A / "results" / "effective_seed_manifest.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in seeds), encoding="utf-8"
    )
    controls = []
    for row in seeds:
        if "_E0" in row["stream"] or row["stream"].endswith("_E0"):
            controls.append(row)
    # Reference E0 streams are named device_encoder_E0.
    e0_rows = [row for row in seeds if row["stream"].split("_")[-1] == "E0" or "_E0_" in row["stream"] or row["stream"].endswith("E0")]
    write_csv(R2A / "results" / "negative_control_results.csv", e0_rows or [{"note": "no E0 rows"}])
    residual_rows = []
    stage_dir = R2A / "arrays" / "stages"
    if stage_dir.exists():
        for path in sorted(stage_dir.glob("*_off.npz")):
            on_path = path.with_name(path.name.replace("_off.npz", "_on.npz"))
            if not on_path.exists():
                continue
            off = np.load(path)
            on = np.load(on_path)
            for stage in ("W0", "W1", "W2"):
                if stage not in off.files:
                    continue
                for index in range(off[stage].shape[0]):
                    delta = on[stage][index].astype(np.float64) - off[stage][index].astype(np.float64)
                    residual_rows.append({
                        "stream": path.name[:-8],
                        "stage": stage,
                        "frame": index,
                        "energy_off": float(np.sum(np.square(off[stage][index].astype(np.float64)))),
                        "energy_on": float(np.sum(np.square(on[stage][index].astype(np.float64)))),
                        "delta_energy": float(np.sum(np.square(delta))),
                        "delta_mean_abs": float(np.mean(np.abs(delta))),
                    })
    write_csv(R2A / "results" / "residual_stage_results.csv", residual_rows[:5000] if False else residual_rows)
    frames = []
    canonical = R2A / "arrays" / "canonical"
    if canonical.exists():
        for path in sorted(canonical.glob("*.yuv")):
            raw = path.read_bytes()
            count = len(raw) // (320 * 240 * 3 // 2)
            frames.append({"file": path.name, "frames": count, "sha256": sha256_file(path)})
    write_csv(R2A / "results" / "canonical_frame_manifest.csv", frames)
    encodes = []
    record = R2A / "results" / "encoding_records.json"
    if record.exists():
        encodes = json.loads(record.read_text())
    write_csv(R2A / "results" / "encoding_manifest.csv", encodes or [{"note": "no outdoor encodes"}])
    write_csv(R2A / "results" / "decoder_output_manifest.csv", seeds[:1] and [{
        "decoded_json_files": len(list(decoded.glob('*.json'))) if decoded.exists() else 0,
        "seed_records": len(seeds),
    }] or [{"decoded_json_files": 0}])
    factorial = []
    for name in ("archived_factorial_contrasts.csv", "independent_factorial_contrasts.csv"):
        path = R2A / "results" / name
        if path.exists() and path.stat().st_size:
            with path.open(encoding="utf-8") as handle:
                factorial.extend(list(csv.DictReader(handle)))
    write_csv(R2A / "results" / "decoder_factorial_contrasts.csv", factorial)
    write_json(R2A / "results" / "historical_archive_identity.json", archives)


def interpret(part_b: dict) -> dict:
    def rows(name):
        path = R2A / "results" / name
        if not path.exists() or path.stat().st_size == 0:
            return []
        with path.open(encoding="utf-8") as handle:
            return list(csv.DictReader(handle))

    medians = []
    for row in rows("archived_cross_device_scores.csv"):
        if row.get("row_kind") == "same_position_median_ncc" and row.get("condition_a") == "C" and row.get("stage") == "W2" and row.get("category") == "same_position_equal_seed":
            medians.append(row)
    retained = []
    for encoder in ("svt", "aom"):
        for pair in (("D01", "D02"), ("D04", "D06"), ("D07", "D08")):
            on = next((row for row in medians if row["encoder"] == encoder and row["device_a"] == pair[0] and row["mode_a"] == "on" and row["mode_b"] == "on"), None)
            off = next((row for row in medians if row["encoder"] == encoder and row["device_a"] == pair[0] and row["mode_a"] == "off" and row["mode_b"] == "off"), None)
            on_v = float(on["ncc"]) if on and on["ncc"] else None
            off_v = float(off["ncc"]) if off and off["ncc"] else None
            flag = on_v is not None and off_v is not None and on_v > 0.10 and on_v > 5 * abs(off_v)
            retained.append({"encoder": encoder, "pair": pair[0] + "_" + pair[1], "on": on_v, "off": off_v, "h1_numeric_rule": flag})
    rankings = [row for row in rows("genuine_device_rankings.csv") if row.get("workflow") == "F2" and row.get("frames") == "48" and row.get("score") == "pce_peak" and row.get("reference_kind") == "N" and row.get("probe_kind") == "N"]
    unique = sum(row.get("ranked_first") == "True" for row in rankings)
    genuine_scores = [float(row["genuine_score"]) for row in rankings if row.get("genuine_score")]
    impostor_scores = [float(row["max_impostor"]) for row in rankings if row.get("max_impostor")]
    baseline_limited = True
    if rankings:
        median_g = float(np.median(genuine_scores)) if genuine_scores else None
        median_i = float(np.median(impostor_scores)) if impostor_scores else None
        baseline_limited = unique < min(4, len(rankings)) or median_g is None or median_i is None or not (median_g > median_i)
    else:
        median_g = median_i = None
    ready = part_b.get("ready", [])
    status = "R2A_COMPLETE_PENDING_PI_AUDIT" if len(ready) == 6 else "R2A_PARTIAL_PENDING_PI_DECISION"
    return {
        "status": status,
        "ready_devices": ready,
        "h1_cells": retained,
        "h1_any_retained": any(item["h1_numeric_rule"] for item in retained),
        "native_unique_rank1": unique,
        "native_median_genuine_pce_peak": median_g,
        "native_median_max_impostor_pce_peak": median_i,
        "baseline_status": "BASELINE_LIMITED" if baseline_limited or not rankings else "NATIVE_BASELINE_SEPARATES",
        "decision_level": "not_interpretable_without_a_separating_native_baseline" if baseline_limited or not rankings else "compare GG and BB ranks in genuine_device_rankings.csv",
    }


def run_pytest() -> dict:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC)
    completed = subprocess.run(
        [sys.executable, "-m", "pytest", str(R2A / "tests" / "test_r2a.py"), "-q"],
        cwd=str(R2A), capture_output=True, text=True, env=env,
    )
    (R2A / "logs" / "pytest.txt").write_text(completed.stdout + "\n" + completed.stderr, encoding="utf-8")
    return {"returncode": completed.returncode, "stdout": completed.stdout[-2000:], "stderr": completed.stderr[-2000:]}


def handoff(summary: dict) -> dict:
    primary = R2A.parents[1] / "PRIV12_R2A_PI_HANDOFF.zip"
    include_roots = [
        R2A / "src", R2A / "tests", R2A / "configs", R2A / "manifests", R2A / "results",
        R2A / "reports", R2A / "figures", R2A / "witnesses", R2A / "bitstreams",
        R2A / "fingerprints", R2A / "arrays" / "canonical", R2A / "logs",
        R2A / "third_party",
    ]
    skip_parts = {"ivf", "sources", "__pycache__", "rejected"}
    records = []
    with zipfile.ZipFile(primary, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for root in include_roots:
            if not root.exists():
                continue
            for path in root.rglob("*"):
                if not path.is_file():
                    continue
                if any(part in skip_parts for part in path.parts) or path.suffix == ".pyc":
                    continue
                rel = path.relative_to(R2A.parents[1])
                data = path.read_bytes()
                info = zipfile.ZipInfo(str(rel))
                info.compress_type = zipfile.ZIP_DEFLATED
                archive.writestr(info, data)
                records.append(str(rel) + "  " + hashlib.sha256(data).hexdigest())
        archive.writestr("research/R2A/SHA256SUMS", "\n".join(records) + "\n")
    digest = sha256_file(primary)
    primary.with_suffix(primary.suffix + ".sha256").write_text(digest + "  " + primary.name + "\n", encoding="utf-8")
    desktop = Path("outputs/export") / primary.name
    shutil.copy2(primary, desktop)
    shutil.copy2(primary.with_suffix(primary.suffix + ".sha256"), desktop.with_suffix(desktop.suffix + ".sha256"))
    bad = primary.with_suffix(primary.suffix + ".sha256")
    # zip crc test
    with zipfile.ZipFile(primary) as archive:
        broken = archive.testzip()
    if broken:
        raise RuntimeError("zip crc failed at " + broken)
    return {"path": str(primary), "bytes": primary.stat().st_size, "sha256": digest, "desktop": str(desktop)}


def main() -> None:
    started = time.time()
    log("R2A_START")
    expected = (R2A / "manifests" / "r2a_freeze_sha256.txt").read_text().split()[0]
    if freeze_hash() != expected:
        raise RuntimeError("initial freeze changed before execution")
    archives = verify_archives()
    write_json(R2A / "logs" / "environment.json", {
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
    })
    part_a_marker = R2A / "results" / "archived_fingerprint_scores.csv"
    if not part_a_marker.exists():
        from part_a import run_part_a
        run_part_a()
    else:
        log("PART_A_RESUME_SKIP")
    # The first process already waited through the registered window. At the restart the
    # official server was transferring at a few hundred bytes per second and then timing out.
    # This confirmation window records that the missing files are still absent, then scores
    # the devices whose outdoor recordings are already valid.
    wait_for_probes(deadline_s=90, stall_s=30)
    from part_b import prepare
    from part_b_score import score
    prepared = prepare(write_revision)
    part_b = {"ready": prepared["ready"], "availability": prepared["availability"]}
    if prepared["ready"] and not (R2A / "results" / "independent_capture_fingerprint_scores.csv").exists():
        score(prepared["ready"])
    elif prepared["ready"]:
        log("PART_B_RESUME_SKIP")
    collect_manifests(archives, part_b)
    from figures import make_figures
    figures = make_figures()
    tests = run_pytest()
    summary = interpret(part_b)
    summary.update({
        "elapsed_seconds": time.time() - started,
        "figures": figures,
        "pytest": tests,
        "archives": archives,
        "freeze_sha256": expected,
    })
    write_json(R2A / "results" / "r2a_summary.json", summary)
    write_json(R2A / "results" / "correctness_test_results.json", tests)
    package = handoff(summary)
    summary["handoff"] = package
    write_json(R2A / "results" / "r2a_summary.json", summary)
    log("R2A_DONE " + summary["status"] + " " + package["sha256"])


if __name__ == "__main__":
    main()
