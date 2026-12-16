#!/usr/bin/env python3
"""Public execution routes for the registered experiment families.

``--replay`` recomputes numerical results from registered arrays or from
the registered coordinate and identity checks. ``--execute`` is full-media
reproduction. ``--all`` runs every family's numerical replay and records
whether media inputs are present. It does not encode video.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

FAMILIES = (
    "mechanism",
    "spatial_origin",
    "encoder_generalization",
    "independent_devices",
    "temporal_origin",
    "score_projection",
    "template_ablation",
)

ROUTE_TEXT = {
    "mechanism": "replay runs the synthetic mechanism tests; execute runs the VISION correctness test",
    "spatial_origin": "replay checks the registered spatial coordinate convention; execute does not relaunch the reference-tree search",
    "encoder_generalization": "replay checks the registered libaom 3.12.1 identity; execute does not encode with another version",
    "independent_devices": "replay recomputes conditional template support from the stored fingerprints",
    "temporal_origin": "replay recomputes the stored temporal tables; execute encodes, scores, contrasts, and compares",
    "score_projection": "replay recomputes the fixed-location projection from stored fingerprints and templates",
    "template_ablation": "replay recomputes the template-subspace diagnostic from stored fingerprints and templates",
}


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_report(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    print(f"wrote {path}")


def check_config() -> None:
    from decoder_grain_forensics import configure

    configure(ROOT)
    from r8b.common import (
        CROP_H,
        CROP_W,
        FPS,
        FRAME_END,
        GEOMETRY,
        LONG_FRAMES,
        PHASE_SEEDS,
        PRIMARY_THRESHOLD,
        RESET_FRAMES,
        SKIP_FRAMES,
        SUPPORT_THRESHOLD,
        THRESHOLDS,
        WINDOW_FRAMES,
    )

    expected = {
        "long_frames": LONG_FRAMES,
        "reset_frames": RESET_FRAMES,
        "window_frames": WINDOW_FRAMES,
        "skip_frames": SKIP_FRAMES,
        "frame_end": FRAME_END,
        "fps": FPS,
        "geometry": list(GEOMETRY),
        "crop": [CROP_W, CROP_H],
        "support_threshold": SUPPORT_THRESHOLD,
        "pce_thresholds": list(THRESHOLDS),
        "primary_pce_threshold": PRIMARY_THRESHOLD,
        "phase_seed_first": PHASE_SEEDS[0],
        "phase_seed_last": PHASE_SEEDS[-1],
    }
    text = (ROOT / "configs" / "experiments" / "temporal_origin.yaml").read_text(encoding="utf-8")
    for key, value in expected.items():
        rendered = str(value).replace("'", "")
        if f"{key}:" not in text:
            raise SystemExit(f"config is missing {key}")
        if str(value) not in text and rendered not in text:
            raise SystemExit(f"config value for {key} does not match the implementation ({value})")
    print("temporal-origin configuration matches the implementation")


def vision_rows(original: Path | None = None) -> list[dict]:
    module = load_module("dgf_vision_sources", ROOT / "research" / "R0" / "scripts" / "download_sources.py")
    directory = original or (ROOT / "research" / "R0" / "resources" / "original")
    rows = []
    for device, category, name, size in module.registered_tasks():
        path = directory / name
        rows.append(
            {
                "device": device,
                "category": category,
                "filename": name,
                "expected_bytes": size,
                "present": path.is_file() and path.stat().st_size == size,
            }
        )
    return rows


def missing_vision(original: Path | None = None) -> list[str]:
    return [f"{row['filename']} ({row['expected_bytes']} bytes)" for row in vision_rows(original) if not row["present"]]


def _read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _norm(value: str) -> str:
    text = (value or "").strip()
    lowered = text.lower()
    if lowered in {"true", "1"}:
        return "true"
    if lowered in {"false", "0"}:
        return "false"
    return text


def compare_registered(generated_dir: Path, reference_dir: Path) -> dict:
    """Compare newly written temporal tables with the registered tables.

    The registered files are only read. Numerical disagreement is reported
    and is not written back over the reference.
    """
    specs = (
        (
            "observed_hypothesis_scores.csv",
            ("recording_id", "window", "condition", "representation", "hypothesis"),
            ("status",),
            ("primary_score",),
        ),
        (
            "temporal_origin_contrasts.csv",
            ("reference_id", "probe_id", "contrast", "support"),
            ("matched_exceeds_mismatched", "matched_label", "mismatched_label"),
            ("paired_difference", "matched_joint"),
        ),
        (
            "matched_content_reversal.csv",
            ("recording_id", "condition"),
            ("matched_content_hypothesis_reversal",),
            (),
        ),
    )
    tables = {}
    for filename, keys, labels, numbers in specs:
        generated = generated_dir / filename
        reference = reference_dir / filename
        if not generated.is_file() or not reference.is_file():
            tables[filename] = {
                "generated": generated.is_file(),
                "reference": reference.is_file(),
                "agreement": False,
            }
            continue
        left = {_key(row, keys): row for row in _read_csv(generated)}
        right = {_key(row, keys): row for row in _read_csv(reference)}
        label_mismatches = 0
        numeric_mismatches = 0
        max_abs = 0.0
        for key in sorted(set(left) & set(right)):
            for field in labels:
                if _norm(left[key].get(field, "")) != _norm(right[key].get(field, "")):
                    label_mismatches += 1
            for field in numbers:
                try:
                    difference = abs(float(left[key][field]) - float(right[key][field]))
                except (KeyError, TypeError, ValueError):
                    numeric_mismatches += 1
                    continue
                max_abs = max(max_abs, difference)
                if difference > 1e-8:
                    numeric_mismatches += 1
        only_generated = len(set(left) - set(right))
        only_reference = len(set(right) - set(left))
        tables[filename] = {
            "generated_rows": len(left),
            "reference_rows": len(right),
            "rows_only_in_generated": only_generated,
            "rows_only_in_reference": only_reference,
            "label_mismatches": label_mismatches,
            "numeric_mismatches": numeric_mismatches,
            "max_abs_error": max_abs,
            "agreement": not any((only_generated, only_reference, label_mismatches, numeric_mismatches)),
        }
    return {
        "reference_directory_modified": False,
        "tables": tables,
        "agreement": all(item.get("agreement") for item in tables.values()),
    }


def _key(row: dict, fields: tuple[str, ...]) -> tuple:
    return tuple(row.get(field, "") for field in fields)


def mechanism_replay() -> dict:
    command = [
        sys.executable,
        "-m",
        "pytest",
        "-o",
        "addopts=",
        "-q",
        "research/R0/tests/test_correctness.py",
        "-k",
        "not test_03_frame_extraction_crop_geometry",
    ]
    completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        raise SystemExit((completed.stdout + completed.stderr)[-2000:])
    rows = vision_rows()
    present = sum(row["present"] for row in rows)
    return {
        "family": "mechanism",
        "mode": "numerical_replay",
        "category": "A",
        "synthetic_tests": "passed",
        "vision_media_test": "not included in numerical replay",
        "vision_files_present": f"{present}/{len(rows)}",
        "media_category": "D" if present < len(rows) else "C",
        "media_command": "python scripts/run_experiments.py --family mechanism --execute",
    }


def mechanism_execute() -> dict:
    missing = missing_vision()
    if missing:
        raise SystemExit(
            "VISION inputs are missing, so the mechanism correctness test was not run.\n"
            + "\n".join(f"missing {name}" for name in missing)
        )
    command = [
        sys.executable,
        "-m",
        "pytest",
        "-o",
        "addopts=",
        "-rs",
        "research/R0/tests/test_correctness.py",
    ]
    completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=False)
    text = completed.stdout + completed.stderr
    if completed.returncode != 0 or " skipped" in text:
        raise SystemExit(text[-2000:] or "VISION correctness test did not pass without skips")
    return {"family": "mechanism", "mode": "full_media", "category": "B", "vision_files_present": "12/12"}


def spatial_replay() -> dict:
    from decoder_grain_forensics import configure

    configure(ROOT)
    from pce_scores import signed_shift
    from r6cd.correction import index_from_shift

    failures = []
    for length in (384, 640, 1080):
        for index in (0, 1, length // 2, length // 2 + 1, length - 1):
            shift = -signed_shift(index, length)
            if index_from_shift(shift, length) != index:
                failures.append(f"{index},{length}")
    if failures:
        raise SystemExit(f"spatial coordinate roundtrip failed: {failures}")
    text = (ROOT / "configs" / "experiments" / "temporal_origin.yaml").read_text(encoding="utf-8")
    supports = ("FULL_CENTER", "FULL_COMMON_ORIGIN")
    for name in supports:
        if name not in text:
            raise SystemExit(f"registered spatial support {name} is missing from the experiment config")
    reference = ROOT / "research" / "R8B" / "results" / "temporal_origin_contrasts.csv"
    if not reference.is_file():
        raise SystemExit(f"missing reference table {reference.relative_to(ROOT)}")
    return {
        "family": "spatial_origin",
        "mode": "numerical_replay",
        "category": "A",
        "coordinate_failures": 0,
        "supports": list(supports),
        "media_category": "C",
        "media_note": (
            "The preserved full-search implementation is research/R6B1/src/r6b1/pipeline.py. "
            "It writes the reference tree, so this entrypoint does not relaunch it."
        ),
    }


def mach_o(path: Path) -> bool:
    header = path.read_bytes()[:4]
    return header in {
        b"\xfe\xed\xfa\xce",
        b"\xce\xfa\xed\xfe",
        b"\xfe\xed\xfa\xcf",
        b"\xcf\xfa\xed\xfe",
        b"\xca\xfe\xba\xbe",
    }


def encoder_replay() -> dict:
    identity = json.loads((ROOT / "toolchain" / "libaom" / "3.12.1" / "identity.json").read_text(encoding="utf-8"))
    if identity.get("version") != "3.12.1":
        raise SystemExit("registered libaom identity is not 3.12.1")
    binary = ROOT / "toolchain" / "libaom" / "3.12.1" / "bin" / "aomenc"
    if not binary.is_file():
        raise SystemExit("bundled aomenc 3.12.1 is missing")
    apple = mach_o(binary)
    executed = False
    version_line = ""
    if sys.platform == "darwin" and apple:
        completed = subprocess.run([str(binary), "--help"], capture_output=True, text=True, check=False)
        text = (completed.stdout or "") + (completed.stderr or "")
        version_line = next((line.strip() for line in text.splitlines() if "AV1 Encoder" in line), "")
        if "3.12.1" not in version_line:
            raise SystemExit(f"bundled aomenc did not report 3.12.1: {version_line or text[-400:]}")
        executed = True
    return {
        "family": "encoder_generalization",
        "mode": "numerical_replay",
        "category": "A",
        "version": "3.12.1",
        "registered_binary_is_mach_o": apple,
        "executed_on_this_platform": executed,
        "version_line": version_line,
        "cross_platform_reproduction_established": False,
        "media_category": "C",
        "media_note": (
            "Historical encoder-generalization media remains under research/R6CD. "
            "scripts/build_libaom_3_12_1.sh builds 3.12.1 without substituting a newer release. "
            "That build does not by itself reproduce the registered bitstreams."
        ),
    }


def _verify():
    return load_module("dgf_verify_results", ROOT / "scripts" / "verify_results.py")


def independent_replay() -> dict:
    verify = _verify()
    verify.stage_temporal(ROOT / "outputs" / "numerical_replay")
    report = verify.independent_ccev()
    report.update(
        {
            "family": "independent_devices",
            "mode": "numerical_replay",
            "category": "A",
            "media_category": "C",
            "media_note": "The preserved media runner is research/R6E/src/r6e/pipeline.py. It writes the reference tree and is not relaunched here.",
        }
    )
    return report


def temporal_replay() -> dict:
    report = _verify().temporal_replay()
    report.update(
        {
            "family": "temporal_origin",
            "mode": "numerical_replay",
            "category": "A",
            "media_category": "C",
            "media_command": "python scripts/run_experiments.py --family temporal_origin --execute --output-root outputs/media",
        }
    )
    return report


def projection_replay(output: Path) -> dict:
    from decoder_grain_forensics.projection import replay

    report = replay(ROOT)
    if not report.get("passed"):
        raise SystemExit(f"projection replay failed: {json.dumps(report, sort_keys=True)}")
    report.update({"family": "score_projection", "mode": "numerical_replay", "category": "A", "media_category": "C", "output": str(output)})
    return report


def ablation_replay(output: Path) -> dict:
    from decoder_grain_forensics.ablation import replay

    report = replay(ROOT, output / "template_ablation")
    if not report.get("passed"):
        raise SystemExit(f"template-subspace replay failed: {json.dumps(report, sort_keys=True)}")
    report.update({"family": "template_ablation", "mode": "numerical_replay", "category": "A", "media_category": "C"})
    return report


def run_replay(family: str, output: Path) -> dict:
    if family == "mechanism":
        return mechanism_replay()
    if family == "spatial_origin":
        return spatial_replay()
    if family == "encoder_generalization":
        return encoder_replay()
    if family == "independent_devices":
        return independent_replay()
    if family == "temporal_origin":
        return temporal_replay()
    if family == "score_projection":
        return projection_replay(output)
    if family == "template_ablation":
        return ablation_replay(output)
    raise SystemExit(f"unknown family {family}")


def temporal_media(output: Path) -> None:
    manifest = output / "results" / "canonical_recordings.json"
    if not manifest.is_file():
        raise SystemExit(
            "Canonical inputs are not in the output directory. "
            "Run python scripts/prepare_data.py --execute --output-root "
            f"{output} first."
        )
    if "r8b.common" in sys.modules and os.environ.get("DGF_OUTPUT") != str(output.resolve()):
        os.execv(
            sys.executable,
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--family",
                "temporal_origin",
                "--execute",
                "--output-root",
                str(output),
            ],
        )
    from decoder_grain_forensics import configure

    configure(ROOT, output=output)
    from r8b.analysis import leave_one_device_out, pair_tables, reversal_rows, seed_validation
    from r8b.common import RESULTS, mark_start, write_csv, write_json
    from r8b.hypotheses import bundles
    from r8b.media import encode_and_fingerprint
    from r8b.run import _flatten, _score

    sources = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(sources, list) or not sources:
        raise SystemExit("canonical_recordings.json does not contain recordings")
    for source in sources:
        required = ("recording_id", "device_key", "role", "canonical_long_path", "canonical_reset_path")
        missing = [name for name in required if source.get(name) in (None, "")]
        if missing:
            raise SystemExit(f"{source.get('recording_id', '<unknown>')} is missing {', '.join(missing)}")
        for name in ("canonical_long_path", "canonical_reset_path"):
            if not Path(source[name]).is_file():
                raise SystemExit(f"missing canonical input {source[name]}")
    mark_start()
    encoded = encode_and_fingerprint(sources)
    signature = []
    for recording in encoded["recordings"]:
        for row in recording.get("fingerprints", []):
            signature.append(f"{row.get('fingerprint_id')}:{row.get('sha256')}")
    signature.sort()
    verification_path = RESULTS / "verification.json"
    if verification_path.is_file() and (RESULTS / "observed_hypothesis_scores.csv").is_file():
        previous = json.loads(verification_path.read_text(encoding="utf-8"))
        if previous.get("fingerprint_signature") == signature:
            print("continuation: reused encoded fingerprints and existing scores")
            summary = {key: value for key, value in previous.items() if key != "fingerprint_signature"}
            print(json.dumps(summary, indent=2, sort_keys=True))
            return
    fingerprints, windows, encoders = _flatten(encoded)
    labeled, isolation = _score(fingerprints, bundles())
    seeds = seed_validation(encoded["recordings"])
    pairs, contrasts = pair_tables(fingerprints, sources)
    reversals = reversal_rows(labeled, sources)
    write_csv(RESULTS / "encoder_manifest.csv", encoders)
    write_csv(RESULTS / "window_manifest.csv", [row for row in windows if row.get("representation") != "GRAIN_SUMMARY"])
    write_csv(RESULTS / "grain_difference_summary.csv", [row for row in windows if row.get("representation") == "GRAIN_SUMMARY"])
    write_csv(RESULTS / "observed_hypothesis_scores.csv", labeled)
    write_csv(RESULTS / "pair_cfea_scores.csv", pairs)
    write_csv(RESULTS / "temporal_origin_contrasts.csv", contrasts)
    write_csv(RESULTS / "matched_content_reversal.csv", reversals)
    write_csv(RESULTS / "leave_one_device_out.csv", leave_one_device_out(contrasts))
    write_csv(RESULTS / "seed_validation.csv", seeds)
    comparison = compare_registered(RESULTS, ROOT / "research" / "R8B" / "results")
    verification = {
        "family": "temporal_origin",
        "mode": "full_media",
        "category": "B" if comparison["agreement"] else "generated_not_identical_to_reference",
        "recordings": len(encoded["recordings"]),
        "fingerprints": len(fingerprints),
        "hypothesis_scores": len(labeled),
        "contrast_rows": len(contrasts),
        "reversal_rows": len(reversals),
        "isolation_mode": isolation.get("mode"),
        "reference_comparison": comparison,
        "fingerprint_signature": signature,
    }
    write_json(RESULTS / "reference_comparison.json", comparison)
    write_json(verification_path, verification)
    summary = {key: value for key, value in verification.items() if key != "fingerprint_signature"}
    print(json.dumps(summary, indent=2, sort_keys=True))


def refuse_reference_write(family: str, note: str) -> None:
    raise SystemExit(
        f"{family} full-media execution is not started from this entrypoint. {note} "
        "Use --replay for the numerical route. Generated files from --replay stay under outputs/."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a registered numerical replay or a full-media route.")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--check-config", action="store_true")
    parser.add_argument("--family", choices=FAMILIES)
    parser.add_argument("--replay", action="store_true", help="Recompute from registered arrays or registered checks.")
    parser.add_argument("--execute", action="store_true", help="Run the full-media route where one is implemented.")
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None, help="Alias of --output-root.")
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run the numerical replay for every family. This does not encode video.",
    )
    args = parser.parse_args()
    if args.output_root is not None and args.output is not None and args.output_root != args.output:
        raise SystemExit("output root was given two different paths")
    if args.replay and args.execute:
        raise SystemExit("choose either --replay or --execute")
    default_output = ROOT / "outputs" / ("media" if args.execute and args.family == "temporal_origin" else "replay")
    args.output = args.output_root or args.output or default_output
    if args.list or not any((args.check_config, args.family, args.all)):
        for name in FAMILIES:
            print(f"{name}\t{ROUTE_TEXT[name]}")
    if args.check_config:
        check_config()
    if args.all and not args.family:
        check_config()
        report = {}
        for name in FAMILIES:
            print(f"replay {name}", flush=True)
            report[name] = run_replay(name, args.output)
        write_report(args.output / "family_report.json", report)
        return
    if args.family and args.execute:
        if args.family == "temporal_origin":
            temporal_media(args.output)
            return
        if args.family == "mechanism":
            write_report(args.output / "mechanism_execute.json", mechanism_execute())
            return
        if args.family == "spatial_origin":
            refuse_reference_write(args.family, spatial_replay()["media_note"])
        if args.family == "encoder_generalization":
            refuse_reference_write(args.family, encoder_replay()["media_note"])
        if args.family == "independent_devices":
            refuse_reference_write(args.family, "The preserved runner is research/R6E/src/r6e/pipeline.py and it writes the reference tree.")
        refuse_reference_write(args.family, "This family is a numerical diagnostic. Its operational route is --replay.")
    if args.family and (args.replay or not args.execute):
        if not args.replay:
            print(ROUTE_TEXT[args.family])
            print("Numerical replay: add --replay. Full-media reproduction: add --execute.")
            return
        write_report(args.output / f"{args.family}.json", run_replay(args.family, args.output))


if __name__ == "__main__":
    main()
