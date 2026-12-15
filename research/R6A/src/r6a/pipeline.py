"""R6A feasibility pilot. Target scores are computed only after the pre-outcome freeze."""

from __future__ import annotations

import shutil
import subprocess
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .access import SeparationGate
from .checks import (
    MANDATORY_TEST_ORDER,
    test_deterministic_generation,
    test_disjointness,
    test_fingerprint_identity,
    test_fixed_coordinates,
    test_fixture_independence,
    test_freeze_integrity,
    test_gate_calculation,
    test_hidden_fixture_invariance,
    test_historical_archives,
    test_historical_immutability,
    test_input_isolation,
    test_normalization,
    test_rank_and_ties,
    test_recurrence,
    test_reference_probe_accounting,
    test_registered_parameters,
    test_signed_projection,
    test_zero_norm,
)
from .cohort import (
    comparison_pairs,
    fingerprint_path,
    primary_banks,
    recording_rows,
)
from .common import (
    BUILD,
    CONFIGS,
    FIXTURES,
    LIBRARY,
    LOGS,
    MANIFESTS,
    R6A,
    REPORTS,
    RESULTS,
    ROOT,
    SRC,
    TEMPLATES,
    ensure_directories,
    fmt_float,
    sha256_bytes,
    sha256_file,
    write_csv,
    write_json,
)
from .freeze import seal_implementation, write_protocol_yaml
from .gates import completion_status, evaluate_gates
from .inference import joint_template_evidence, score_fingerprint
from .private_eval import evaluate_private
from .protocol import (
    CLIP_TO_RESTRICTED_RANGE,
    FORBIDDEN_PATH_TOKENS,
    HEIGHT,
    LIMITATIONS,
    OBSERVED_REPRESENTATION,
    REPRESENTATIONS,
    SIGNALED_AR_COEFF_SHIFT_MINUS_6,
    SIGNALED_GRAIN_SCALING_MINUS_8,
    WIDTH,
)
from .schedule import ScheduleDefect, load_historical_recurrence, schedule_blocks
from .synthesize import ImplementationBlocked, load_library, open_session, registered_params
from .template import build_template

AOMENC = "/opt/homebrew/bin/aomenc"
SESSION_IDENTITY_TOLERANCE = 1e-8


def log(message: str) -> None:
    line = f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {message}"
    print(line, flush=True)
    with (LOGS / "r6a_execution.log").open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def cell(value):
    if value is None:
        return ""
    if isinstance(value, (bool, np.bool_)):
        return "true" if bool(value) else "false"
    if isinstance(value, float):
        return fmt_float(value)
    return value


def csv_rows(rows: list[dict], fields: list[str]) -> list[dict]:
    return [{key: cell(row.get(key)) for key in fields} for row in rows]


def compile_library() -> None:
    BUILD.mkdir(parents=True, exist_ok=True)
    command = [
        "cc",
        "-O2",
        "-Wall",
        "-Wextra",
        "-fPIC",
        "-dynamiclib",
        "-I/opt/homebrew/include",
        "-o",
        str(LIBRARY),
        str(SRC / "neutral_grain.c"),
        "-L/opt/homebrew/lib",
        "-ldav1d",
        "-Wl,-rpath,/opt/homebrew/lib",
    ]
    completed = subprocess.run(command, check=False, text=True, capture_output=True)
    if completed.returncode != 0:
        raise ImplementationBlocked(completed.stderr.strip() or "neutral synthesis library failed to compile")


def write_constant_carrier(width: int, height: int, stem: str) -> dict:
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
    completed = subprocess.run(command, check=False, text=True, capture_output=True)
    if completed.returncode != 0:
        raise ImplementationBlocked(completed.stderr.strip() or f"synthetic carrier encode failed for {stem}")
    return {
        "stem": stem,
        "width": width,
        "height": height,
        "yuv": str(yuv.relative_to(ROOT)),
        "ivf": str(ivf.relative_to(ROOT)),
        "yuv_sha256": sha256_bytes(frame),
        "ivf_sha256": sha256_file(ivf),
        "command": command,
    }


def protocol_payload() -> dict:
    return {
        "project": "PRIV-12",
        "stage": "R6A",
        "method": "codec-conditioned evidence verification feasibility pilot",
        "independent_confirmation": False,
        "manuscript_writing_authorized": False,
        "cfea_modified": False,
        "dimensions": {"width": WIDTH, "height": HEIGHT},
        "neutral_luma": 128,
        "effective_decoder_parameters": {
            "bitdepth": 8,
            "num_y_points": 2,
            "y_points": [[0, 64], [255, 64]],
            "ar_coeff_lag": 0,
            "grain_scale_shift": 0,
            "scaling_shift": 8,
            "ar_coeff_shift": 6,
            "overlap_flag": 1,
            "clip_to_restricted_range": CLIP_TO_RESTRICTED_RANGE,
            "signaled_grain_scaling_minus_8": SIGNALED_GRAIN_SCALING_MINUS_8,
            "signaled_ar_coeff_shift_minus_6": SIGNALED_AR_COEFF_SHIFT_MINUS_6,
        },
        "api_mapping": "scaling_shift and ar_coeff_shift stored in the decoder are effective values. clip_to_restricted_range is 0 because the registration does not request restricted-range clipping.",
        "carrier": "One lossless synthetic constant IVF is decoded only to obtain a dav1d-allocated picture. Luma and chroma are the registered constant. Grain parameters are written by this pilot and are not read from target media.",
        "seed_schedule": {"initialization": 7391, "increment": 3381, "modulus": 65536, "zero_replacement": 7391, "source": "research/R1B/src/common.py recurrence"},
        "wrong_schedule_offsets": list(range(128, 1921, 128)),
        "aggregation": "Per frame, subtract the spatial mean and divide by the L2 norm. Average the registered session, then mean-center and L2-normalize. A reference bank repeats the same session start twice.",
        "score": "q(K,U)=inner(L(K),U)/norm(L(K)); UNDEFINED when the centered fingerprint norm is zero.",
        "witness": "positive unique rank one requires q_primary>0 and q_primary strictly above every registered wrong-schedule score.",
        "gates": {
            "A": "information integrity is mandatory",
            "B": "at least 5 of 6 grain-on banks have a positive unique rank-one witness",
            "C": "at least 5 of 6 banks have q(G)>q(B)",
            "D": "at most 1 of 6 native banks and at most 1 of 6 grain-off banks have such a witness; E0 is reported separately",
            "E": "at least 5 valid changes, positive alignment in at least 5 of 6, median directional energy at least 0.10",
            "F": "all mandatory correctness controls pass",
        },
        "target_scores_included": False,
        "scientific_limitations": list(LIMITATIONS),
    }


def identity_rows(gate: SeparationGate) -> list[dict]:
    rows = []
    seen = set()
    entries = []
    for bank in primary_banks():
        entries.append((bank["bank_id"], bank["device"], "primary_bank", bank["kind"], bank["stem"], bank["suffix"], bank["sessions"]))
    for recording in recording_rows():
        entries.append((recording["recording_id"], recording["device"], "recording", recording["recording"], recording["stem"], recording["suffix"], 1))
    for bank_id, device, role, kind, stem, suffix, sessions in entries:
        for representation in REPRESENTATIONS:
            path = fingerprint_path(stem, representation, suffix)
            relative = path.relative_to(ROOT).as_posix()
            if relative in seen:
                continue
            seen.add(relative)
            array = gate.load_fingerprint(path, "identity")
            rows.append(
                {
                    "bank_id": bank_id,
                    "device": device,
                    "role": role,
                    "kind": kind,
                    "representation": representation,
                    "sessions": sessions,
                    "relative_path": relative,
                    "sha256": sha256_file(path),
                    "bytes": path.stat().st_size,
                    "shape": f"{array.shape[0]}x{array.shape[1]}",
                    "dtype": str(array.dtype),
                    "primary_inference_bank": role == "primary_bank",
                }
            )
            del array
    if len(rows) != 40:
        raise ImplementationBlocked(f"expected 40 M02 primary fingerprint files, found {len(rows)}")
    return rows


def build_templates(session, blocks: list[dict]) -> tuple[dict, list[dict], dict]:
    templates_by_sessions = {1: [], 2: []}
    manifest = []
    saved_hashes = {}
    for block in blocks:
        built = {}
        for sessions in (1, 2):
            template = build_template(session, block["seeds"], sessions)
            built[sessions] = template
        difference = float(np.max(np.abs(built[1] - built[2])))
        if not np.isfinite(difference) or difference > SESSION_IDENTITY_TOLERANCE:
            raise ImplementationBlocked(
                f"restarted two-session template at offset {block['offset']} differs by {difference}"
            )
        for sessions in (1, 2):
            filename = f"U_{block['template_id']}_s{sessions}.npy"
            path = TEMPLATES / filename
            if sessions == 2 and np.array_equal(built[1], built[2]):
                path = TEMPLATES / f"U_{block['template_id']}_s1.npy"
                template = built[1]
            else:
                template = built[sessions]
                np.save(path, np.asarray(template, dtype=np.float64))
            digest = sha256_file(path)
            relative = path.relative_to(ROOT).as_posix()
            saved_hashes[relative] = digest
            manifest.append(
                {
                    "template_id": block["template_id"],
                    "schedule_offset": block["offset"],
                    "role": block["role"],
                    "sessions": sessions,
                    "relative_path": relative,
                    "sha256": digest,
                    "l2_norm": float(np.linalg.norm(template)),
                    "spatial_mean": float(template.mean()),
                    "finite": bool(np.isfinite(template).all()),
                    "session_restart_max_abs_difference": difference,
                    "bitwise_equal_to_one_session": bool(np.array_equal(built[1], built[2])),
                }
            )
            templates_by_sessions[sessions].append(template if sessions == 1 or not np.array_equal(built[1], built[2]) else built[1])
    return templates_by_sessions, manifest, saved_hashes


def blocked_summary(status: str, message: str, started: float) -> None:
    payload = {
        "status": status,
        "blocker": message,
        "independent_confirmation": False,
        "manuscript_readiness_awarded": False,
        "strong_go_awarded": False,
        "cfea_modified": False,
        "elapsed_seconds": time.time() - started,
        "scientific_limitations": list(LIMITATIONS),
    }
    write_json(RESULTS / "r6a_summary.json", payload)
    log(f"stopped {status}: {message}")


def package_handoff() -> dict:
    handoff = ROOT / "PRIV12_R6A_PI_HANDOFF.zip"
    if handoff.exists():
        handoff.unlink()
    excluded_names = {"packaging_manifest.json", handoff.name, "neutral_probe", "neutral_probe.c", "neutral_grain.o"}
    members = []
    for path in R6A.rglob("*"):
        if not path.is_file():
            continue
        if "__pycache__" in path.parts or path.suffix in {".pyc", ".o"}:
            continue
        if path.name in excluded_names:
            continue
        members.append(path)
    members = sorted(members)
    checksum_lines = []
    with zipfile.ZipFile(handoff, "w", compression=zipfile.ZIP_STORED) as archive:
        for path in members:
            arcname = path.relative_to(ROOT).as_posix()
            archive.write(path, arcname)
            checksum_lines.append(f"{sha256_file(path)}  {arcname}")
        payload = ("\n".join(checksum_lines) + "\n").encode()
        archive.writestr("SHA256SUMS", payload)
    digest = sha256_file(handoff)
    with zipfile.ZipFile(handoff) as archive:
        bad_member = archive.testzip()
        sums = archive.read("SHA256SUMS").decode().strip().splitlines()
        listed = {}
        for line in sums:
            file_hash, arcname = line.split("  ", 1)
            listed[arcname] = file_hash
            extracted = archive.read(arcname)
            if sha256_bytes(extracted) != file_hash:
                raise RuntimeError(f"handoff internal hash mismatch: {arcname}")
        if "SHA256SUMS" in listed:
            raise RuntimeError("SHA256SUMS lists itself")
        if bad_member is not None:
            raise RuntimeError(f"handoff CRC error: {bad_member}")
    desktop = Path("outputs/export") / handoff.name
    shutil.copy2(handoff, desktop)
    sidecar = desktop.with_suffix(desktop.suffix + ".sha256")
    sidecar.write_text(f"{digest}  {handoff.name}\n", encoding="utf-8")
    if sha256_file(desktop) != digest:
        raise RuntimeError("desktop handoff hash does not match the workspace handoff")
    manifest = {
        "handoff": str(handoff),
        "desktop_handoff": str(desktop),
        "sha256": digest,
        "bytes": handoff.stat().st_size,
        "members_excluding_checksum_file": len(listed),
        "crc_ok": bad_member is None,
        "scientific_summary_inside_zip_has_no_handoff_hash": True,
    }
    write_json(MANIFESTS / "packaging_manifest.json", manifest)
    return manifest


def execute() -> dict:
    started = time.time()
    ensure_directories()
    log("R6A feasibility pilot started")
    gate = SeparationGate()
    archive_test = test_historical_archives()
    write_json(RESULTS / "historical_integrity_report.json", archive_test)
    if not archive_test["passed"]:
        raise ImplementationBlocked("historical archive hash verification failed")
    identity = identity_rows(gate)
    identity_fields = [
        "bank_id", "device", "role", "kind", "representation", "sessions", "relative_path",
        "sha256", "bytes", "shape", "dtype", "primary_inference_bank",
    ]
    write_csv(RESULTS / "input_fingerprint_manifest.csv", csv_rows(identity, identity_fields), identity_fields)
    identity_test = test_fingerprint_identity(identity)
    if not identity_test["passed"]:
        raise ImplementationBlocked(f"historical fingerprint identity failed: {identity_test['evidence']['mismatches']}")

    gate.phase = "synthetic"
    write_protocol_yaml(protocol_payload())
    primary_carrier = write_constant_carrier(WIDTH, HEIGHT, "carrier_640x384")
    alternate_carrier = write_constant_carrier(160, 96, "carrier_160x96")
    compile_library()
    library = load_library()
    params = registered_params(library)
    parameter_test = test_registered_parameters(params)
    if not parameter_test["passed"]:
        raise ImplementationBlocked(f"registered decoder parameters were not represented: {params}")
    independence_test = test_fixture_independence(FIXTURES / "carrier_640x384.yuv", gate)
    if not independence_test["passed"]:
        raise ImplementationBlocked("synthetic fixture is not independent of target fingerprints")

    historical = load_historical_recurrence()
    blocks = schedule_blocks(historical.recurrence)
    recurrence_test = test_recurrence()
    disjoint_test = test_disjointness(blocks)
    if not recurrence_test["passed"] or not disjoint_test["passed"]:
        raise ScheduleDefect(f"recurrence or disjointness failed: {disjoint_test['evidence']}")
    disjoint_rows = []
    for index, left in enumerate(blocks):
        for right in blocks[index + 1 :]:
            disjoint_rows.append(
                {
                    "offset_a": left["offset"],
                    "offset_b": right["offset"],
                    "shared_seed_count": len(set(left["seeds"]).intersection(right["seeds"])),
                    "disjoint": True,
                }
            )
    write_csv(
        RESULTS / "schedule_disjointness_results.csv",
        csv_rows(disjoint_rows, ["offset_a", "offset_b", "shared_seed_count", "disjoint"]),
        ["offset_a", "offset_b", "shared_seed_count", "disjoint"],
    )

    with open_session(library, FIXTURES / "carrier_640x384.ivf") as session:
        if not session.carrier_was_constant or (session.width, session.height) != (WIDTH, HEIGHT):
            raise ImplementationBlocked(
                f"primary carrier is {session.width}x{session.height}, constant={session.carrier_was_constant}"
            )
        raw_primary = session.luma_difference(7391)
        raw_other = session.luma_difference(10772)
        np.save(FIXTURES / "seed_7391_luma_diff_int16.npy", raw_primary)
        np.save(FIXTURES / "seed_10772_luma_diff_int16.npy", raw_other)
        with open_session(library, FIXTURES / "carrier_160x96.ivf") as alternate:
            if not alternate.carrier_was_constant:
                raise ImplementationBlocked("alternate coordinate carrier did not decode to the registered constant")
            alternate_shape = (alternate.height, alternate.width)
        pattern_hashes = []
        for seed in blocks[0]["seeds"]:
            pattern = session.luma_difference(int(seed))
            pattern_hashes.append({"seed": int(seed), "sha256": sha256_bytes(pattern.tobytes())})
        templates_by_sessions, template_manifest, template_hashes = build_templates(session, blocks)
        normalization_test = test_normalization(templates_by_sessions[1] + templates_by_sessions[2])
        coordinate_test = test_fixed_coordinates((session.height, session.width), alternate_shape)
        if not normalization_test["passed"] or not coordinate_test["passed"]:
            raise ImplementationBlocked("template normalization or coordinate control failed")
        synthetic_manifest = {
            "dav1d_version": params["dav1d_version"],
            "effective_parameters": params["effective_parameters"],
            "api_mapping": protocol_payload()["api_mapping"],
            "carriers": [primary_carrier, alternate_carrier],
            "carrier_decoded_constant_before_fill": True,
            "primary_raw_seed_7391_sha256": sha256_file(FIXTURES / "seed_7391_luma_diff_int16.npy"),
            "alternate_seed_10772_sha256": sha256_file(FIXTURES / "seed_10772_luma_diff_int16.npy"),
            "primary_schedule_pattern_sha256": pattern_hashes,
            "source_sha256": {
                "neutral_grain.c": sha256_file(SRC / "neutral_grain.c"),
                "neutral_grain.h": sha256_file(SRC / "neutral_grain.h"),
                "r1b_common.py": sha256_file(ROOT / "research" / "R1B" / "src" / "common.py"),
                "library": sha256_file(LIBRARY),
            },
            "counts_as_real_media_evidence": False,
            "forbidden_path_tokens": list(FORBIDDEN_PATH_TOKENS),
        }
        write_json(RESULTS / "synthetic_fixture_manifest.json", synthetic_manifest)
        template_fields = [
            "template_id", "schedule_offset", "role", "sessions", "relative_path", "sha256",
            "l2_norm", "spatial_mean", "finite", "session_restart_max_abs_difference",
            "bitwise_equal_to_one_session",
        ]
        write_csv(RESULTS / "template_bank_manifest.csv", csv_rows(template_manifest, template_fields), template_fields)
        for name in (
            "inference_score_results.csv",
            "template_rank_results.csv",
            "paired_representation_results.csv",
            "gate_results.json",
        ):
            if (RESULTS / name).exists():
                raise ImplementationBlocked(f"target outcome {name} existed before the pre-outcome freeze")
        preoutcome_hashes = {
            path.relative_to(ROOT).as_posix(): sha256_file(path)
            for path in (
                RESULTS / "historical_integrity_report.json",
                RESULTS / "input_fingerprint_manifest.csv",
                RESULTS / "synthetic_fixture_manifest.json",
                RESULTS / "template_bank_manifest.csv",
                RESULTS / "schedule_disjointness_results.csv",
                CONFIGS / "r6a_frozen_protocol.yaml",
            )
        }
        preoutcome_hashes.update(template_hashes)
        event = seal_implementation(preoutcome_hashes)
        log(f"pre-outcome freeze {event['implementation_zip_sha256']}")

        gate.phase = "inference"
        observed = {}
        observed_scores = {}
        score_rows = []
        rank_rows = []
        for bank in primary_banks():
            path = fingerprint_path(bank["stem"], OBSERVED_REPRESENTATION, bank["suffix"])
            fingerprint = gate.load_fingerprint(path, "observed")
            observed[bank["bank_id"]] = fingerprint
            report = score_fingerprint(fingerprint, templates_by_sessions[bank["sessions"]])
            observed_scores[bank["bank_id"]] = report
            for block, score in zip(blocks, report["scores"]):
                score_rows.append(
                    {
                        "bank_id": bank["bank_id"],
                        "representation": OBSERVED_REPRESENTATION,
                        "template_id": block["template_id"],
                        "schedule_offset": block["offset"],
                        "template_role": block["role"],
                        "sessions": bank["sessions"],
                        "score": score,
                        "status": "UNDEFINED" if score is None else "DEFINED",
                    }
                )
            rank_rows.append(
                {
                    "bank_id": bank["bank_id"],
                    "representation": OBSERVED_REPRESENTATION,
                    "sessions": bank["sessions"],
                    "status": report["status"],
                    "primary_score": report["primary_score"],
                    "rank": report["rank"],
                    "max_alternative_score": report["max_alternative_score"],
                    "margin": report["margin"],
                    "tie": report["tie"],
                    "positive_unique_rank_one": report["positive_unique_rank_one"],
                }
            )
        joint_template = templates_by_sessions[1][0]
        joint_rows = []
        for pair in comparison_pairs():
            value = joint_template_evidence(observed[pair["reference_bank"]], observed[pair["probe_bank"]], joint_template)
            joint_rows.append(
                {
                    "reference_bank": pair["reference_bank"],
                    "probe_bank": pair["probe_bank"],
                    "j_template": value,
                }
            )
        score_fields = ["bank_id", "representation", "template_id", "schedule_offset", "template_role", "sessions", "score", "status"]
        rank_fields = ["bank_id", "representation", "sessions", "status", "primary_score", "rank", "max_alternative_score", "margin", "tie", "positive_unique_rank_one"]
        write_csv(RESULTS / "inference_score_results.csv", csv_rows(score_rows, score_fields), score_fields)
        write_csv(RESULTS / "template_rank_results.csv", csv_rows(rank_rows, rank_fields), rank_fields)
        inference_witness = {
            "inference_outputs_frozen": True,
            "private_evaluation_started": False,
            "files": {
                "inference_score_results.csv": sha256_file(RESULTS / "inference_score_results.csv"),
                "template_rank_results.csv": sha256_file(RESULTS / "template_rank_results.csv"),
            },
        }
        write_json(R6A / "witnesses" / "inference_output_freeze.json", inference_witness)
        frozen_score_hash = inference_witness["files"]["inference_score_results.csv"]

        gate.phase = "private"
        private = evaluate_private(gate, templates_by_sessions, joint_template, observed_scores, joint_rows)
        if sha256_file(RESULTS / "inference_score_results.csv") != frozen_score_hash:
            raise ImplementationBlocked("inference scores changed after the inference freeze")
        paired_fields = [
            "bank_id", "device", "kind", "sessions", "representation", "status", "q", "rank",
            "max_alternative_score", "margin", "tie", "positive_unique_rank_one", "q_g_minus_q_b",
            "e0_alias_of_b", "historical_e1_grain_available_all_frames", "historical_seed_sequence_agreement",
        ]
        write_csv(RESULTS / "paired_representation_results.csv", csv_rows(private["paired_rows"], paired_fields), paired_fields)
        seed_fields = [
            "bank_id", "recording_id", "historical_frame_count", "hypothesis_frame_count",
            "seed_sequence_agreement", "first_mismatch_index", "e1_frames_with_grain", "e1_num_y_points",
            "e0_historical_frame_count", "e0_frames_with_grain", "sequence_realigned",
        ]
        write_csv(RESULTS / "private_seed_hypothesis_audit.csv", csv_rows(private["seed_rows"], seed_fields), seed_fields)
        alignment_fields = ["bank_id", "status", "alignment_d", "directional_energy_fraction", "e0_alias_of_b", "template_revised_from_d"]
        write_csv(RESULTS / "fingerprint_change_alignment.csv", csv_rows(private["alignment_rows"], alignment_fields), alignment_fields)
        joint_fields = [
            "reference_bank", "probe_bank", "reference_device", "probe_device", "same_physical_device",
            "j_template_gg", "j_template_bb", "j_template_nn", "j_true", "absolute_discrepancy_gg",
            "rank_j_template", "rank_j_true", "tie_j_template", "tie_j_true",
        ]
        write_csv(RESULTS / "pairwise_template_evidence.csv", csv_rows(private["joints"], joint_fields), joint_fields)
        negative_rows = [row for row in private["paired_rows"] if row["representation"] in {"N", "B", "E0"}]
        for joint in private["joints"]:
            negative_rows.append(
                {
                    "bank_id": f"{joint['reference_bank']}__{joint['probe_bank']}",
                    "representation": "BB_NN_joint",
                    "j_template_bb": joint["j_template_bb"],
                    "j_template_nn": joint["j_template_nn"],
                    "same_physical_device": joint["same_physical_device"],
                }
            )
        negative_fields = sorted({key for row in negative_rows for key in row})
        write_csv(RESULTS / "negative_control_results.csv", csv_rows(negative_rows, negative_fields), negative_fields)

        by_bank = {}
        for row in private["paired_rows"]:
            by_bank.setdefault(row["bank_id"], {}).setdefault(row["representation"], row)
        gate_records = []
        for bank in primary_banks():
            item = by_bank[bank["bank_id"]]
            alignment = next(row for row in private["alignment_rows"] if row["bank_id"] == bank["bank_id"])
            gate_records.append(
                {
                    "bank_id": bank["bank_id"],
                    "g_witness": bool(item["G"]["positive_unique_rank_one"]),
                    "n_witness": bool(item["N"]["positive_unique_rank_one"]),
                    "b_witness": bool(item["B"]["positive_unique_rank_one"]),
                    "e0_witness": bool(item["E0"]["positive_unique_rank_one"]),
                    "q_g": item["G"]["q"],
                    "q_b": item["B"]["q"],
                    "alignment_defined": alignment["status"] == "DEFINED",
                    "alignment_d": alignment["alignment_d"],
                    "directional_energy_fraction": alignment["directional_energy_fraction"],
                }
            )
        observed_paths = [str(fingerprint_path(bank["stem"], "G", bank["suffix"])) for bank in primary_banks()]
        private_path = fingerprint_path(primary_banks()[0]["stem"], "B", primary_banks()[0]["suffix"])
        tests = [
            archive_test,
            identity_test,
            independence_test,
            parameter_test,
            test_deterministic_generation(session, raw_primary, raw_other),
            recurrence_test,
            disjoint_test,
            coordinate_test,
            normalization_test,
            test_signed_projection(),
            test_zero_norm(),
            test_input_isolation(gate, observed_paths, private_path),
            test_hidden_fixture_invariance(observed[primary_banks()[0]["bank_id"]], templates_by_sessions[1]),
            test_reference_probe_accounting(comparison_pairs()),
            test_rank_and_ties(),
            test_historical_immutability(identity),
            test_gate_calculation(),
            test_freeze_integrity(event, template_hashes),
        ]
        ordered = []
        by_name = {item["name"]: item for item in tests}
        if set(by_name) != set(MANDATORY_TEST_ORDER):
            raise ImplementationBlocked(f"mandatory test set mismatch: {sorted(set(MANDATORY_TEST_ORDER).symmetric_difference(by_name))}")
        for name in MANDATORY_TEST_ORDER:
            ordered.append(by_name[name])
        correctness = all(item["passed"] for item in ordered)
        isolation = by_name["true_inference_input_isolation"]["passed"] and by_name["inference_invariance_to_hidden_fixtures"]["passed"]
        gates = evaluate_gates(gate_records, isolation, correctness)
        status = completion_status(gates)
        write_json(RESULTS / "information_isolation_results.json", by_name["true_inference_input_isolation"])
        write_json(RESULTS / "gate_results.json", {"status": status, "records": gate_records, "gates": gates})
        write_json(RESULTS / "correctness_test_results.json", {"passed": correctness, "tests": ordered})
        write_json(REPORTS / "scientific_limitations.json", {"limitations": list(LIMITATIONS), "independent_confirmation": False})
        summary = {
            "project": "PRIV-12",
            "stage": "R6A",
            "status": status,
            "independent_confirmation": False,
            "manuscript_readiness_awarded": False,
            "strong_go_awarded": False,
            "cfea_modified": False,
            "development_cohort": ["M02_A", "M02_B"],
            "primary_banks": 6,
            "recordings": 8,
            "templates": 16,
            "preoutcome_freeze_sha256": event["implementation_zip_sha256"],
            "preoutcome_freeze_bytes": event["implementation_zip_bytes"],
            "evaluation_outcomes_observed_at_freeze": False,
            "gates": {name: {"pass": value["pass"]} for name, value in gates.items()},
            "gate_counts": {
                "grain_on_witnesses": gates["B"]["grain_on_positive_unique_rank_one"],
                "q_g_above_q_b": gates["C"]["q_g_above_q_b"],
                "native_witnesses": gates["D"]["native_positive_unique_rank_one"],
                "grain_off_witnesses": gates["D"]["grain_off_positive_unique_rank_one"],
                "e0_witnesses_reported_separately": gates["D"]["e0_positive_unique_rank_one_reported_separately"],
                "valid_changes": gates["E"]["valid_fingerprint_changes"],
                "positive_alignment": gates["E"]["positive_alignment_d"],
                "median_directional_energy_fraction": gates["E"]["median_directional_energy_fraction"],
            },
            "correctness_tests_passed": sum(item["passed"] for item in ordered),
            "correctness_tests_failed": sum(not item["passed"] for item in ordered),
            "elapsed_seconds": time.time() - started,
            "scientific_limitations": list(LIMITATIONS),
            "handoff_sha256": None,
            "handoff_bytes": None,
        }
        write_json(RESULTS / "r6a_summary.json", summary)
        packaged = package_handoff()
        summary["handoff_sha256"] = packaged["sha256"]
        summary["handoff_bytes"] = packaged["bytes"]
        summary["desktop_handoff"] = packaged["desktop_handoff"]
        write_json(RESULTS / "r6a_summary.json", summary)
        log(f"completed {status} handoff {packaged['sha256']} bytes {packaged['bytes']}")
        return summary


def main() -> int:
    started = time.time()
    try:
        summary = execute()
    except (ImplementationBlocked, ScheduleDefect, Exception) as exc:
        import traceback

        status = "R6A_IMPLEMENTATION_BLOCKED"
        blocked_summary(status, "".join(traceback.format_exception(exc)), started)
        return 1
    if summary["status"] not in {
        "R6A_FEASIBILITY_PASS_PENDING_PI_AUDIT",
        "R6A_FEASIBILITY_FAIL_PENDING_PI_DECISION",
        "R6A_IMPLEMENTATION_BLOCKED",
    }:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
