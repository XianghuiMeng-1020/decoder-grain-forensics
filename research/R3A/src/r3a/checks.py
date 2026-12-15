"""Executed correctness checks. A missing result is a failure, not a pass."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .common import RESULTS, ROOT, read_csv, read_json
from .inventory import choose_geometry, displayed_dimensions, selection_digest
from .rules import (
    EXCLUSION_CARDINALITY,
    HEIGHT,
    HISTORICAL_SHA256,
    MODELS,
    WIDTH,
    ordered_devices,
    ordered_probes,
)


def run_logic() -> list[dict]:
    checks = [
        _check("05_deterministic_hash_selection", _selection),
        _check("06_development_evaluation_disjoint", _cohorts),
        _check("07_canonical_crop_geometry", _crop),
        _check("09_color_range_conversion", _color),
        _check("10_upstream_prnu_fidelity", _prnu_fidelity),
        _check("11_fingerprint_immutability", _immutable),
        _check("12_known_shift_recovery", _shift),
        _check("13_circular_exclusion_cardinality", _exclusion),
        _check("14_signed_pce", _signed_pce),
        _check("15_undefined_score", _undefined),
        _check("16_encoder_parameter_integrity", _encoder),
        _check("18_e0_negative_control_semantics", _e0_rule),
        _check("20_multi_recording_enrollment", _enrollment),
        _check("22_genuine_impostor_accounting", _counts),
        _check("23_same_model_impostor_accounting", _same_model_count),
        _check("24_decoder_factorial", _factorial),
        _check("25_qualification_and_rank", _qualification),
        _check("26_tie_handling", _tie),
    ]
    return checks


def run_evidence() -> list[dict]:
    return [
        _check("01_historical_archive_integrity", _historical),
        _check("02_official_device_labels", _labels),
        _check("03_distinct_reference_probe_identities", _distinct_sources),
        _check("04_duplicate_source_detection", _duplicates),
        _check("08_frame_count_and_alignment", _frames),
        _check("17_same_bitstream_decoder_intervention", _same_bitstream),
        _check("19_matched_base_reconstruction", _matched),
        _check("21_probe_independence", _probe_independence),
        _check("27_prospective_freeze_integrity", _freeze),
        _check("28_deterministic_representative_replay", _replay),
    ]


def _check(name: str, function) -> dict:
    try:
        detail = function()
    except Exception as exc:
        return {"name": name, "passed": False, "detail": f"{type(exc).__name__}: {exc}"}
    return {"name": name, "passed": True, "detail": detail}


def _selection() -> str:
    first = selection_digest("M02", "A", "a.mp4")
    second = selection_digest("M02", "A", "b.mp4")
    repeat = selection_digest("M02", "A", "a.mp4")
    if first != repeat or first == second:
        raise AssertionError("selection digest is not deterministic")
    if choose_geometry(["1920x1080", "1280x720", "1280x720"]) != "1280x720":
        raise AssertionError("frequency rule failed")
    if choose_geometry(["1920x1080", "1280x720"]) != "1280x720":
        raise AssertionError("lexicographic geometry tie failed")
    width, height, angle = displayed_dimensions(1920, 1080, -90)
    if (width, height, angle) != (1080, 1920, 90.0):
        raise AssertionError((width, height, angle))
    return "hash order and geometry rule match the registration"


def _cohorts() -> str:
    development = {item["model_id"] for item in MODELS if item["cohort"] == "development"}
    evaluation = {item["model_id"] for item in MODELS if item["cohort"] == "evaluation"}
    if development != {"M02"} or evaluation != {"M03", "M05", "M07"} or development & evaluation:
        raise AssertionError("cohorts overlap or differ from the registration")
    return "M02 is development; M03, M05, and M07 are evaluation"


def _crop() -> str:
    from r2b.geometry import even_center_crop

    x, y = even_center_crop(1920, 1080, WIDTH, HEIGHT)
    if x % 2 or y % 2 or x < 0 or y < 0:
        raise AssertionError("crop origin is not even")
    if x != ((1920 - WIDTH) // 2) // 2 * 2 or y != ((1080 - HEIGHT) // 2) // 2 * 2:
        raise AssertionError("crop formula changed")
    return f"center crop origin {x},{y}"


def _color() -> str:
    from r2b.color import range_decision, synthetic_patch_report

    report = synthetic_patch_report()
    if not all(case["pass"] for case in report["cases"]):
        raise AssertionError(report)
    from r3a.inventory import resolve_range_metadata

    full = range_decision("yuvj420p", None, None, None, None)
    limited = range_decision("yuv420p", "tv", "bt601", None, None)
    absent = range_decision("yuv420p", None, None, None, None)
    if full["mode"] != "full" or limited["mode"] != "limited" or absent["name"] != "absent_metadata_fallback_bt601_limited":
        raise AssertionError((full, limited, absent))
    conflict = resolve_range_metadata(
        {"pix_fmt": "yuvj420p", "color_range": "tv", "color_space": "bt709", "color_primaries": "bt709", "color_transfer": "bt709"},
        {"pix_fmt": "yuvj420p", "color_range": "pc", "color_space": "smpte170m", "color_primaries": "smpte170m", "color_transfer": "smpte170m"},
    )
    if conflict["mode"] != "full" or conflict["container_range_conflict"] is not True:
        raise AssertionError(conflict)
    unchanged = resolve_range_metadata(
        {"pix_fmt": "yuv420p", "color_range": None, "color_space": None, "color_primaries": None, "color_transfer": None},
        None,
    )
    if unchanged["name"] != "absent_metadata_fallback_bt601_limited" or unchanged["container_range_conflict"] is not False:
        raise AssertionError(unchanged)
    return "full range stays unscaled; container yuvj/tv conflict follows the decoded full-range tag"


def _prnu_fidelity() -> str:
    from r2b.prnu_local import extract_single_matches, module
    from r2b.rules import PRNU_COMMIT

    commit = (ROOT / "research/R2A/third_party/prnu-python/COMMIT").read_text(encoding="utf-8").strip()
    if commit != PRNU_COMMIT:
        raise AssertionError(commit)
    image = np.random.default_rng(271203).integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
    if not extract_single_matches(image):
        raise AssertionError("W2 does not match extract_single")
    module()
    return commit


def _immutable() -> str:
    from r2b.analysis import score_pair

    rng = np.random.default_rng(7)
    left = rng.normal(size=(32, 32))
    right = rng.normal(size=(32, 32))
    before = (left.copy(), right.copy())
    score_pair(left, right, with_upstream=True)
    if not np.array_equal(left, before[0]) or not np.array_equal(right, before[1]):
        raise AssertionError("scoring mutated a fingerprint")
    return "score_pair left both inputs unchanged"


def _shift() -> str:
    from r2b.analysis import score_pair

    rng = np.random.default_rng(11)
    left = rng.normal(size=(48, 48))
    right = np.roll(left, (3, 5), axis=(0, 1))
    row = score_pair(left, right, with_upstream=False)
    if (row["shift_y"], row["shift_x"]) != (3, 5):
        raise AssertionError((row["shift_y"], row["shift_x"]))
    return "known roll recovered"


def _exclusion() -> str:
    from pce_scores import exclusion_cardinality

    count = exclusion_cardinality((HEIGHT, WIDTH), 4, 4)
    if count != EXCLUSION_CARDINALITY:
        raise AssertionError(count)
    return str(count)


def _signed_pce() -> str:
    from r2b.analysis import score_pair

    left = np.random.default_rng(5).normal(size=(40, 40))
    row = score_pair(left, left.copy(), with_upstream=False)
    if row["pce_fixed"] is None or row["pce_fixed"] <= 0:
        raise AssertionError(row["pce_fixed"])
    return str(row["pce_fixed"])


def _undefined() -> str:
    from pce_scores import zero_lag_ncc

    value = zero_lag_ncc(np.zeros((8, 8)), np.ones((8, 8)))
    if value is not None:
        raise AssertionError(value)
    return "zero-variance NCC is undefined"


def _encoder() -> str:
    from r2b.codec import encode_command

    from .rules import PROFILES

    for profile in PROFILES:
        command = " ".join(encode_command(Path("in.yuv"), Path("out.mp4"), WIDTH, HEIGHT, profile))
        if "film-grain-seed" in command or "seed=" in command:
            raise AssertionError(command)
        if profile["film_grain"] == 0 and "film-grain=0" not in command:
            raise AssertionError(command)
        if profile["film_grain"] == 8 and "film-grain=8:film-grain-denoise=0" not in command:
            raise AssertionError(command)
    return "E0 and E1 commands differ by the registered grain settings"


def _e0_rule() -> str:
    from r2br.controls import e0_control_passes, packed_grain_difference

    same = packed_grain_difference(b"abc", b"abc")
    row = {
        "evidence_status": "verified",
        "decoder_on_off_byte_equal": True,
        "decoder_grain_max_abs_all_planes": same["decoder_grain_max_abs_all_planes"],
        "decoder_grain_sum_square_all_planes": same["decoder_grain_sum_square_all_planes"],
        "grain_present_frames": 0,
        "base_equals_rendered_all_frames": True,
        "max_abs": 40,
    }
    if not e0_control_passes(row):
        raise AssertionError("identical decoder outputs were rejected")
    row["decoder_on_off_byte_equal"] = False
    row["decoder_grain_max_abs_all_planes"] = 1
    if e0_control_passes(row):
        raise AssertionError("nonzero grain passed an E0 control")
    row["evidence_status"] = "missing"
    if e0_control_passes(row):
        raise AssertionError("missing evidence passed")
    return "reconstruction error is not the E0 pass rule"


def _enrollment() -> str:
    from r2b.prnu_local import adapter, module, w2_from_residual
    from r2b.rules import LEVELS, SIGMA

    prnu = module()
    finish = adapter().finish_fingerprint
    rng = np.random.default_rng(271203)
    r1 = [rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8) for _ in range(2)]
    r2 = [rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8) for _ in range(2)]

    def sums(images):
        residual = np.zeros((64, 64, 3), np.float32)
        norm = np.zeros((64, 64, 3), np.float32)
        for image in images:
            noise = prnu.noise_extract(image, LEVELS, SIGMA)
            residual += (noise * image / 255.0).astype(np.float32)
            norm += (prnu.inten_scale(image) * prnu.saturation(image)) ** 2
            w2_from_residual(noise)
        return residual, norm

    combined, combined_norm = sums(r1 + r2)
    continued, continued_norm = sums(r1)
    extra_residual = np.zeros_like(continued)
    extra_norm = np.zeros_like(continued_norm)
    for image in r2:
        noise = prnu.noise_extract(image, LEVELS, SIGMA)
        contribution = (noise * image / 255.0).astype(np.float32)
        norm = (prnu.inten_scale(image) * prnu.saturation(image)) ** 2
        continued += contribution
        continued_norm += norm
        extra_residual += contribution
        extra_norm += norm
    bank = finish(combined, combined_norm)
    separate = [finish(*sums(group)) for group in (r1, r2)]
    averaged = np.mean(np.stack(separate), axis=0)
    if np.array_equal(bank, averaged):
        raise AssertionError("combined estimator collapsed to an average of normalized fingerprints")
    if not np.array_equal(bank, finish(continued, continued_norm)):
        raise AssertionError("continued running sum does not match the concatenated bank")
    secondary = finish(extra_residual, extra_norm)
    if np.array_equal(secondary, bank):
        raise AssertionError("a single recording fingerprint matched the two-recording bank")
    return "combined running sum differs from the average of normalized fingerprints"


def _counts() -> str:
    full_refs = ordered_devices()
    full_probes = ordered_probes()
    eval_refs = ordered_devices("evaluation")
    eval_probes = ordered_probes("evaluation")
    if len(full_refs) * len(full_probes) != 128 or len(full_probes) != 16:
        raise AssertionError("full denominator changed")
    genuine = sum(probe.rsplit("_", 1)[0] == ref for ref in full_refs for probe in full_probes)
    if genuine != 16 or 128 - genuine != 112:
        raise AssertionError(genuine)
    if len(eval_refs) * len(eval_probes) != 72:
        raise AssertionError("evaluation denominator changed")
    eval_genuine = sum(probe.rsplit("_", 1)[0] == ref for ref in eval_refs for probe in eval_probes)
    if eval_genuine != 12 or 72 - eval_genuine != 60:
        raise AssertionError(eval_genuine)
    return "128/16/112 and 72/12/60"


def _same_model_count() -> str:
    refs = ordered_devices("evaluation")
    probes = ordered_probes("evaluation")
    count = 0
    for ref in refs:
        for probe in probes:
            same = ref.split("_")[0] == probe.split("_")[0]
            genuine = probe.rsplit("_", 1)[0] == ref
            count += int(same and not genuine)
    if count != 12:
        raise AssertionError(count)
    return "12 same-model different-device evaluation cells"


def _factorial() -> str:
    from r2b.analysis import factorial

    row = factorial(1, 2, 4, 7)
    if row["bg_minus_bb"] != 3 or row["gb_minus_bb"] != 1 or row["gg_minus_bb"] != 6 or row["interaction"] != 2:
        raise AssertionError(row)
    return "score contrasts match GG-GB-BG+BB"


def _qualification() -> str:
    from r2b.analysis import complete_rank, qualifies

    good = complete_rank(200, [10, 20, 30])
    weak = complete_rank(50, [1, 2, 3])
    second = complete_rank(10, [40])
    if not qualifies(good) or qualifies(weak) or qualifies(second):
        raise AssertionError((qualifies(good), qualifies(weak), qualifies(second)))
    return "unique rank, PCE 100, and ratio 2"


def _tie() -> str:
    from r2b.analysis import complete_rank, qualifies

    tied = complete_rank(200, [200])
    if tied["ranked_first"] or tied["tie"] is not True or qualifies(tied):
        raise AssertionError(tied)
    return "exact equality is a tie and does not qualify"


def _historical() -> str:
    report = read_json(RESULTS / "historical_integrity_report.json")
    if not report["all_match"]:
        raise AssertionError(report)
    return "historical archives match the registered hashes"


def _labels() -> str:
    rows = read_csv(RESULTS / "dataset_archive_manifest.csv")
    if len(rows) != 8:
        raise AssertionError(len(rows))
    for row in rows:
        expected = "eval-A" if row["device_id"] == "A" else "eval-B"
        if row["official_directory"] != expected:
            raise AssertionError(row)
    return "eval-A is device A and eval-B is device B"


def _distinct_sources() -> str:
    rows = read_csv(RESULTS / "registered_source_selection.csv")
    if len(rows) != 32:
        raise AssertionError(len(rows))
    paths = [row["member_path"] + "|" + row["device_key"] for row in rows]
    hashes = [row["sha256"] for row in rows]
    if len(set(paths)) != 32 or len(set(hashes)) != 32:
        raise AssertionError("selected sources are not distinct")
    return "32 distinct recordings"


def _duplicates() -> str:
    summary = read_json(ROOT / "research/R3A/manifests/selection_summary.json")
    if summary["selected_hashes_unique"] is not True:
        raise AssertionError(summary)
    return f"duplicate byte groups retained in the inventory: {summary['duplicate_hash_groups']}"


def _frames() -> str:
    rows = read_csv(RESULTS / "canonical_frame_manifest.csv")
    if len(rows) != 32 * 96:
        raise AssertionError(len(rows))
    for row in rows:
        if int(row["native_index"]) != 16 + int(row["local_index"]):
            raise AssertionError(row)
    geometry = read_csv(RESULTS / "geometry_manifest.csv")
    for row in geometry:
        if int(row["out_width"]) != WIDTH or int(row["out_height"]) != HEIGHT:
            raise AssertionError(row)
    return "96 frames begin at native index 16"


def _same_bitstream() -> str:
    rows = read_csv(RESULTS / "decoder_output_manifest.csv")
    if len(rows) != 64:
        raise AssertionError(len(rows))
    e0 = [row for row in rows if row["family"] == "E0"]
    if len(e0) != 32 or any(row["e0_control_pass"] != "true" for row in e0):
        raise AssertionError("E0 control did not pass for every registered recording")
    for row in rows:
        if not row["bitstream_sha256"] or row["evidence_status"] != "verified":
            raise AssertionError(row["recording_id"])
    return "64 same-bitstream pairs; 32/32 E0 controls passed"


def _matched() -> str:
    rows = read_csv(RESULTS / "matched_base_reconstruction_results.csv")
    if len(rows) != 32:
        raise AssertionError(len(rows))
    equal = sum(row["packed_byte_equal"] == "true" for row in rows)
    return f"{equal}/32 packed reconstructions are byte-identical"


def _probe_independence() -> str:
    rows = read_csv(RESULTS / "reference_probe_assignment.csv")
    for device in {row["device_key"] for row in rows}:
        roles = {row["role"]: row["sha256"] for row in rows if row["device_key"] == device}
        if set(roles) != {"R1", "R2", "P1", "P2"}:
            raise AssertionError(device)
        if len(set(roles.values())) != 4:
            raise AssertionError(device)
    return "each device has four distinct files and separate probes"


def _freeze() -> str:
    event = read_json(ROOT / "research/R3A/r3a_freeze_event.json")
    if event["evaluation_outcomes_observed"] is not False:
        raise AssertionError("freeze claims outcomes were already observed")
    listing = (ROOT / "research/R3A/r3a_preoutcome_freeze_sha256.txt").read_text(encoding="utf-8")
    import hashlib
    import zipfile

    if hashlib.sha256(listing.encode("utf-8")).hexdigest() != event["list_sha256"]:
        raise AssertionError("freeze list hash changed")
    archive = zipfile.ZipFile(ROOT / "research/R3A/r3a_frozen_implementation.zip")
    names = archive.namelist()
    if not any(name.endswith("src/r3a/scoring.py") for name in names):
        raise AssertionError("implementation zip has no analysis source")
    if archive.testzip() is not None:
        raise AssertionError("freeze zip crc failed")
    archive.close()
    from .common import sha256_file

    correction = ROOT / "research/R3A/r3a_c1_freeze_event.json"
    if correction.exists():
        corrected = read_json(correction)
        if corrected["evaluation_outcomes_observed"] is not False or corrected["not_the_original_preoutcome_implementation"] is not True:
            raise AssertionError("C1 freeze is not identified as a correction")
        if corrected["original_implementation_zip_sha256"] != event["implementation_zip_sha256"]:
            raise AssertionError("C1 does not point at the original snapshot")
        if sha256_file(ROOT / "research/R3A/r3a_frozen_implementation.zip") != event["implementation_zip_sha256"]:
            raise AssertionError("original implementation zip bytes changed")
    return event["implementation_zip_sha256"]


def _replay() -> str:
    from r2b.analysis import score_pair

    scores = read_csv(RESULTS / "primary_fingerprint_scores.csv")
    target = next(row for row in scores if row["condition"] == "NN" and row["reference_device"] == "M02_A" and row["probe_recording"] == "M02_B_P1")
    from .common import FINGERPRINTS

    left = np.load(FINGERPRINTS / "primary" / "M02_A_N_ref192.npy")
    right = np.load(FINGERPRINTS / "primary" / "M02_B_P1_N_probe96.npy")
    scored = score_pair(left, right, with_upstream=True)
    if abs(float(scored["pce_fixed"]) - float(target["pce_fixed"])) > 1e-6:
        raise AssertionError((scored["pce_fixed"], target["pce_fixed"]))
    cases = [("M02", "A", "R1"), ("M02", "B", "P1"), ("M03", "A", "R1"), ("M03", "B", "P1"), ("M07", "A", "P2")]
    for model, device, role in cases:
        path = ROOT / "research/R3A/arrays/canonical" / f"{model}_{device}_{role}.yuv"
        if not path.exists():
            raise AssertionError(path)
    return "representative replay score matches the recorded NN cell"


def historical_expected() -> dict:
    return dict(HISTORICAL_SHA256)
