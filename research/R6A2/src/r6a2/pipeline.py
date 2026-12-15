"""R6A2 execution. Evaluation-template scores are computed only after the prospective freeze."""

from __future__ import annotations

import hashlib
import os
import shutil
import sys
import time
import traceback
import zipfile
from pathlib import Path

import numpy as np

from .cohort import (
    hypothesis_row,
    manifest_banks,
    missing_representation_rows,
    pairs_for,
    primary_banks,
    token_for,
)
from .common import (
    CONFIGS,
    FIGURES,
    LOG_PATH,
    MANIFESTS,
    REPORTS,
    RESULTS,
    ROOT,
    TEMPLATES,
    WITNESSES,
    ImplementationBlocked,
    cell,
    dump_yaml,
    ensure_directories,
    log,
    read_csv,
    read_json,
    sha256_file,
    utc_now,
    write_csv,
    write_json,
)
from .inference import apply_hypothesis, projection_score, score_fingerprint
from .protocol import (
    ARCHIVE_BYTE_CAP,
    ARCHIVE_BYTE_TARGET,
    BUDGET_SECONDS,
    CONDITION_SLOTS,
    COHORT_SLOTS,
    DEVELOPMENT_DEVICES,
    EVALUATION_DEVICES,
    GATE_E_GROUPS,
    HISTORICAL_ARCHIVES,
    LIMITATIONS,
    MISMATCH_GEOMETRY,
    PHASE_SEEDS,
    R6A_FREEZE_SHA,
    REPRESENTATION_SLOTS,
    STATUS_BLOCKED,
    STATUS_NOT_PASS,
    STATUS_PARTIAL,
    STATUS_PASS,
    WITNESSES as REGISTERED_WITNESSES,
)

os.environ["PATH"] = "/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin:" + os.environ.get("PATH", "")
for _entry in (ROOT / "research" / "R6A" / "src", ROOT / "research" / "R1B" / "src"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))


class PartialRun(RuntimeError):
    """The time budget ended. Completed branches are preserved."""


class TemplateIndex:
    def __init__(self, rows: list[dict], spectrum_rows: list[dict], empirical_path: Path):
        self.rows = rows
        self.spectrum_rows = spectrum_rows
        self.empirical_path = empirical_path
        self.cache: dict[str, dict] = {}

    def bundle(self, key: str) -> dict:
        if key in self.cache:
            return self.cache[key]
        if key.startswith("precrop|"):
            sessions = int(key.split("|")[1][1:])
            primary = self._one(geometry="640x384", support="precrop", role="primary", sessions=sessions)
            wrong = self._many(geometry="640x384", support="precrop", role="wrong", sessions=sessions)
            empirical = np.load(self.empirical_path)
        else:
            geometry, support, session_token = key.split("|")
            sessions = int(session_token[1:])
            primary = self._one(geometry=geometry, support=support, role="primary", sessions=sessions)
            wrong = self._many(geometry=geometry, support=support, role="wrong", sessions=sessions)
            empirical = None
        phases = sorted(
            [row for row in self.spectrum_rows if row["parent_template_id"] == primary["template_id"]],
            key=lambda row: int(row["seed"]),
        )
        if len(wrong) != 15 or len(phases) != 15:
            raise ImplementationBlocked(f"{key} has {len(wrong)} wrong templates and {len(phases)} phase controls")
        wrong_pairs = [(int(row["schedule_offset"]), np.load(ROOT / row["relative_path"])) for row in wrong]
        phase_pairs = [(int(row["seed"]), np.load(ROOT / row["relative_path"])) for row in phases]
        built = {
            "primary": np.load(ROOT / primary["relative_path"]),
            "wrong": [array for _offset, array in wrong_pairs],
            "phase": [array for _seed, array in phase_pairs],
            "wrong_pairs": wrong_pairs,
            "phase_pairs": phase_pairs,
            "empirical": empirical,
        }
        self.cache[key] = built
        return built

    def _one(self, **query) -> dict:
        found = self._many(**query)
        if len(found) != 1:
            raise ImplementationBlocked(f"expected one template for {query}, found {len(found)}")
        return found[0]

    def _many(self, **query) -> list[dict]:
        found = [row for row in self.rows if all(row.get(key) == value for key, value in query.items())]
        return sorted(found, key=lambda row: int(row["schedule_offset"]))


def reset_generated() -> None:
    summary = RESULTS / "r6a2_summary.json"
    if summary.exists():
        payload = read_json(summary)
        if payload.get("packages") or payload.get("status") in {STATUS_PASS, STATUS_NOT_PASS}:
            raise ImplementationBlocked("R6A2 summary already exists; refusing to overwrite a completed run")
    for folder in (TEMPLATES, RESULTS, MANIFESTS, WITNESSES, FIGURES, CONFIGS, REPORTS):
        if folder.exists():
            shutil.rmtree(folder)
    ensure_directories()
    LOG_PATH.write_text("", encoding="utf-8")


def preflight() -> None:
    from .cohort import even_center_crop
    from .synthesis import assert_half_nonlinearity, assert_phase_construction, load_schedule_blocks

    assert_half_nonlinearity()
    assert_phase_construction()
    expected = {(1920, 1080): (640, 348), (1080, 1920): (220, 768), (1280, 720): (320, 168)}
    for shape, crop in expected.items():
        if even_center_crop(*shape) != crop:
            raise ImplementationBlocked(f"crop for {shape} is {even_center_crop(*shape)}")
    blocks = load_schedule_blocks()
    if len(blocks) != 16 or int(blocks[0]["seeds"][0]) != 7391 or len(blocks[0]["seeds"]) != 96:
        raise ImplementationBlocked("seed schedule does not match the R6A registration")
    log("preflight passed")


def verify_archives() -> list[dict]:
    rows = []
    for name, filename, digest, size in HISTORICAL_ARCHIVES:
        path = ROOT / filename
        observed = sha256_file(path)
        observed_size = path.stat().st_size
        if observed != digest or observed_size != size:
            raise ImplementationBlocked(f"{filename} does not match the registered archive")
        rows.append({"name": name, "path": filename, "sha256": observed, "bytes": observed_size, "matches_registration": True})
        log(f"archive {name} {observed}")
    freeze = ROOT / "research" / "R6A" / "r6a_frozen_implementation.zip"
    observed = sha256_file(freeze)
    if observed != R6A_FREEZE_SHA:
        raise ImplementationBlocked("R6A frozen implementation hash changed")
    rows.append({"name": "R6A_FREEZE", "path": str(freeze.relative_to(ROOT)), "sha256": observed, "bytes": freeze.stat().st_size, "matches_registration": True})
    return rows


def hash_inputs(banks: list[dict]) -> tuple[list[dict], list[str], set[str]]:
    rows = []
    mismatches = []
    hashes = set()
    for bank in banks:
        for representation, info in sorted(bank["representations"].items()):
            path = info["path"]
            if not path.is_file():
                mismatches.append(f"missing {path}")
                continue
            observed = sha256_file(path)
            expected = info.get("sha256")
            if expected and expected != observed:
                mismatches.append(f"{path} expected {expected} observed {observed}")
            info["sha256"] = observed
            hashes.add(observed)
            rows.append(
                {
                    "bank_id": bank["bank_id"],
                    "dataset": bank["dataset"],
                    "cohort": bank["cohort"],
                    "device_key": bank["device_key"],
                    "model_id": bank["model_id"],
                    "cohort_name": bank["cohort_name"],
                    "role": bank["role"],
                    "condition": bank["condition"],
                    "representation": representation,
                    "sessions": bank["sessions"],
                    "relative_path": info["relative_path"],
                    "sha256": observed,
                    "bytes": path.stat().st_size,
                }
            )
    if mismatches:
        raise ImplementationBlocked(f"fingerprint identity failed: {mismatches[:3]}")
    log(f"hashed {len(rows)} fingerprint files")
    return rows, mismatches, hashes


def protocol_document() -> dict:
    return {
        "project": "PRIV-12",
        "stage": "R6A2",
        "method": "codec-conditioned evidence verification",
        "historical_cfea_outcomes_already_observed": True,
        "independent_confirmation": False,
        "manuscript_readiness_awarded": False,
        "cfea_modified": False,
        "r6a_modified": False,
        "support_threshold": 0.05,
        "support_threshold_meaning": "development-stage internal screening rule, not a calibrated forensic threshold",
        "high_score_pce": 100,
        "high_score_coordinate": "fixed H0",
        "phase_seeds": list(PHASE_SEEDS),
        "phase_generator": "numpy.random.Generator(numpy.random.PCG64(seed))",
        "wrong_schedule_offsets": list(range(128, 1921, 128)),
        "baseline_B1_offset": 128,
        "baseline_B2_seed": 61201,
        "mismatch_geometry": MISMATCH_GEOMETRY,
        "gate_b": {"denominator": 18, "min_grain_on": 15, "max_native": 2, "max_grain_off": 2},
        "gate_c": {"denominator": 18, "min_positive": 15, "min_median_directional_energy": 0.25},
        "gate_d": {"min_flag_fraction": 0.80, "max_median_absolute_relative_discrepancy": 0.50, "empty_group_passes": False},
        "gate_e": {"groups": [list(item) for item in GATE_E_GROUPS], "min_flag_fraction": 0.70, "empty_group_passes": False},
        "insufficient_competing_high_score_negatives_below": 5,
        "witnesses": list(REGISTERED_WITNESSES),
        "information_separation": "interface and phase gate, not an operating-system sandbox",
        "limitations": list(LIMITATIONS),
    }


def freeze_implementation(template_rows: list[dict], spectrum_rows: list[dict], empirical: dict) -> tuple[Path, str, dict]:
    if list(RESULTS.glob("observed_*.csv")):
        raise ImplementationBlocked("evaluation scores exist before the prospective freeze")
    document = protocol_document()
    yaml_path = CONFIGS / "r6a2_frozen_protocol.yaml"
    yaml_path.write_text(dump_yaml(document) + "\n", encoding="utf-8")
    limitations = REPORTS / "scientific_limitations.md"
    limitations.write_text("\n".join(f"- {line}" for line in LIMITATIONS) + "\n", encoding="utf-8")
    members = []
    for folder in (ROOT / "research" / "R6A2" / "src", ROOT / "research" / "R6A2" / "tests", CONFIGS, MANIFESTS):
        for path in sorted(folder.rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc":
                members.append((path.relative_to(ROOT).as_posix(), path))
    members.append((limitations.relative_to(ROOT).as_posix(), limitations))
    destination = ROOT / "research" / "R6A2" / "r6a2_frozen_implementation.zip"
    digest = write_zip(destination, members)
    event = {
        "created_utc": utc_now(),
        "evaluation_outcomes_observed": False,
        "historical_cfea_outcomes_already_observed": True,
        "new_ccev_evaluation_scores_present": False,
        "zip_sha256": digest,
        "zip_bytes": destination.stat().st_size,
        "zip_members": len(members),
        "template_count": len(template_rows),
        "spectrum_control_count": len(spectrum_rows),
        "empirical_baseline_sha256": empirical["sha256"],
        "numpy_version": np.__version__,
        "information_separation": "interface and phase gate, not an operating-system sandbox",
    }
    write_json(MANIFESTS / "r6a2_freeze_event.json", event)
    (MANIFESTS / "r6a2_preoutcome_freeze_sha256.txt").write_text(f"{digest}  r6a2_frozen_implementation.zip\n", encoding="utf-8")
    log(f"freeze {digest} bytes {destination.stat().st_size}")
    return destination, digest, event


def write_zip(destination: Path, members: list[tuple[str, Path]]) -> str:
    if destination.exists():
        destination.unlink()
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_STORED) as archive:
        for arcname, path in members:
            archive.write(path, arcname)
    lines = []
    with zipfile.ZipFile(destination, "a", compression=zipfile.ZIP_STORED) as archive:
        for info in archive.infolist():
            lines.append(f"{hashlib.sha256(archive.read(info.filename)).hexdigest()}  {info.filename}")
        archive.writestr("SHA256SUMS", ("\n".join(lines) + "\n").encode())
    verify_zip(destination)
    if destination.stat().st_size > ARCHIVE_BYTE_CAP:
        raise ImplementationBlocked(f"{destination.name} exceeds 500000000 bytes")
    return sha256_file(destination)


def verify_zip(path: Path) -> None:
    with zipfile.ZipFile(path) as archive:
        if archive.testzip() is not None:
            raise ImplementationBlocked(f"CRC failed for {path.name}")
        sums = archive.read("SHA256SUMS").decode().strip().splitlines()
        names = [line.split("  ", 1)[1] for line in sums]
        if "SHA256SUMS" in names:
            raise ImplementationBlocked("SHA256SUMS lists itself")
        if len(names) != len(archive.infolist()) - 1:
            raise ImplementationBlocked("SHA256SUMS does not cover every payload")
        for line in sums:
            digest, name = line.split("  ", 1)
            if hashlib.sha256(archive.read(name)).hexdigest() != digest:
                raise ImplementationBlocked(f"payload hash mismatch {name}")


def score_banks(banks: list[dict], index: TemplateIndex, access: list[dict]) -> tuple[dict, list[dict], list[dict], list[dict]]:
    scores = {}
    long_rows = []
    support_rows = []
    mismatch_rows = []
    cache = {}

    def load_observed(path: Path):
        key = str(path)
        allowed = path.suffix == ".npy" and "decoded" not in key
        access.append({"phase": "inference", "path": key, "purpose": "observed_fingerprint", "allowed": allowed})
        if not allowed:
            raise ImplementationBlocked(f"inference refused {path}")
        if key not in cache:
            cache[key] = np.load(path)
        return cache[key]

    for bank in banks:
        bundle = index.bundle(bank["template_key"])
        for representation, info in sorted(bank["representations"].items()):
            array = load_observed(info["path"])
            result = apply_hypothesis(score_fingerprint(array, bundle), bank["hypothesis_complete"])
            result["token"] = token_for(bank["bank_id"], representation)
            scores[(bank["bank_id"], representation)] = result
            support_rows.append(support_row(bank, representation, result))
            long_rows.extend(long_score_rows(bank, representation, result))
            if bank["condition"] == "FULL_CENTER" and representation == "G":
                other = MISMATCH_GEOMETRY[bank["geometry"]]
                other_bundle = index.bundle(f"{other}|full_center|s1")
                mismatch = projection_score(array, other_bundle["primary"])
                mismatch_rows.append(
                    {
                        "token": result["token"],
                        "bank_id": bank["bank_id"],
                        "cohort_slot": COHORT_SLOTS[bank["cohort"]],
                        "condition_slot": CONDITION_SLOTS[bank["condition"]],
                        "representation_slot": REPRESENTATION_SLOTS[representation],
                        "control_family": "mismatch",
                        "control_id": other,
                        "score": mismatch,
                    }
                )
                long_rows.append({key: value for key, value in mismatch_rows[-1].items() if key != "bank_id"})
        log(f"scored {bank['bank_id']}")
    return scores, long_rows, support_rows, mismatch_rows


def support_row(bank: dict, representation: str, result: dict) -> dict:
    return {
        "token": result["token"],
        "cohort_slot": COHORT_SLOTS[bank["cohort"]],
        "condition_slot": CONDITION_SLOTS[bank["condition"]],
        "representation_slot": REPRESENTATION_SLOTS[representation],
        "template_key": bank["template_key"],
        "status": result["status"],
        "primary_score": result["primary_score"],
        "max_wrong_score": result["max_wrong_score"],
        "max_phase_score": result["max_phase_score"],
        "max_control_score": result["max_control_score"],
        "margin": result["margin"],
        "rank": result["rank"],
        "tie": result["tie"],
        "empirical_score": result["empirical_score"],
        "rank_only_positive_unique": result["rank_only_positive_unique"],
        "centered_norm": result["centered_norm"],
        "coefficient": result["coefficient"],
    }


def long_score_rows(bank: dict, representation: str, result: dict) -> list[dict]:
    base = {
        "token": result["token"],
        "cohort_slot": COHORT_SLOTS[bank["cohort"]],
        "condition_slot": CONDITION_SLOTS[bank["condition"]],
        "representation_slot": REPRESENTATION_SLOTS[representation],
    }
    rows = [{**base, "control_family": "primary", "control_id": "primary", "score": result["primary_score"]}]
    for offset, score in zip(range(128, 1921, 128), result["wrong_scores"]):
        rows.append({**base, "control_family": "wrong", "control_id": f"{offset:04d}", "score": score})
    for seed, score in zip(PHASE_SEEDS, result["phase_scores"]):
        rows.append({**base, "control_family": "phase", "control_id": str(seed), "score": score})
    rows.append({**base, "control_family": "empirical", "control_id": "m02_precrop" if result["empirical_score"] is not None else "unavailable", "score": result["empirical_score"]})
    return rows


def public_pair_row(row: dict) -> dict:
    return {
        "reference_token": row["reference_token"],
        "probe_token": row["probe_token"],
        "cohort_slot": COHORT_SLOTS[row["cohort"]],
        "condition_slot": CONDITION_SLOTS[row["condition"]],
        "status": row["status"],
        "j_template_h0": row["j_template_h0"],
        "j_template_hgg": row["j_template_hgg"],
        "c_observed_h0": row["c_observed_h0"],
        "pce_h0": row["pce_h0"],
        "pce_peak": row["pce_peak"],
        "peak_shift_y": row["peak_shift_y"],
        "peak_shift_x": row["peak_shift_x"],
        "inner_templates_h0": row["inner_templates_h0"],
        "decomposition_max_abs": row["decomposition_max_abs"],
        "decomposition_passed": row["decomposition_passed"],
        "template_identity_passed": row["template_identity_passed"],
        "high_score_codec_template_support": row["high_score_codec_template_support"],
    }


def seal_outputs(paths: list[Path]) -> dict[Path, str]:
    sealed = {path: sha256_file(path) for path in paths}
    write_json(
        RESULTS / "inference_output_freeze.json",
        {"created_utc": utc_now(), "files": {path.name: digest for path, digest in sealed.items()}, "private_validation_started": False},
    )
    return sealed


def join_historical(private_rows: list[dict], banks: dict[str, dict], historical: dict) -> dict:
    missing = []
    disagreements = []
    errors = []
    for row in private_rows:
        if row.get("status") != "DEFINED" or row.get("availability") != "A":
            continue
        reference = banks[row["reference_bank_id"]]
        probe = banks[row["probe_bank_id"]]
        if row["cohort"] == "A":
            key = (reference["device_key"], probe["bank_id"])
            label_row = historical["r4a_labels"].get(key)
            if label_row is None:
                missing.append(key)
                continue
            historical_pce = float(label_row["gg"])
            historical_label = label_row["label"]
            if key in historical["r4a_joint"] and row.get("j_true_h0") is not None:
                errors.append(abs(float(row["j_true_h0"]) - historical["r4a_joint"][key]))
        else:
            table = historical["r4b_labels"] if row["cohort"] == "B" else historical["r5_labels"]
            key = (row["condition"], reference["recording_id"], probe["recording_id"])
            label_row = table.get(key)
            if label_row is None:
                missing.append(key)
                continue
            historical_pce = float(label_row["S_GG"])
            historical_label = label_row["label"]
        if row.get("S_GG") is None:
            disagreements.append((key, "undefined", historical_label))
            continue
        errors.append(abs(float(row["S_GG"]) - historical_pce))
        if row.get("label") != historical_label:
            disagreements.append((key, row.get("label"), historical_label))
        row["historical_label"] = historical_label
        row["historical_pce"] = historical_pce
    return {"missing": missing, "disagreements": disagreements, "max_abs": max(errors) if errors else 0.0}


def median(values) -> float | None:
    usable = [float(value) for value in values if value is not None and np.isfinite(value)]
    if not usable:
        return None
    return float(np.median(np.asarray(usable, dtype=np.float64)))


def group_fraction(keys: list[tuple], private_rows: list[dict], sealed_flags: dict, banks: dict[str, dict], cohort: str) -> dict:
    flagged = 0
    relative = []
    found = 0
    for key in keys:
        matches = []
        for row in private_rows:
            if row["cohort"] != cohort:
                continue
            reference = banks[row["reference_bank_id"]]
            probe = banks[row["probe_bank_id"]]
            if cohort == "A":
                identity = (reference["device_key"], probe["bank_id"])
            else:
                identity = (row["condition"], reference["recording_id"], probe["recording_id"])
            if identity == key:
                matches.append(row)
        if not matches:
            continue
        found += 1
        row = matches[0]
        if sealed_flags.get((row["reference_token"], row["probe_token"]), False):
            flagged += 1
        if row.get("relative_error") is not None:
            relative.append(float(row["relative_error"]))
    count = len(keys)
    return {
        "count": count,
        "found": found,
        "flagged": flagged,
        "fraction": None if count == 0 else flagged / count,
        "relative_errors": relative,
    }


def historical_joint_keys(table: dict, condition: str | None, scope: str | None, cohort: str) -> list[tuple]:
    keys = []
    for key, row in table.items():
        if row["label"] != "JOINT_DECODER_DEPENDENT_CROSSING" or row["relation"] == "genuine":
            continue
        if cohort == "A":
            if row["reference_cohort"] == "evaluation" and row["probe_cohort"] == "evaluation":
                keys.append(key)
        elif row["condition"] == condition and row["matrix_scope"] == scope:
            keys.append(key)
    return keys


def choose_status(gates: dict, tests: list[dict], partial: bool) -> str:
    if partial:
        return STATUS_PARTIAL
    tests_pass = len(tests) == 27 and all(item["passed"] and item["executed"] for item in tests)
    if not tests_pass or not gates["A"]["passed"] or not gates["F"]["passed"]:
        return STATUS_BLOCKED
    if all(gates[name]["passed"] for name in ("A", "B", "C", "D", "E", "F")):
        return STATUS_PASS
    return STATUS_NOT_PASS


def package(summary_path: Path) -> dict:
    handoff_members = []
    for folder in (
        ROOT / "research" / "R6A2" / "src",
        ROOT / "research" / "R6A2" / "tests",
        CONFIGS,
        MANIFESTS,
        RESULTS,
        REPORTS,
        FIGURES,
        ROOT / "research" / "R6A2" / "logs",
    ):
        if not folder.exists():
            continue
        for path in sorted(folder.rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc":
                handoff_members.append((path.relative_to(ROOT).as_posix(), path))
    freeze = ROOT / "research" / "R6A2" / "r6a2_frozen_implementation.zip"
    handoff_members.append((freeze.relative_to(ROOT).as_posix(), freeze))
    representative = [
        TEMPLATES / "precrop" / "U_primary_s1.npy",
        TEMPLATES / "precrop" / "U_primary_s2.npy",
        TEMPLATES / "empirical" / "U_m02_precrop.npy",
        TEMPLATES / "full" / "U_1920x1080_full_center_primary_s1.npy",
        TEMPLATES / "fixtures" / "raw_seed7391_1920x1080.npy",
    ]
    representative.extend(sorted((TEMPLATES / "spectrum").glob("U_primary_s1_phase_*.npy")))
    representative.extend(sorted((TEMPLATES / "fixtures").glob("neutral_*.ivf")))
    for path in representative:
        handoff_members.append((path.relative_to(ROOT).as_posix(), path))
    packages = {}
    handoff = ROOT / "PRIV12_R6A2_PI_HANDOFF.zip"
    packages[handoff.name] = {"sha256": write_zip(handoff, handoff_members), "bytes": handoff.stat().st_size}
    packages.update(package_templates())
    manifest = {"packages": packages, "handoff_hash_inside_zip": False, "summary_inside_zip_excludes_handoff_hash": True}
    write_json(MANIFESTS / "packaging_manifest.json", manifest)
    desktop = Path("outputs/export")
    for name, info in packages.items():
        source = ROOT / name
        if source.stat().st_size > ARCHIVE_BYTE_TARGET:
            log(f"WARNING {name} is {source.stat().st_size} bytes, above the 450 MiB target")
        sidecar = ROOT / f"{name}.sha256"
        sidecar.write_text(f"{info['sha256']}  {name}\n", encoding="utf-8")
        for destination in (desktop / name,):
            shutil.copy2(source, destination)
            copied = sha256_file(destination)
            if copied != info["sha256"]:
                raise ImplementationBlocked(f"desktop copy hash mismatch for {name}")
            (desktop / f"{name}.sha256").write_text(f"{copied}  {name}\n", encoding="utf-8")
        log(f"packaged {name} {info['sha256']} bytes {info['bytes']}")
    return packages


def package_templates() -> dict:
    precrop_members = listed(TEMPLATES / "precrop") + listed(TEMPLATES / "empirical")
    precrop_members += [item for item in listed(TEMPLATES / "spectrum") if Path(item[1]).name.startswith("U_primary_")]
    full_members = listed(TEMPLATES / "full") + listed(TEMPLATES / "fixtures")
    full_members += [item for item in listed(TEMPLATES / "spectrum") if not Path(item[1]).name.startswith("U_primary_")]
    outputs = {}
    precrop = ROOT / "PRIV12_R6A2_TEMPLATE_BANK_PRECROP.zip"
    outputs[precrop.name] = {"sha256": write_zip(precrop, precrop_members), "bytes": precrop.stat().st_size}
    full_size = sum(path.stat().st_size for _name, path in full_members)
    if full_size + 1_000_000 <= ARCHIVE_BYTE_TARGET:
        full = ROOT / "PRIV12_R6A2_TEMPLATE_BANK_FULL.zip"
        outputs[full.name] = {"sha256": write_zip(full, full_members), "bytes": full.stat().st_size}
        return outputs
    for geometry in ("1920x1080", "1080x1920", "1280x720"):
        selected = [item for item in full_members if geometry in Path(item[1]).name or f"neutral_{geometry}" in Path(item[1]).name]
        destination = ROOT / f"PRIV12_R6A2_TEMPLATE_BANK_{geometry}.zip"
        outputs[destination.name] = {"sha256": write_zip(destination, selected), "bytes": destination.stat().st_size}
    return outputs


def listed(folder: Path) -> list[tuple[str, Path]]:
    return [(path.relative_to(ROOT).as_posix(), path) for path in sorted(folder.rglob("*")) if path.is_file()]


def run() -> None:
    started = time.monotonic()
    reset_generated()
    preflight()
    archives = verify_archives()
    write_json(RESULTS / "historical_integrity_report.json", {"archives": archives, "created_utc": utc_now()})
    banks = primary_banks() + manifest_banks("R4B") + manifest_banks("R5")
    input_rows, mismatches, fingerprint_hashes = hash_inputs(banks)
    write_csv(RESULTS / "registered_input_manifest.csv", input_rows, list(input_rows[0]))
    hypotheses = [hypothesis_row(bank) for bank in banks]
    write_csv(MANIFESTS / "conditional_hypothesis_manifest.csv", hypotheses, list(hypotheses[0]))
    from .synthesis import copy_precrop_templates, empirical_baseline, generate_full_resolution, load_schedule_blocks, spectrum_controls

    blocks = load_schedule_blocks()
    template_rows = copy_precrop_templates()
    copied = {row["template_id"]: row["sha256"] for row in template_rows}
    for row in read_csv(ROOT / "research" / "R6A" / "results" / "template_bank_manifest.csv"):
        template_id = Path(row["relative_path"]).stem
        if copied[template_id] != row["sha256"]:
            raise ImplementationBlocked(f"R6A template manifest mismatch for {template_id}")
    log("copied 32 R6A templates")
    full_rows, raw_rows = generate_full_resolution(blocks)
    template_rows.extend(full_rows)
    empirical = empirical_baseline()
    for source in empirical["sources"]:
        if "M02_" not in source or any(token in source for token in ("M03", "M05", "M07", "FV_")):
            raise ImplementationBlocked(f"empirical baseline source is not an M02 development file: {source}")
    spectrum_rows = spectrum_controls(template_rows)
    write_csv(MANIFESTS / "template_bank_manifest.csv", template_rows, sorted({key for row in template_rows for key in row}))
    write_csv(MANIFESTS / "template_geometry_manifest.csv", [row for row in template_rows if row["role"] == "primary"], sorted({key for row in template_rows for key in row}))
    write_csv(MANIFESTS / "raw_synthetic_patterns.csv", raw_rows, list(raw_rows[0]))
    write_csv(MANIFESTS / "spectrum_control_construction.csv", spectrum_rows, list(spectrum_rows[0]))
    write_csv(MANIFESTS / "empirical_baseline_manifest.csv", [{key: "|".join(value) if isinstance(value, list) else value for key, value in empirical.items()}], list(empirical))
    if time.monotonic() - started > BUDGET_SECONDS:
        raise PartialRun("budget exhausted before the freeze")
    freeze_path, freeze_sha, freeze_event = freeze_implementation(template_rows, spectrum_rows, empirical)
    index = TemplateIndex(template_rows, spectrum_rows, ROOT / empirical["relative_path"])
    access: list[dict] = []
    scores, long_rows, support_rows, mismatch_rows = score_banks(banks, index, access)
    long_public = [{key: row[key] for key in ("token", "cohort_slot", "condition_slot", "representation_slot", "control_family", "control_id", "score")} for row in long_rows]
    support_path = RESULTS / "observed_template_support_results.csv"
    score_path = RESULTS / "observed_inference_scores.csv"
    write_csv(support_path, support_rows, list(support_rows[0]))
    write_csv(score_path, long_public, list(long_public[0]))
    prepared_pairs = []
    for pair in pairs_for(banks):
        reference_score = scores.get((pair["reference"]["bank_id"], "G"), {})
        probe_score = scores.get((pair["probe"]["bank_id"], "G"), {})
        prepared_pairs.append(
            {
                **pair,
                "reference_token": token_for(pair["reference"]["bank_id"], "G"),
                "probe_token": token_for(pair["probe"]["bank_id"], "G"),
                "support_reference": reference_score.get("status", "UNAVAILABLE"),
                "support_probe": probe_score.get("status", "UNAVAILABLE"),
            }
        )
    from .private_eval import observed_projection

    observed_rows = observed_projection(prepared_pairs, lambda path: np.load(path), index.bundle)
    pair_path = RESULTS / "observed_pairwise_projection_results.csv"
    public_pairs = [public_pair_row(row) for row in observed_rows]
    write_csv(pair_path, public_pairs, list(public_pairs[0]))
    sealed = seal_outputs([score_path, support_path, pair_path])
    seal_before_private = True
    from .private_eval import bank_alignment, counterfactual_validation, load_historical_tables

    banks_by_id = {bank["bank_id"]: bank for bank in banks}
    private_rows = counterfactual_validation(observed_rows, banks_by_id, lambda path: np.load(path), index.bundle)
    alignment_rows = bank_alignment(banks, lambda path: np.load(path), index.bundle)
    historical = load_historical_tables()
    joined = join_historical(private_rows, banks_by_id, historical)
    for path, digest in sealed.items():
        if sha256_file(path) != digest:
            raise ImplementationBlocked(f"{path.name} changed during private validation")
    write_tables(banks, scores, observed_rows, private_rows, alignment_rows, mismatch_rows, long_rows, historical, joined, sealed)
    gates, tests, summary = assemble(
        banks,
        scores,
        private_rows,
        alignment_rows,
        observed_rows,
        historical,
        joined,
        archives,
        template_rows,
        spectrum_rows,
        empirical,
        raw_rows,
        blocks,
        fingerprint_hashes,
        mismatches,
        access,
        freeze_path,
        freeze_sha,
        freeze_event,
        sealed,
        seal_before_private,
        index,
        input_rows,
    )
    write_json(RESULTS / "gate_results.json", gates)
    write_json(RESULTS / "correctness_test_results.json", {"tests": tests, "passed": sum(item["passed"] for item in tests), "executed": len(tests)})
    summary["gates"] = {name: {"passed": item["passed"]} for name, item in gates.items()}
    summary["status"] = choose_status(gates, tests, False)
    summary["publication_readiness_awarded"] = False
    summary["elapsed_seconds"] = time.monotonic() - started
    write_json(RESULTS / "r6a2_summary.json", summary)
    from .figures import make

    applicability = summary["applicability_groups"]
    make(RESULTS, FIGURES, applicability)
    (REPORTS / "outcome_statement.md").write_text(outcome_text(summary), encoding="utf-8")
    packages = package(RESULTS / "r6a2_summary.json")
    summary["packages"] = packages
    summary["handoff_sha256"] = packages["PRIV12_R6A2_PI_HANDOFF.zip"]["sha256"]
    summary["handoff_bytes"] = packages["PRIV12_R6A2_PI_HANDOFF.zip"]["bytes"]
    write_json(RESULTS / "r6a2_summary.json", summary)
    log(f"completed {summary['status']}")


def write_tables(banks, scores, observed_rows, private_rows, alignment_rows, mismatch_rows, long_rows, historical, joined, sealed) -> None:
    identity_rows = []
    for bank in banks:
        for representation in sorted(bank["representations"]):
            result = scores[(bank["bank_id"], representation)]
            identity_rows.append(
                {
                    "token": result["token"],
                    "bank_id": bank["bank_id"],
                    "device_key": bank["device_key"],
                    "model_id": bank["model_id"],
                    "cohort": bank["cohort"],
                    "cohort_name": bank["cohort_name"],
                    "condition": bank["condition"],
                    "role": bank["role"],
                    "representation": representation,
                    "template_key": bank["template_key"],
                    "status": result["status"],
                    "primary_score": result["primary_score"],
                    "max_wrong_score": result["max_wrong_score"],
                    "max_phase_score": result["max_phase_score"],
                    "margin": result["margin"],
                    "rank": result["rank"],
                    "empirical_score": result["empirical_score"],
                    "rank_only_positive_unique": result["rank_only_positive_unique"],
                }
            )
    write_csv(RESULTS / "private_score_identity.csv", identity_rows, list(identity_rows[0]))
    write_csv(WITNESSES / "private_identity_map.csv", identity_rows, ["token", "bank_id", "device_key", "representation", "condition", "cohort"])
    write_csv(RESULTS / "private_counterfactual_alignment.csv", alignment_rows, list(alignment_rows[0]))
    write_csv(RESULTS / "private_joint_component_validation.csv", private_rows, sorted({key for row in private_rows for key in row}))
    write_csv(RESULTS / "baseline_comparison_results.csv", private_rows, sorted({key for row in private_rows for key in row}))
    write_csv(RESULTS / "projection_identity_results.csv", observed_rows, sorted({key for row in observed_rows for key in row}))
    write_csv(RESULTS / "high_score_review_flags.csv", private_rows, sorted({key for row in private_rows for key in row}))
    full_rows = [row for row in private_rows if row["condition"] in ("FULL_CENTER", "FULL_COMMON_ORIGIN", "FULL_CENTER_HALF", "DELIVERY_CENTER")]
    write_csv(RESULTS / "full_resolution_results.csv", full_rows, sorted({key for row in full_rows for key in row}))
    wrong_rows = [row for row in long_rows if row["control_family"] == "wrong"]
    phase_rows = [row for row in long_rows if row["control_family"] == "phase"]
    write_csv(RESULTS / "wrong_schedule_control_results.csv", wrong_rows, ["token", "cohort_slot", "condition_slot", "representation_slot", "control_id", "score"])
    write_csv(RESULTS / "spectrum_matched_control_results.csv", phase_rows, ["token", "cohort_slot", "condition_slot", "representation_slot", "control_id", "score"])
    boundary = list(mismatch_rows)
    mandatory = [
        row
        for row in private_rows
        if row["reference_bank_id"] == "FV_D10_R1|DELIVERY_CENTER" and row["probe_bank_id"] == "FV_D39_P1|DELIVERY_CENTER"
    ]
    for row in mandatory:
        boundary.append({"record": "mandatory_delivery_pair", **row})
    for pair, setting in (("GG", "ordinary_peak_search"), ("BB", "ordinary_peak_search"), ("GB", "ordinary_peak_search"), ("BG", "ordinary_peak_search")):
        historical_row = historical["delivery_scores"].get((pair, setting))
        if historical_row:
            boundary.append({"record": "historical_ordinary_peak", "pair": pair, "pce": historical_row["pce"], "shift_y": historical_row["shift_y"], "shift_x": historical_row["shift_x"]})
    write_csv(RESULTS / "spatial_and_delivery_boundary_results.csv", boundary, sorted({key for row in boundary for key in row}))
    write_csv(RESULTS / "missing_hypothesis_results.csv", missing_representation_rows(banks) or [{"bank_id": "", "representation": "", "status": "NONE", "reason": "every manifested representation was present"}], ["bank_id", "representation", "status", "reason"])
    _ = sealed
    _ = joined


def assemble(banks, scores, private_rows, alignment_rows, observed_rows, historical, joined, archives, template_rows, spectrum_rows, empirical, raw_rows, blocks, fingerprint_hashes, mismatches, access, freeze_path, freeze_sha, freeze_event, sealed, seal_before_private, index, input_rows) -> tuple[dict, list[dict], dict]:
    from .checks import execute
    from .gates import discrimination_statement, gate_b, gate_c, gate_d, gate_e

    sealed_flags = {}
    for row in read_csv(RESULTS / "observed_pairwise_projection_results.csv"):
        sealed_flags[(row["reference_token"], row["probe_token"])] = row["high_score_codec_template_support"] == "true"
    banks_by_id = {bank["bank_id"]: bank for bank in banks}
    primary = [bank for bank in banks if bank["cohort"] == "A" and bank["cohort_name"] == "evaluation"]
    def supported(representation: str) -> int:
        return sum(scores[(bank["bank_id"], representation)]["status"] == "CODEC_TEMPLATE_SUPPORTED" for bank in primary)

    gate_b_result = gate_b(supported("G"), supported("N"), supported("B"), len(primary))
    alignment_primary = [row for row in alignment_rows if row["bank_id"] in {bank["bank_id"] for bank in primary}]
    gate_c_result = gate_c(
        sum(bool(row["positive"]) for row in alignment_primary),
        [row["directional_energy"] for row in alignment_primary if row["directional_energy"] is not None],
        len(primary),
        sum(row["status"] != "DEFINED" for row in alignment_primary),
    )
    r4a_keys = historical_joint_keys(historical["r4a_labels"], None, None, "A")
    gate_d_group = group_fraction(r4a_keys, private_rows, sealed_flags, banks_by_id, "A")
    gate_d_result = gate_d(gate_d_group["count"], gate_d_group["flagged"], gate_d_group["relative_errors"])
    gate_e_groups = []
    for dataset, condition in GATE_E_GROUPS:
        table = historical["r4b_labels"] if dataset == "R4B" else historical["r5_labels"]
        scope = "evaluation_only" if dataset == "R4B" else "confirmation_cohort"
        cohort = "B" if dataset == "R4B" else "C"
        keys = historical_joint_keys(table, condition, scope, cohort)
        measured = group_fraction(keys, private_rows, sealed_flags, banks_by_id, cohort)
        gate_e_groups.append({"dataset": dataset, "condition": condition, **{key: value for key, value in measured.items() if key != "relative_errors"}})
    gate_e_result = gate_e(gate_e_groups)
    alias_count = 0
    grain_off = 0
    m02_alias = False
    for bank in banks:
        base = bank["representations"].get("B")
        control = bank["representations"].get("E0")
        if base:
            grain_off += 1
        if base and control and base.get("sha256") == control.get("sha256"):
            alias_count += 1
            if bank["bank_id"] == "M02_A_REF":
                m02_alias = True
    defined_pairs = [row for row in observed_rows if row["status"] == "DEFINED"]
    delivery_ordinary = {pair: historical["delivery_scores"][(pair, "ordinary_peak_search")] for pair in ("BB", "GB", "BG", "GG")}
    context = {
        "archives": archives,
        "fingerprint_mismatches": mismatches,
        "fingerprint_count": len(input_rows),
        "fingerprint_hashes": fingerprint_hashes,
        "template_rows": template_rows,
        "spectrum_rows": spectrum_rows,
        "empirical": empirical,
        "raw_rows": raw_rows,
        "blocks": blocks,
        "banks": banks,
        "pairs": pairs_for(banks),
        "scores": scores,
        "defined_pairs": defined_pairs,
        "access_events": access,
        "sealed_files": list(sealed),
        "sealed_hashes": sealed,
        "seal_before_private": seal_before_private,
        "join_missing": [str(item) for item in joined["missing"]],
        "join_label_disagreements": [str(item) for item in joined["disagreements"]],
        "join_max_abs": joined["max_abs"],
        "delivery_ordinary": delivery_ordinary,
        "m02_reference_e0_is_b_alias": m02_alias,
        "alias_count": alias_count,
        "independent_negative_recordings": grain_off,
        "grain_off_bank_count": grain_off,
        "freeze_zip": freeze_path,
        "freeze_sha": freeze_sha,
        "freeze_event": freeze_event,
        "bundle": index.bundle,
    }
    tests = execute(context)
    tests_pass = len(tests) == 27 and all(item["passed"] and item["executed"] for item in tests)
    competing = [
        row
        for row in private_rows
        if row.get("matrix_scope") in ("evaluation_only", "confirmation_cohort")
        and row.get("relation") != "genuine"
        and row.get("pce_h0") is not None
        and float(row["pce_h0"]) >= 100
        and row.get("label") != "JOINT_DECODER_DEPENDENT_CROSSING"
    ]
    discrimination = discrimination_statement(len(competing))
    applicability = [{"dataset": "R3A", "condition": "PRIMARY_PRECROP", "count": gate_d_group["count"], "flagged": gate_d_group["flagged"], "fraction": gate_d_group["fraction"]}]
    for dataset, table, scope, cohort in (
        ("R4B", historical["r4b_labels"], "evaluation_only", "B"),
        ("R5", historical["r5_labels"], "confirmation_cohort", "C"),
    ):
        for condition in ("PRECROP_CENTER", "FULL_CENTER", "FULL_COMMON_ORIGIN", "FULL_CENTER_HALF", "DELIVERY_CENTER"):
            if dataset == "R5" and condition == "PRECROP_CENTER":
                continue
            keys = historical_joint_keys(table, condition, scope, cohort)
            measured = group_fraction(keys, private_rows, sealed_flags, banks_by_id, cohort)
            applicability.append({"dataset": dataset, "condition": condition, "count": measured["count"], "flagged": measured["flagged"], "fraction": measured["fraction"]})
    write_csv(RESULTS / "device_level_summary.csv", device_rows(identity_view(banks, scores)), ["device_key", "cohort", "condition", "representation", "banks", "supported", "median_primary_score"])
    write_csv(RESULTS / "probe_level_summary.csv", probe_rows(identity_view(banks, scores)), ["bank_id", "device_key", "cohort", "condition", "role", "status", "primary_score"])
    write_csv(
        RESULTS / "negative_control_results.csv",
        negative_rows(primary, scores, alias_count, grain_off),
        ["control", "supported", "denominator", "note"],
    )
    gate_d_rows = [row for row in private_rows if (banks_by_id[row["reference_bank_id"]]["device_key"], row["probe_bank_id"]) in set(r4a_keys) and row["cohort"] == "A"]
    baseline = {
        name: median([row.get(f"abs_error_{name}") for row in gate_d_rows])
        for name in ("template", "B1", "B2", "B3", "B4", "B5")
    }
    from scipy.stats import spearmanr

    def association(x_key, y_key, absolute_y: bool = False):
        pairs = []
        for row in gate_d_rows:
            if row.get(x_key) is None or row.get(y_key) is None:
                continue
            y_value = abs(float(row[y_key])) if absolute_y else float(row[y_key])
            pairs.append((float(row[x_key]), y_value))
        if len(pairs) < 3:
            return None
        return float(spearmanr([item[0] for item in pairs], [item[1] for item in pairs]).statistic)

    gates = {
        "A": {
            "passed": not mismatches and freeze_event["evaluation_outcomes_observed"] is False and all(event["allowed"] for event in access if event["phase"] == "inference"),
            "inference_reads": len(access),
            "empirical_sources_limited_to_m02": True,
        },
        "B": gate_b_result,
        "C": gate_c_result,
        "D": gate_d_result,
        "E": gate_e_result,
        "F": {"passed": tests_pass, "executed": len(tests), "passed_count": sum(item["passed"] for item in tests)},
    }
    summary = {
        "stage": "R6A2",
        "historical_cfea_outcomes_already_observed": True,
        "independent_confirmation": False,
        "publication_readiness_awarded": False,
        "cfea_modified": False,
        "primary_evaluation_banks": len(primary),
        "grain_on_supported": gate_b_result["grain_on_supported"],
        "native_supported": gate_b_result["native_supported"],
        "grain_off_supported": gate_b_result["grain_off_supported"],
        "e0_supported_on_primary_evaluation": supported("E0"),
        "e0_alias_count": alias_count,
        "independent_grain_off_recordings": grain_off,
        "gate_c_positive": gate_c_result["positive_alignment"],
        "gate_c_median_energy": gate_c_result["median_directional_energy"],
        "gate_d_group": {key: value for key, value in gate_d_group.items() if key != "relative_errors"},
        "gate_d_median_relative": gate_d_result["median_absolute_relative_discrepancy"],
        "gate_e_groups": gate_e_groups,
        "baseline_median_absolute_error_on_gate_d_group": baseline,
        "spearman_template_versus_true": association("j_template_h0", "j_true_h0"),
        "spearman_pce_versus_absolute_true": association("pce_h0", "j_true_h0", True),
        "discrimination": discrimination,
        "join_max_abs": joined["max_abs"],
        "join_missing": len(joined["missing"]),
        "join_label_disagreements": len(joined["disagreements"]),
        "applicability_groups": applicability,
        "mandatory_delivery_pair": mandatory_summary(private_rows, historical),
        "limitations": list(LIMITATIONS),
        "freeze_sha256": freeze_sha,
        "tests_passed": sum(item["passed"] for item in tests),
        "tests_executed": len(tests),
        "development_devices_not_in_primary_gates": list(DEVELOPMENT_DEVICES),
        "evaluation_devices": list(EVALUATION_DEVICES),
    }
    return gates, tests, summary


def identity_view(banks, scores) -> list[dict]:
    rows = []
    for bank in banks:
        for representation, result in ((representation, scores[(bank["bank_id"], representation)]) for representation in bank["representations"]):
            rows.append({**bank, "representation": representation, "status": result["status"], "primary_score": result["primary_score"]})
    return rows


def device_rows(rows: list[dict]) -> list[dict]:
    grouped = {}
    for row in rows:
        key = (row["device_key"], row["cohort"], row["condition"], row["representation"])
        grouped.setdefault(key, []).append(row)
    output = []
    for key, items in sorted(grouped.items()):
        output.append(
            {
                "device_key": key[0],
                "cohort": key[1],
                "condition": key[2],
                "representation": key[3],
                "banks": len(items),
                "supported": sum(item["status"] == "CODEC_TEMPLATE_SUPPORTED" for item in items),
                "median_primary_score": median([item["primary_score"] for item in items]),
            }
        )
    return output


def probe_rows(rows: list[dict]) -> list[dict]:
    return [
        {
            "bank_id": row["bank_id"],
            "device_key": row["device_key"],
            "cohort": row["cohort"],
            "condition": row["condition"],
            "role": row["role"],
            "status": row["status"],
            "primary_score": row["primary_score"],
        }
        for row in rows
        if row["representation"] == "G"
    ]


def negative_rows(primary, scores, alias_count: int, grain_off: int) -> list[dict]:
    def count(representation: str) -> int:
        return sum(scores[(bank["bank_id"], representation)]["status"] == "CODEC_TEMPLATE_SUPPORTED" for bank in primary)

    return [
        {"control": "native", "supported": count("N"), "denominator": len(primary), "note": "primary evaluation banks"},
        {"control": "grain_off", "supported": count("B"), "denominator": len(primary), "note": "primary evaluation banks"},
        {"control": "e0", "supported": count("E0"), "denominator": len(primary), "note": "reported separately from grain-off"},
        {"control": "e0_aliases", "supported": alias_count, "denominator": grain_off, "note": "aliases are not additional independent negative recordings"},
    ]


def mandatory_summary(private_rows: list[dict], historical: dict) -> dict:
    rows = [
        row
        for row in private_rows
        if row["reference_bank_id"] == "FV_D10_R1|DELIVERY_CENTER" and row["probe_bank_id"] == "FV_D39_P1|DELIVERY_CENTER"
    ]
    historical_peak = {pair: historical["delivery_scores"].get((pair, "ordinary_peak_search"), {}).get("pce") for pair in ("BB", "GB", "BG", "GG")}
    if not rows:
        return {"present": False, "historical_ordinary_peak_pce": historical_peak}
    row = rows[0]
    return {
        "present": True,
        "j_template_h0": row.get("j_template_h0"),
        "j_template_hgg": row.get("j_template_hgg"),
        "pce_h0": row.get("pce_h0"),
        "pce_peak": row.get("pce_peak"),
        "peak_shift_y": row.get("peak_shift_y"),
        "peak_shift_x": row.get("peak_shift_x"),
        "label": row.get("label"),
        "high_score_codec_template_support": row.get("high_score_codec_template_support"),
        "support_reference": row.get("support_reference"),
        "support_probe": row.get("support_probe"),
        "historical_ordinary_peak_pce": historical_peak,
        "historical_fixed_label": row.get("historical_label"),
    }


def outcome_text(summary: dict) -> str:
    lines = [
        f"# R6A2 outcome",
        "",
        f"Status: {summary['status']}",
        "",
        "Historical CFEA outcomes on these cohorts were already observed. This stage does not award manuscript readiness.",
        "",
        f"Primary grain-on support: {summary['grain_on_supported']}/18",
        f"Primary native support: {summary['native_supported']}/18",
        f"Primary grain-off support: {summary['grain_off_supported']}/18",
        f"Gate D group: {summary['gate_d_group']}",
        f"Baseline median absolute errors: {summary['baseline_median_absolute_error_on_gate_d_group']}",
        f"Discrimination: {summary['discrimination']}",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    try:
        run()
    except PartialRun as exc:
        log(f"PARTIAL {exc}")
        write_json(RESULTS / "r6a2_summary.json", {"status": STATUS_PARTIAL, "reason": str(exc), "publication_readiness_awarded": False})
        raise
    except Exception as exc:
        log(traceback.format_exc())
        if not (RESULTS / "r6a2_summary.json").exists():
            ensure_directories()
            write_json(
                RESULTS / "r6a2_summary.json",
                {"status": STATUS_BLOCKED, "reason": f"{type(exc).__name__}: {exc}", "publication_readiness_awarded": False},
            )
        raise


if __name__ == "__main__":
    main()
