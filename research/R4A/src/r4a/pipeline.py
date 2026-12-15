"""R4A entry point. The freeze is written before CFEA scores are computed."""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

from r4a.analyze import analyze, loader_checksum
from r4a.audit import audit_historical
from r4a.catalog import build_catalog, structural_expectations
from r4a.checks import integration_tests, synthetic_tests
from r4a.common import MANIFESTS, REPORTS, RESULTS, ROOT, STAGE, WITNESSES, ensure_dirs, log, sha256_file, write_json
from r4a.energy import clarify_temporal_energy
from r4a.figures import make_figures
from r4a.freeze import ensure_freeze, verify_freeze
from r4a.summarize import summarize

HANDOFF = ROOT / "PRIV12_R4A_PI_HANDOFF.zip"
SURFACES = ROOT / "PRIV12_R4A_CROSSING_SURFACES.zip"
REPLAY = ROOT / "PRIV12_R3A_REPRESENTATIVE_REPLAY.zip"
DESKTOP = Path("outputs/export")
SEND_LIMIT = 500 * 1024 * 1024


def main() -> None:
    from r4a.common import bootstrap

    bootstrap()
    ensure_dirs()
    if HANDOFF.exists() and (RESULTS / "r4a_summary.json").exists() and (STAGE / "r4a_freeze_event.json").exists():
        log("R4A handoff already exists")
        return
    log("audit")
    audit = audit_historical()
    log("temporal energy")
    energy = clarify_temporal_energy()
    log("catalog")
    specs, notes = build_catalog()
    write_json(MANIFESTS / "catalog_notes.json", notes)
    preflight = _preflight(audit, energy, specs)
    write_json(RESULTS / "preflight_checks.json", preflight)
    if not preflight["passed"]:
        write_json(RESULTS / "correctness_test_results.json", {"tests": preflight["tests"], "passed": False, "stage": "preflight"})
        log("preflight failed; no freeze and no CFEA evaluation")
        raise SystemExit(1)
    log("freeze")
    ensure_freeze()
    log("CFEA evaluation")
    state = analyze(specs)
    summary = summarize()
    make_figures()
    tests = synthetic_tests() + integration_tests()
    failed = [item for item in tests if not item["passed"]]
    if state["skipped_groups"] or failed:
        status = "R4A_PARTIAL_PENDING_PI_DECISION"
    else:
        status = "R4A_COMPLETE_PENDING_PI_AUDIT"
    summary["status"] = status
    summary["correctness_failed"] = failed
    summary["skipped_groups"] = state["skipped_groups"]
    summary["elapsed_seconds"] = state["elapsed_seconds"]
    write_json(RESULTS / "r4a_summary.json", summary)
    write_json(RESULTS / "correctness_test_results.json", {
        "tests": tests,
        "passed_count": sum(1 for item in tests if item["passed"]),
        "failed_count": len(failed),
        "all_passed": not failed,
    })
    report = REPORTS / "R4A_EXECUTION_REPORT.md"
    text = report.read_text(encoding="utf-8")
    text = text.replace("Status is recorded in `r4a_summary.json` after the correctness tests are attached.", f"Status: {status}")
    report.write_text(text, encoding="utf-8")
    verify_freeze()
    log("package")
    package = _package()
    summary["package"] = package
    write_json(RESULTS / "r4a_summary.json", summary)
    # The summary hash is outside the zip. A packaging manifest records the sealed hashes.
    write_json(MANIFESTS / "packaging_manifest.json", package)
    log(f"status {status}")
    log(json.dumps(package, indent=2))


def _preflight(audit: dict, energy: dict, specs: list[dict]) -> dict:
    tests = []

    def add(name: str, passed: bool, detail) -> None:
        tests.append({"id": name, "passed": bool(passed), "detail": detail})
        log(f"preflight {name} {passed}")

    counts = structural_expectations(specs)
    add("catalog_primary", counts["r3a_primary_factorial"] == 128 and counts["r3a_secondary_factorial"] == 128, counts)
    add("catalog_evaluation", counts["r3a_primary_evaluation_factorial"] == 72 and counts["r3a_primary_evaluation_different_device"] == 60, counts)
    add("catalog_e0", counts["r3a_primary_e0"] == 128, counts)
    witness_ids = set()
    for spec in specs:
        witness_ids.update(part for part in spec["witness_ids"].split("|") if part)
    required = {"genuine", "same_model_different_device", "different_model", "e0_negative_control"}
    add("witness_ids", required <= witness_ids, sorted(witness_ids))
    add("r2_present", any(spec["study"] == "R2B" and spec["family"] == "factorial" for spec in specs) and any(spec["study"] == "R2A" for spec in specs), "R2A and R2B factorial specs")
    add("archives", audit["archives_match"], audit["archives_match"])
    add("fingerprints_256", audit["fingerprint_manifest_matches"] == 256 and audit["fingerprint_manifest_rows"] == 256, audit["fingerprint_manifest_matches"])
    add("bitstreams_64", audit["bitstream_matches"] == 64 and audit["bitstream_rows"] == 64, audit["bitstream_matches"])
    replay = audit["replay"]
    add("replay_hashes", replay["expected_hash_matches"] == replay["expected_hash_checks"] and replay["missing"] == 0, replay)
    pooled_ok = all(
        energy["medians"]["all_recordings"][f"max_abs_pooled_minus_historical_{count}"] <= 1e-6
        for count in (16, 32, 64, 96)
    )
    add("pooled_energy_matches_historical_table", pooled_ok, energy["medians"]["all_recordings"])
    synthetic = synthetic_tests()
    for item in synthetic:
        add(item["id"], item["passed"], item["detail"])
    checksum = loader_checksum(specs)
    add("loader_checksum", checksum["passed"], checksum["checks"])
    return {"passed": all(item["passed"] for item in tests), "tests": tests}


def _package() -> dict:
    handoff_members = []
    for path in STAGE.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(ROOT).as_posix()
        if "__pycache__" in relative or relative.endswith(".pyc"):
            continue
        if "/surfaces/eval_gg100/" in relative:
            continue
        if path.name == "packaging_manifest.json":
            continue
        handoff_members.append(path)
    handoff = _zip(HANDOFF, handoff_members)
    crossing = [path for path in (WITNESSES / "surfaces" / "eval_gg100").glob("*") if path.is_file()] if (WITNESSES / "surfaces" / "eval_gg100").exists() else []
    surfaces = _zip(SURFACES, crossing) if crossing else {"bytes": 0, "sha256": "", "members": 0, "verified": True}
    replay_members = _replay_members()
    replay = _zip(REPLAY, replay_members)
    copied = []
    for archive in (HANDOFF, REPLAY):
        if archive.exists() and archive.stat().st_size <= SEND_LIMIT:
            destination = DESKTOP / archive.name
            destination.write_bytes(archive.read_bytes())
            sidecar = destination.with_suffix(destination.suffix + ".sha256")
            sidecar.write_text(f"{sha256_file(destination)}  {destination.name}\n", encoding="utf-8")
            copied.append(str(destination))
    return {"handoff": handoff, "crossing_surfaces": surfaces, "replay": replay, "desktop": copied}


def _replay_members() -> list[Path]:
    members = [RESULTS / "r3a_replay_resource_manifest.csv"]
    readme = REPORTS / "R3A_REPLAY_README.md"
    readme.write_text(
        "\n".join([
            "# R3A representative replay resources",
            "",
            "Recordings: M02_A_R1, M02_A_R2, M02_B_P1, M03_A_R1, M03_A_R2, M03_B_P1, M07_A_P2.",
            "M02_A_R2 and M03_A_R2 are included because the enrollment fingerprint combines R1 and R2.",
            "",
            "This zip contains the fingerprint arrays, the pinned PRNU source, and the hash manifest.",
            "Canonical YUV, decoded YUV, and W2 residual arrays are not duplicated.",
            "Their paths and SHA-256 values are in r3a_replay_resource_manifest.csv.",
            "They remain in the workspace and in PRIV12_R3A_RAW_EVIDENCE.zip.",
            "SHA-256 of that raw archive: e1565ef29eb184c4e65cf6e90fb7ef0c5f1fc65030dafcec1380aec6f20f09f7.",
            "",
            "Do not replace the archived fingerprints with regenerated arrays.",
            "A regenerated extract must be labeled as regenerated.",
            "",
            "Reproduction uses the frozen R4A implementation and the historical pce_scores correlation.",
            "PRNU parameters remain db4, 4 levels, sigma 5, commit 91e1585a39287e26f9e770b71cf9124c35d9248d.",
            "",
        ]),
        encoding="utf-8",
    )
    members.append(readme)
    manifest = __import__("csv").DictReader((RESULTS / "r3a_replay_resource_manifest.csv").open(encoding="utf-8"))
    for row in manifest:
        if row["kind"].startswith("fingerprint") and row["exists"] == "true":
            members.append(ROOT / row["relative_path"])
    prnu = ROOT / "research" / "R2A" / "third_party" / "prnu-python"
    for path in prnu.rglob("*"):
        if path.is_file() and "__pycache__" not in path.parts and path.suffix in {".py", ".md", ".txt"} or path.name in {"LICENSE.md", "COMMIT"}:
            if path.is_file() and "__pycache__" not in path.parts and (path.suffix in {".py", ".md", ".txt"} or path.name == "COMMIT"):
                members.append(path)
    adapter = ROOT / "research" / "R2A" / "src" / "prnu_adapter.py"
    if adapter.exists():
        members.append(adapter)
    return sorted(set(members))


def _zip(destination: Path, files: list[Path]) -> dict:
    if destination.exists():
        destination.unlink()
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
        lines = []
        for path in files:
            if not path.exists():
                continue
            name = path.relative_to(ROOT).as_posix()
            archive.write(path, name)
            lines.append(f"{sha256_file(path)}  {name}")
        archive.writestr("SHA256SUMS.txt", ("\n".join(lines) + "\n").encode("utf-8"))
    verified = _verify_zip(destination)
    digest = sha256_file(destination)
    destination.with_suffix(destination.suffix + ".sha256").write_text(f"{digest}  {destination.name}\n", encoding="utf-8")
    log(f"zip {destination.name} bytes={destination.stat().st_size} sha={digest} verified={verified['ok']}")
    return {
        "path": str(destination),
        "bytes": destination.stat().st_size,
        "sha256": digest,
        "members": verified["members"],
        "verified": verified["ok"],
    }


def _verify_zip(path: Path) -> dict:
    with zipfile.ZipFile(path) as archive:
        if archive.testzip() is not None:
            return {"ok": False, "members": 0}
        listing = {}
        for line in archive.read("SHA256SUMS.txt").decode("utf-8").splitlines():
            digest, name = line.split("  ", 1)
            listing[name] = digest
        for info in archive.infolist():
            if info.filename == "SHA256SUMS.txt":
                continue
            digest = hashlib.sha256()
            with archive.open(info) as handle:
                for chunk in iter(lambda: handle.read(1 << 20), b""):
                    digest.update(chunk)
            if digest.hexdigest() != listing.get(info.filename):
                return {"ok": False, "members": len(archive.namelist())}
        return {"ok": True, "members": len(archive.namelist())}


if __name__ == "__main__":
    main()
