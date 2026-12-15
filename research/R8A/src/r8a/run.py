"""R8A entrypoint. Freeze, observed scoring, seal, then private evaluation."""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
import subprocess
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from r8a.observe import (
    FIELDS,
    build_context,
    hard_negative_audit,
    inventory_rows,
    results_dir,
    score_observed,
    sha256_file,
    write_csv,
)
from r8a.tsa import workspace

EXPECTED_ARCHIVES = {
    "PRIV12_R6E_PI_HANDOFF.zip": "9b6cb5f41bc47447ee8fc545f9c623c4fd9c0cb44a36a2935d27dc717c35c89c",
    "PRIV12_R6E_BITSTREAMS.zip": "c7f3efba74cfdd45d4499598d2907842e24041375b3210922d21d02361b5fd6d",
    "PRIV12_R6E_FINGERPRINTS.zip": "f7d4686b46d6883f9376f6cdb16b79f1375f26e42ed32a6fb9aff5450b82d36d",
    "PRIV12_R6E_TEMPLATES.zip": "644e2e08c77ce57a5a5bfb342b854f770e4579cb5db8b483334923f9691bcc4f",
    "research/R6E/r6e_prospective_freeze.zip": "f7b6d02e58e1f431a1147d641c20fff476149c45b0e9948bc273825e670636cc",
    "PRIV12_R7_PI_HANDOFF.zip": "6422ad221a5e595ca576114df15965e942164f9f3a1c2d3aa54e316ad38a2b39",
    "PRIV12_R7C_PI_HANDOFF.zip": "130bb71b321bad2720b63e81ae52e0a638342450ef1a33989e597eef6753b1a8",
    "PRIV12_R7C_REPRODUCIBILITY.zip": "aff0c39842b613470f368b828f27d717ea338d840c40288928ea25261e896cd3",
    "PRIV12_R6CD_PI_HANDOFF.zip": "0db62ee1bed261e889ebb508427756aa57c5f236ebdd8376decaf5c99ec58da4",
    "PRIV12_R6CD_R_PI_HANDOFF.zip": "59ddb5bc5092584f08370f2c567e2d3f6af0f62e1aeb0785a8bfa213ebf5af0f",
}
R6B1_RECORDS_SHA = "6b5e0af7a7fd903d27c806d25555c8545ddf675aab1ace7caf52da0c62d35993"
DEPENDENCIES = (
    "research/R1A/src/metrics.py",
    "research/R2A/src/common.py",
    "research/R2A/src/pce_scores.py",
    "research/R4A/src/r4a/metrics.py",
    "research/R4A/src/r4a/protocol.py",
    "research/R6A2/src/r6a2/inference.py",
    "research/R6A2/src/r6a2/protocol.py",
    "research/R6A2/src/r6a2/cohort.py",
    "research/R6A2/src/r6a2/common.py",
    "research/R6B2/src/r6b2/hardneg.py",
    "research/R7/src/r7/coordinates.py",
)


def _root() -> Path:
    return workspace()


def _r8a() -> Path:
    return _root() / "research" / "R8A"


def verify_archives() -> dict:
    records = []
    ok = True
    for relative, expected in EXPECTED_ARCHIVES.items():
        path = _root() / relative
        if not path.exists():
            records.append({"path": relative, "status": "ABSENT", "expected_sha256": expected})
            ok = False
            continue
        digest = sha256_file(path)
        match = digest == expected
        ok = ok and match
        records.append({"path": relative, "status": "MATCH" if match else "MISMATCH", "sha256": digest, "expected_sha256": expected, "bytes": path.stat().st_size})
    r6b1 = []
    for path in list(_root().glob("*R6B1*")) + list(_root().glob("PRIV12_R6B1*")):
        if path.is_file():
            digest = sha256_file(path)
            r6b1.append({"path": str(path.relative_to(_root())), "sha256": digest, "is_records_archive": digest == R6B1_RECORDS_SHA})
    records_found = any(item["is_records_archive"] for item in r6b1)
    return {"archives": records, "archives_ok": ok, "r6b1_candidates": r6b1, "r6b1_records_archive": "PRESENT" if records_found else "ABSENT"}


def run_tests() -> dict:
    command = [sys.executable, "-m", "pytest", str(_r8a() / "tests" / "test_tsa.py"), "-q"]
    completed = subprocess.run(command, cwd=_root(), capture_output=True, text=True)
    output = (completed.stdout + "\n" + completed.stderr).strip()
    path = results_dir() / "correctness_tests.txt"
    path.write_text(output + "\n")
    return {"passed": completed.returncode == 0, "returncode": completed.returncode, "output": output}


def freeze_protocol(inventory_files: list[Path]) -> dict:
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    freeze_dir = _r8a() / "freeze"
    if freeze_dir.exists():
        shutil.rmtree(freeze_dir)
    payload = freeze_dir / "payload"
    payload.mkdir(parents=True)
    copied = []
    for relative in (
        "research/R8A/configs/PI_AUTHORIZED_PROTOCOL.md",
        "research/R8A/src/r8a/tsa.py",
        "research/R8A/src/r8a/observe.py",
        "research/R8A/src/r8a/private_stage.py",
        "research/R8A/src/r8a/run.py",
        "research/R8A/tests/test_tsa.py",
        *DEPENDENCIES,
    ):
        source = _root() / relative
        if not source.exists():
            raise FileNotFoundError(relative)
        destination = payload / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        copied.append({"path": relative, "sha256": sha256_file(destination)})
    for path in inventory_files:
        destination = payload / "inventory" / path.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
        copied.append({"path": f"inventory/{path.name}", "sha256": sha256_file(destination)})
    manifest = {"frozen_at_utc": stamp, "files": copied, "note": "Retrospective analysis freeze. No diagnostic score is inside this archive."}
    (payload / "FREEZE_MANIFEST.json").write_text(json.dumps(manifest, indent=2))
    archive = _r8a() / "r8a_prospective_freeze.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_STORED) as handle:
        for file in payload.rglob("*"):
            if file.is_file():
                handle.write(file, file.relative_to(payload).as_posix())
    return {"path": str(archive), "sha256": sha256_file(archive), "frozen_at_utc": stamp, "bytes": archive.stat().st_size}


def split_observed(observed: Path) -> None:
    buckets = {
        "primary": results_dir() / "primary_tsa_observed.csv",
        "wrong_schedule": results_dir() / "wrong_schedule_tsa.csv",
        "phase": results_dir() / "phase_control_tsa.csv",
        "empirical": results_dir() / "empirical_availability.csv",
    }
    handles = {name: path.open("w", newline="") for name, path in buckets.items()}
    writers = {name: csv.DictWriter(handle, fieldnames=FIELDS) for name, handle in handles.items()}
    for writer in writers.values():
        writer.writeheader()
    identity_path = results_dir() / "decomposition_checks.csv"
    with observed.open(newline="") as source, identity_path.open("w", newline="") as identity_handle:
        reader = csv.DictReader(source)
        identity_writer = csv.DictWriter(identity_handle, fieldnames=["cohort", "condition", "reference_id", "probe_id", "template_family", "template_identity", "setting", "identity_passed", "identity_max_abs", "reason"])
        identity_writer.writeheader()
        for row in reader:
            family = row["template_family"]
            if family in writers:
                writers[family].writerow(row)
            if row["setting"] == "fixed_H0":
                identity_writer.writerow({key: row[key] for key in identity_writer.fieldnames})
    for handle in handles.values():
        handle.close()


def seal_observed(files: list[Path]) -> dict:
    items = []
    for path in files:
        items.append({"path": str(path.relative_to(_root())), "sha256": sha256_file(path), "bytes": path.stat().st_size})
    payload = {
        "stage": "OBSERVED",
        "files": items,
        "permitted_inputs": ["grain-on fingerprint arrays", "registered geometry", "frozen primary templates", "frozen wrong-schedule templates", "frozen phase templates", "empirical template only where donor rules allow"],
        "excluded_inputs": ["base fingerprints", "native fingerprints during the diagnostic", "counterfactual labels", "true fingerprint differences", "seed lists", "camera identity as a predictor"],
    }
    path = results_dir() / "R8A_OBSERVED_INFERENCE_SEAL.json"
    path.write_text(json.dumps(payload, indent=2))
    digest = sha256_file(path)
    sidecar = results_dir() / "R8A_OBSERVED_INFERENCE_SEAL.sha256"
    sidecar.write_text(f"{digest}  {path.name}\n")
    return {"path": str(path), "sha256": digest}


def package(status: str) -> dict:
    handoff = _root() / "PRIV12_R8A_PI_HANDOFF.zip"
    repro = _root() / "PRIV12_R8A_REPRODUCIBILITY.zip"
    with zipfile.ZipFile(handoff, "w", compression=zipfile.ZIP_STORED) as handle:
        for path in (_r8a()).rglob("*"):
            if not path.is_file():
                continue
            if path.suffix == ".pyc" or "__pycache__" in path.parts:
                continue
            handle.write(path, path.relative_to(_root()).as_posix())
        protocol = _r8a() / "configs" / "PI_AUTHORIZED_PROTOCOL.md"
        if protocol.exists():
            pass
    with zipfile.ZipFile(repro, "w", compression=zipfile.ZIP_STORED) as handle:
        for relative in (
            "research/R8A/src/r8a/tsa.py",
            "research/R8A/src/r8a/observe.py",
            "research/R8A/src/r8a/private_stage.py",
            "research/R8A/src/r8a/run.py",
            "research/R8A/src/r8a/__init__.py",
            "research/R8A/replay/replay.py",
            "research/R8A/tests/test_tsa.py",
            "research/R8A/configs/PI_AUTHORIZED_PROTOCOL.md",
            *DEPENDENCIES,
        ):
            source = _root() / relative
            if source.exists():
                handle.write(source, relative)
    sums = []
    for path in (handoff, repro):
        digest = sha256_file(path)
        sidecar = Path(str(path) + ".sha256")
        sidecar.write_text(f"{digest}  {path.name}\n")
        sums.append(f"{digest}  {path.name}")
        desktop = Path("outputs/export") / path.name
        shutil.copy2(path, desktop)
        shutil.copy2(sidecar, Path(str(desktop) + ".sha256"))
    (results_dir() / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    return {"status": status, "handoff_sha256": sums[0].split()[0], "reproducibility_sha256": sums[1].split()[0]}


def main() -> dict:
    results_dir().mkdir(parents=True, exist_ok=True)
    started = time.time()
    tests = run_tests()
    if not tests["passed"]:
        status = {"status": "R8A_IMPLEMENTATION_BLOCKED", "tests": tests["output"]}
        (results_dir() / "execution_status.json").write_text(json.dumps(status, indent=2))
        return status
    context = build_context()
    labels = context.pop("labels")
    inventory = inventory_rows(context)
    write_csv(results_dir() / "pair_manifest.csv", inventory)
    support = hard_negative_audit(labels)
    (results_dir() / "hard_negative_support_audit.json").write_text(json.dumps(support, indent=2))
    cohorts = {}
    for row in inventory:
        slot = cohorts.setdefault(row["cohort"], {"pairs": 0, "replayable": 0, "partial": 0, "historical_only": 0})
        slot["pairs"] += 1
        if row["eligibility"] == "FULLY_REPLAYABLE":
            slot["replayable"] += 1
        elif row["eligibility"] == "HISTORICAL_RECORD_ONLY":
            slot["historical_only"] += 1
        else:
            slot["partial"] += 1
    (results_dir() / "cohort_eligibility.json").write_text(json.dumps(cohorts, indent=2))
    archives = verify_archives()
    (results_dir() / "historical_evidence_integrity.json").write_text(json.dumps(archives, indent=2))
    freeze = freeze_protocol([
        results_dir() / "pair_manifest.csv",
        results_dir() / "hard_negative_support_audit.json",
        results_dir() / "cohort_eligibility.json",
        results_dir() / "historical_evidence_integrity.json",
        results_dir() / "historical_label_index.json",
    ])
    (results_dir() / "freeze_record.json").write_text(json.dumps(freeze, indent=2))
    if "labels" in context:
        raise RuntimeError("labels were not removed before observed scoring")
    observed = score_observed(context)
    split_observed(observed)
    audit_path = results_dir() / "observed_interface_audit.json"
    interface = json.loads(audit_path.read_text())
    sealed_files = [
        observed,
        results_dir() / "primary_tsa_observed.csv",
        results_dir() / "wrong_schedule_tsa.csv",
        results_dir() / "phase_control_tsa.csv",
        results_dir() / "empirical_availability.csv",
        results_dir() / "decomposition_checks.csv",
        audit_path,
        results_dir() / "pair_manifest.csv",
    ]
    seal = seal_observed(sealed_files)
    seal_before = seal["sha256"]
    from r8a.private_stage import build_reports, run_private

    private = run_private(context, observed)
    if sha256_file(Path(seal["path"])) != seal_before:
        raise RuntimeError("observed seal changed after the private stage opened")
    gates = build_reports(context, private, {
        "observed_only": interface.get("unexpected_paths") == [] and interface.get("hash_mismatches") == [],
        "tests_passed": True,
        "archives_ok": archives["archives_ok"] and archives["r6b1_records_archive"] == "ABSENT",
        "seal_before_private": True,
    })
    elapsed = time.time() - started
    if elapsed > 4 * 3600:
        status_name = "R8A_RESOURCE_BLOCKED"
    elif gates["gate_a"] != "PASS":
        status_name = "R8A_PARTIAL_PENDING_PI_DECISION"
    else:
        status_name = "R8A_COMPLETE_PENDING_PI_AUDIT"
    status = {"status": status_name, "elapsed_seconds": elapsed, "gates": gates, "freeze": freeze, "seal": seal}
    (results_dir() / "execution_status.json").write_text(json.dumps(status, indent=2))
    packaged = package(status_name)
    print(json.dumps(packaged, indent=2), flush=True)
    return status


if __name__ == "__main__":
    result = main()
    print(json.dumps({"status": result["status"], "gates": result.get("gates", {})}, indent=2))
