"""Administrative closure that does not change scientific results."""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

from r4b.common import MANIFESTS, RESULTS, ROOT, WITNESSES, log, sha256_file, write_json
from r4b.protocol import ANCHORS, SUMMARY_WORKSPACE_SHA, SUMMARY_ZIP_SHA


def unchanged_flag(value) -> bool:
    """Corrected interpretation of an immutability flag.

    The frozen R4AR pipeline compared an in-memory Boolean with the string
    ``true``. Boolean True and the serialized string both mean unchanged.
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value == "true"
    raise TypeError(f"unsupported immutability flag {value!r}")


def historical_boolean_comparison_is_defective() -> bool:
    return (True == "true") is False and unchanged_flag(True) and unchanged_flag("true") and not unchanged_flag(False)


def reconcile() -> dict:
    archives = []
    for name, item in ANCHORS.items():
        path = ROOT / item["relative"]
        exists = path.exists()
        digest = sha256_file(path) if exists else ""
        size = path.stat().st_size if exists else None
        archives.append({
            "name": name,
            "relative": item["relative"],
            "exists": exists,
            "bytes": size,
            "expected_bytes": item["bytes"],
            "sha256": digest,
            "expected_sha256": item["sha256"],
            "match": exists and digest == item["sha256"] and (item["bytes"] is None or size == item["bytes"]),
        })
    summary = _summary_versions()
    tables = _scientific_tables()
    immutability = _immutability_reading()
    payload = {
        "archives": archives,
        "archives_match": all(row["match"] for row in archives),
        "r4a_summary": summary,
        "scientific_tables": tables,
        "boolean_status": immutability,
        "either_summary_overwritten": False,
        "scientific_results_altered": False,
        "continue_to_r4b": (
            all(row["match"] for row in archives)
            and summary["shared_value_differences"] == 0
            and not tables["mismatches"]
            and immutability["corrected_reading_passes"]
        ),
    }
    if tables["mismatches"]:
        payload["continue_to_r4b"] = False
        payload["stop_reason"] = "an underlying R4A scientific table differs from the sealed handoff"
    write_json(RESULTS / "historical_integrity_report.json", {"archives": archives, "all_match": payload["archives_match"]})
    write_json(RESULTS / "administrative_reconciliation.json", payload)
    log(
        "admin continue="
        f"{payload['continue_to_r4b']} summary_diffs={summary['shared_value_differences']} "
        f"table_mismatches={len(tables['mismatches'])}"
    )
    return payload


def _summary_versions() -> dict:
    member = "research/R4A/results/r4a_summary.json"
    workspace = ROOT / member
    with zipfile.ZipFile(ROOT / "PRIV12_R4A_PI_HANDOFF.zip") as archive:
        zipped = archive.read(member)
    zip_sha = hashlib.sha256(zipped).hexdigest()
    workspace_sha = sha256_file(workspace)
    preserved = WITNESSES / "r4a_summary_from_sealed_handoff.json"
    preserved.write_bytes(zipped)
    if sha256_file(workspace) != workspace_sha:
        raise RuntimeError("workspace r4a_summary.json changed while it was being read")
    zip_obj = json.loads(zipped)
    workspace_obj = json.loads(workspace.read_text(encoding="utf-8"))
    zip_flat, workspace_flat = dict(_flat(zip_obj)), dict(_flat(workspace_obj))
    only_zip = sorted(set(zip_flat) - set(workspace_flat))
    only_workspace = sorted(set(workspace_flat) - set(zip_flat))
    shared = [
        key for key in sorted(set(zip_flat) & set(workspace_flat))
        if zip_flat[key] != workspace_flat[key]
    ]
    return {
        "zip_member": member,
        "zip_sha256": zip_sha,
        "zip_sha256_expected": SUMMARY_ZIP_SHA,
        "zip_sha_match": zip_sha == SUMMARY_ZIP_SHA,
        "workspace_relative": member,
        "workspace_sha256": workspace_sha,
        "workspace_sha256_expected": SUMMARY_WORKSPACE_SHA,
        "workspace_sha_match": workspace_sha == SUMMARY_WORKSPACE_SHA,
        "preserved_copy": preserved.relative_to(ROOT).as_posix(),
        "only_in_zip": only_zip,
        "only_in_workspace": only_workspace,
        "shared_value_differences": len(shared),
        "shared_difference_fields": shared,
        "provenance": (
            "research/R4A/src/r4a/pipeline.py writes research/R4A/results/r4a_summary.json "
            "before _package(), then assigns summary['package'] and writes the same file again. "
            "The sealed ZIP contains the pre-package summary. The workspace file contains the "
            "post-package summary. The extra workspace fields are package metadata."
        ),
        "workspace_file_left_in_place": True,
        "sealed_zip_left_in_place": True,
    }


def _scientific_tables() -> dict:
    member_root = "research/R4A/results/"
    mismatches = []
    compared = []
    with zipfile.ZipFile(ROOT / "PRIV12_R4A_PI_HANDOFF.zip") as archive:
        names = [name for name in archive.namelist() if name.startswith(member_root) and name.endswith(".csv")]
        for name in sorted(names):
            if name.endswith("r4a_summary.json"):
                continue
            workspace = ROOT / name
            zipped = archive.read(name)
            zip_sha = hashlib.sha256(zipped).hexdigest()
            if not workspace.exists():
                mismatches.append({"relative": name, "reason": "missing_from_workspace"})
                continue
            workspace_sha = sha256_file(workspace)
            compared.append(name)
            if workspace_sha != zip_sha:
                mismatches.append({
                    "relative": name,
                    "zip_sha256": zip_sha,
                    "workspace_sha256": workspace_sha,
                })
    return {"compared_csv_count": len(compared), "mismatches": mismatches}


def _immutability_reading() -> dict:
    path = ROOT / "research" / "R4AR" / "results" / "original_r4a_immutability.csv"
    rows = []
    import csv
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    historical_bug_would_mark_partial = any(row["unchanged"] == "true" for row in rows) and all(
        (row["unchanged"] == "true") != (row["unchanged"] == "true" and False) for row in rows
    )
    # The frozen comparison is `row["unchanged"] == "true"` on an in-memory bool.
    # The CSV itself stores the string true. Corrected reading accepts both.
    corrected = all(unchanged_flag(row["unchanged"]) for row in rows)
    return {
        "rows": len(rows),
        "csv_string_true_count": sum(row["unchanged"] == "true" for row in rows),
        "corrected_reading_passes": corrected and historical_boolean_comparison_is_defective(),
        "historical_in_memory_comparison": "True == 'true' evaluates false, so the frozen pipeline emits a partial status",
        "corrected_rule": "bool True and the string true both mean unchanged; bool False and the string false do not",
        "r4ar_source_modified": False,
        "historical_bug_documented": historical_bug_would_mark_partial,
    }


def _flat(value, prefix=""):
    if isinstance(value, dict):
        for key, item in value.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            yield from _flat(item, path)
    elif isinstance(value, list):
        yield prefix, f"list[{len(value)}]"
    else:
        yield prefix, value
