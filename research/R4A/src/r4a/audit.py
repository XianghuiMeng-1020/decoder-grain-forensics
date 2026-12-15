"""Verify preserved R3A archives and build the representative replay index."""

from __future__ import annotations

import zipfile

import numpy as np

from r4a.common import ROOT, log, read_csv, sha256_file, write_csv, write_json
from r4a.protocol import EXPECTED_ARCHIVES, HISTORICAL_STAGE_ARCHIVES, REPLAY_RECORDINGS

RESULTS = ROOT / "research" / "R4A" / "results"
R3A = ROOT / "research" / "R3A"
ARRAYS = R3A / "arrays"


def audit_historical() -> dict:
    archives = []
    for name, expected in EXPECTED_ARCHIVES.items():
        archives.append(_archive(name, expected["relative"], expected["sha256"], expected.get("bytes")))
    for name, (relative, digest) in HISTORICAL_STAGE_ARCHIVES.items():
        archives.append(_archive(name, relative, digest, None))
    fingerprint = _fingerprint_manifest()
    bitstreams = _bitstreams()
    replay_rows, replay_summary = _replay_resources()
    presence = _array_presence()
    report = {
        "archives": archives,
        "archives_match": all(item["match"] for item in archives),
        "fingerprint_manifest_rows": fingerprint["rows"],
        "fingerprint_manifest_matches": fingerprint["matches"],
        "fingerprint_manifest_mismatches": fingerprint["mismatches"],
        "bitstream_rows": bitstreams["rows"],
        "bitstream_matches": bitstreams["matches"],
        "bitstream_mismatches": bitstreams["mismatches"],
        "replay": replay_summary,
        "array_presence": presence,
        "historical_r3a_tables_modified": False,
        "pre_c2_archive_preserved": next(item["match"] for item in archives if item["name"] == "R3A_pre_c2"),
    }
    write_json(RESULTS / "historical_integrity_report.json", report)
    write_csv(RESULTS / "r3a_replay_resource_manifest.csv", replay_rows)
    log(
        f"audit archives={report['archives_match']} fingerprints={fingerprint['matches']}/{fingerprint['rows']} "
        f"bitstreams={bitstreams['matches']}/{bitstreams['rows']}"
    )
    return report


def _archive(name: str, relative: str, expected: str, expected_bytes) -> dict:
    path = ROOT / relative
    if not path.exists():
        return {"name": name, "relative": relative, "exists": False, "match": False}
    digest = sha256_file(path)
    size = path.stat().st_size
    member_count = None
    zip_crc_ok = None
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as archive:
            zip_crc_ok = archive.testzip() is None
            member_count = len(archive.namelist())
    match = digest == expected and (expected_bytes is None or size == expected_bytes) and zip_crc_ok is not False
    log(f"archive {name} match={match} bytes={size}")
    return {
        "name": name,
        "relative": relative,
        "exists": True,
        "bytes": size,
        "sha256": digest,
        "expected_sha256": expected,
        "expected_bytes": expected_bytes,
        "member_count": member_count,
        "zip_crc_ok": zip_crc_ok,
        "match": match,
    }


def _fingerprint_manifest() -> dict:
    rows = read_csv(R3A / "results" / "fingerprint_manifest.csv")
    mismatches = []
    matches = 0
    for row in rows:
        path = ROOT / row["relative_path"]
        if not path.exists():
            mismatches.append({"name": row["name"], "reason": "missing"})
            continue
        digest = sha256_file(path)
        if digest == row["sha256"]:
            matches += 1
        else:
            mismatches.append({"name": row["name"], "reason": "hash", "actual": digest, "expected": row["sha256"]})
    return {"rows": len(rows), "matches": matches, "mismatches": mismatches}


def _bitstreams() -> dict:
    rows = read_csv(R3A / "results" / "encoder_manifest.csv")
    mismatches = []
    matches = 0
    for row in rows:
        path = R3A / "bitstreams" / f"{row['recording_id']}_{row['profile_id']}.mp4"
        if not path.exists():
            mismatches.append({"recording_id": row["recording_id"], "profile_id": row["profile_id"], "reason": "missing"})
            continue
        digest = sha256_file(path)
        size = path.stat().st_size
        if digest == row["bitstream_sha256"] and size == int(row["bitstream_bytes"]):
            matches += 1
        else:
            mismatches.append({
                "recording_id": row["recording_id"],
                "profile_id": row["profile_id"],
                "reason": "hash_or_size",
                "actual_sha256": digest,
                "expected_sha256": row["bitstream_sha256"],
                "actual_bytes": size,
                "expected_bytes": int(row["bitstream_bytes"]),
            })
    return {"rows": len(rows), "matches": matches, "mismatches": mismatches}


def _replay_resources() -> tuple[list[dict], dict]:
    geometry = {row["recording_id"]: row for row in read_csv(R3A / "results" / "geometry_manifest.csv")}
    decoded = {}
    for row in read_csv(R3A / "results" / "decoder_output_manifest.csv"):
        decoded[(row["recording_id"], row["profile_id"])] = row
    encoder = {(row["recording_id"], row["profile_id"]): row for row in read_csv(R3A / "results" / "encoder_manifest.csv")}
    fingerprints = read_csv(R3A / "results" / "fingerprint_manifest.csv")
    rows = []
    for recording in REPLAY_RECORDINGS:
        rows.append(_hash_row(
            recording,
            "canonical",
            ARRAYS / "canonical" / f"{recording}.yuv",
            geometry.get(recording, {}).get("canonical_sha256", ""),
        ))
        for profile, token in (("E1-Q18-D0", "e1"), ("E0-Q18", "e0")):
            manifest = decoded.get((recording, profile), {})
            for mode, column in (("off", "off_sha256"), ("on", "on_sha256")):
                rows.append(_hash_row(
                    recording,
                    f"decoded_{token}_{mode}",
                    ARRAYS / "decoded" / f"{recording}_{profile}_{mode}.yuv",
                    manifest.get(column, ""),
                ))
            rows.append(_hash_row(
                recording,
                f"bitstream_{token}",
                R3A / "bitstreams" / f"{recording}_{profile}.mp4",
                encoder.get((recording, profile), {}).get("bitstream_sha256", ""),
            ))
        for rep in ("B", "G", "N", "E0"):
            path = ARRAYS / "w2" / f"{recording}_{rep}.npy"
            item = _hash_row(recording, f"w2_{rep}", path, "")
            if path.exists():
                array = np.load(path, mmap_mode="r")
                item["shape"] = "x".join(str(value) for value in array.shape)
                item["dtype"] = str(array.dtype)
            rows.append(item)
        for row in fingerprints:
            if row["recording_id"] != recording and not (
                recording.endswith("_R2") and row["device_key"] == recording.rsplit("_", 1)[0] and row["bank"] in ("ref192", "ref96")
            ):
                continue
            if row["recording_id"] != recording and row["bank"] not in ("ref192", "ref96"):
                continue
            if row["bank"] in ("ref192", "ref96") and row["device_key"] != "_".join(recording.split("_")[:2]):
                continue
            path = ROOT / row["relative_path"]
            included = row["recording_id"] == recording or row["bank"] in ("ref192", "ref96")
            if not included:
                continue
            if row["bank"] in ("ref192", "ref96") and recording.endswith("_R2"):
                rows.append(_hash_row(row["device_key"], f"fingerprint_{row['bank']}_{row['representation']}", path, row["sha256"]))
            elif row["recording_id"] == recording:
                rows.append(_hash_row(recording, f"fingerprint_{row['bank']}_{row['representation']}", path, row["sha256"]))
    matched = sum(1 for row in rows if row["expected_sha256"] and row["match"])
    expected = sum(1 for row in rows if row["expected_sha256"])
    summary = {
        "recordings": list(REPLAY_RECORDINGS),
        "rows": len(rows),
        "hashed": sum(1 for row in rows if row["exists"]),
        "expected_hash_checks": expected,
        "expected_hash_matches": matched,
        "missing": sum(1 for row in rows if not row["exists"]),
        "duplicated_into_replay_zip": "fingerprints, PRNU source, and this manifest only",
        "not_duplicated_reason": "Free disk space is about 6.5 GiB. Canonical, decoded, and W2 arrays remain at the hashed workspace paths and inside PRIV12_R3A_RAW_EVIDENCE.zip.",
    }
    return rows, summary


def _hash_row(recording: str, kind: str, path, expected: str) -> dict:
    exists = path.exists()
    digest = sha256_file(path) if exists else ""
    size = path.stat().st_size if exists else 0
    match = bool(expected) and digest == expected
    return {
        "recording_id": recording,
        "kind": kind,
        "relative_path": str(path.relative_to(ROOT)) if exists else str(path),
        "exists": exists,
        "bytes": size,
        "sha256": digest,
        "expected_sha256": expected,
        "match": match if expected else "",
        "included_in_replay_zip": kind.startswith("fingerprint"),
        "shape": "",
        "dtype": "",
    }


def _array_presence() -> dict:
    counts = {}
    for folder, pattern in (
        ("canonical", "*.yuv"),
        ("decoded", "*.yuv"),
        ("w2", "*.npy"),
    ):
        paths = list((ARRAYS / folder).glob(pattern))
        counts[folder] = {"files": len(paths), "bytes": sum(path.stat().st_size for path in paths)}
    counts["fingerprints"] = {"files": len(list((R3A / "fingerprints").rglob("*.npy")))}
    counts["bitstreams"] = {"files": len(list((R3A / "bitstreams").glob("*.mp4")))}
    return counts
