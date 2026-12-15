#!/usr/bin/env python3
"""Collect registered source rows that already carry a checksum or a direct URL."""

from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data" / "manifests" / "registered_sources.csv"
FIELDS = [
    "dataset",
    "landing_page",
    "license",
    "source_id",
    "filename",
    "relative_path",
    "url",
    "bytes",
    "sha256",
    "identity_status",
    "scientific_use",
]


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def add(rows: list[dict], **fields) -> None:
    sha = (fields.get("sha256") or "").strip()
    url = (fields.get("url") or "").strip()
    if sha and url:
        status = "recorded_checksum_and_direct_url"
    elif sha:
        status = "checksum_recorded_without_direct_url"
    elif url:
        status = "direct_url_without_checksum"
    else:
        status = "unavailable"
    fields["identity_status"] = status
    rows.append({key: fields.get(key, "") for key in FIELDS})


def collect() -> list[dict]:
    rows: list[dict] = []
    for row in read_csv(ROOT / "data/manifests/floreview_sources.csv"):
        add(
            rows,
            dataset="FloreView",
            landing_page="https://lesc.dinfo.unifi.it/FloreView/",
            license="CC BY-SA 4.0",
            source_id=row["recording_id"],
            filename=row["file_name"],
            relative_path=row["relative_path"],
            url=row["url"],
            bytes=row["bytes"],
            sha256=row["sha256"],
            scientific_use="temporal-origin source recording",
        )
    for row in read_csv(ROOT / "research/R6E/results/registered_source_manifest.csv"):
        add(
            rows,
            dataset="FloreView",
            landing_page="https://lesc.dinfo.unifi.it/FloreView/",
            license="CC BY-SA 4.0",
            source_id=row["recording_id"],
            filename=Path(row["relative_path"]).name,
            relative_path=row["relative_path"],
            url=row.get("source_url", ""),
            bytes=row.get("bytes", ""),
            sha256=row.get("sha256", ""),
            scientific_use="independent-device source recording",
        )
    for row in read_csv(ROOT / "research/R5/manifests/registered_source_selection.csv"):
        add(
            rows,
            dataset="FloreView",
            landing_page="https://lesc.dinfo.unifi.it/FloreView/",
            license="CC BY-SA 4.0",
            source_id=row["recording_id"],
            filename=Path(row["relative_path"]).name,
            relative_path=row["relative_path"],
            url=row.get("source_url", ""),
            bytes=row.get("bytes", ""),
            sha256=row.get("sha256", ""),
            scientific_use="encoder-generalization source recording",
        )
    for row in read_csv(ROOT / "research/R6B0/manifests/registered_native_source_manifest.csv"):
        add(
            rows,
            dataset="VISION",
            landing_page="https://lesc.dinfo.unifi.it/VISION/",
            license="see the VISION dataset page",
            source_id=row["device_id"],
            filename=Path(row["relative_path"]).name,
            relative_path=row["relative_path"],
            url=row.get("url", ""),
            bytes=row.get("bytes", ""),
            sha256=row.get("sha256", ""),
            scientific_use="still-image and flat-video reference",
        )
    for row in read_csv(ROOT / "research/R3A/manifests/dataset_archive_manifest.csv"):
        add(
            rows,
            dataset="VideoACID",
            landing_page="https://research.coe.drexel.edu/shared/ece/misl/VideoACID/",
            license="see the VideoACID dataset page",
            source_id=f"{row['model_id']}_{row['device_id']}" if "device_id" in row else row.get("archive_filename", ""),
            filename=row.get("archive_filename", ""),
            relative_path=row.get("archive_filename", ""),
            url=row.get("url", ""),
            bytes=row.get("archive_bytes", ""),
            sha256=row.get("archive_sha256", row.get("sha256", "")),
            scientific_use="device-archive used to extract registered recordings",
        )
    unique = []
    seen = set()
    for row in rows:
        key = (row["sha256"], row["url"], row["relative_path"])
        if key in seen:
            continue
        seen.add(key)
        unique.append(row)
    return unique


def main() -> None:
    rows = collect()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
