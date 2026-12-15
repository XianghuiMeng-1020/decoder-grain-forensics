"""R1A preparation: development gate, metadata extraction, and protocol freeze."""

from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

SRC = Path(__file__).resolve().parent
ROOT = SRC.parents[2]
R1A = ROOT / "research" / "R1A"
FROZEN = ROOT / "historical" / "p0_frozen_evidence" / "PRIV12_CIFE"
ARCHIVE_SHA = "823103221c2d3129383ec196876470ad552f27b301ee9159e86015d773852eb1"
DEVICES = ("D01", "D02", "D04", "D06", "D07", "D08")
CODED_SEEDS = [7391, 34439, 20915, 14153, 10772, 17534, 27677, 24296,
               31058, 47963, 41201, 37820, 44582, 54725, 51344, 58106]
LOG = R1A / "logs" / "r1a_execution.log"

from grainlib import DIRECT, PRIVATE, GrainSession, canonical_nonseed, remux_ivf
from metrics import FRAME_BYTES, luma_frames


def sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha_bytes(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def stage(name: str, detail: str = "") -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    line = f"{datetime.now(timezone.utc).isoformat()} {name} {detail}".rstrip()
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        if not rows:
            return
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def device_record(device: str) -> dict:
    return json.loads((FROZEN / "manifests" / f"device_{device}.json").read_text(encoding="utf-8"))


def ensure_ivf(device: str, condition: str) -> Path:
    source = ROOT / device_record(device)["conditions"][condition]["bitstream_path"]
    destination = R1A / "build" / "ivf" / f"{device}_flat_{condition}.ivf"
    remux_ivf(source, destination)
    return destination


def luma_of(frame: bytes):
    return luma_frames(frame, 1)[0]


def ivf_clock(path: Path) -> tuple[int, int]:
    header = path.read_bytes()[:32]
    rate = int.from_bytes(header[16:20], "little")
    scale = int.from_bytes(header[20:24], "little")
    return rate, scale


def record_from_info(device: str, condition: str, index: int, info, base: bytes, rate: int, scale: int) -> dict:
    seconds = None if rate == 0 else int(info.timestamp) * scale / rate
    present = int(info.film_grain_present)
    nonseed = canonical_nonseed(info)
    return {
        "source_id": device,
        "condition": condition,
        "presentation_index": index,
        "presentation_timestamp_seconds": seconds,
        "ivf_timestamp": int(info.timestamp),
        "ivf_timebase_rate": rate,
        "ivf_timebase_scale": scale,
        "packet_offset": int(info.packet_offset),
        "packet_size": int(info.packet_size),
        "frame_offset": int(info.frame_offset),
        "frame_id": int(info.frame_id),
        "show_existing_frame": int(info.show_existing_frame),
        "existing_frame_idx": int(info.existing_frame_idx),
        "show_frame": int(info.show_frame),
        "showable_frame": int(info.showable_frame),
        "frame_type": int(info.frame_type),
        "film_grain_present": present,
        "film_grain_update": int(info.film_grain_update),
        "effective_seed": int(info.seed) if present else None,
        "signaled_seed_field": int(info.seed),
        "base_sha256": sha_bytes(base),
        "base_luma_sha256": sha_bytes(luma_of(base).tobytes()),
        "width": int(info.width),
        "height": int(info.height),
        "bpc": int(info.bpc),
        "layout": int(info.layout),
        "apply_grain_setting": int(info.apply_grain_setting),
        "n_threads": int(info.n_threads),
        "nonseed_sha256": sha_bytes(nonseed.encode()),
        "nonseed": json.loads(nonseed),
        "coded_order_list_value_at_index": CODED_SEEDS[index] if condition == "E1" else None,
        "coded_order_note": "historical coded-order list position; not a display-frame assignment",
    }


def development_gate() -> None:
    for device in ("D01", "D02"):
        record = device_record(device)
        for condition in ("E1", "E0"):
            ivf = ensure_ivf(device, condition)
            item = record["conditions"][condition]
            changed = False
            with GrainSession(ivf) as session:
                if session.version != "1.5.3" or session.frame_count != 16 or session.frame_bytes != FRAME_BYTES:
                    raise RuntimeError(f"unexpected decoder session {device} {condition}")
                bases, directs = [], []
                for index in range(16):
                    base, info = session.base(index)
                    direct, dinfo = session.synthesize(index, DIRECT, 0, 0)
                    sham, sinfo = session.synthesize(index, PRIVATE, 0, 0)
                    original, _ = session.synthesize(index, PRIVATE, 1, int(info.seed))
                    alt_seed = 1 if int(info.seed) != 1 else 2
                    alternative, ainfo = session.synthesize(index, PRIVATE, 1, alt_seed)
                    again, again_info = session.base(index)
                    if not (sham == direct == original and again == base):
                        raise RuntimeError(f"invariance failed {device} {condition} frame {index}")
                    same_nonseed = canonical_nonseed(dinfo) == canonical_nonseed(sinfo) == canonical_nonseed(ainfo)
                    if not same_nonseed or canonical_nonseed(again_info) != canonical_nonseed(info):
                        raise RuntimeError(f"nonseed drift {device} {condition} frame {index}")
                    if int(info.apply_grain_setting) != 0 or int(info.n_threads) != 1:
                        raise RuntimeError("decode was not single-threaded and grain-disabled")
                    if condition == "E0" and direct != base:
                        raise RuntimeError(f"E0 synthesis introduced grain {device} frame {index}")
                    if condition == "E1" and alternative != direct:
                        changed = True
                    bases.append(base)
                    directs.append(direct)
                if condition == "E1" and not changed:
                    raise RuntimeError(f"alternative seed did not change {device}")
                if sha_bytes(b"".join(bases)) != item["off_raw_yuv_sha256"]:
                    raise RuntimeError(f"base replay mismatch {device} {condition}")
                if sha_bytes(b"".join(directs)) != item["on_raw_yuv_sha256"]:
                    raise RuntimeError(f"native replay mismatch {device} {condition}")
            if condition == "E1":
                with GrainSession(ivf) as fresh:
                    for index, base in enumerate(bases):
                        fresh_base, _ = fresh.base(index)
                        if fresh_base != base:
                            raise RuntimeError(f"fresh decode diverged {device} frame {index}")
    stage("DEVELOPMENT_CONTROLS_PASS", "D01 D02")


def extract_metadata() -> list[dict]:
    rows = []
    for device in DEVICES:
        for condition in ("E0", "E1"):
            ivf = ensure_ivf(device, condition)
            rate, scale = ivf_clock(ivf)
            with GrainSession(ivf) as session:
                for index in range(session.frame_count):
                    base, info = session.base(index)
                    row = record_from_info(device, condition, index, info, base, rate, scale)
                    row["decoder_version"] = session.version
                    rows.append(row)
    stage("METADATA_EXTRACTED", str(len(rows)))
    return rows


def original_seeds(rows: list[dict]) -> dict[str, list[int]]:
    seeds = {}
    for device in DEVICES:
        chosen = [row for row in rows if row["source_id"] == device and row["condition"] == "E1"]
        chosen.sort(key=lambda row: row["presentation_index"])
        if len(chosen) != 16 or any(row["effective_seed"] is None for row in chosen):
            raise RuntimeError(f"missing effective seeds for {device}")
        seeds[device] = [int(row["effective_seed"]) for row in chosen]
    return seeds


def write_freeze(rows: list[dict], seed_rows: list[dict]) -> None:
    manifests = R1A / "manifests"
    manifests.mkdir(parents=True, exist_ok=True)
    presentation = manifests / "presentation_order_grain_manifest.jsonl"
    with presentation.open("w", encoding="utf-8") as handle:
        for row in rows:
            public = {key: value for key, value in row.items() if key != "nonseed"}
            handle.write(json.dumps(public, sort_keys=True) + "\n")
    nonseed_path = manifests / "nonseed_parameter_manifest.jsonl"
    with nonseed_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps({
                "source_id": row["source_id"], "condition": row["condition"],
                "presentation_index": row["presentation_index"],
                "nonseed_sha256": row["nonseed_sha256"], "nonseed": row["nonseed"],
            }, sort_keys=True) + "\n")
    write_csv(manifests / "registered_alternative_seeds.csv", seed_rows)
    bitstream_rows = []
    for device in DEVICES:
        record = device_record(device)
        for condition in ("E0", "E1"):
            item = record["conditions"][condition]
            path = ROOT / item["bitstream_path"]
            digest = sha_file(path)
            bitstream_rows.append({
                "device": device, "condition": condition, "path": item["bitstream_path"],
                "sha256": digest, "expected_sha256": item["bitstream_sha256"],
                "match": digest == item["bitstream_sha256"], "bytes": path.stat().st_size,
            })
    if not all(row["match"] for row in bitstream_rows):
        raise RuntimeError("input bitstream hash mismatch before freeze")
    write_csv(manifests / "input_bitstream_manifest.csv", bitstream_rows)
    source_files = [
        "research/R1A/src/priv12_grain.c", "research/R1A/src/priv12_grain.h",
        "research/R1A/src/probe_main.c", "research/R1A/src/grainlib.py",
        "research/R1A/src/metrics.py", "research/R1A/src/seeds.py",
        "research/R1A/src/figures.py", "research/R1A/src/prepare.py",
        "research/R1A/src/synthesize.py", "research/R1A/src/analyze.py",
        "research/R1A/src/run_r1a.py", "research/R1A/Makefile",
        "research/R1A/tests/test_r1a.py",
    ]
    source_hashes = {relative: sha_file(ROOT / relative) for relative in source_files}
    protocol = {
        "schema": "priv12_r1a_frozen_protocol_v1",
        "project": "PRIV-12",
        "stage": "R1A",
        "question": "How much of the observed cross-device noise agreement can be causally attributed to the shared pseudorandom realization, when reconstructed content and all other film grain parameters are held fixed?",
        "input_archive_sha256": ARCHIVE_SHA,
        "input_archive_bytes": 221546926,
        "decoder": {
            "library": "dav1d", "version": "1.5.3", "api": "7.0.0",
            "license": "BSD-2-Clause",
            "source_tag": "https://github.com/videolan/dav1d/tree/1.5.3",
            "installed_library": "/opt/homebrew/lib/libdav1d.dylib",
            "system_library_modified": False,
            "apply_grain": 0, "n_threads": 1, "max_frame_delay": 1,
            "route": "private Dav1dFrameHeader copy supplied to dav1d_apply_grain; dav1d 1.5.3 reads the seed from the output picture frame header",
        },
        "seed_preimage": "PRIV12-R1A-271201 | device_id | presentation_index | replicate_index | counter",
        "seed_digest": "SHA-256 of the UTF-8 preimage; first two bytes as an unsigned big-endian integer",
        "seed_rejections": ["zero", "own_original_effective_seed", "partner_original_effective_seed", "already_accepted_in_pair_presentation_bank"],
        "seed_order": "device ID, presentation index, replicate index",
        "replicate_bank": "accepted alternative seeds for one registered device pair and presentation index",
        "pairs": [
            {"id": "D01D02", "devices": ["D01", "D02"], "role": "development_diagnostic"},
            {"id": "A", "devices": ["D04", "D06"], "role": "primary"},
            {"id": "B", "devices": ["D07", "D08"], "role": "primary"},
        ],
        "directions": {
            "primary": "the first listed device keeps its original seed; the second receives the alternative seed",
            "reverse": "predefined mechanism control, not an additional acquisition-device pair",
        },
        "operator": {"formula": "H(X)=X-GaussianFilter(X, sigma=1.2)", "dtype": "float64",
                     "mode": "reflect", "truncate": 4.0, "border": 8, "channel": "Y"},
        "criteria": {"median_raw_grain_correlation_reduction": 0.20,
                     "absolute_median_alternative_grain_correlation": 0.10,
                     "median_residual_correlation_reduction": 0.005},
        "historical_coded_order_seeds": CODED_SEEDS,
        "coded_order_note": "The coded-order list is not assigned to presentation positions. Effective seeds come from returned display pictures whose base frames match the historical grain-off sequence.",
        "bitstream_sha256": {f"{row['device']}_{row['condition']}": row["sha256"] for row in bitstream_rows},
        "source_sha256": source_hashes,
        "manifest_sha256": {
            "presentation_order_grain_manifest.jsonl": sha_file(presentation),
            "nonseed_parameter_manifest.jsonl": sha_file(nonseed_path),
            "registered_alternative_seeds.csv": sha_file(manifests / "registered_alternative_seeds.csv"),
            "input_bitstream_manifest.csv": sha_file(manifests / "input_bitstream_manifest.csv"),
        },
    }
    protocol_path = manifests / "r1a_frozen_protocol.yaml"
    protocol_path.write_text(json.dumps(protocol, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    lines = [f"{sha_file(protocol_path)}  manifests/r1a_frozen_protocol.yaml"]
    for name, digest in protocol["manifest_sha256"].items():
        lines.append(f"{digest}  manifests/{name}")
    for relative, digest in source_hashes.items():
        lines.append(f"{digest}  {relative}")
    (manifests / "r1a_freeze_sha256.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    stage("FREEZE_WRITTEN", str(protocol_path.relative_to(ROOT)))
