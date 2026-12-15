"""Paths for the isolated R6E stage."""

from __future__ import annotations

import csv
import hashlib
import json
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
STAGE = ROOT / "research" / "R6E"
R6CD_R = ROOT / "research" / "R6CD_R"
R6A2 = ROOT / "research" / "R6A2"
R5 = ROOT / "research" / "R5"
CONFIGS = STAGE / "configs"
SRC = STAGE / "src" / "r6e"
TESTS = STAGE / "tests"
MANIFESTS = STAGE / "manifests"
RESULTS = STAGE / "results"
REPORTS = STAGE / "reports"
LOGS = STAGE / "logs"
WITNESSES = STAGE / "witnesses"
BITSTREAMS = STAGE / "bitstreams"
FINGERPRINTS = STAGE / "fingerprints"
ARRAYS = STAGE / "arrays"
RESOURCES = STAGE / "resources"
SOURCES = RESOURCES / "sources"
DESKTOP = Path("outputs/export")
LOG_PATH = LOGS / "r6e_execution.log"

R6CDR_HANDOFF = ROOT / "PRIV12_R6CD_R_PI_HANDOFF.zip"
R6CDR_HANDOFF_SHA = "59ddb5bc5092584f08370f2c567e2d3f6af0f62e1aeb0785a8bfa213ebf5af0f"
R6CDR_HANDOFF_BYTES = 82571618
R6CDR_BITS = ROOT / "PRIV12_R6CD_R_BITSTREAMS.zip"
R6CDR_BITS_SHA = "9cf2b415c1914492471b1aee67ed562f95f493d93bf6370ebc1a73cc08988984"
R6CDR_BITS_BYTES = 47752656
R6CD_ARCHIVE_SHA = "0db62ee1bed261e889ebb508427756aa57c5f236ebdd8376decaf5c99ec58da4"
R6B1_RECORDS_SHA = "6b5e0af7a7fd903d27c806d25555c8545ddf675aab1ace7caf52da0c62d35993"
HISTORICAL_AOMENC_SHA = "7be4172894a1845cb4eba7a9ac6d9c6c33fe10c3acc0167e2a4b37936109b692"
WORKING_LIBAOM_SHA = "73b94258672a62e9ddacc3601a9e8640a6e09d362710711b8f79e13db90b24c0"
CELLAR_LIBAOM_SHA = "e02a56bc3c8f8acced36d6e1f6d2ac2a4c50f08c9528bb10c510c0295e4c8559"
SVT_EXPECTED = "SVT-AV1 Encoder Lib v4.3.0"
PRNU_COMMIT = "91e1585a39287e26f9e770b71cf9124c35d9248d"
SELECTION_SEED = "20261214"
KEEP_FRAMES = 96
SKIP_FRAMES = 16
FRAME_END = SKIP_FRAMES + KEEP_FRAMES - 1
FPS = 15
CROP_W = 640
CROP_H = 384
SUPPORTS = ("FULL_CENTER", "FULL_COMMON_ORIGIN")
PRIMARY_SUPPORT = "FULL_CENTER"
PCE_THRESHOLDS = (30, 60, 100)
SUPPORT_THRESHOLD = 0.05
TAU_N = 0.011152018283414113
TAU_B_Q18 = 0.0115240008891033
PACKAGE_LIMIT = 450 * 1024 * 1024
PROFILE = {"id": "E1-Q18-D0", "crf": 18, "film_grain": 8, "denoise": 0, "family": "E1", "label": "SVT-D0"}


BUDGET_SECONDS = 8 * 60 * 60


def mark_start() -> None:
    path = RESULTS / "run_started.json"
    if not path.exists():
        write_json(path, {"utc": utc_now(), "epoch": time.time()})


def budget_ok() -> bool:
    payload = read_json(RESULTS / "run_started.json")
    return time.time() - float(payload["epoch"]) < BUDGET_SECONDS


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def log(message: str) -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    line = f"{utc_now()} {message}\n"
    with LOG_PATH.open("a", encoding="utf-8") as handle:
        handle.write(line)
    print(line, end="", flush=True)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict]:
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                keys.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys or ["empty"])
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _cell(row.get(key)) for key in (keys or ["empty"])})


def _cell(value):
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return repr(value)
    return value


def ensure_dirs() -> None:
    for path in (
        CONFIGS, SRC, TESTS, MANIFESTS, RESULTS, REPORTS, LOGS, WITNESSES,
        BITSTREAMS, FINGERPRINTS, ARRAYS, ARRAYS / "canonical_full", ARRAYS / "crops",
        ARRAYS / "decoded_full", ARRAYS / "grain", RESOURCES, SOURCES, MANIFESTS / "checkpoints",
    ):
        path.mkdir(parents=True, exist_ok=True)


def write_stored_zip(destination: Path, members: list[tuple[str, Path]]) -> str:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".partial")
    if temporary.exists():
        temporary.unlink()
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
        present = []
        used = set()
        for arcname, source in members:
            if arcname in used or not source.is_file() or "__pycache__" in Path(arcname).parts or source.suffix == ".pyc":
                continue
            used.add(arcname)
            archive.write(source, arcname)
            present.append(arcname)
        lines = [f"{hashlib.sha256(archive.read(name)).hexdigest()}  {name}" for name in present]
        archive.writestr("SHA256SUMS", "\n".join(lines) + "\n")
    temporary.replace(destination)
    return sha256_file(destination)
