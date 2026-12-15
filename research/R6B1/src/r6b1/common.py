"""Paths, records, and registered constants for the R6B1 intervention."""

from __future__ import annotations

import csv
import hashlib
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
STAGE = ROOT / "research" / "R6B1"
RESULTS = STAGE / "results"
MANIFESTS = STAGE / "manifests"
REPORTS = STAGE / "reports"
LOGS = STAGE / "logs"
CONFIGS = STAGE / "configs"
REPLAY = STAGE / "replay"
FINGERPRINTS = STAGE / "fingerprints"
BITSTREAMS = STAGE / "bitstreams"
ARRAYS = STAGE / "arrays"
CELLS = RESULTS / "cells"
FRAME_CACHE = RESULTS / "frame_cache"
RESIDUALS = FINGERPRINTS / "residuals"
LOG_PATH = LOGS / "r6b1_execution.log"
NATIVE_ROOT = ROOT / "datasets" / "VISION" / "native" / "r6b0"
SOURCE_MANIFEST = ROOT / "research" / "R6B0R3" / "manifests" / "registered_source_manifest.csv"
HISTORICAL_FINGERPRINTS = ROOT / "research" / "R6B0R3" / "fingerprints" / "references"
BUDGET_SECONDS = 32 * 60 * 60

TAU_N = 0.011152018283414113
TAU_W0 = 37.42570844441914
TAU_W1 = 0.0042335450054939135
FRAME_COUNT = 96
MATCH_FRAMES = (1, 2, 3, 4, 5, 6, 7, 8, 9)
FPS = 15
PRESET = 6
THREADS = 1
SVT_TAIL = "keyint=-1:scd=0:lp=1"
SVT_EXPECTED = "SVT-AV1 Encoder Lib v4.3.0"
PRNU_COMMIT = "91e1585a39287e26f9e770b71cf9124c35d9248d"
DEVICE_ORDER = ("D02", "D06", "D05", "D14", "D15", "D20")
EXTERNAL = ("D05", "D14", "D15", "D20")
SAME_MODEL = {"D05": "D14", "D14": "D05", "D06": "D15", "D15": "D06"}
QUALITIES = ("Q18", "Q10")
CRF = {"Q18": 18, "Q10": 10}
REPRESENTATIVE = (("D05", "still_evaluation"), ("D20", "still_evaluation"))
NATURAL_ROLES = ("still_calibration", "still_evaluation", "move_evaluation")
PRIMARY_BANK = "primary_nine"

ARCHIVES = {
    "r6b0r3_handoff": {
        "path": ROOT / "PRIV12_R6B0R3_PI_HANDOFF.zip",
        "sha256": "0ec337488c8346b54d79b78560a3505e3617fd464d05f8b76f654686ef99d9e0",
        "bytes": 221315605,
    },
    "r6b0r3_freeze": {
        "path": ROOT / "research" / "R6B0R3" / "r6b0r3_frozen_implementation.zip",
        "sha256": "288b9d9f17ec2a1312f5233ba3d8d439b5facac1239d321ff64deede0d5d2040",
    },
    "predevelopment": {
        "path": ROOT / "research" / "R6B0" / "r6b0_frozen_implementation_pre_development_scores.zip",
        "sha256": "d5afcd8df52f7577c0b19491cc5aa4e5de9fc47e75fd3688f4826426f51d27d5",
    },
    "r6b0r2_handoff": {
        "path": ROOT / "PRIV12_R6B0R2_PI_HANDOFF.zip",
        "sha256": "8a6f62687f7429e19259331f9ff809a6e3d8461c2a60bea48d2737d860d602a8",
        "bytes": 169664352,
    },
    "r6b0r2_freeze": {
        "path": ROOT / "research" / "R6B0R2" / "r6b0r2_frozen_implementation.zip",
        "sha256": "0064f0a016ff4a277e25b4c9e147aead1140e3de14d9dfa0be2dcd34bb13f447",
    },
    "r6a2_handoff": {
        "path": ROOT / "PRIV12_R6A2_PI_HANDOFF.zip",
        "sha256": "bbd25256477f63c5f5e471c2b0ca8ef12ab4899f7e2cbb37dee11859b800df0f",
    },
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def log(message: str) -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    line = f"{utc_now()} {message}"
    print(line, flush=True)
    with LOG_PATH.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def canonical_hash(payload: dict) -> str:
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()


def jsonable(value):
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, np.floating):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(jsonable(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    names = fields or (list(rows[0]) if rows else [])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=names, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _csv(row.get(key)) for key in names})


def read_csv(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _csv(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return ""
    if isinstance(value, float):
        return repr(value) if np.isfinite(value) else ""
    return value


def write_stored_zip(destination: Path, members: list[tuple[str, Path]]) -> str:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".partial")
    if temporary.exists():
        temporary.unlink()
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_STORED) as archive:
        used = set()
        present = []
        for arcname, source in members:
            if arcname in used:
                raise RuntimeError(f"duplicate zip member {arcname}")
            if not source.exists() or not source.is_file():
                continue
            if "__pycache__" in Path(arcname).parts or source.suffix == ".pyc":
                continue
            used.add(arcname)
            archive.write(source, arcname)
            present.append((arcname, source))
        lines = [f"{sha256_file(source)}  {arcname}" for arcname, source in present]
        archive.writestr("SHA256SUMS", "\n".join(lines) + "\n")
    temporary.replace(destination)
    return sha256_file(destination)


def recording_id(device_id: str, role: str) -> str:
    return f"{device_id}_{role}"


def svt_params(film_grain: int, denoise: int | None) -> str:
    if film_grain == 0:
        return f"film-grain=0:{SVT_TAIL}"
    return f"film-grain={film_grain}:film-grain-denoise={denoise}:{SVT_TAIL}"


def profile_for(quality: str, family: str) -> dict:
    crf = CRF[quality]
    if family == "E0":
        return {"id": f"E0-{quality}", "quality": quality, "crf": crf, "film_grain": 0, "denoise": None, "family": "E0"}
    if family == "E1-D0":
        return {"id": f"E1-{quality}-D0", "quality": quality, "crf": crf, "film_grain": 8, "denoise": 0, "family": "E1-D0"}
    raise KeyError(family)
