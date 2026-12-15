"""R2A paths, cohort constants, and serialization helpers."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
R2A = ROOT / "research" / "R2A"
R1B = ROOT / "research" / "R1B"
R1A_SRC = ROOT / "research" / "R1A" / "src"
if str(R1A_SRC) not in sys.path:
    sys.path.append(str(R1A_SRC))

from metrics import FRAME_BYTES, H, PLANE, W  # noqa: E402

DEVICES = ("D01", "D02", "D04", "D06", "D07", "D08")
DEVELOPMENT = ("D01", "D02")
EVALUATION = ("D04", "D06", "D07", "D08")
PAIRS = (("D01", "D02"), ("D04", "D06"), ("D07", "D08"))
ENCODERS = ("svt", "aom")
ARCHIVED_CONDITIONS = ("C", "S0", "S1", "E0")
CONTRASTS = (("C", "C"), ("S0", "S1"), ("S1", "S0"), ("C", "S0"), ("C", "S1"), ("E0", "E0"))
MODES = ("off", "on")
MODE_PAIRS = (("off", "off"), ("on", "off"), ("off", "on"), ("on", "on"))
PREFIXES = (8, 24, 48)
THRESHOLDS = (30, 60, 100)
EXCLUSION_RADIUS = 5
LEVELS = 4
SIGMA = 5.0
WAVELET = "db4"
P0_ZIP = ROOT / "historical" / "PI_audited_archives" / "PRIV12_P0_PI_HANDOFF.zip"
P0_SHA256 = "823103221c2d3129383ec196876470ad552f27b301ee9159e86015d773852eb1"
R0R1A_ZIP = ROOT / "PRIV12_R0_R1A_PI_HANDOFF.zip"
R0R1A_SHA256 = "26f3695de846bd20cea68d6b87e4787cb0ca6e437ee148fa224e2c6218c4db34"
R0R1A_BYTES = 18166249
R1B_ZIP = ROOT / "PRIV12_R1B_PI_HANDOFF.zip"
R1B_SHA256 = "fa74a98b5c6c1085f2fbc7716ef8fcdd403e5c6ff7bbdabec1814dbbe37ff280"
R1B_BYTES = 102455196
PRNU_COMMIT = "91e1585a39287e26f9e770b71cf9124c35d9248d"
PRNU_URL = "https://github.com/polimi-ispl/prnu-python"
LOG_PATH = R2A / "logs" / "r2a_execution.log"
DEVICE_INDEX = {device: index for index, device in enumerate(DEVICES)}

OUTDOOR_URLS = {
    "D01": "https://lesc.dinfo.unifi.it/VISION/dataset/D01_Samsung_GalaxyS3Mini/videos/outdoor/D01_V_outdoor_still_0001.mp4",
    "D02": "https://lesc.dinfo.unifi.it/VISION/dataset/D02_Apple_iPhone4s/videos/outdoor/D02_V_outdoor_still_0001.mov",
    "D04": "https://lesc.dinfo.unifi.it/VISION/dataset/D04_LG_D290/videos/outdoor/D04_V_outdoor_still_0001.mp4",
    "D06": "https://lesc.dinfo.unifi.it/VISION/dataset/D06_Apple_iPhone6/videos/outdoor/D06_V_outdoor_still_0001.mov",
    "D07": "https://lesc.dinfo.unifi.it/VISION/dataset/D07_Lenovo_P70A/videos/outdoor/D07_V_outdoor_still_0001.3gp",
    "D08": "https://lesc.dinfo.unifi.it/VISION/dataset/D08_Samsung_GalaxyTab3/videos/outdoor/D08_V_outdoor_still_0001.mp4",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def log(message: str) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    line = f"{datetime.now().isoformat(timespec='seconds')} {message}"
    print(line, flush=True)
    with LOG_PATH.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def to_builtin(value):
    if value is None or isinstance(value, (str, int, float, bool)):
        if isinstance(value, float) and value != value:
            return None
        return value
    if isinstance(value, Path):
        return str(value)
    item = getattr(value, "item", None)
    if callable(item):
        try:
            return to_builtin(item())
        except Exception:
            pass
    if isinstance(value, dict):
        return {str(key): to_builtin(inner) for key, inner in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_builtin(inner) for inner in value]
    return str(value)


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_builtin(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(rows[0].keys())
    for row in rows[1:]:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: "" if row.get(key) is None else row.get(key) for key in fields})


def condition_frames(condition: str) -> int:
    if condition in ("S0", "S1"):
        return 24
    return 48


def split_of(device: str) -> str:
    return "development" if device in DEVELOPMENT else "historical_evaluation"


def bitstream_path(device: str, encoder: str, condition: str) -> Path:
    suffix = "mp4" if encoder == "svt" else "ivf"
    return R1B / "bitstreams" / f"{device}_{encoder}_{condition}.{suffix}"
