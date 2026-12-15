"""R1B constants and shared helpers. Frozen before primary encodes."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
R1B = ROOT / "research" / "R1B"
R1A_SRC = ROOT / "research" / "R1A" / "src"
if str(R1A_SRC) not in sys.path:
    sys.path.append(str(R1A_SRC))

from metrics import FRAME_BYTES, H, PLANE, W  # noqa: E402

DEVICES = ("D01", "D02", "D04", "D06", "D07", "D08")
PAIRS = (("D01", "D02"), ("D04", "D06"), ("D07", "D08"))
PRIMARY_DEVICES = ("D04", "D06", "D07", "D08")
ENCODERS = ("svt", "aom")
CONDITIONS = ("C", "K", "S0", "S1", "E0")
PREFIXES = (1, 2, 4, 8, 16, 24, 48)
CATEGORIES = (
    "same_position_equal_seed",
    "same_position_unequal_seed",
    "different_position_equal_seed",
    "different_position_unequal_seed",
)
SEED_START = 7391
SEED_STEP = 3381
SEED_MODULUS = 65536
KEYFRAME_PRESENTATION_INDEX = 24
P0_ZIP = ROOT / "historical" / "PI_audited_archives" / "PRIV12_P0_PI_HANDOFF.zip"
P0_SHA256 = "823103221c2d3129383ec196876470ad552f27b301ee9159e86015d773852eb1"
R0R1A_ZIP = ROOT / "PRIV12_R0_R1A_PI_HANDOFF.zip"
R0R1A_SHA256 = "26f3695de846bd20cea68d6b87e4787cb0ca6e437ee148fa224e2c6218c4db34"
R0R1A_BYTES = 18166249
LOG_PATH = R1B / "logs" / "r1b_execution.log"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def recurrence(count: int, start: int = SEED_START, step: int = SEED_STEP) -> list[int]:
    """Source-code update: emit the current uint16 seed, then add the step.

    A wrapped result of 0 is replaced by the initialization value. This is the
    frozen prediction rule, not a fit to R1B outcomes.
    """
    seed = start
    values = []
    for _ in range(count):
        values.append(seed)
        seed = (seed + step) & 0xFFFF
        if seed == 0:
            seed = start
    return values


def historical_linear(index: int) -> int:
    return (SEED_START + SEED_STEP * index) % SEED_MODULUS


def log(message: str) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    line = f"{datetime.now().isoformat(timespec='seconds')} {message}"
    print(line, flush=True)
    with LOG_PATH.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: cell(row.get(key)) for key in fieldnames})


def cell(value):
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            return ""
        return format(value, ".17g")
    return value


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def to_builtin(value):
    if isinstance(value, dict):
        return {str(key): to_builtin(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_builtin(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    converter = getattr(value, "item", None)
    if callable(converter):
        return to_builtin(converter())
    return value


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_builtin(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def stream_id(device: str, encoder: str, condition: str) -> str:
    return f"{device}_{encoder}_{condition}"


def segment_bounds(condition: str) -> tuple[int, int]:
    if condition == "S0":
        return 0, 24
    if condition == "S1":
        return 24, 48
    return 0, 48


def expected_frames(condition: str) -> int:
    start, end = segment_bounds(condition)
    return end - start


SOURCE_RECORDS = {
    "svt_4_0_1": {
        "implementation": "SVT-AV1",
        "version": "4.0.1",
        "role": "installed encoder",
        "official_url": "https://github.com/AOMediaCodec/SVT-AV1",
        "tag": "v4.0.1",
        "commit": "4ae9272b588a05ee6e77a43e8dfdac05f54c4ff0",
        "license": "BSD-2-Clause and AOMedia Patent License 1.0",
        "files": [
            {
                "path": "Source/Lib/Globals/sequence_control_set.c",
                "function": "svt_sequence_control_set_ctor",
                "lines": "74",
                "sha256": "8e719474c31a32ab28f04c793d9f3cfe8d02162b87408cad45580020187d46ba",
                "behavior": "initializes film_grain_random_seed to 7391",
            },
            {
                "path": "Source/Lib/Encoder/src/resource_coordination_process.c",
                "function": "assign_film_grain_random_seed",
                "lines": "279-285",
                "sha256": "7cdd84d324d9369b631b1ab66e2fca0a55bfe5ae72e67c91e543bb0a9b52fd31",
                "behavior": "copies the uint16 seed, then adds 3381, and replaces a wrapped 0 with 7391",
            },
        ],
    },
    "svt_2_3_0": {
        "implementation": "SVT-AV1",
        "version": "2.3.0",
        "role": "historical source inspection only; binary not built",
        "official_url": "https://github.com/AOMediaCodec/SVT-AV1",
        "tag": "v2.3.0",
        "license": "BSD-2-Clause and AOMedia Patent License 1.0",
        "files": [
            {
                "path": "Source/Lib/Globals/sequence_control_set.c",
                "function": "svt_sequence_control_set_ctor",
                "lines": "71",
                "sha256": "85dc0dd79a45e1e1a8195f7ef5da29a838aa6833eda3f9169cd020770f239ca0",
                "behavior": "initializes film_grain_random_seed to 7391",
            },
            {
                "path": "Source/Lib/Encoder/src/resource_coordination_process.c",
                "function": "assign_film_grain_random_seed",
                "lines": "305-311",
                "sha256": "52df3564d48005812d838a3b4d05fbae7f7b4a4a38f17e5a009bb8219344bd4c",
                "behavior": "same copy-then-add-3381 rule as 4.0.1",
            },
        ],
    },
    "libaom_3_12_1": {
        "implementation": "libaom",
        "version": "3.12.1",
        "role": "installed encoder via aomenc; FFmpeg was built without libaom-av1",
        "official_url": "https://aomedia.googlesource.com/aom/",
        "retrieval_note": "googlesource timed out; files retrieved from the v3.12.1 tag of https://github.com/m-ab-s/aom",
        "tag": "v3.12.1",
        "license": "BSD-2-Clause and AOMedia Patent License 1.0",
        "files": [
            {
                "path": "av1/encoder/encoder_utils.c",
                "function": "av1_finalize_encoded_frame",
                "lines": "1201-1215",
                "sha256": "6ca2ab27ec51ed0ddb9baf69a0d34e071b6c590c544f6993ae89e02065ba84c1",
                "behavior": "after copying parameters for a shown non-show-existing grain frame, adds 3381 and replaces 0 with 7391",
            },
            {
                "path": "av1/encoder/noise_model.c",
                "function": "aom_denoise_and_model_run",
                "lines": "1157-1159,1679-1680",
                "sha256": "1affa41ed6d45e261d0a55ebcca4cf6000db49000f123af64fe3f058f08e68aa",
                "behavior": "preserves an incoming seed and sets a zero seed to 7391 after a noise estimate",
            },
            {
                "path": "av1/encoder/encoder.c",
                "function": "set_grain_syn_params",
                "lines": "3126-3130,3268",
                "sha256": "338301d5ffe7b1f6e44fa49cb76c853dda8c631bc3d3d6f0ab0d2d407b4ac67a",
                "behavior": "rand path is used only for AOM_CONTENT_FILM and is not the registered profile",
            },
            {
                "path": "av1/encoder/bitstream.c",
                "function": "write_film_grain_params",
                "lines": "2536",
                "sha256": "a7996ff795b4ba9bdf2b5647d18ac4b19524cac94f6cdae22c5b0c16c2a25933",
                "behavior": "writes the 16-bit seed when apply_grain is set and does not advance it",
            },
        ],
    },
}
