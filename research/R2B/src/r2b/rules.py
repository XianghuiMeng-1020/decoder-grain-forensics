"""Registered R2B constants. These values are frozen before evaluation-device outcomes."""

from __future__ import annotations

DEVICES = ("D01", "D04", "D07", "D08")
DEVELOPMENT = ("D01",)
EVALUATION = ("D04", "D07", "D08")
ROLES = ("flat", "outdoor")
REFERENCE_ROLE = "flat"
PROBE_ROLE = "outdoor"

SUPPORTS = {
    "S320": {"width": 320, "height": 240},
    "S640": {"width": 640, "height": 384},
}
PRIMARY_SUPPORT = "S640"
PRIMARY_PREFIX = 96
NATIVE_PREFIXES = (48, 96, 192)
ENCODED_PREFIXES = (48, 96)
BANK_START = 16
BANK_COUNT = 192
FIRST_FIVE = (0, 1, 2, 3, 4)
EXTRACT_END = 207

QUALIFY_PCE = 100.0
QUALIFY_RATIO = 2.0
THRESHOLDS = (30, 60, 100)
EXCLUSION_RADIUS = 5
EXCLUSION_CARDINALITY = 121
LEVELS = 4
SIGMA = 5.0
WAVELET = "db4"

PRNU_COMMIT = "91e1585a39287e26f9e770b71cf9124c35d9248d"
PRNU_URL = "https://github.com/polimi-ispl/prnu-python"

PROFILES = (
    {"id": "E0-Q28", "crf": 28, "film_grain": 0, "denoise": None, "family": "E0"},
    {"id": "E1-Q28-D1", "crf": 28, "film_grain": 8, "denoise": 1, "family": "E1"},
    {"id": "E1-Q28-D0", "crf": 28, "film_grain": 8, "denoise": 0, "family": "E1"},
    {"id": "E0-Q18", "crf": 18, "film_grain": 0, "denoise": None, "family": "E0"},
    {"id": "E1-Q18-D0", "crf": 18, "film_grain": 8, "denoise": 0, "family": "E1"},
)
PROFILE_ORDER = tuple(item["id"] for item in PROFILES)
PRESET = 6
FPS = 15
THREADS = 1
SVT_TAIL = "keyint=-1:scd=0:lp=1"
BUDGET_SECONDS = 120 * 60

FULL_GENUINE_CELLS = 4
FULL_DIFFERENT_CELLS = 12
FULL_IMPOSTORS_PER_PROBE = 3
EVAL_GENUINE_CELLS = 3
EVAL_DIFFERENT_CELLS = 6
EVAL_IMPOSTORS_PER_PROBE = 2

NATIVE_NAMES = {
    ("D01", "flat"): "D01_V_flat_still_0001.mp4",
    ("D01", "outdoor"): "D01_V_outdoor_still_0001.mp4",
    ("D04", "flat"): "D04_V_flat_still_0001.mp4",
    ("D04", "outdoor"): "D04_V_outdoor_still_0001.mp4",
    ("D07", "flat"): "D07_V_flat_still_0001.3gp",
    ("D07", "outdoor"): "D07_V_outdoor_still_0001.3gp",
    ("D08", "flat"): "D08_V_flat_still_0001.mp4",
    ("D08", "outdoor"): "D08_V_outdoor_still_0001.mp4",
}

ARCHIVES = {
    "P0": {
        "relative": "historical/PI_audited_archives/PRIV12_P0_PI_HANDOFF.zip",
        "sha256": "823103221c2d3129383ec196876470ad552f27b301ee9159e86015d773852eb1",
        "bytes": 221546926,
    },
    "R0_R1A": {
        "relative": "PRIV12_R0_R1A_PI_HANDOFF.zip",
        "sha256": "26f3695de846bd20cea68d6b87e4787cb0ca6e437ee148fa224e2c6218c4db34",
        "bytes": 18166249,
    },
    "R1B": {
        "relative": "PRIV12_R1B_PI_HANDOFF.zip",
        "sha256": "fa74a98b5c6c1085f2fbc7716ef8fcdd403e5c6ff7bbdabec1814dbbe37ff280",
        "bytes": 102455196,
    },
    "R2A": {
        "relative": "PRIV12_R2A_PI_HANDOFF.zip",
        "sha256": "bfa357b966f8d48b44833fe0e67763509f7ea0064f48fdf064d9f7f45a129566",
        "bytes": 224324089,
    },
}
R2A_PROTOCOL_RELATIVE = "research/R2A/manifests/r2a_frozen_protocol.yaml"
R2A_PROTOCOL_SHA256 = "041a9fa8d1697c0fa325c1ea87518e2d7f827958c9c2d68caab7d21ec13797d6"

REPRESENTATIVE_SURFACES = (
    {"id": "native_D01", "kind": "native", "support": "S640", "prefix": 96, "ref": "D01", "probe": "D01"},
    {"id": "native_D04", "kind": "native", "support": "S640", "prefix": 96, "ref": "D04", "probe": "D04"},
    {"id": "native_D07_D08", "kind": "native", "support": "S640", "prefix": 96, "ref": "D07", "probe": "D08"},
    {"id": "E1Q28D1_D01_BB", "kind": "encoded", "profile": "E1-Q28-D1", "prefix": 96, "ref": "D01", "probe": "D01", "ref_mode": "off", "probe_mode": "off"},
    {"id": "E1Q28D1_D01_GG", "kind": "encoded", "profile": "E1-Q28-D1", "prefix": 96, "ref": "D01", "probe": "D01", "ref_mode": "on", "probe_mode": "on"},
    {"id": "E1Q18D0_D01_BB", "kind": "encoded", "profile": "E1-Q18-D0", "prefix": 96, "ref": "D01", "probe": "D01", "ref_mode": "off", "probe_mode": "off"},
    {"id": "E1Q18D0_D01_GG", "kind": "encoded", "profile": "E1-Q18-D0", "prefix": 96, "ref": "D01", "probe": "D01", "ref_mode": "on", "probe_mode": "on"},
)

REPRESENTATIVE_RAW = (
    ("D01", "flat"),
    ("D01", "outdoor"),
    ("D04", "flat"),
    ("D04", "outdoor"),
    ("D07", "flat"),
    ("D08", "outdoor"),
)
REPRESENTATIVE_ENCODED_PROFILES = ("E1-Q28-D1", "E1-Q18-D0")
REPRESENTATIVE_ENCODED_DEVICES = (("D01", "flat"), ("D01", "outdoor"))


def profile_by_id(profile_id: str) -> dict:
    for item in PROFILES:
        if item["id"] == profile_id:
            return item
    raise KeyError(profile_id)


def svt_params(profile: dict) -> str:
    if profile["film_grain"] == 0:
        return f"film-grain=0:{SVT_TAIL}"
    return f"film-grain={profile['film_grain']}:film-grain-denoise={profile['denoise']}:{SVT_TAIL}"
