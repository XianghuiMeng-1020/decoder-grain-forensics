"""H0 reuses the historical bank. H128 promotes offset 128 and adds new phase controls."""

from __future__ import annotations

import csv

import numpy as np

from .common import PHASE_SEEDS, ROOT, TEMPLATES, repo_path, repo_relative, sha256_file, write_csv, write_json


def _rows(path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def historical_templates() -> list[dict]:
    rows = []
    for row in _rows(ROOT / "research" / "R6A2" / "manifests" / "template_bank_manifest.csv"):
        if row["geometry"] == "1920x1080" and row["sessions"] == "1" and row["support"] in {"full_center", "full_common_origin"}:
            rows.append(row)
    return rows


def _support_name(value: str) -> str:
    return {"full_center": "FULL_CENTER", "full_common_origin": "FULL_COMMON_ORIGIN"}[value]


def _load_verified(row: dict) -> np.ndarray:
    path = repo_path(row["relative_path"])
    digest = sha256_file(path)
    if digest != row["sha256"]:
        raise RuntimeError(f"historical template hash changed: {row['template_id']}")
    array = np.load(path)
    if array.shape != (384, 640):
        raise RuntimeError(f"template shape {array.shape}")
    return np.asarray(array, dtype=np.float64)


def build_h128_phase(parent: np.ndarray, support: str, parent_id: str) -> list[dict]:
    from r6a2.synthesis import phase_randomized

    destination = TEMPLATES / "h128_phase" / support
    destination.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in PHASE_SEEDS:
        path = destination / f"{parent_id}_phase_{seed}.npy"
        if path.exists():
            array = np.load(path)
        else:
            array, imaginary, relative = phase_randomized(parent, seed)
            if imaginary > 1e-8 or relative > 1e-5:
                raise RuntimeError(f"phase control {seed} failed imag {imaginary} relative {relative}")
            np.save(path, np.asarray(array, dtype=np.float64))
            array = np.load(path)
        rows.append({
            "hypothesis": "H128",
            "support": support,
            "parent_template_id": parent_id,
            "seed": seed,
            "relative_path": repo_relative(path),
            "sha256": sha256_file(path),
            "historically_evaluated_primary_control": False,
            "newly_registered": True,
        })
    return rows


def bundles() -> dict:
    bank = historical_templates()
    spectrum = _rows(ROOT / "research" / "R6A2" / "manifests" / "spectrum_control_construction.csv")
    built = {}
    phase_rows = []
    identity = []
    for support_key in ("full_center", "full_common_origin"):
        support = _support_name(support_key)
        group = [row for row in bank if row["support"] == support_key]
        by_offset = {int(row["schedule_offset"]): row for row in group}
        if set(by_offset) != set(range(0, 1921, 128)):
            raise RuntimeError(f"schedule offsets for {support} are {sorted(by_offset)}")
        primary = _load_verified(by_offset[0])
        wrong = [_load_verified(by_offset[offset]) for offset in range(128, 1921, 128)]
        parent_id = by_offset[0]["template_id"]
        phase_meta = [row for row in spectrum if row["parent_template_id"] == parent_id and int(row["seed"]) in set(PHASE_SEEDS)]
        if len(phase_meta) != 15:
            raise RuntimeError(f"historical phase controls {len(phase_meta)} for {parent_id}")
        phase = []
        for row in sorted(phase_meta, key=lambda item: int(item["seed"])):
            path = repo_path(row["relative_path"])
            if sha256_file(path) != row["sha256"]:
                raise RuntimeError(f"historical phase hash changed: {path.name}")
            phase.append(np.load(path))
        h128 = _load_verified(by_offset[128])
        h128_controls = [_load_verified(by_offset[offset]) for offset in sorted(by_offset) if offset != 128]
        if len(h128_controls) != 15:
            raise RuntimeError("H128 schedule controls must be the other fifteen offsets")
        if by_offset[128]["template_id"].find("wrong_0128") < 0:
            raise RuntimeError(f"H128 parent is not historical wrong_0128: {by_offset[128]['template_id']}")
        new_phase_rows = build_h128_phase(h128, support, by_offset[128]["template_id"])
        phase_rows.extend(new_phase_rows)
        h128_phase = [np.load(repo_path(row["relative_path"])) for row in new_phase_rows]
        built[( "H0", support )] = {"primary": primary, "wrong": wrong, "phase": phase, "empirical": None}
        built[( "H128", support )] = {"primary": h128, "wrong": h128_controls, "phase": h128_phase, "empirical": None}
        identity.append({
            "support": support,
            "h0_primary_id": by_offset[0]["template_id"],
            "h0_primary_sha256": by_offset[0]["sha256"],
            "h128_primary_id": by_offset[128]["template_id"],
            "h128_primary_sha256": by_offset[128]["sha256"],
            "h128_matches_historical_wrong_0128": True,
            "empirical_baseline": "UNAVAILABLE",
            "empirical_reason": "No full-frame empirical template is registered. Historical donors are not resized.",
        })
    write_csv(TEMPLATES / "h128_phase_manifest.csv", phase_rows)
    write_json(TEMPLATES / "hypothesis_identity.json", {"rows": identity, "h0_bank_modified": False})
    return built
