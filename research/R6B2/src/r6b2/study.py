"""W2 observed-only projection and private fixed-location validation."""

from __future__ import annotations

import hashlib

import numpy as np

from r6b1.hypothesis import score_at_hypothesis

from .common import (
    DEVICE_ORDER,
    DONORS,
    EVALUATION_ASSIGNMENTS,
    EXTERNAL,
    PHASE_SEEDS,
    QUALITIES,
    R6B1,
    TAU_B,
    TAU_N,
    WRONG_OFFSETS,
    log,
    read_json,
)
from .geometry import geometry_ok, query_strip, reference_window
from .inference import observe, observe_prepared
from .templates import TemplateBank, empirical_strip, phase_strip, session_seed, unit_strip


def _token(parts: tuple) -> str:
    return hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:32]


def _fingerprint(cache: dict, device: str) -> np.ndarray:
    if device not in cache:
        cache[device] = np.load(R6B1 / "fingerprints" / "references" / f"{device}_image_50.npy")
    return cache[device]


def _residual(cache: dict, device: str, assignment: str, quality: str, representation: str, frame: int):
    folder = "N_CAN" if representation == "N_CAN" else f"{quality}_{representation}"
    path = R6B1 / "fingerprints" / "residuals" / f"{device}_{assignment}" / folder / f"residual_{frame}.npy"
    if not path.exists():
        return None
    key = str(path)
    if key not in cache:
        cache[key] = np.load(path)
    return cache[key]


def display_geometry_ok() -> bool:
    files = sorted((R6B1 / "results" / "media").glob("*.json"))
    if len(files) < 18:
        return False
    return all(geometry_ok(int(read_json(path)["display_width"]), int(read_json(path)["display_height"])) for path in files)


def build_catalog(geometry_ready: bool) -> list[dict]:
    rows = []
    for quality in QUALITIES:
        for reference_id in DEVICE_ORDER:
            for probe_id in DEVICE_ORDER:
                for assignment in EVALUATION_ASSIGNMENTS:
                    path = R6B1 / "results" / "hypotheses" / f"{quality}_{reference_id}_{probe_id}_{assignment}.json"
                    if not path.exists():
                        continue
                    stored = read_json(path)
                    common = _common(quality, reference_id, probe_id, assignment, geometry_ready)
                    rows.append({**common, "representation": "G", "family_role": "primary", "frame": int(stored["h_g_frame"]), "scale": float(stored["h_g_scale"]), "block": int(stored["h_g_block"]), "y": int(stored["h_g_y"]), "x": int(stored["h_g_x"]), "observed_score_stored": float(stored["S_G_hG"]), "stored_b_at_hg": float(stored["S_B_hG"])})
                    rows.append({**common, "representation": "B", "family_role": "negative", "frame": int(stored["h_b_frame"]), "scale": float(stored["h_b_scale"]), "block": int(stored["h_b_block"]), "y": int(stored["h_b_y"]), "x": int(stored["h_b_x"]), "observed_score_stored": float(stored["pooled_b"])})
    for reference_id in DEVICE_ORDER:
        for probe_id in DEVICE_ORDER:
            for assignment in EVALUATION_ASSIGNMENTS:
                path = R6B1 / "results" / "cells" / f"canonical_N_CAN_evaluation_{reference_id}_{probe_id}_{assignment}.json"
                if not path.exists():
                    continue
                cell = read_json(path)
                if not cell.get("defined"):
                    continue
                common = _common("canonical", reference_id, probe_id, assignment, geometry_ready)
                rows.append({**common, "representation": "N_CAN", "family_role": "negative", "frame": int(cell["frame_index"]), "scale": float(cell["scale"]), "block": int(cell["block_index"]), "y": int(cell["y"]), "x": int(cell["x"]), "observed_score_stored": float(cell["score"])})
    for row in rows:
        row["token"] = _token((row["quality"], row["reference_device"], row["probe_device"], row["assignment"], row["representation"]))
    return rows


def _common(quality: str, reference_id: str, probe_id: str, assignment: str, geometry_ready: bool) -> dict:
    return {
        "quality": quality,
        "reference_device": reference_id,
        "probe_device": probe_id,
        "assignment": assignment,
        "genuine": reference_id == probe_id,
        "external": reference_id in EXTERNAL and probe_id in EXTERNAL,
        "geometry_ok": geometry_ready,
    }


def run_observed(catalog: list[dict]) -> tuple[list[dict], TemplateBank, list[dict]]:
    bank = TemplateBank()
    arrays = {}
    fingerprints = {}
    cache = {}
    rows = []
    templates = []
    for index, record in enumerate(catalog, start=1):
        quality = "canonical" if record["representation"] == "N_CAN" else record["quality"]
        residual = _residual(arrays, record["probe_device"], record["assignment"], quality, record["representation"], record["frame"])
        reference = _fingerprint(fingerprints, record["reference_device"])
        hypothesis = {key: record[key] for key in ("frame", "scale", "block", "y", "x")}
        assumptions = {"geometry_ok": bool(record["geometry_ok"])}
        query = None if residual is None else query_strip(residual, record["scale"], record["block"])
        window = None if query is None else reference_window(reference, query, record["y"], record["x"])
        for family, control, kind, payload in _templates(bank, cache, arrays, record):
            token = _token((record["token"], family, control))
            if not record["geometry_ok"]:
                scored = {"token": token, "status": "HYPOTHESIS_UNAVAILABLE"}
            elif kind == "full":
                scored = observe(token, residual, reference, hypothesis, payload, assumptions) if payload is not None and residual is not None else {"token": token, "status": "HYPOTHESIS_UNAVAILABLE"}
            else:
                scored = observe_prepared(token, query, window, payload)
            scored.update({"case_token": record["token"], "family": family, "control": control})
            rows.append(scored)
        templates.append({"quality": record["quality"], "frame": record["frame"], "scale": record["scale"], "block": record["block"], "primary_seed": session_seed(record["frame"], 0), "donors": ",".join(DONORS)})
        if index % 12 == 0:
            log(f"observed inference {index}/{len(catalog)}")
    return rows, bank, templates


def _templates(bank: TemplateBank, cache: dict, arrays: dict, record: dict):
    frame = int(record["frame"])
    scale = float(record["scale"])
    block = int(record["block"])
    primary = _cached(cache, ("full", "primary", frame), lambda: bank.primary_frame(frame))
    yield "codec", "primary", "full", primary
    for offset in WRONG_OFFSETS:
        yield "wrong", str(offset), "full", _cached(cache, ("full", "wrong", offset, frame), lambda offset=offset: bank.wrong_frame(frame, offset))
    primary_strip = _cached(cache, ("strip", "primary", frame, scale, block), lambda: unit_strip(primary, scale, block))
    for seed in PHASE_SEEDS:
        phase = None if primary_strip is None else _cached(cache, ("strip", "phase", seed, frame, scale, block), lambda seed=seed: phase_strip(primary_strip, seed))
        yield "phase", str(seed), "strip", phase
    if record["quality"] in QUALITIES:
        empirical = _cached(
            cache,
            ("strip", "empirical", record["quality"], frame, scale, block),
            lambda: empirical_strip(lambda device, assignment, quality, representation, frame_index: _residual(arrays, device, assignment, quality, representation, frame_index), record["quality"], frame, scale, block),
        )
        yield "empirical", "D02_D06_still_calibration", "strip", empirical
    else:
        yield "empirical", "unavailable", "strip", None


def _cached(cache: dict, key, builder):
    if key not in cache:
        cache[key] = builder()
    return cache[key]


def private_targets(catalog: list[dict], observed_rows: list[dict]) -> list[dict]:
    arrays = {}
    fingerprints = {}
    by_case = {}
    for row in observed_rows:
        by_case.setdefault(row["case_token"], {})[(row["family"], row["control"])] = row
    targets = []
    for record in catalog:
        if record["representation"] != "G":
            continue
        reference = _fingerprint(fingerprints, record["reference_device"])
        base = _residual(arrays, record["probe_device"], record["assignment"], record["quality"], "B", record["frame"])
        grain = _residual(arrays, record["probe_device"], record["assignment"], record["quality"], "G", record["frame"])
        if base is None or grain is None:
            continue
        score_g = score_at_hypothesis(reference, grain, record["scale"], record["block"], record["y"], record["x"])
        score_b = score_at_hypothesis(reference, base, record["scale"], record["block"], record["y"], record["x"])
        codec = by_case.get(record["token"], {}).get(("codec", "primary"), {})
        targets.append({
            "token": record["token"],
            "quality": record["quality"],
            "reference_device": record["reference_device"],
            "probe_device": record["probe_device"],
            "assignment": record["assignment"],
            "genuine": record["genuine"],
            "external": record["external"],
            "S_G_hG": score_g,
            "S_B_hG": score_b,
            "observed_ncc": codec.get("observed_ncc"),
            "projected_ncc": codec.get("projected_ncc"),
            "projected_status": codec.get("status"),
        })
    return targets


def error_rows(catalog: list[dict], observed_rows: list[dict], targets: list[dict]) -> list[dict]:
    target_by = {row["token"]: row for row in targets}
    catalog_by = {row["token"]: row for row in catalog}
    rows = []
    for observed in observed_rows:
        record = catalog_by[observed["case_token"]]
        if record["representation"] != "G":
            continue
        target = target_by.get(record["token"])
        if target is None or observed.get("projected_ncc") is None or target["S_B_hG"] is None or target["S_G_hG"] is None:
            rows.append({**_identity(record), "family": observed["family"], "control": observed["control"], "status": "UNDEFINED"})
            continue
        projected = float(observed["projected_ncc"])
        truth = float(target["S_B_hG"])
        observed_score = float(target["S_G_hG"])
        noop = abs(observed_score - truth)
        error = abs(projected - truth)
        predicted = projected - observed_score
        actual = truth - observed_score
        rows.append({
            **_identity(record),
            "family": observed["family"],
            "control": observed["control"],
            "status": "DEFINED",
            "projected_ncc": projected,
            "S_G_hG": observed_score,
            "S_B_hG": truth,
            "absolute_error": error,
            "signed_error": projected - truth,
            "noop_absolute_error": noop,
            "error_reduction": noop - error,
            "correct_direction": int(np.sign(predicted)) == int(np.sign(actual)),
        })
    return rows


def _identity(record: dict) -> dict:
    return {key: record[key] for key in ("quality", "reference_device", "probe_device", "assignment", "genuine", "external", "token")}


def perturbation_rows(catalog: list[dict], observed_rows: list[dict]) -> list[dict]:
    catalog_by = {row["token"]: row for row in catalog}
    rows = []
    for observed in observed_rows:
        record = catalog_by[observed["case_token"]]
        if record["representation"] == "G" or observed.get("family") != "codec":
            continue
        observed_score = observed.get("observed_ncc")
        projected = observed.get("projected_ncc")
        if observed_score is None or projected is None:
            rows.append({**_identity(record), "representation": record["representation"], "status": observed.get("status")})
            continue
        delta = float(projected) - float(observed_score)
        threshold = TAU_N if record["representation"] == "N_CAN" else TAU_B[record["quality"]]
        rows.append({
            **_identity(record),
            "representation": record["representation"],
            "status": "DEFINED",
            "observed_ncc": float(observed_score),
            "projected_ncc": float(projected),
            "absolute_perturbation": abs(delta),
            "signed_perturbation": delta,
            "threshold": threshold,
            "observed_crosses": float(observed_score) >= threshold,
            "projected_crosses": float(projected) >= threshold,
            "hypothetical_threshold_change": (float(observed_score) >= threshold) != (float(projected) >= threshold),
        })
    return rows


def anchor_rows(error_table: list[dict]) -> list[dict]:
    expected = {
        ("Q18",): {
            "observed": 0.010963487618818622,
            "true_b": 0.011515358849634406,
            "projected": 0.011799861127243,
            "wrong_128": 0.010963647764346664,
        },
        ("Q10",): {
            "observed": 0.021882795422316137,
            "true_b": 0.024023525184467154,
            "projected": 0.023283929659968672,
            "wrong_128": 0.02188438939553173,
        },
    }
    rows = []
    for quality, values in (("Q18", expected[("Q18",)]), ("Q10", expected[("Q10",)])):
        selected = [row for row in error_table if row["quality"] == quality and row["reference_device"] == "D20" and row["probe_device"] == "D20" and row["assignment"] == "still_evaluation" and row.get("status") == "DEFINED"]
        codec = next((row for row in selected if row["family"] == "codec"), None)
        wrong = next((row for row in selected if row["family"] == "wrong" and row["control"] == "128"), None)
        if codec is None:
            continue
        rows.append({
            "quality": quality,
            "observed_difference": None if codec.get("S_G_hG") is None else float(codec["S_G_hG"]) - values["observed"],
            "true_b_difference": None if codec.get("S_B_hG") is None else float(codec["S_B_hG"]) - values["true_b"],
            "projected_difference": None if codec.get("projected_ncc") is None else float(codec["projected_ncc"]) - values["projected"],
            "wrong_128_difference": None if wrong is None else float(wrong["projected_ncc"]) - values["wrong_128"],
            "note": "Exploratory PI anchor on previously observed data. Differences are not used to change the template.",
        })
    return rows
