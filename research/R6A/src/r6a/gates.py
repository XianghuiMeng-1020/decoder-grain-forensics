"""Prespecified feasibility gates. Denominators stay at the registered bank count."""

from __future__ import annotations

import numpy as np

from .protocol import (
    GATE_B_MIN_GRAIN_ON_WITNESSES,
    GATE_BANK_DENOMINATOR,
    GATE_C_MIN_GRAIN_ON_ABOVE_OFF,
    GATE_D_MAX_GRAIN_OFF_WITNESSES,
    GATE_D_MAX_NATIVE_WITNESSES,
    GATE_E_MIN_MEDIAN_ENERGY,
    GATE_E_MIN_POSITIVE_ALIGNMENT,
    GATE_E_MIN_VALID,
)


def _count(values: list[bool]) -> int:
    return sum(bool(value) for value in values)


def evaluate_gates(records: list[dict], isolation_pass: bool, correctness_pass: bool) -> dict:
    denominator = len(records)
    denominator_ok = denominator == GATE_BANK_DENOMINATOR
    grain_on_witnesses = _count(record["g_witness"] for record in records) if denominator_ok else 0
    native_witnesses = _count(record["n_witness"] for record in records) if denominator_ok else 0
    grain_off_witnesses = _count(record["b_witness"] for record in records) if denominator_ok else 0
    e0_witnesses = _count(record["e0_witness"] for record in records) if denominator_ok else 0
    grain_above_off = 0
    positive_alignment = 0
    energies = []
    for record in records:
        q_g = record["q_g"]
        q_b = record["q_b"]
        if q_g is not None and q_b is not None and q_g > q_b:
            grain_above_off += 1
        if record["alignment_defined"] and record["alignment_d"] is not None and record["alignment_d"] > 0.0:
            positive_alignment += 1
        if record["alignment_defined"] and record["directional_energy_fraction"] is not None:
            energies.append(float(record["directional_energy_fraction"]))
    valid = len(energies)
    median_energy = float(np.median(np.asarray(energies, dtype=np.float64))) if energies else None
    gate_a = bool(isolation_pass)
    gate_b = denominator_ok and grain_on_witnesses >= GATE_B_MIN_GRAIN_ON_WITNESSES
    gate_c = denominator_ok and grain_above_off >= GATE_C_MIN_GRAIN_ON_ABOVE_OFF
    gate_d = (
        denominator_ok
        and native_witnesses <= GATE_D_MAX_NATIVE_WITNESSES
        and grain_off_witnesses <= GATE_D_MAX_GRAIN_OFF_WITNESSES
    )
    gate_e = (
        denominator_ok
        and valid >= GATE_E_MIN_VALID
        and positive_alignment >= GATE_E_MIN_POSITIVE_ALIGNMENT
        and median_energy is not None
        and median_energy >= GATE_E_MIN_MEDIAN_ENERGY
    )
    gate_f = bool(correctness_pass)
    gates = {
        "A": {"name": "information_integrity", "mandatory": True, "pass": gate_a},
        "B": {
            "name": "template_specificity",
            "pass": gate_b,
            "grain_on_positive_unique_rank_one": grain_on_witnesses,
            "denominator": GATE_BANK_DENOMINATOR,
            "observed_records": denominator,
        },
        "C": {
            "name": "paired_decoder_sensitivity",
            "pass": gate_c,
            "q_g_above_q_b": grain_above_off,
            "denominator": GATE_BANK_DENOMINATOR,
        },
        "D": {
            "name": "negative_control_specificity",
            "pass": gate_d,
            "native_positive_unique_rank_one": native_witnesses,
            "grain_off_positive_unique_rank_one": grain_off_witnesses,
            "e0_positive_unique_rank_one_reported_separately": e0_witnesses,
            "e0_counted_as_independent_negative_samples": False,
            "denominator": GATE_BANK_DENOMINATOR,
        },
        "E": {
            "name": "mechanistic_relevance",
            "pass": gate_e,
            "valid_fingerprint_changes": valid,
            "positive_alignment_d": positive_alignment,
            "median_directional_energy_fraction": median_energy,
            "median_method": "numpy.median; even counts use the mean of the two central values",
            "denominator": GATE_BANK_DENOMINATOR,
            "minimum_median": GATE_E_MIN_MEDIAN_ENERGY,
        },
        "F": {"name": "correctness", "mandatory": True, "pass": gate_f},
    }
    return gates


def completion_status(gates: dict) -> str:
    if not gates["A"]["pass"] or not gates["F"]["pass"]:
        return "R6A_IMPLEMENTATION_BLOCKED"
    if all(gates[name]["pass"] for name in ("B", "C", "D", "E")):
        return "R6A_FEASIBILITY_PASS_PENDING_PI_AUDIT"
    return "R6A_FEASIBILITY_FAIL_PENDING_PI_DECISION"
