"""Diagnostic figures. Fixed device order; not manuscript graphics."""

from __future__ import annotations

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .common import FIGURES, RESULTS, WITNESSES, log, write_json
from .rules import ordered_devices, ordered_probes


def _rows(name: str) -> list[dict]:
    with (RESULTS / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _num(value):
    if value in ("", None):
        return np.nan
    return float(value)


def make_all() -> None:
    scores = [row for row in _rows("primary_fingerprint_scores.csv") if row["aggregation"] == "primary"]
    contrasts = [row for row in _rows("decoder_factorial_contrasts.csv") if row["aggregation"] == "primary"]
    qualification = [row for row in _rows("baseline_qualification.csv") if row["aggregation"] == "primary" and row["metric"] == "pce_fixed"]
    transitions = [row for row in _rows("decision_transition_results.csv") if row["aggregation"] == "primary" and row["metric"] == "pce_fixed" and row["matrix"] == "evaluation_only"]
    matched = _rows("matched_base_reconstruction_results.csv")
    residual = _rows("residual_change_results.csv")
    _native(scores)
    _model_split(scores)
    _matrices(scores)
    _effects(contrasts)
    _margins(transitions)
    _qualification(qualification)
    _matched(matched)
    _grain(residual)
    _witness(transitions)
    log("figures written")


def _native(scores) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for axis, matrix, title in (
        (axes[0], "evaluation", "Evaluation devices"),
        (axes[1], "full", "All eight devices"),
    ):
        subset = scores if matrix == "full" else [row for row in scores if row["reference_cohort"] == "evaluation" and row["probe_cohort"] == "evaluation"]
        subset = [row for row in subset if row["condition"] == "NN"]
        genuine = [_num(row["pce_fixed"]) for row in subset if row["genuine"] == "true"]
        impostor = [_num(row["pce_fixed"]) for row in subset if row["genuine"] == "false"]
        axis.boxplot([genuine, impostor], tick_labels=["genuine", "different device"])
        axis.set_title(title)
        axis.set_ylabel("fixed-coordinate PCE")
    fig.suptitle("Native fingerprint evidence")
    fig.tight_layout()
    fig.savefig(FIGURES / "01_native_evidence.png", dpi=120)
    plt.close(fig)


def _model_split(scores) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    subset = [row for row in scores if row["reference_cohort"] == "evaluation" and row["probe_cohort"] == "evaluation" and row["genuine"] == "false"]
    for axis, condition in zip(axes, ("NN", "GG")):
        rows = [row for row in subset if row["condition"] == condition]
        same = [_num(row["pce_fixed"]) for row in rows if row["same_model_impostor"] == "true"]
        different = [_num(row["pce_fixed"]) for row in rows if row["same_model_impostor"] == "false"]
        axis.boxplot([same, different], tick_labels=["same model", "different model"])
        axis.set_title(condition)
        axis.set_ylabel("fixed-coordinate PCE")
    fig.suptitle("Evaluation impostors")
    fig.tight_layout()
    fig.savefig(FIGURES / "02_same_model_vs_different_model.png", dpi=120)
    plt.close(fig)


def _matrices(scores) -> None:
    refs = ordered_devices("evaluation")
    probes = ordered_probes("evaluation")
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    subset = [row for row in scores if row["reference_device"] in refs and row["probe_recording"] in probes]
    for axis, condition in zip(axes.ravel(), ("BB", "GB", "BG", "GG")):
        matrix = np.full((len(refs), len(probes)), np.nan)
        for row in subset:
            if row["condition"] != condition:
                continue
            matrix[refs.index(row["reference_device"]), probes.index(row["probe_recording"])] = _num(row["pce_fixed"])
        image = axis.imshow(matrix, aspect="auto")
        axis.set_title(condition)
        axis.set_yticks(range(len(refs)), refs, fontsize=7)
        axis.set_xticks(range(len(probes)), probes, rotation=90, fontsize=6)
        fig.colorbar(image, ax=axis, fraction=0.046)
    fig.suptitle("Evaluation fixed PCE")
    fig.tight_layout()
    fig.savefig(FIGURES / "03_factorial_matrices.png", dpi=120)
    plt.close(fig)


def _effects(contrasts) -> None:
    subset = [row for row in contrasts if row["reference_cohort"] == "evaluation" and row["probe_cohort"] == "evaluation"]
    labels = ["genuine", "same_model_impostor", "different_model_impostor"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for axis, key, title in (
        (axes[0], "pce_fixed_gb_minus_bb", "Reference grain on, probe grain off"),
        (axes[1], "pce_fixed_bg_minus_bb", "Reference grain off, probe grain on"),
    ):
        groups = [[_num(row[key]) for row in subset if row["relation"] == label] for label in labels]
        axis.boxplot(groups, tick_labels=["genuine", "same model", "different model"])
        axis.axhline(0, color="gray", linewidth=0.8)
        axis.set_title(title)
        axis.tick_params(axis="x", labelrotation=15)
    fig.suptitle("Fixed PCE change from BB")
    fig.tight_layout()
    fig.savefig(FIGURES / "04_reference_and_probe_effects.png", dpi=120)
    plt.close(fig)


def _margins(transitions) -> None:
    ordered = sorted(transitions, key=lambda row: row["probe_recording"])
    fig, axis = plt.subplots(figsize=(10, 4))
    x = np.arange(len(ordered))
    bb = [_num(row["bb_margin"]) for row in ordered]
    gg = [_num(row["gg_margin"]) for row in ordered]
    axis.plot(x, bb, "o-", label="BB margin")
    axis.plot(x, gg, "s-", label="GG margin")
    axis.axhline(0, color="gray", linewidth=0.8)
    axis.set_xticks(x, [row["probe_recording"] for row in ordered], rotation=90, fontsize=7)
    axis.set_ylabel("genuine margin")
    axis.legend()
    axis.set_title("Evaluation probe margins")
    fig.tight_layout()
    fig.savefig(FIGURES / "05_probe_margin_transitions.png", dpi=120)
    plt.close(fig)


def _qualification(qualification) -> None:
    subset = [row for row in qualification if row["matrix"] == "evaluation_only"]
    labels = []
    values = []
    for condition in ("NN", "BB", "GG"):
        rows = [row for row in subset if row["condition"] == condition]
        labels.append(condition)
        values.append(sum(row["qualified"] == "true" for row in rows))
    fig, axis = plt.subplots(figsize=(6, 4))
    axis.bar(labels, values)
    axis.set_ylim(0, max(12, max(values + [1])))
    axis.set_ylabel("qualified probes / 12")
    axis.set_title("Evaluation qualification, fixed PCE")
    fig.tight_layout()
    fig.savefig(FIGURES / "06_baseline_qualification.png", dpi=120)
    plt.close(fig)


def _matched(rows) -> None:
    ordered = sorted(rows, key=lambda row: row["recording_id"])
    fig, axis = plt.subplots(figsize=(10, 4))
    axis.bar(range(len(ordered)), [_num(row["max_abs"]) for row in ordered])
    axis.set_xticks(range(len(ordered)), [row["recording_id"] for row in ordered], rotation=90, fontsize=6)
    axis.set_ylabel("max absolute sample difference")
    axis.set_title("E0 grain-off versus E1-D0 grain-off")
    fig.tight_layout()
    fig.savefig(FIGURES / "07_matched_base_reconstruction.png", dpi=120)
    plt.close(fig)


def _grain(rows) -> None:
    frames = [row for row in rows if row["position"] != "aggregate"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for axis, key, title in (
        (axes[0], "grain_ncc", "Synthesized grain"),
        (axes[1], "residual_change_ncc", "Residual change"),
    ):
        equal = [_num(row[key]) for row in frames if row["seed_equal"] == "true"]
        unequal = [_num(row[key]) for row in frames if row["seed_equal"] == "false"]
        axis.boxplot([equal or [np.nan], unequal or [np.nan]], tick_labels=["equal seed", "unequal seed"])
        axis.set_title(title)
        axis.set_ylabel("NCC")
    fig.suptitle("Evaluation same-role pairs at fixed frames")
    fig.tight_layout()
    fig.savefig(FIGURES / "08_grain_and_residual_change.png", dpi=120)
    plt.close(fig)


def _witness(transitions) -> None:
    witnesses = [row for row in transitions if row["strict_degradation_witness"] == "true"]
    fig, axis = plt.subplots(figsize=(8, 3))
    axis.axis("off")
    if not witnesses:
        text = "Strict decision-degradation witnesses: 0\nNo qualified BB decision was overtaken or tied under GG."
    else:
        lines = [f"{row['probe_recording']}: competitor {row['competitor_device']}" for row in witnesses]
        text = "Strict decision-degradation witnesses:\n" + "\n".join(lines)
    axis.text(0.02, 0.5, text, va="center", family="monospace")
    fig.tight_layout()
    fig.savefig(FIGURES / "09_decision_witnesses.png", dpi=120)
    plt.close(fig)
    write_json(WITNESSES / "strict_witnesses.json", {"count": len(witnesses), "probes": [row["probe_recording"] for row in witnesses]})
