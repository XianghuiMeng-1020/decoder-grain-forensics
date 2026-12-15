"""Diagnostic figures. Witness order is the pre-registered identity list."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .common import read_csv
from .protocol import EVALUATION_DEVICES, WITNESSES


def make(results: Path, figures: Path, groups: list[dict]) -> list[str]:
    figures.mkdir(parents=True, exist_ok=True)
    scores = read_csv(results / "private_score_identity.csv")
    validation = read_csv(results / "private_joint_component_validation.csv")
    paths = [
        _score_controls(figures / "01_primary_versus_controls.png", scores),
        _representation_panel(figures / "02_representation_scores.png", scores),
        _joint_scatter(figures / "03_true_versus_template_joint.png", validation),
        _model_contrast(figures / "04_same_model_versus_different_model.png", validation),
        _applicability(figures / "05_full_resolution_versus_precrop.png", groups),
        _condition_scores(figures / "06_spatial_coordinate_boundaries.png", scores),
        _high_score(figures / "07_high_score_versus_cfea.png", validation),
        _witnesses(figures / "08_registered_witnesses.png", scores, validation),
    ]
    plt.close("all")
    return [str(path) for path in paths]


def _number(row: dict, key: str):
    text = row.get(key, "")
    if text == "":
        return None
    return float(text)


def _flag(row: dict) -> bool:
    return row.get("high_score_codec_template_support") == "true"


def _ordered_banks(scores: list[dict], representation: str) -> list[dict]:
    rows = []
    for device in EVALUATION_DEVICES:
        for role in ("REF", "P1", "P2"):
            bank_id = f"{device}_REF" if role == "REF" else f"{device}_{role}"
            match = [
                row
                for row in scores
                if row["bank_id"] == bank_id and row["representation"] == representation and row["condition"] == "PRIMARY_PRECROP"
            ]
            if match:
                rows.append(match[0])
    return rows


def _score_controls(path: Path, scores: list[dict]) -> Path:
    rows = _ordered_banks(scores, "G")
    positions = np.arange(len(rows))
    figure, axis = plt.subplots(figsize=(12, 4.8))
    axis.plot(positions, [_number(row, "primary_score") for row in rows], "o", label="primary")
    axis.plot(positions, [_number(row, "max_wrong_score") for row in rows], "s", label="maximum wrong schedule")
    axis.plot(positions, [_number(row, "max_phase_score") for row in rows], "^", label="maximum phase control")
    axis.axhline(0.05, color="0.4", linewidth=0.8, label="0.05 screening line")
    axis.set_xticks(positions, [row["bank_id"] for row in rows], rotation=75, ha="right", fontsize=7)
    axis.set_ylabel("signed cosine")
    axis.set_title("Primary evaluation grain-on scores")
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    return path


def _representation_panel(path: Path, scores: list[dict]) -> Path:
    figure, axis = plt.subplots(figsize=(12, 4.8))
    for representation, marker in (("N", "o"), ("B", "s"), ("G", "^"), ("E0", "x")):
        rows = _ordered_banks(scores, representation)
        axis.plot(np.arange(len(rows)), [_number(row, "primary_score") for row in rows], marker, label=representation)
    rows = _ordered_banks(scores, "G")
    axis.set_xticks(np.arange(len(rows)), [row["bank_id"] for row in rows], rotation=75, ha="right", fontsize=7)
    axis.axhline(0.05, color="0.4", linewidth=0.8)
    axis.set_ylabel("signed cosine")
    axis.set_title("Primary evaluation representations")
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    return path


def _joint_scatter(path: Path, validation: list[dict]) -> Path:
    rows = [row for row in validation if row["cohort"] == "A" and row["matrix_scope"] == "evaluation_only" and row["status"] == "DEFINED"]
    figure, axis = plt.subplots(figsize=(6.2, 5.4))
    for relation, marker in (("genuine", "o"), ("same_model_impostor", "s"), ("different_model_impostor", "^")):
        selected = [row for row in rows if row["relation"] == relation]
        axis.scatter(
            [_number(row, "j_true_h0") for row in selected],
            [_number(row, "j_template_h0") for row in selected],
            marker=marker,
            label=relation,
            alpha=0.8,
        )
    axis.set_xlabel("J_true at fixed coordinate")
    axis.set_ylabel("J_template at fixed coordinate")
    axis.set_title("Primary evaluation pairs")
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    return path


def _model_contrast(path: Path, validation: list[dict]) -> Path:
    rows = [
        row
        for row in validation
        if row["cohort"] == "A" and row["matrix_scope"] == "evaluation_only" and row["relation"] != "genuine" and row["status"] == "DEFINED"
    ]
    figure, axis = plt.subplots(figsize=(6.2, 4.6))
    data = []
    for relation in ("same_model_impostor", "different_model_impostor"):
        data.append([value for row in rows if row["relation"] == relation if (value := _number(row, "j_template_h0")) is not None])
    axis.boxplot(data, tick_labels=["same model", "different model"])
    axis.set_ylabel("J_template at fixed coordinate")
    axis.set_title("Primary evaluation impostor pairs")
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    return path


def _applicability(path: Path, groups: list[dict]) -> Path:
    figure, axis = plt.subplots(figsize=(10, 4.6))
    labels = [f"{group['dataset']}\n{group['condition']}" for group in groups]
    fractions = [0.0 if group["fraction"] is None else group["fraction"] for group in groups]
    axis.bar(np.arange(len(groups)), fractions)
    axis.axhline(0.70, color="0.35", linewidth=0.8)
    axis.set_xticks(np.arange(len(groups)), labels, fontsize=7)
    axis.set_ylim(0, 1.05)
    axis.set_ylabel("flagged fraction of joint crossings")
    axis.set_title("Registered applicability groups")
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    return path


def _condition_scores(path: Path, scores: list[dict]) -> Path:
    figure, axis = plt.subplots(figsize=(8.4, 4.6))
    conditions = ["PRECROP_CENTER", "FULL_CENTER", "FULL_COMMON_ORIGIN", "FULL_CENTER_HALF", "DELIVERY_CENTER"]
    for cohort, label in (("B", "Video-ACID evaluation"), ("C", "FloreView")):
        medians = []
        for condition in conditions:
            values = [
                _number(row, "primary_score")
                for row in scores
                if row["cohort"] == cohort
                and row["condition"] == condition
                and row["representation"] == "G"
                and row["cohort_name"] in ("evaluation", "confirmation")
            ]
            medians.append(float(np.median(values)) if values else np.nan)
        axis.plot(conditions, medians, "o-", label=label)
    axis.tick_params(axis="x", rotation=20)
    axis.set_ylabel("median grain-on signed cosine")
    axis.set_title("Registered spatial conditions")
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    return path


def _high_score(path: Path, validation: list[dict]) -> Path:
    rows = [
        row
        for row in validation
        if row["matrix_scope"] in ("evaluation_only", "confirmation_cohort")
        and row["relation"] != "genuine"
        and row["status"] == "DEFINED"
        and (_number(row, "pce_h0") or 0) >= 100
    ]
    labels = sorted({row.get("label", "") for row in rows}) or ["none"]
    flagged = [sum(1 for row in rows if row.get("label") == label and _flag(row)) for label in labels]
    unflagged = [sum(1 for row in rows if row.get("label") == label and not _flag(row)) for label in labels]
    figure, axis = plt.subplots(figsize=(8.4, 4.6))
    positions = np.arange(len(labels))
    axis.bar(positions, flagged, label="flag")
    axis.bar(positions, unflagged, bottom=flagged, label="no flag")
    axis.set_xticks(positions, labels, rotation=20, ha="right", fontsize=7)
    axis.set_ylabel("different-device pairs with fixed PCE >= 100")
    axis.set_title("Observed flag against CFEA labels")
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    return path


def _witnesses(path: Path, scores: list[dict], validation: list[dict]) -> Path:
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    names = []
    values = []
    for witness in WITNESSES:
        if "bank_id" not in witness:
            continue
        row = next(
            (
                item
                for item in scores
                if item["bank_id"] == witness["bank_id"] and item["representation"] == "G" and item["condition"] == "PRIMARY_PRECROP"
            ),
            None,
        )
        names.append(witness["bank_id"])
        values.append(0.0 if row is None else (_number(row, "primary_score") or 0.0))
    axes[0].bar(np.arange(len(names)), values)
    axes[0].set_xticks(np.arange(len(names)), names, rotation=20, ha="right", fontsize=8)
    axes[0].axhline(0.05, color="0.4", linewidth=0.8)
    axes[0].set_ylabel("grain-on signed cosine")
    axes[0].set_title("Registered bank witnesses")
    pair_rows = [
        row
        for row in validation
        if row["reference_bank_id"] == "FV_D10_R1|DELIVERY_CENTER" and row["probe_bank_id"] == "FV_D39_P1|DELIVERY_CENTER"
    ]
    if pair_rows:
        row = pair_rows[0]
        axes[1].bar([0, 1], [_number(row, "j_template_h0") or 0.0, _number(row, "j_template_hgg") or 0.0])
    axes[1].set_xticks([0, 1], ["fixed coordinate", "observed peak"])
    axes[1].set_ylabel("template joint correlation")
    axes[1].set_title("FV_D10_R1 vs FV_D39_P1 delivery")
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    return path
