"""Diagnostic figures. These are research figures, not manuscript figures."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .common import R2B
from .rules import DEVICES

RESULTS = R2B / "results"
FIGURES = R2B / "figures"


def _rows(name: str) -> list[dict]:
    path = RESULTS / name
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _float(value):
    if value in (None, ""):
        return np.nan
    return float(value)


def _matrix(rows, value_key: str) -> np.ndarray:
    grid = np.full((len(DEVICES), len(DEVICES)), np.nan)
    index = {device: position for position, device in enumerate(DEVICES)}
    for row in rows:
        if row["ref_device"] not in index or row["probe_device"] not in index:
            continue
        grid[index[row["ref_device"]], index[row["probe_device"]]] = _float(row[value_key])
    return grid


def _heat(ax, grid, title: str, vmin, vmax):
    image = ax.imshow(grid, vmin=vmin, vmax=vmax, cmap="viridis")
    ax.set_xticks(range(len(DEVICES)), DEVICES, rotation=45, fontsize=7)
    ax.set_yticks(range(len(DEVICES)), DEVICES, fontsize=7)
    ax.set_title(title, fontsize=8)
    for y in range(grid.shape[0]):
        for x in range(grid.shape[1]):
            value = grid[y, x]
            if np.isfinite(value):
                ax.text(x, y, f"{value:.0f}" if abs(value) >= 10 else f"{value:.1f}", ha="center", va="center", fontsize=6, color="white" if value > (vmin + vmax) / 2 else "black")
                if y == x:
                    ax.add_patch(plt.Rectangle((x - 0.5, y - 0.5), 1, 1, fill=False, edgecolor="red", linewidth=1.0))
    return image


def _save(fig, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURES / name, dpi=120)
    plt.close(fig)


def render() -> list[str]:
    written = []
    written.append(_native_matrices())
    written.append(_native_frames())
    written.append(_native_versus_base())
    written.append(_denoise())
    written.append(_factorial())
    written.append(_separation())
    written.append(_transitions())
    written.append(_energy())
    written.append(_witnesses())
    return written


def _native_matrices() -> str:
    rows = [row for row in _rows("native_fingerprint_scores.csv") if row["cohort"] == "full"]
    fig, axes = plt.subplots(2, 3, figsize=(11, 7))
    panels = [(support, prefix) for support in ("S320", "S640") for prefix in (48, 96, 192)]
    grids = [_matrix([row for row in rows if row["support"] == support and int(row["prefix"]) == prefix], "pce_fixed") for support, prefix in panels]
    finite = np.concatenate([grid[np.isfinite(grid)] for grid in grids if np.isfinite(grid).any()]) if any(np.isfinite(grid).any() for grid in grids) else np.array([0.0])
    vmin, vmax = 0.0, max(100.0, float(np.nanmax(finite)))
    for ax, grid, (support, prefix) in zip(axes.ravel(), grids, panels):
        _heat(ax, grid, f"{support} n={prefix} fixed PCE", vmin, vmax)
    fig.suptitle("Native fixed-coordinate PCE. Red outline marks the genuine cell. Shared scale.")
    _save(fig, "01_native_score_matrices.png")
    return "01_native_score_matrices.png"


def _native_frames() -> str:
    rows = [row for row in _rows("native_frame_scores.csv") if row["support"] == "S640" and row["relation"] == "genuine"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, bank, title in zip(axes, ("first_five", "bank_192"), ("First five native frames", "192-frame bank")):
        for device in DEVICES:
            selected = [row for row in rows if row["probe_device"] == device and row["bank"] == bank]
            selected.sort(key=lambda row: int(row["probe_native_index"]))
            if not selected:
                continue
            ax.plot([int(row["probe_native_index"]) for row in selected], [_float(row["pce_fixed"]) for row in selected], marker="o", label=device)
        ax.set_title(title)
        ax.set_xlabel("Native frame index")
        ax.set_ylabel("Fixed PCE vs 192-frame reference")
        ax.legend(fontsize=7)
    fig.suptitle("S640 genuine frame-level evidence. The maximum is diagnostic, not the primary score.")
    _save(fig, "02_native_frame_evidence.png")
    return "02_native_frame_evidence.png"


def _native_versus_base() -> str:
    rows = [row for row in _rows("encoder_side_evidence_results.csv") if row.get("row_type") == "attribution_contrast" and row.get("score_variant") == "fixed"]
    fig, ax = plt.subplots(figsize=(9, 4))
    labels = []
    width = 0.18
    contrasts = ["native_vs_E0-Q28", "native_vs_E0-Q18"]
    for position, device in enumerate(DEVICES):
        values = []
        for contrast in contrasts:
            match = [row for row in rows if row["device"] == device and row["contrast"] == contrast]
            values.append(_float(match[0]["left_genuine"]) if match else np.nan)
            values.append(_float(match[0]["right_genuine"]) if match else np.nan)
        # The two contrasts share the native left side; plot native once and both E0 rights.
        native = values[0]
        e028 = values[1]
        e018 = values[3]
        xs = np.arange(3) + position * 0.0
        if position == 0:
            ax.bar(np.arange(3) - 1.5 * width, [native, e028, e018], width, label=device)
        else:
            ax.bar(np.arange(3) + (position - 1.5) * width, [native, e028, e018], width, label=device)
    ax.set_xticks(range(3), ["Native", "E0-Q28", "E0-Q18"])
    ax.set_ylabel("Genuine fixed PCE")
    ax.set_title("Native versus encoded-base attribution evidence, S640 96-frame fingerprints")
    ax.legend(fontsize=7)
    _save(fig, "03_native_vs_encoded_base.png")
    return "03_native_vs_encoded_base.png"


def _denoise() -> str:
    rows = [row for row in _rows("encoded_baseline_qualification.csv") if str(row.get("prefix")) == "96" and row.get("score_variant") == "fixed" and row.get("mode_pair") == "BB"]
    fig, ax = plt.subplots(figsize=(9, 4))
    profiles = ["E0-Q28", "E1-Q28-D0", "E1-Q28-D1"]
    for position, device in enumerate(DEVICES):
        values = []
        for profile in profiles:
            match = [row for row in rows if row["device"] == device and row["profile"] == profile]
            values.append(_float(match[0]["genuine_score"]) if match else np.nan)
        ax.plot(profiles, values, marker="o", label=device)
    ax.set_ylabel("Genuine BB fixed PCE")
    ax.set_title("Encoder-side grain-off contrast at CRF 28. Denoise disabled is not sensor-noise preservation.")
    ax.legend(fontsize=7)
    _save(fig, "04_encoder_denoise_contrast.png")
    return "04_encoder_denoise_contrast.png"


def _factorial() -> str:
    rows = [row for row in _rows("encoded_fingerprint_scores.csv") if row.get("matrix_kind") == "same" and row.get("cohort") == "full" and str(row.get("prefix")) == "96" and row.get("profile") == "E1-Q28-D1"]
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.4))
    grids = [_matrix([row for row in rows if row["mode_pair"] == pair], "pce_fixed") for pair in ("BB", "GB", "BG", "GG")]
    finite = [grid[np.isfinite(grid)] for grid in grids if np.isfinite(grid).any()]
    vmax = max(100.0, float(np.nanmax(np.concatenate(finite)))) if finite else 100.0
    for ax, grid, pair in zip(axes, grids, ("BB", "GB", "BG", "GG")):
        _heat(ax, grid, pair, 0.0, vmax)
    fig.suptitle("E1-Q28-D1 fixed PCE, shared scale. Red outline marks genuine cells.")
    _save(fig, "05_factorial_score_matrices.png")
    return "05_factorial_score_matrices.png"


def _separation() -> str:
    rows = [row for row in _rows("encoded_fingerprint_scores.csv") if row.get("cohort") == "full" and str(row.get("prefix")) == "96" and row.get("matrix_kind") == "same"]
    native = [row for row in _rows("native_fingerprint_scores.csv") if row["cohort"] == "full" and row["support"] == "S640" and row["prefix"] == "96"]
    fig, ax = plt.subplots(figsize=(10, 4))
    series = [("Native", native)]
    for profile in ("E0-Q28", "E1-Q28-D1", "E1-Q28-D0", "E0-Q18", "E1-Q18-D0"):
        for pair in ("BB", "GG"):
            selected = [row for row in rows if row["profile"] == profile and row["mode_pair"] == pair]
            if selected:
                series.append((f"{profile} {pair}", selected))
    positions = []
    for index, (label, selected) in enumerate(series):
        genuine = [_float(row["pce_fixed"]) for row in selected if row["relation"] == "genuine"]
        impostor = [_float(row["pce_fixed"]) for row in selected if row["relation"] == "different"]
        ax.scatter(np.full(len(genuine), index) - 0.1, genuine, marker="o", color="tab:green", s=18)
        ax.scatter(np.full(len(impostor), index) + 0.1, impostor, marker="x", color="tab:red", s=18)
        positions.append(label)
    ax.set_xticks(range(len(positions)), positions, rotation=40, ha="right", fontsize=7)
    ax.set_ylabel("Fixed PCE")
    ax.set_title("Green circles are genuine. Red crosses are different-device.")
    _save(fig, "06_genuine_impostor_separation.png")
    return "06_genuine_impostor_separation.png"


def _transitions() -> str:
    rows = [row for row in _rows("decision_transition_results.csv") if str(row.get("prefix")) == "96" and row.get("score_variant") == "fixed"]
    fig, ax = plt.subplots(figsize=(9, 4))
    profiles = []
    for row in rows:
        if row["profile"] not in profiles and row["profile"].startswith("E1"):
            profiles.append(row["profile"])
    for device in DEVICES:
        ys = []
        for profile in profiles:
            match = [row for row in rows if row["device"] == device and row["profile"] == profile]
            if not match:
                ys.append(np.nan)
                continue
            ax.annotate("", xy=(profiles.index(profile) + 0.15, _float(match[0]["gg_margin"])), xytext=(profiles.index(profile) - 0.15, _float(match[0]["bb_margin"])), arrowprops={"arrowstyle": "->"})
            ys.append(_float(match[0]["bb_margin"]))
        ax.plot(range(len(profiles)), [_float(next((row["bb_margin"] for row in rows if row["device"] == device and row["profile"] == profile), "nan")) for profile in profiles], marker="o", linestyle="none", label=device)
    ax.axhline(0, color="gray", linewidth=0.5)
    ax.set_xticks(range(len(profiles)), profiles, rotation=20)
    ax.set_ylabel("Margin, BB point and arrow toward GG")
    ax.set_title("Genuine-device margin transition from BB to GG")
    ax.legend(fontsize=7)
    _save(fig, "07_rank_margin_transitions.png")
    return "07_rank_margin_transitions.png"


def _energy() -> str:
    rows = [row for row in _rows("negative_control_results.csv")]
    fig, ax = plt.subplots(figsize=(10, 4))
    labels = []
    values = []
    for row in rows:
        if row["role"] != "outdoor":
            continue
        labels.append(f"{row['device']} {row['profile']}")
        values.append(_float(row["grain_energy_sum_square"]))
    ax.bar(range(len(values)), values)
    ax.set_xticks(range(len(labels)), labels, rotation=70, ha="right", fontsize=6)
    ax.set_ylabel("Signed grain energy, sum of squares")
    ax.set_title("Outdoor probe grain energy. E0 controls should be zero. Weak E1 grain is retained.")
    _save(fig, "08_grain_residual_energy.png")
    return "08_grain_residual_energy.png"


def _witnesses() -> str:
    rows = [row for row in _rows("decision_transition_results.csv") if str(row.get("prefix")) == "96" and row.get("score_variant") == "fixed"]
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.axis("off")
    if not rows:
        ax.text(0.1, 0.5, "No encoded decision rows were computed.")
    else:
        lines = ["Primary fixed-coordinate decisions, S640-equivalent 96-frame fingerprints"]
        for row in rows:
            witness = "WITNESS" if row.get("strict_primary_decision_degradation_witness") == "true" else "not a strict witness"
            lines.append(
                f"{row['profile']} {row['device']}: native={row['native_qualified_primary']} BB={row['bb_qualified']} "
                f"rank {row['bb_rank']}->{row['gg_rank']} margin {row['bb_margin']}->{row['gg_margin']} {witness} {row['primary_class']}"
            )
        ax.text(0.01, 0.99, "\n".join(lines), va="top", family="monospace", fontsize=7)
    fig.suptitle("Qualified and nonqualified decision outcomes. Absence of a witness is a reported result.")
    _save(fig, "09_decision_witnesses.png")
    return "09_decision_witnesses.png"
