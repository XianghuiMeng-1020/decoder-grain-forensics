"""Diagnostic figures. Scales are shared inside each figure."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import CATEGORIES, PAIRS, R1B, read_csv

FIGURES = R1B / "figures"
RESULTS = R1B / "results"
COLORS = {"C": "#222222", "K": "#0072B2", "S0": "#E69F00", "S1": "#009E73", "E0": "#999999"}


def number(value: str):
    if value is None or value == "" or value == "NA":
        return np.nan
    return float(value)


def save(figure, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURES / name, dpi=140)
    plt.close(figure)


def prediction_rows() -> list[dict]:
    return read_csv(RESULTS / "seed_schedule_prediction_comparison.csv")


def plot_seed_trajectories() -> None:
    rows = [row for row in prediction_rows() if row["condition"] in {"C", "K", "S0", "S1"}]
    figure, axes = plt.subplots(len(PAIRS), 2, figsize=(12, 10), sharex=True, sharey=True)
    for row_index, pair in enumerate(PAIRS):
        for column, encoder in enumerate(("svt", "aom")):
            axis = axes[row_index, column]
            for condition in ("C", "K", "S0", "S1"):
                for device, style in ((pair[0], "-"), (pair[1], "--")):
                    selected = [
                        row for row in rows
                        if row["device"] == device and row["encoder"] == encoder and row["condition"] == condition
                    ]
                    if not selected:
                        continue
                    axis.plot(
                        [int(row["presentation_index"]) for row in selected],
                        [number(row["effective_seed"]) for row in selected],
                        style, color=COLORS[condition], linewidth=1.2,
                        label=f"{device} {condition}",
                    )
            axis.set_title(f"{pair[0]} vs {pair[1]} / {encoder}")
            axis.set_ylim(0, 65536)
            axis.grid(True, linewidth=0.3)
    axes[-1, 0].set_xlabel("Local presentation index")
    axes[-1, 1].set_xlabel("Local presentation index")
    axes[0, 0].set_ylabel("Effective seed")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=4, frameon=False)
    figure.suptitle("Effective seed trajectories")
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    save(figure, "01_seed_trajectories.png")


def plot_source_aligned(name: str, conditions: tuple[str, ...], title: str) -> None:
    rows = prediction_rows()
    devices = [device for pair in PAIRS for device in pair]
    figure, axes = plt.subplots(len(devices), 2, figsize=(12, 16), sharex=True, sharey=True)
    for row_index, device in enumerate(devices):
        for column, encoder in enumerate(("svt", "aom")):
            axis = axes[row_index, column]
            for condition in conditions:
                selected = [
                    item for item in rows
                    if item["device"] == device and item["encoder"] == encoder and item["condition"] == condition
                ]
                axis.plot(
                    [int(item["canonical_index"]) for item in selected],
                    [number(item["effective_seed"]) for item in selected],
                    "-o", color=COLORS[condition], markersize=2, linewidth=1,
                    label=condition,
                )
            axis.set_title(f"{device} / {encoder}")
            axis.set_ylim(0, 65536)
            axis.grid(True, linewidth=0.3)
            if row_index == 0 and column == 1:
                axis.legend(frameon=False)
    axes[-1, 0].set_xlabel("Canonical source index")
    axes[-1, 1].set_xlabel("Canonical source index")
    axes[0, 0].set_ylabel("Effective seed")
    figure.suptitle(title)
    figure.tight_layout()
    save(figure, name)


def plot_matrices() -> None:
    specs = [
        ("svt", "C", "svt", "C"),
        ("aom", "C", "aom", "C"),
        ("svt", "S0", "svt", "S1"),
        ("aom", "S0", "aom", "S1"),
    ]
    figure, axes = plt.subplots(len(PAIRS), len(specs), figsize=(14, 10))
    image = None
    for row_index, pair in enumerate(PAIRS):
        for column, (encoder_a, condition_a, encoder_b, condition_b) in enumerate(specs):
            axis = axes[row_index, column]
            matrix_id = f"{pair[0]}_{pair[1]}_{encoder_a}_{condition_a}_vs_{encoder_b}_{condition_b}"
            path = RESULTS / "matrices" / f"{matrix_id}.npz"
            axis.set_title(matrix_id.replace("_", " "), fontsize=8)
            if not path.exists():
                axis.text(0.5, 0.5, "absent", ha="center", va="center")
                axis.set_axis_off()
                continue
            values = np.load(path)["raw_grain_correlation"]
            image = axis.imshow(values, vmin=-1, vmax=1, cmap="coolwarm", origin="upper", aspect="equal")
            axis.set_xlabel("column presentation")
            axis.set_ylabel("row presentation")
    if image is not None:
        figure.colorbar(image, ax=axes.ravel().tolist(), fraction=0.02, pad=0.01)
    figure.suptitle("Cross-device raw grain correlation")
    save(figure, "04_grain_correlation_matrices.png")


def plot_categories() -> None:
    rows = [
        row for row in read_csv(RESULTS / "cross_device_matrix_index.csv")
        if row["condition_a"] == "C" and row["condition_b"] == "C" and row["encoder_a"] == row["encoder_b"]
    ]
    figure, axes = plt.subplots(len(PAIRS), 2, figsize=(12, 9), sharey=True)
    for row_index, pair in enumerate(PAIRS):
        for column, encoder in enumerate(("svt", "aom")):
            axis = axes[row_index, column]
            matrix_id = f"{pair[0]}_{pair[1]}_{encoder}_C_vs_{encoder}_C"
            samples = []
            labels = []
            for category in CATEGORIES:
                values = [
                    float(row["raw_grain_correlation"])
                    for row in rows
                    if row["matrix_id"] == matrix_id and row["category"] == category and row["raw_grain_correlation"] != ""
                ]
                labels.append(f"{category}\nn={len(values)}")
                samples.append(values if values else [np.nan])
            axis.boxplot(samples, tick_labels=labels, showfliers=False)
            axis.set_ylim(-1, 1)
            axis.tick_params(axis="x", labelrotation=15, labelsize=6)
            axis.set_title(f"{pair[0]} vs {pair[1]} / {encoder}")
            axis.grid(True, axis="y", linewidth=0.3)
    figure.suptitle("Raw grain correlation by seed-equality category")
    figure.tight_layout()
    save(figure, "05_grain_correlation_by_seed_equality.png")


def plot_aggregation() -> None:
    rows = read_csv(RESULTS / "temporal_aggregation_results.csv")
    energy, axes = plt.subplots(len(PAIRS), 2, figsize=(12, 9), sharex=True, sharey=True)
    residual, residual_axes = plt.subplots(len(PAIRS), 2, figsize=(12, 9), sharex=True, sharey=True)
    for row_index, pair in enumerate(PAIRS):
        for column, encoder in enumerate(("svt", "aom")):
            axis = axes[row_index, column]
            residual_axis = residual_axes[row_index, column]
            for condition, color in (("C", COLORS["C"]), ("E0", COLORS["E0"])):
                selected = [
                    row for row in rows
                    if row["device_a"] == pair[0] and row["device_b"] == pair[1]
                    and row["encoder_a"] == encoder and row["condition_a"] == condition
                    and row["encoder_b"] == encoder and row["condition_b"] == condition
                ]
                selected.sort(key=lambda row: int(row["prefix"]))
                prefixes = [int(row["prefix"]) for row in selected]
                axis.plot(prefixes, [number(row["aggregated_grain_energy_a"]) for row in selected], "-o", color=color, label=f"{pair[0]} {condition}")
                axis.plot(prefixes, [number(row["aggregated_grain_energy_b"]) for row in selected], "--o", color=color, label=f"{pair[1]} {condition}")
                residual_axis.plot(prefixes, [number(row["aggregated_grain_on_residual_correlation"]) for row in selected], "-o", color=color, label=f"{condition} grain-on")
                residual_axis.plot(prefixes, [number(row["aggregated_grain_off_residual_correlation"]) for row in selected], "--o", color=color, label=f"{condition} grain-off")
            axis.set_title(f"{pair[0]} vs {pair[1]} / {encoder}")
            residual_axis.set_title(f"{pair[0]} vs {pair[1]} / {encoder}")
            axis.grid(True, linewidth=0.3)
            residual_axis.grid(True, linewidth=0.3)
            residual_axis.set_ylim(-1, 1)
            if row_index == 0 and column == 1:
                axis.legend(frameon=False, fontsize=7)
                residual_axis.legend(frameon=False, fontsize=7)
    energy.suptitle("Aggregated grain energy")
    residual.suptitle("Aggregated residual correlation")
    energy.tight_layout()
    residual.tight_layout()
    save(energy, "06_aggregated_grain_energy.png")
    save(residual, "07_aggregated_residual_correlation.png")


def plot_covariance_contributions() -> None:
    rows = [
        row for row in read_csv(RESULTS / "temporal_covariance_decomposition.csv")
        if row["domain"] == "raw_grain" and "_C_vs_" in row["comparison_id"] and "S0" not in row["comparison_id"] and "E0" not in row["comparison_id"]
    ]
    figure, axes = plt.subplots(len(PAIRS), 2, figsize=(12, 9), sharex=True, sharey=True)
    limit = 0.0
    parsed = []
    for row in rows:
        matched = abs(number(row["matched_position"]))
        off = abs(number(row["off_position"]))
        limit = max(limit, matched, off)
        parsed.append(row)
    limit = max(limit * 1.1, 1e-6)
    for row_index, pair in enumerate(PAIRS):
        for column, label in enumerate((f"{pair[0]}_{pair[1]}_svt_C_vs_svt_C", f"{pair[0]}_{pair[1]}_aom_C_vs_aom_C")):
            axis = axes[row_index, column]
            selected = [row for row in parsed if row["comparison_id"] == label]
            selected.sort(key=lambda row: int(row["prefix"]))
            prefixes = [int(row["prefix"]) for row in selected]
            axis.plot(prefixes, [number(row["matched_position"]) for row in selected], "-o", label="matched position")
            axis.plot(prefixes, [number(row["off_position"]) for row in selected], "-o", label="off position")
            axis.plot(prefixes, [number(row["equal_seed_contribution"]) for row in selected], "--", label="equal seed")
            axis.set_ylim(-limit, limit)
            axis.set_title(label.replace("_", " "), fontsize=8)
            axis.grid(True, linewidth=0.3)
            if row_index == 0 and column == 1:
                axis.legend(frameon=False, fontsize=7)
    figure.suptitle("Temporal covariance contributions")
    figure.tight_layout()
    save(figure, "08_temporal_covariance_contributions.png")


def generate_figures() -> None:
    plot_seed_trajectories()
    plot_source_aligned("02_continuous_vs_segment_seeds.png", ("C", "S0", "S1"), "Continuous session versus independent segments")
    plot_source_aligned("03_continuous_vs_keyframe_seeds.png", ("C", "K"), "Continuous session versus internal keyframe")
    plot_matrices()
    plot_categories()
    plot_aggregation()
    plot_covariance_contributions()
