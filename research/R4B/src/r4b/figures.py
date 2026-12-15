"""Diagnostic figures from registered outputs. Schematics are labeled as schematics."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from r4b.common import ARRAYS, FIGURES, RESULTS, log, read_csv
from r4b.protocol import DEVICES, EVALUATION_DEVICES


def make_figures() -> None:
    contrasts = read_csv(RESULTS / "full_resolution_paired_contrasts.csv")
    spatial = read_csv(RESULTS / "spatial_support_paired_contrasts.csv")
    energy = read_csv(RESULTS / "grain_energy_results.csv")
    agreement = read_csv(RESULTS / "grain_agreement_results.csv") if (RESULTS / "grain_agreement_results.csv").exists() else []
    delivery = read_csv(RESULTS / "delivery_persistence_results.csv")
    labels = read_csv(RESULTS / "assessment_labels.csv")
    _paired(contrasts)
    _coordinates()
    _energy(energy, agreement)
    _geometry(agreement)
    _matrices()
    _delivery(delivery)
    _peak()
    _availability(labels)
    log("figures written")


def _paired(rows) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    precrop = [_float(row["precrop_delta"]) for row in rows]
    full = [_float(row["full_delta"]) for row in rows]
    ax.scatter(precrop, full, s=18, c="#1f4e79")
    finite = [value for value in precrop + full if value is not None]
    if finite:
        limit = max(abs(min(finite)), abs(max(finite)))
        ax.plot([-limit, limit], [-limit, limit], color="#888888", linewidth=0.8)
    ax.set_xlabel("PRECROP_CENTER GG-BB")
    ax.set_ylabel("FULL_CENTER GG-BB")
    ax.set_title("Evaluation different-device fixed H0")
    fig.tight_layout()
    fig.savefig(FIGURES / "01_precrop_versus_full_resolution.png", dpi=140)
    plt.close(fig)


def _coordinates() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 4.2))
    ax = axes[0]
    ax.add_patch(plt.Rectangle((0, 0), 1920, 1080, fill=False, linewidth=1))
    ax.add_patch(plt.Rectangle((640, 348), 640, 384, fill=False, edgecolor="#1f4e79", linewidth=1.4))
    ax.add_patch(plt.Rectangle((128, 128), 640, 384, fill=False, edgecolor="#b85c38", linewidth=1.4))
    ax.set_xlim(0, 1920)
    ax.set_ylim(1080, 0)
    ax.set_title("Schematic, landscape coordinates")
    ax.set_aspect("equal")
    image_path = ARRAYS / "crops" / "M02_A_R1_FULL_CENTER_B.yuv"
    axes[1].set_title("Actual M02_A_R1 FULL_CENTER luma, frame 0")
    if image_path.exists():
        payload = image_path.read_bytes()
        luma = np.frombuffer(payload[: WIDTH * HEIGHT], dtype=np.uint8).reshape(HEIGHT, WIDTH)
        axes[1].imshow(luma, cmap="gray", vmin=0, vmax=255)
    axes[1].axis("off")
    fig.tight_layout()
    fig.savefig(FIGURES / "02_spatial_coordinate_supports.png", dpi=140)
    plt.close(fig)


def _energy(energy, agreement) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    conditions = ["PRECROP_CENTER", "FULL_CENTER", "FULL_COMMON_ORIGIN", "FULL_CENTER_HALF", "DELIVERY_CENTER"]
    positions = np.arange(len(conditions))
    medians = []
    for condition in conditions:
        values = [_float(row["pooled_frame_energy"]) for row in energy if row["condition"] == condition and row["cohort"] == "evaluation"]
        medians.append(float(np.median([value for value in values if value is not None])) if values else 0.0)
    ax.bar(positions, medians, color="#1f4e79")
    ax.set_xticks(positions, [item.replace("_", "\n") for item in conditions], fontsize=8)
    ax.set_ylabel("Median pooled luma energy")
    ax.set_title("Evaluation recordings")
    fig.tight_layout()
    fig.savefig(FIGURES / "03_grain_energy.png", dpi=140)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    values = [_float(row["grain_ncc"]) for row in agreement if row["condition"] == "FULL_CENTER" and row.get("same_device") == "false"]
    ax.hist([value for value in values if value is not None], bins=12, color="#1f4e79")
    ax.set_xlabel("Cross-recording grain NCC")
    ax.set_title("FULL_CENTER different recordings")
    fig.tight_layout()
    fig.savefig(FIGURES / "03b_grain_correlation.png", dpi=140)
    plt.close(fig)


def _geometry(agreement) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    equal = [_float(row["grain_ncc"]) for row in agreement if row["condition"] == "FULL_CENTER" and row.get("equal_geometry") == "true" and row.get("same_device") == "false"]
    mixed = [_float(row["grain_ncc"]) for row in agreement if row["condition"] == "FULL_CENTER" and row.get("equal_geometry") == "false"]
    equal_values = [value for value in equal if value is not None]
    mixed_values = [value for value in mixed if value is not None]
    if equal_values and mixed_values:
        ax.boxplot([equal_values, mixed_values])
        ax.set_xticks([1, 2], ["Equal geometry", "Mixed geometry"])
    ax.set_ylabel("Grain NCC")
    ax.set_title("FULL_CENTER mean-pattern agreement")
    fig.tight_layout()
    fig.savefig(FIGURES / "04_geometry_agreement.png", dpi=140)
    plt.close(fig)


def _matrices() -> None:
    payload = np.load(RESULTS / "complete_score_matrices.npz")
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.0))
    indexes = [DEVICES.index(device) for device in EVALUATION_DEVICES]
    for ax, key, title in ((axes[0], "FULL_CENTER_BB", "FULL_CENTER BB"), (axes[1], "FULL_CENTER_GG", "FULL_CENTER GG")):
        grid = payload[key][np.ix_(indexes, indexes)]
        image = ax.imshow(grid, cmap="coolwarm")
        ax.set_xticks(range(len(EVALUATION_DEVICES)), EVALUATION_DEVICES, rotation=45, fontsize=7)
        ax.set_yticks(range(len(EVALUATION_DEVICES)), EVALUATION_DEVICES, fontsize=7)
        ax.set_title(title)
        fig.colorbar(image, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(FIGURES / "05_score_matrices.png", dpi=140)
    plt.close(fig)


def _delivery(rows) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    before = [_float(row["full_center_delta"]) for row in rows]
    after = [_float(row["delivery_delta"]) for row in rows]
    ax.scatter(before, after, s=18, c="#1f4e79")
    ax.axhline(0, color="#888888", linewidth=0.6)
    ax.axvline(0, color="#888888", linewidth=0.6)
    ax.set_xlabel("FULL_CENTER GG-BB")
    ax.set_ylabel("DELIVERY_CENTER GG-BB")
    ax.set_title("Upstream contribution after H.264 delivery")
    fig.tight_layout()
    fig.savefig(FIGURES / "06_delivery_persistence.png", dpi=140)
    plt.close(fig)


def _peak() -> None:
    rows = read_csv(RESULTS / "fingerprint_scores.csv")
    chosen = [
        row for row in rows
        if row["condition"] == "FULL_CENTER" and row["pair"] == "GG" and row["matrix_scope"] == "evaluation_only" and row["relation"] != "genuine"
    ]
    fixed = {_key(row): _float(row["pce"]) for row in chosen if row["score_setting"] == "fixed_H0"}
    peak = {_key(row): _float(row["pce"]) for row in chosen if row["score_setting"] == "ordinary_peak_search"}
    keys = sorted(set(fixed) & set(peak))
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.scatter([fixed[key] for key in keys], [peak[key] for key in keys], s=18, c="#1f4e79")
    ax.set_xlabel("Fixed-coordinate PCE")
    ax.set_ylabel("Peak-search PCE")
    ax.set_title("FULL_CENTER evaluation different-device GG")
    fig.tight_layout()
    fig.savefig(FIGURES / "07_fixed_versus_peak.png", dpi=140)
    plt.close(fig)


def _availability(labels) -> None:
    from collections import Counter

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    modes = ["A", "B", "C", "D"]
    counts = []
    for mode in modes:
        chosen = [
            row for row in labels
            if row["condition"] == "FULL_CENTER" and row["availability_mode"] == mode
            and row["score_setting"] == "fixed_H0" and row["threshold"] == "100"
            and row["matrix_scope"] == "evaluation_only" and row["relation"] != "genuine"
        ]
        counts.append(Counter(row["label"] for row in chosen))
    names = sorted({key for item in counts for key in item})
    positions = np.arange(len(names))
    for offset, mode in enumerate(modes):
        ax.bar(positions + offset * 0.18, [counts[offset].get(name, 0) for name in names], width=0.18, label=mode)
    ax.set_xticks(positions + 0.27, names, rotation=70, fontsize=7)
    ax.legend(frameon=False)
    ax.set_title("FULL_CENTER labels at 100, simulated masks are not prevalence")
    fig.tight_layout()
    fig.savefig(FIGURES / "08_availability_labels.png", dpi=140)
    plt.close(fig)


def _key(row) -> tuple[str, str]:
    return row["reference_device"], row["probe_device"]


def _float(value):
    if value in (None, ""):
        return None
    try:
        return float(value)
    except ValueError:
        return None


WIDTH = 640
HEIGHT = 384
