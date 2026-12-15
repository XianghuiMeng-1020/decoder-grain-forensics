"""Diagnostic figures from registered outputs."""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from r5.common import FIGURES, RESULTS, read_csv


def make_figures() -> None:
    boundaries = read_csv(RESULTS / "processing_boundary_results.csv") if (RESULTS / "processing_boundary_results.csv").exists() else []
    agreement = read_csv(RESULTS / "grain_agreement_results.csv") if (RESULTS / "grain_agreement_results.csv").exists() else []
    if boundaries:
        _scatter(boundaries)
    if agreement:
        _geometry(agreement)


def _float(value):
    if value in (None, ""):
        return None
    return float(value)


def _scatter(rows) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    before = [_float(row["full_center_delta"]) for row in rows]
    after = [_float(row["delivery_delta"]) for row in rows]
    pairs = [(left, right) for left, right in zip(before, after) if left is not None and right is not None]
    if pairs:
        ax.scatter([item[0] for item in pairs], [item[1] for item in pairs], s=18, c="#1f4e79")
    ax.axhline(0, color="#888888", linewidth=0.6)
    ax.axvline(0, color="#888888", linewidth=0.6)
    ax.set_xlabel("FULL_CENTER GG-BB")
    ax.set_ylabel("DELIVERY_CENTER GG-BB")
    ax.set_title("FloreView different-device cells")
    fig.tight_layout()
    fig.savefig(FIGURES / "01_delivery_persistence.png", dpi=140)
    plt.close(fig)


def _geometry(rows) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    equal = [_float(row["grain_ncc"]) for row in rows if row["condition"] == "FULL_CENTER" and row.get("equal_geometry") == "true"]
    mixed = [_float(row["grain_ncc"]) for row in rows if row["condition"] == "FULL_CENTER" and row.get("equal_geometry") == "false"]
    equal = [value for value in equal if value is not None]
    mixed = [value for value in mixed if value is not None]
    if equal and mixed:
        ax.boxplot([equal, mixed])
        ax.set_xticks([1, 2], ["Equal displayed geometry", "Mixed displayed geometry"])
    elif equal:
        ax.boxplot([equal])
        ax.set_xticks([1], ["Equal displayed geometry"])
        ax.set_title("Mixed-geometry stratum unavailable")
    ax.set_ylabel("Grain NCC")
    fig.tight_layout()
    fig.savefig(FIGURES / "02_geometry_agreement.png", dpi=140)
    plt.close(fig)
