"""Diagnostic figures. Examples follow registered source order, not the largest score change."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import R2A


def _rows(name: str) -> list[dict]:
    path = R2A / "results" / name
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _f(value):
    if value in (None, ""):
        return None
    try:
        number = float(value)
    except ValueError:
        return None
    if number != number:
        return None
    return number


def _save(fig, name: str) -> None:
    path = R2A / "figures" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def make_figures() -> list[str]:
    written = []
    written.append(_survival())
    written.append(_intervention())
    written.append(_native())
    written.append(_matrices())
    written.append(_ranks())
    written.append(_margins())
    written.append(_aggregation())
    written.append(_fixed_peak())
    written.append(_surfaces())
    return [item for item in written if item]


def _survival() -> str:
    rows = [row for row in _rows("archived_cross_device_scores.csv") if row.get("row_kind") == "same_position_median_ncc" and row.get("condition_a") == "C" and row.get("category") == "same_position_equal_seed"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for axis, encoder in zip(axes, ("svt", "aom")):
        labels, off, on = [], [], []
        for stage in ("W0", "W1", "W2"):
            for pair in (("D01", "D02"), ("D04", "D06"), ("D07", "D08")):
                def pick(mode, stage=stage, pair=pair):
                    found = [row for row in rows if row["encoder"] == encoder and row["stage"] == stage and row["device_a"] == pair[0] and row["device_b"] == pair[1] and row["mode_a"] == mode and row["mode_b"] == mode]
                    return _f(found[0]["ncc"]) if found else None
                labels.append(pair[0] + stage)
                off.append(pick("off"))
                on.append(pick("on"))
        xpos = np.arange(len(labels))
        axis.bar(xpos - 0.15, [np.nan if value is None else value for value in off], width=0.3, label="grain off/off")
        axis.bar(xpos + 0.15, [np.nan if value is None else value for value in on], width=0.3, label="grain on/on")
        axis.set_xticks(xpos, labels, rotation=90, fontsize=7)
        axis.set_title(encoder + " continuous equal-seed NCC")
        axis.axhline(0, color="black", linewidth=0.4)
        axis.legend(fontsize=7)
    _save(fig, "fig1_stage_survival.png")
    return "fig1_stage_survival.png"


def _intervention() -> str:
    rows = [row for row in _rows("archived_factorial_contrasts.csv") if row.get("condition_a") == "C" and row.get("frames") == "48" and row.get("score") == "pce_peak"]
    fig, axis = plt.subplots(figsize=(8, 4))
    if not rows:
        axis.text(0.5, 0.5, "archived factorial unavailable", ha="center")
    else:
        labels, ref_side, probe_side = [], [], []
        for row in rows:
            if row["device_a"] not in ("D01", "D04", "D07"):
                continue
            labels.append(row["encoder"] + " " + row["device_a"])
            ref_side.append(np.nan if _f(row["reference_side"]) is None else _f(row["reference_side"]))
            probe_side.append(np.nan if _f(row["probe_side"]) is None else _f(row["probe_side"]))
        xpos = np.arange(len(labels))
        axis.bar(xpos - 0.15, ref_side, width=0.3, label="reference-side GB-BB")
        axis.bar(xpos + 0.15, probe_side, width=0.3, label="probe-side BG-BB")
        axis.set_xticks(xpos, labels, rotation=45, ha="right", fontsize=7)
        axis.legend(fontsize=7)
        axis.set_title("Archived fingerprint peak-search PCE, 48 frames")
    _save(fig, "fig2_intervention.png")
    return "fig2_intervention.png"


def _native() -> str:
    rows = [row for row in _rows("independent_capture_fingerprint_scores.csv") if row.get("reference_kind") == "N" and row.get("probe_kind") == "N" and row.get("frames") == "48"]
    fig, axis = plt.subplots(figsize=(6, 4))
    if not rows:
        axis.text(0.5, 0.5, "Part B native scores unavailable", ha="center")
    else:
        genuine = [value for value in (_f(row["pce_peak"]) for row in rows if row["genuine"] == "True") if value is not None]
        impostor = [value for value in (_f(row["pce_peak"]) for row in rows if row["genuine"] == "False") if value is not None]
        if genuine and impostor:
            axis.boxplot([genuine, impostor], tick_labels=["genuine", "impostor"])
        else:
            axis.text(0.5, 0.5, "defined native scores unavailable", ha="center")
        axis.set_ylabel("peak-search signed PCE")
        axis.set_title("Native 48-frame reference versus outdoor probe")
    _save(fig, "fig3_native_distributions.png")
    return "fig3_native_distributions.png"


def _matrices() -> str:
    path = R2A / "results" / "genuine_impostor_score_matrices.npz"
    fig, axes = plt.subplots(1, 4, figsize=(12, 3))
    names = ("svt_B_B_f48_F2_pce_peak", "svt_G_B_f48_F2_pce_peak", "svt_B_G_f48_F2_pce_peak", "svt_G_G_f48_F2_pce_peak")
    titles = ("BB", "GB", "BG", "GG")
    if not path.exists():
        for axis, title in zip(axes, titles):
            axis.set_title(title)
            axis.text(0.5, 0.5, "unavailable", ha="center")
    else:
        data = np.load(path)
        mats = [data[name] for name in names if name in data.files]
        if len(mats) == 4:
            finite = np.concatenate([item[np.isfinite(item)] for item in mats])
            vmin, vmax = (np.min(finite), np.max(finite)) if finite.size else (0, 1)
            for axis, matrix, title in zip(axes, mats, titles):
                image = axis.imshow(matrix, vmin=vmin, vmax=vmax, cmap="coolwarm")
                axis.set_title(title)
            fig.colorbar(image, ax=axes.ravel().tolist(), fraction=0.02)
        else:
            axes[0].text(0.5, 0.5, "matrix keys missing", ha="center")
    _save(fig, "fig4_factorial_matrices.png")
    return "fig4_factorial_matrices.png"


def _ranks() -> str:
    rows = [row for row in _rows("genuine_device_rankings.csv") if row.get("frames") == "48" and row.get("score") == "pce_peak" and row.get("reference_kind") in ("N", "B", "G")]
    fig, axis = plt.subplots(figsize=(8, 4))
    if not rows:
        axis.text(0.5, 0.5, "rankings unavailable", ha="center")
    else:
        devices = []
        for row in rows:
            if row["probe_device"] not in devices and row["reference_kind"] == "N" and row["probe_kind"] == "N":
                devices.append(row["probe_device"])
        native, grain = [], []
        for device in devices:
            native.append(_rank(rows, device, "N", "N"))
            grain.append(_rank(rows, device, "G", "G", "svt"))
        xpos = np.arange(len(devices))
        axis.plot(xpos, [np.nan if value is None else value for value in native], marker="o", label="native/native")
        axis.plot(xpos, [np.nan if value is None else value for value in grain], marker="o", label="SVT GG")
        axis.set_xticks(xpos, devices)
        axis.set_ylabel("rank of genuine reference")
        axis.invert_yaxis()
        axis.legend(fontsize=7)
    _save(fig, "fig5_ranks.png")
    return "fig5_ranks.png"


def _rank(rows, device, ref_kind, probe_kind, encoder=None):
    for row in rows:
        if row["probe_device"] == device and row["reference_kind"] == ref_kind and row["probe_kind"] == probe_kind:
            if encoder is None or row["encoder"] == encoder:
                return _f(row["rank"])
    return None


def _margins() -> str:
    rows = [row for row in _rows("genuine_device_rankings.csv") if row.get("frames") == "48" and row.get("score") == "pce_peak"]
    fig, axis = plt.subplots(figsize=(8, 4))
    if not rows:
        axis.text(0.5, 0.5, "margins unavailable", ha="center")
    else:
        for kind, label in (("N", "native"), ("B", "BB"), ("G", "GG")):
            vals = []
            for row in rows:
                if row["reference_kind"] == kind and row["probe_kind"] == ("N" if kind == "N" else kind) and (kind == "N" or row["encoder"] == "svt"):
                    value = _f(row["margin"])
                    vals.append(np.nan if value is None else value)
            if vals:
                axis.plot(range(len(vals)), vals, marker="o", label=label)
        axis.axhline(0, color="black", linewidth=0.4)
        axis.legend(fontsize=7)
        axis.set_title("Genuine minus maximum impostor, SVT or native, peak-search PCE")
    _save(fig, "fig6_margins.png")
    return "fig6_margins.png"


def _aggregation() -> str:
    rows = [row for row in _rows("aggregation_results.csv") if row.get("workflow") == "F2" and row.get("reference_device") == row.get("probe_device")]
    fig, axis = plt.subplots(figsize=(6, 4))
    if not rows:
        axis.text(0.5, 0.5, "aggregation unavailable", ha="center")
    else:
        for frames in ("8", "24", "48"):
            vals = [_f(row["pce_peak"]) for row in rows if row["frames"] == frames and row["reference_kind"] == "G" and row["probe_kind"] == "G" and row["encoder"] == "svt"]
            if vals:
                axis.scatter([int(frames)] * len(vals), vals, label=frames)
        axis.set_xlabel("frames")
        axis.set_ylabel("genuine GG peak-search PCE")
        axis.legend(fontsize=7)
    _save(fig, "fig7_aggregation.png")
    return "fig7_aggregation.png"


def _fixed_peak() -> str:
    rows = [row for row in _rows("independent_capture_fingerprint_scores.csv") if row.get("frames") == "48"]
    if not rows:
        rows = [row for row in _rows("archived_fingerprint_scores.csv") if row.get("frames") == "48" and row.get("condition_a") == "C"]
    fig, axis = plt.subplots(figsize=(5, 5))
    xs = [_f(row["pce_fixed"]) for row in rows]
    ys = [_f(row["pce_peak"]) for row in rows]
    pairs = [(x, y) for x, y in zip(xs, ys) if x is not None and y is not None]
    if pairs:
        axis.scatter([item[0] for item in pairs], [item[1] for item in pairs], s=12)
        limit = max(max(abs(item[0]), abs(item[1])) for item in pairs)
        axis.plot([-limit, limit], [-limit, limit], linewidth=0.4)
    axis.set_xlabel("fixed-coordinate signed PCE")
    axis.set_ylabel("peak-search signed PCE")
    axis.set_title("Registered score variants")
    _save(fig, "fig8_fixed_vs_peak.png")
    return "fig8_fixed_vs_peak.png"


def _surfaces() -> str:
    folder = R2A / "witnesses" / "surfaces"
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    files = [folder / "D01_D02_svt_C_W2_off_off_index0.npy", folder / "D01_D02_svt_C_W2_on_on_index0.npy"]
    loaded = [np.load(path) if path.exists() else None for path in files]
    finite = [item for item in loaded if item is not None]
    if not finite:
        axes[0].text(0.5, 0.5, "surfaces unavailable", ha="center")
    else:
        peak = max(np.max(np.abs(item)) for item in finite)
        for axis, surface, title in zip(axes, loaded, ("grain off/off", "grain on/on")):
            if surface is None:
                continue
            image = axis.imshow(surface, cmap="coolwarm", vmin=-peak, vmax=peak)
            axis.set_title(title)
        fig.colorbar(image, ax=axes.ravel().tolist(), fraction=0.04)
    _save(fig, "fig9_correlation_surfaces.png")
    return "fig9_correlation_surfaces.png"
