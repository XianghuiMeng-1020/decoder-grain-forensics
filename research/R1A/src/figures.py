"""Diagnostic figures for the R1A seed intervention. These are not manuscript figures."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from metrics import signed_grain


def _rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _float(text: str) -> float | None:
    return None if text == "" else float(text)


def correlation_figure(path: Path, rows: list[dict], field: str, ylabel: str) -> None:
    pairs = ["A", "B"]
    directions = ["primary", "reverse"]
    figure, axes = plt.subplots(2, 2, figsize=(10.5, 7.2), sharex=True, sharey=True)
    for column, pair in enumerate(pairs):
        for row_index, direction in enumerate(directions):
            axis = axes[row_index, column]
            chosen = [item for item in rows if item["pair"] == pair and item["direction"] == direction]
            native = {}
            for item in chosen:
                native[int(item["presentation_index"])] = _float(item["native_" + field])
            xs = sorted(native)
            axis.plot(xs, [native[x] for x in xs], color="black", marker="o", label="original seeds")
            for replicate in range(4):
                subset = [item for item in chosen if int(item["replicate_index"]) == replicate]
                subset.sort(key=lambda item: int(item["presentation_index"]))
                axis.plot(
                    [int(item["presentation_index"]) for item in subset],
                    [_float(item["alternative_" + field]) for item in subset],
                    marker=".", linestyle="none", label=f"alternative {replicate}",
                )
            axis.set_title(f"Pair {pair}, {direction}")
            axis.set_ylim(-0.25, 1.05)
            axis.axhline(0, color="0.7", linewidth=0.6)
            axis.grid(True, linewidth=0.3)
    axes[0, 0].legend(fontsize=7, loc="best")
    for axis in axes[1, :]:
        axis.set_xlabel("Presentation index")
    for axis in axes[:, 0]:
        axis.set_ylabel(ylabel)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def covariance_figure(path: Path, rows: list[dict]) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(10.5, 7.2), sharex=True)
    terms = ("direct_grain_covariance", "off_off", "off_grain", "grain_off")
    colors = {"direct_grain_covariance": "black", "off_off": "tab:blue", "off_grain": "tab:orange", "grain_off": "tab:green"}
    for column, pair in enumerate(("A", "B")):
        for row_index, direction in enumerate(("primary", "reverse")):
            axis = axes[row_index, column]
            chosen = [item for item in rows if item["pair"] == pair and item["direction"] == direction]
            for term in terms:
                native = {}
                alt = {index: [] for index in range(16)}
                for item in chosen:
                    index = int(item["presentation_index"])
                    native[index] = _float(item["native_" + term])
                    alt[index].append(_float(item["alternative_" + term]))
                xs = sorted(native)
                axis.plot(xs, [native[x] for x in xs], color=colors[term], label=f"native {term}")
                axis.plot(xs, [float(np.median(alt[x])) for x in xs], color=colors[term], linestyle="--", label=f"alt median {term}")
            axis.set_title(f"Pair {pair}, {direction}")
            axis.grid(True, linewidth=0.3)
    axes[0, 0].legend(fontsize=6, ncol=2)
    for axis in axes[1, :]:
        axis.set_xlabel("Presentation index")
    for axis in axes[:, 0]:
        axis.set_ylabel("Covariance")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def difference_figure(path: Path, array_dir: Path) -> None:
    panels = []
    titles = []
    for pair, first, second in (("A", "D04", "D06"), ("B", "D07", "D08")):
        left = np.load(array_dir / f"{first}_E1_luma.npz")
        right = np.load(array_dir / f"{second}_E1_luma.npz")
        images = [
            signed_grain(left["base_luma"][0], left["native_luma"][0]),
            signed_grain(right["base_luma"][0], right["native_luma"][0]),
            signed_grain(right["base_luma"][0], right["alt_luma"][0, 0]),
            signed_grain(right["base_luma"][0], right["native_luma"][0]) - signed_grain(right["base_luma"][0], right["alt_luma"][0, 0]),
        ]
        panels.extend(images)
        titles.extend([
            f"{pair} {first} original grain",
            f"{pair} {second} original grain",
            f"{pair} {second} alternative 0",
            f"{pair} {second} original minus alternative",
        ])
    finite = np.concatenate([image.astype(np.float64).ravel() for image in panels])
    limit = float(np.max(np.abs(finite)))
    figure, axes = plt.subplots(2, 4, figsize=(12, 6.2))
    image_artist = None
    for axis, image, title in zip(axes.ravel(), panels, titles):
        image_artist = axis.imshow(image, cmap="coolwarm", vmin=-limit, vmax=limit, interpolation="nearest")
        axis.set_title(title, fontsize=8)
        axis.set_xticks([])
        axis.set_yticks([])
    figure.colorbar(image_artist, ax=axes, fraction=0.03, pad=0.02)
    figure.suptitle("Signed luma grain at presentation 0, shared scale")
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def seed_figure(path: Path, manifest: Path) -> None:
    records = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    coded = [7391, 34439, 20915, 14153, 10772, 17534, 27677, 24296, 31058, 47963, 41201, 37820, 44582, 54725, 51344, 58106]
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
    for axis, pair, devices in zip(axes, ("A", "B"), (("D04", "D06"), ("D07", "D08"))):
        for device, marker in zip(devices, ("o", "x")):
            chosen = [item for item in records if item["source_id"] == device and item["condition"] == "E1"]
            chosen.sort(key=lambda item: item["presentation_index"])
            axis.plot([item["presentation_index"] for item in chosen], [item["effective_seed"] for item in chosen],
                      marker=marker, label=f"{device} effective")
        axis.plot(range(16), coded, linestyle=":", color="0.4", label="coded-order list")
        axis.set_title(f"Pair {pair}")
        axis.set_xlabel("Presentation index")
        axis.grid(True, linewidth=0.3)
        axis.legend(fontsize=7)
    axes[0].set_ylabel("16-bit seed")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def make_figures(result_dir: Path, array_dir: Path, figure_dir: Path, manifest: Path) -> list[str]:
    figure_dir.mkdir(parents=True, exist_ok=True)
    effects = _rows(result_dir / "seed_effect_per_frame.csv")
    outputs = []
    correlation_figure(figure_dir / "grain_correlation_primary_pairs.png", effects, "grain_correlation", "Raw grain correlation")
    outputs.append("grain_correlation_primary_pairs.png")
    correlation_figure(figure_dir / "residual_correlation_primary_pairs.png", effects, "residual_correlation", "Grain-on residual correlation")
    outputs.append("residual_correlation_primary_pairs.png")
    covariance_figure(figure_dir / "covariance_contributions_primary_pairs.png", effects)
    outputs.append("covariance_contributions_primary_pairs.png")
    difference_figure(figure_dir / "signed_grain_difference_position0.png", array_dir)
    outputs.append("signed_grain_difference_position0.png")
    seed_figure(figure_dir / "presentation_order_seeds.png", manifest)
    outputs.append("presentation_order_seeds.png")
    return outputs
