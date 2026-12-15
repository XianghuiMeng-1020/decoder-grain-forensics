"""Diagnostic figures. Signed quantities are not drawn as stacked positive bars."""

from __future__ import annotations

import numpy as np

from r4a.common import FIGURES, RESULTS, WITNESSES, parse_bool, parse_float, read_csv

plt = None


def _pyplot():
    global plt
    if plt is None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt_module
        plt = plt_module
    return plt


def make_figures() -> None:
    pyplot = _pyplot()
    components = read_csv(RESULTS / "correlation_component_results.csv")
    pce = {(row["comparison_id"], row["displacement"]): row for row in read_csv(RESULTS / "pce_attribution_results.csv")}
    for row in components:
        extra = pce.get((row["comparison_id"], row["displacement"]), {})
        row["pce_A_peak"] = extra.get("A_peak", "")
        row["pce_A_background"] = extra.get("A_background", "")
        row["pce_delta_S"] = extra.get("delta_S", "")
        row["pce_S_GB"] = extra.get("S_GB", "")
    labels = read_csv(RESULTS / "evidence_assessment_labels.csv")
    reselection = read_csv(RESULTS / "peak_reselection_results.csv")
    availability = read_csv(RESULTS / "evidence_availability_results.csv")
    _surface_figure()
    cells = [
        row for row in components
        if row["study"] == "R3A" and row["aggregation"] == "primary" and row["family"] == "factorial"
        and row["matrix_scope"] == "evaluation_only" and row["displacement"] == "H0"
    ]
    _component_boxes(pyplot, cells)
    _model_joint(pyplot, cells)
    _peak_background(pyplot, cells)
    _reselection_figure(pyplot, cells, reselection)
    _label_figure(pyplot, labels)
    _availability_figure(pyplot, availability)
    _e0_figure(pyplot, components)
    pyplot.close("all")


def _surface_figure() -> None:
    pyplot = _pyplot()
    path = WITNESSES / "surfaces" / "registered" / "R3A__primary__E1-Q18-D0__factorial__M02_A__M03_A_P1.npz"
    if not path.exists():
        return
    data = np.load(path)
    names = ("C_BB", "C_DB", "C_BD", "C_DD", "C_GG")
    shifted = [np.fft.fftshift(data[name]) for name in names]
    limit = float(np.percentile(np.abs(shifted[-1]), 99.5))
    figure, axes = pyplot.subplots(2, 3, figsize=(12, 7), constrained_layout=True)
    artist = None
    for axis, name, image in zip(axes.ravel(), names, shifted):
        drawn = axis.imshow(image, cmap="coolwarm", vmin=-limit, vmax=limit, interpolation="nearest")
        artist = drawn if artist is None else artist
        zero = float(data[name][0, 0])
        axis.set_title(f"{name}\nzero-lag {zero:.4g}")
        axis.set_xticks([])
        axis.set_yticks([])
    residual = data["C_GG"] - (data["C_BB"] + data["C_DB"] + data["C_BD"] + data["C_DD"])
    residual_limit = max(float(np.max(np.abs(residual))), 1e-16)
    axes.ravel()[5].imshow(np.fft.fftshift(residual), cmap="coolwarm", vmin=-residual_limit, vmax=residual_limit, interpolation="nearest")
    axes.ravel()[5].set_title(f"identity residual\nmax abs {float(np.max(np.abs(residual))):.3g}")
    axes.ravel()[5].set_xticks([])
    axes.ravel()[5].set_yticks([])
    figure.colorbar(artist, ax=axes.ravel()[:5].tolist(), fraction=0.03)
    figure.suptitle("Pre-registered different-model witness, shared 99.5% scale, zero lag centered")
    figure.savefig(FIGURES / "01_component_surfaces.png", dpi=140)
    pyplot.close(figure)


def _component_boxes(pyplot, cells) -> None:
    figure, axis = pyplot.subplots(figsize=(8, 4.5), constrained_layout=True)
    series = []
    tick_labels = []
    for relation, label in (("genuine", "genuine"), ("different_device", "different device")):
        rows = [row for row in cells if (relation == "genuine" and parse_bool(row["genuine"])) or (relation != "genuine" and not parse_bool(row["genuine"]))]
        for key, name in (("b", "b"), ("r", "r"), ("p_component", "p"), ("j", "j")):
            series.append([_num(row, key) for row in rows if _num(row, key) is not None])
            tick_labels.append(f"{label}\n{name}")
    axis.axhline(0, color="0.4", linewidth=0.8)
    axis.boxplot(series, tick_labels=tick_labels, showfliers=False)
    axis.set_ylabel("signed correlation at (0,0)")
    axis.set_title("R3A primary evaluation, fixed displacement")
    figure.savefig(FIGURES / "02_component_distributions.png", dpi=140)
    pyplot.close(figure)


def _model_joint(pyplot, cells) -> None:
    figure, axes = pyplot.subplots(1, 2, figsize=(9, 4), constrained_layout=True)
    for axis, key, title in (
        (axes[0], "joint_ratio", "signed j/g"),
        (axes[1], "joint_magnitude_ratio", "magnitude ratio"),
    ):
        series = []
        labels = []
        for relation in ("same_model_impostor", "different_model_impostor"):
            values = [_num(row, key) for row in cells if row["relation"] == relation and _num(row, key) is not None]
            series.append(values)
            labels.append(relation.replace("_", "\n"))
        axis.axhline(0, color="0.4", linewidth=0.8)
        axis.boxplot(series, tick_labels=labels, showfliers=False)
        axis.set_title(title)
    figure.suptitle("R3A primary evaluation impostors, fixed displacement")
    figure.savefig(FIGURES / "03_same_model_joint.png", dpi=140)
    pyplot.close(figure)


def _peak_background(pyplot, cells) -> None:
    figure, axis = pyplot.subplots(figsize=(6, 5), constrained_layout=True)
    for relation, color in (("genuine", "#0072B2"), ("same_model_impostor", "#E69F00"), ("different_model_impostor", "#D55E00")):
        rows = [row for row in cells if row["relation"] == relation]
        axis.scatter(
            [_num(row, "pce_A_peak") for row in rows],
            [_num(row, "pce_A_background") for row in rows],
            s=18, c=color, label=relation.replace("_", " "), alpha=0.8,
        )
    axis.axhline(0, color="0.5", linewidth=0.8)
    axis.axvline(0, color="0.5", linewidth=0.8)
    axis.set_xlabel("peak numerator contribution")
    axis.set_ylabel("background-energy contribution")
    axis.legend(frameon=False, fontsize=8)
    axis.set_title("Fixed-displacement PCE split, R3A evaluation")
    figure.savefig(FIGURES / "04_peak_background.png", dpi=140)
    pyplot.close(figure)


def _reselection_figure(pyplot, cells, reselection) -> None:
    index = {row["comparison_id"]: row for row in reselection}
    fixed = []
    searched = []
    terms = []
    for row in cells:
        item = index.get(row["comparison_id"])
        if item is None:
            continue
        fixed.append(_num(row, "pce_delta_S"))
        searched.append(_num(item, "delta_peak_search"))
        terms.append(_num(item, "base_peak_reselection_term"))
    figure, axes = pyplot.subplots(1, 2, figsize=(9, 4), constrained_layout=True)
    axes[0].scatter(fixed, searched, s=16, c="#0072B2")
    axes[0].axhline(0, color="0.5", linewidth=0.8)
    axes[0].axvline(0, color="0.5", linewidth=0.8)
    axes[0].set_xlabel("fixed-displacement GG minus BB")
    axes[0].set_ylabel("ordinary peak-search GG minus BB")
    axes[1].axvline(0, color="0.5", linewidth=0.8)
    axes[1].hist([value for value in terms if value is not None], bins=30, color="#0072B2")
    axes[1].set_xlabel("base peak reselection term")
    figure.suptitle("Peak reselection is separate from the fixed-displacement contrast")
    figure.savefig(FIGURES / "05_peak_reselection.png", dpi=140)
    pyplot.close(figure)


def _label_figure(pyplot, labels) -> None:
    rows = [
        row for row in labels
        if row["study"] == "R3A" and row["aggregation"] == "primary" and row["family"] == "factorial"
        and row["matrix_scope"] == "evaluation_only" and parse_bool(row["genuine"]) is False
        and row["score_setting"] == "fixed_H0" and row["availability_code"] == "A" and row["availability_mode"] == "historical"
    ]
    order = [
        "JOINT_DECODER_DEPENDENT_CROSSING",
        "DECODER_DEPENDENT_CROSSING",
        "BASE_PERSISTENT_CROSSING",
        "DECODER_ASSOCIATED_SUPPRESSION",
        "NO_REGISTERED_CROSSING",
    ]
    figure, axis = pyplot.subplots(figsize=(10, 4.5), constrained_layout=True)
    width = 0.25
    positions = np.arange(len(order))
    for offset, threshold in enumerate(("30", "60", "100")):
        counts = [sum(1 for row in rows if row["threshold"] == threshold and row["label"] == label) for label in order]
        axis.bar(positions + (offset - 1) * width, counts, width=width, label=f"T={threshold}")
    axis.set_xticks(positions, ["joint", "decoder-dependent\nnot joint", "base persistent", "suppression", "no crossing"])
    axis.set_ylabel("evaluation different-device cells")
    axis.legend(frameon=False)
    axis.set_title("Most specific fixed-displacement labels; joint is included in the parent decoder-dependent count")
    figure.savefig(FIGURES / "06_threshold_labels.png", dpi=140)
    pyplot.close(figure)


def _availability_figure(pyplot, availability) -> None:
    rows = [
        row for row in availability
        if row["study"] == "R3A" and row["aggregation"] == "primary" and row["family"] == "factorial"
        and row["matrix_scope"] == "evaluation_only" and parse_bool(row["genuine"]) is False
    ]
    codes = ("A", "B", "C", "D")
    full = [sum(1 for row in rows if row["availability_code"] == code and row["reports_joint_component"] == "true") for code in codes]
    hidden = [sum(1 for row in rows if row["availability_code"] == code and row["reports_joint_component"] == "false") for code in codes]
    figure, axis = pyplot.subplots(figsize=(6, 4), constrained_layout=True)
    positions = np.arange(len(codes))
    axis.bar(positions, full, label="joint component reported")
    axis.bar(positions, hidden, bottom=full, label="joint component not identified")
    axis.set_xticks(positions, codes)
    axis.set_xlabel("availability code")
    axis.legend(frameon=False)
    axis.set_title("Controlled masks on the same historical cells")
    figure.savefig(FIGURES / "07_availability.png", dpi=140)
    pyplot.close(figure)


def _e0_figure(pyplot, components) -> None:
    rows = [
        row for row in components
        if row["family"] == "e0_control" and row["displacement"] == "H0" and row["aggregation"] in ("primary", "n96")
    ]
    figure, axes = pyplot.subplots(1, 2, figsize=(9, 4), constrained_layout=True)
    for axis, study in ((axes[0], "R3A"), (axes[1], "R2B")):
        subset = [row for row in rows if row["study"] == study and (study != "R3A" or row["aggregation"] == "primary")]
        if study == "R2B":
            subset = [row for row in subset if row["profile"] == "E0-Q18" and row["aggregation"] == "n96"]
        series = [[_num(row, key) for row in subset if _num(row, key) is not None] for key in ("b", "r", "p_component", "j")]
        if any(series):
            axis.axhline(0, color="0.4", linewidth=0.8)
            axis.boxplot(series, tick_labels=["b", "r", "p", "j"], showfliers=False)
        axis.set_title(study)
        axis.set_ylabel("signed correlation at (0,0)")
    figure.suptitle("E0 negative control; R3A and R2B are separate")
    figure.savefig(FIGURES / "08_e0_control.png", dpi=140)
    pyplot.close(figure)


def _num(row, key):
    value = row.get(key)
    if value in (None, ""):
        return None
    return parse_float(str(value))
