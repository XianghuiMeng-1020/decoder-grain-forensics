"""Historical high-score inventory. These rows are not a new held-out evaluation."""

from __future__ import annotations

from collections import defaultdict

from .common import ROOT, read_csv


def build() -> tuple[list[dict], dict]:
    rows = []
    rows.extend(_r3a())
    rows.extend(_matrix("R4B", ROOT / "research/R4B/results/fingerprint_scores.csv", "evaluation_only"))
    rows.extend(_matrix("R5", ROOT / "research/R5/results/fingerprint_scores.csv", "confirmation_cohort"))
    summary = _summarize(rows)
    _attach_aliases(rows)
    summary["independent_recordings"] = _independent(rows)
    summary["preserved_pi_observation"] = {
        "native_fixed_pce_ge_100": "13/324",
        "native_peak_pce_ge_100": "13/324",
        "grain_off_peak_pce_ge_100": "6/396",
        "e0_peak_pce_ge_100": "5/324",
        "note": "Repeated conditions and E0 aliases are included in these denominators. They are not a new held-out evaluation.",
    }
    summary["reproduced_registered_denominators"] = (
        summary["native_fixed"] == "13/324"
        and summary["native_peak"] == "13/324"
        and summary["grain_off_peak"] == "6/396"
        and summary["e0_peak"] == "5/324"
    )
    return rows, summary


def _r3a() -> list[dict]:
    path = ROOT / "research/R3A/results/primary_fingerprint_scores.csv"
    output = []
    for row in read_csv(path):
        if row["reference_cohort"] != "evaluation" or row["probe_cohort"] != "evaluation":
            continue
        if row["condition"] not in {"NN", "BB", "E0E0"}:
            continue
        identity = f"{row['reference_device']}|{row['enrollment_r1']}|{row['enrollment_r2']}|{row['probe_recording']}"
        for statistic, column in (("fixed", "pce_fixed"), ("peak", "pce_peak")):
            if row["condition"] == "NN" or statistic == "peak":
                if row["condition"] == "BB" and statistic != "peak":
                    continue
                if row["condition"] == "E0E0" and statistic != "peak":
                    continue
                if row["condition"] == "NN" and statistic not in {"fixed", "peak"}:
                    continue
            output.append(
                {
                    "study": "R3A",
                    "representation": {"NN": "native", "BB": "grain_off", "E0E0": "E0"}[row["condition"]],
                    "statistic": statistic,
                    "condition": "PRIMARY_PRECROP",
                    "pair_condition": row["condition"],
                    "score": float(row[column]),
                    "high": float(row[column]) >= 100,
                    "reference_id": row["reference_device"],
                    "probe_id": row["probe_recording"],
                    "recording_identity": identity,
                    "genuine": row["genuine"],
                    "source_table": str(path.relative_to(ROOT)),
                }
            )
    return output


def _matrix(study: str, path, scope: str) -> list[dict]:
    output = []
    wanted = {
        ("NN", "fixed_H0"): ("native", "fixed"),
        ("NN", "ordinary_peak_search"): ("native", "peak"),
        ("BB", "ordinary_peak_search"): ("grain_off", "peak"),
        ("E0E0", "ordinary_peak_search"): ("E0", "peak"),
    }
    for row in read_csv(path):
        if row["matrix_scope"] != scope:
            continue
        key = (row["pair"], row["score_setting"])
        if key not in wanted:
            continue
        representation, statistic = wanted[key]
        score = float(row["pce"])
        output.append(
            {
                "study": study,
                "representation": representation,
                "statistic": statistic,
                "condition": row["condition"],
                "pair_condition": row["pair"],
                "score": score,
                "high": score >= 100,
                "reference_id": row["reference_recording"],
                "probe_id": row["probe_recording"],
                "recording_identity": f"{row['reference_recording']}|{row['probe_recording']}",
                "genuine": row["genuine"],
                "source_table": str(path.relative_to(ROOT)),
            }
        )
    return output


def _summarize(rows: list[dict]) -> dict:
    def ratio(representation, statistic):
        selected = [row for row in rows if row["representation"] == representation and row["statistic"] == statistic]
        return f"{sum(row['high'] for row in selected)}/{len(selected)}"

    return {
        "native_fixed": ratio("native", "fixed"),
        "native_peak": ratio("native", "peak"),
        "grain_off_peak": ratio("grain_off", "peak"),
        "e0_peak": ratio("E0", "peak"),
        "cell_count": len(rows),
    }


def _attach_aliases(rows: list[dict]) -> None:
    recordings = _alias_keys()
    for row in rows:
        left = (row["study"], row["condition"], row["reference_id"])
        right = (row["study"], row["condition"], row["probe_id"])
        row["e0_alias_of_grain_off"] = row["representation"] == "E0" and left in recordings and right in recordings


def _alias_keys() -> set[tuple]:
    found = set()
    for study, manifest in (
        ("R4B", ROOT / "research/R4B/results/fingerprint_manifest.csv"),
        ("R5", ROOT / "research/R5/results/fingerprint_manifest.csv"),
    ):
        grouped = defaultdict(dict)
        for row in read_csv(manifest):
            grouped[(row["condition"], row["recording_id"])][row["representation"]] = row["sha256"]
        for (condition, recording), representations in grouped.items():
            if representations.get("E0") and representations.get("E0") == representations.get("B"):
                found.add((study, condition, recording))
    return found


def _independent(rows: list[dict]) -> dict:
    groups = defaultdict(set)
    for row in rows:
        if not row["high"] or row.get("e0_alias_of_grain_off"):
            continue
        groups[(row["representation"], row["statistic"])].add((row["study"], row["recording_identity"], row["condition"]))
    collapsed = defaultdict(set)
    for row in rows:
        if not row["high"] or row.get("e0_alias_of_grain_off"):
            continue
        collapsed[(row["representation"], row["statistic"])].add((row["study"], row["recording_identity"]))
    return {
        "high_cells_by_condition": {f"{key[0]}_{key[1]}": len(value) for key, value in groups.items()},
        "high_cells_collapsed_across_conditions": {f"{key[0]}_{key[1]}": len(value) for key, value in collapsed.items()},
    }
