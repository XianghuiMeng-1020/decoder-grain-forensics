#!/usr/bin/env python3
"""Draw the overview figure from the temporal-origin reference table."""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAIRS = ROOT / "research" / "R8B" / "results" / "pair_cfea_scores.csv"
REVERSAL = ROOT / "research" / "R8B" / "results" / "matched_content_reversal.csv"
DESTINATION = ROOT / "assets" / "figures" / "overview.svg"

CONDITIONS = (
    ("B", "L128 / L128"),
    ("D", "L128 / R0"),
    ("C", "R0 / R0"),
    ("E", "R0 / L128"),
)


def counts() -> list[tuple[str, int, int]]:
    rows = [
        row for row in csv.DictReader(PAIRS.open(newline="", encoding="utf-8"))
        if row["support"] == "FULL_CENTER"
        and row["score_setting"] == "fixed_H0"
        and row["threshold"] == "100"
        and row["relation"] == "different_device"
    ]
    joint = Counter(row["condition_code"] for row in rows if row["label"] == "JOINT_DECODER_DEPENDENT_CROSSING")
    total = Counter(row["condition_code"] for row in rows)
    return [(label, joint[code], total[code]) for code, label in CONDITIONS]


def reversals() -> tuple[int, int]:
    rows = [
        row for row in csv.DictReader(REVERSAL.open(newline="", encoding="utf-8"))
        if row["condition"] == "FULL_CENTER"
    ]
    hits = sum(row["matched_content_hypothesis_reversal"] == "True" for row in rows)
    return hits, len(rows)


def svg(items: list[tuple[str, int, int]], reversal: tuple[int, int]) -> str:
    width = 980
    height = 360
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#f7f4ef"/>',
        '<text x="32" y="36" font-family="Georgia, serif" font-size="22" fill="#1c2833">Same bitstream, two decoder states</text>',
        '<text x="32" y="62" font-family="Helvetica, Arial, sans-serif" font-size="13" fill="#5c6770">Grain-off B and grain-on G are decodes of one AV1 bitstream.</text>',
        '<rect x="32" y="86" width="250" height="54" rx="4" fill="#2c5f7c"/>',
        '<text x="157" y="118" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="14" fill="#f7f4ef">AV1 bitstream</text>',
        '<path d="M282 100 H330" stroke="#1c2833" stroke-width="1.4"/>',
        '<path d="M282 126 H330" stroke="#1c2833" stroke-width="1.4"/>',
        '<rect x="330" y="82" width="150" height="36" rx="4" fill="#8a939b"/>',
        '<text x="405" y="105" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="13" fill="#f7f4ef">B grain off</text>',
        '<rect x="330" y="126" width="150" height="36" rx="4" fill="#b86b3d"/>',
        '<text x="405" y="149" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="13" fill="#f7f4ef">G grain on</text>',
        f'<text x="500" y="118" font-family="Helvetica, Arial, sans-serif" font-size="14" fill="#1c2833">Matched-content reversal {reversal[0]}/{reversal[1]}</text>',
        '<text x="500" y="142" font-family="Helvetica, Arial, sans-serif" font-size="12" fill="#5c6770">FULL_CENTER, fixed location, primary templates</text>',
        '<text x="32" y="206" font-family="Georgia, serif" font-size="18" fill="#1c2833">Different-device joint crossings</text>',
        '<text x="32" y="226" font-family="Helvetica, Arial, sans-serif" font-size="12" fill="#5c6770">FULL_CENTER, fixed zero displacement, diagnostic PCE threshold 100</text>',
    ]
    for index, (label, hit, total) in enumerate(items):
        x = 48 + index * 230
        bar = 0 if total == 0 else int(120 * hit / total)
        parts.append(f'<text x="{x}" y="258" font-family="Helvetica, Arial, sans-serif" font-size="13" fill="#1c2833">{label}</text>')
        parts.append(f'<rect x="{x}" y="{340 - bar}" width="36" height="{bar}" fill="#2c5f7c"/>')
        parts.append(f'<text x="{x + 48}" y="332" font-family="Helvetica, Arial, sans-serif" font-size="16" fill="#1c2833">{hit}/{total}</text>')
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def main() -> None:
    payload = svg(counts(), reversals())
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    DESTINATION.write_text(payload, encoding="utf-8")
    print(DESTINATION)


if __name__ == "__main__":
    main()
