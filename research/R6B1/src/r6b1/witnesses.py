"""Decision-transition rules. These do not choose thresholds from outcomes."""

from __future__ import annotations

import numpy as np

from r6b0.gates import crosses, rank_against


def finite(value) -> bool:
    return value is not None and np.isfinite(value)


def individually_qualified(genuine, impostors: list, threshold, expected_impostors: int) -> bool:
    if len(impostors) != expected_impostors:
        return False
    if not finite(genuine) or any(not finite(score) for score in impostors):
        return False
    ranked = rank_against(genuine, impostors)
    if not ranked["unique_rank_one"]:
        return False
    if not crosses(genuine, threshold):
        return False
    if any(crosses(score, threshold) for score in impostors):
        return False
    return True


def classify_transition(genuine_b, genuine_g, impostors_b: list, impostors_g: list, threshold, expected_impostors: int) -> dict:
    """Classify one qualified B probe. Unqualified B probes emit no strict events."""
    qualified = individually_qualified(genuine_b, impostors_b, threshold, expected_impostors)
    ranked_b = rank_against(genuine_b, impostors_b) if finite(genuine_b) else {"rank": None, "unique_rank_one": False, "margin": None, "tie": None}
    ranked_g = rank_against(genuine_g, impostors_g) if finite(genuine_g) else {"rank": None, "unique_rank_one": False, "margin": None, "tie": None}
    base = {
        "b_qualified": qualified,
        "b_rank": ranked_b["rank"],
        "g_rank": ranked_g["rank"],
        "b_unique": ranked_b["unique_rank_one"],
        "g_unique": ranked_g["unique_rank_one"],
        "b_margin": ranked_b["margin"],
        "g_margin": ranked_g["margin"],
        "b_crosses": crosses(genuine_b, threshold),
        "g_crosses": crosses(genuine_g, threshold),
        "g_qualified": individually_qualified(genuine_g, impostors_g, threshold, expected_impostors),
        "events": [],
    }
    if not qualified:
        return base
    events = []
    if not crosses(genuine_g, threshold):
        events.append({"type": "A", "name": "genuine_rejection"})
    for index, (left, right) in enumerate(zip(impostors_b, impostors_g)):
        if not crosses(left, threshold) and crosses(right, threshold):
            events.append({"type": "B", "name": "new_impostor_acceptance", "impostor_index": index})
    if not ranked_g["unique_rank_one"]:
        events.append({"type": "C", "name": "rank_degradation"})
    strict = {item["type"] for item in events}
    crossing_same = crosses(genuine_b, threshold) == crosses(genuine_g, threshold) and all(
        crosses(left, threshold) == crosses(right, threshold) for left, right in zip(impostors_b, impostors_g)
    )
    if (
        not strict
        and ranked_g["unique_rank_one"]
        and crossing_same
        and finite(ranked_b["margin"])
        and finite(ranked_g["margin"])
        and ranked_g["margin"] < ranked_b["margin"]
    ):
        events.append({"type": "D", "name": "evidence_margin_reduction"})
    if base["g_qualified"]:
        events.append({"type": "E", "name": "preserved_decision"})
    improved = False
    if finite(ranked_b["margin"]) and finite(ranked_g["margin"]) and ranked_g["margin"] > ranked_b["margin"]:
        improved = True
    if ranked_g["unique_rank_one"] and not ranked_b["unique_rank_one"]:
        improved = True
    if crosses(genuine_g, threshold) and not crosses(genuine_b, threshold):
        improved = True
    if improved:
        events.append({"type": "F", "name": "improved_evidence"})
    base["events"] = events
    base["strict_types"] = sorted(strict)
    return base
