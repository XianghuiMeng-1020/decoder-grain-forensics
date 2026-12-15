"""Deterministic alternative-seed registration for PRIV-12 R1A."""

from __future__ import annotations

import hashlib

REGISTRATION = "PRIV12-R1A-271201"
PAIRS = (("D01", "D02"), ("D04", "D06"), ("D07", "D08"))
REPLICATES = 4
POSITIONS = 16


def pair_of(device: str) -> tuple[str, str]:
    for pair in PAIRS:
        if device in pair:
            return pair
    raise KeyError(device)


def partner(device: str) -> str:
    first, second = pair_of(device)
    return second if device == first else first


def candidate(device: str, presentation: int, replicate: int, counter: int) -> tuple[int, str]:
    text = f"{REGISTRATION} | {device} | {presentation} | {replicate} | {counter}"
    value = int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:2], "big")
    return value, text


def register_seeds(original: dict[str, list[int]]) -> list[dict]:
    """Register four alternative seeds per picture.

    Processing order is device ID, presentation index, replicate index.
    The replicate bank is the set of alternative seeds already accepted for the
    same device pair and presentation position.
    """
    bank: dict[tuple[tuple[str, str], int], set[int]] = {}
    rows = []
    for device in sorted(original):
        for presentation in range(POSITIONS):
            for replicate in range(REPLICATES):
                accepted_set = bank.setdefault((pair_of(device), presentation), set())
                rejected = []
                counter = 0
                while True:
                    value, text = candidate(device, presentation, replicate, counter)
                    reasons = []
                    if value == 0:
                        reasons.append("zero")
                    if value == original[device][presentation]:
                        reasons.append("own_original")
                    if value == original[partner(device)][presentation]:
                        reasons.append("partner_original")
                    if value in accepted_set:
                        reasons.append("replicate_bank")
                    if not reasons:
                        accepted_set.add(value)
                        rows.append({
                            "device": device,
                            "pair": "".join(pair_of(device)),
                            "device_a": pair_of(device)[0],
                            "device_b": pair_of(device)[1],
                            "presentation_index": presentation,
                            "replicate_index": replicate,
                            "accepted_seed": value,
                            "accepted_counter": counter,
                            "accepted_preimage": text,
                            "rejected_count": len(rejected),
                            "rejected_counters": ";".join(str(item["counter"]) for item in rejected),
                            "rejected_seeds": ";".join(str(item["seed"]) for item in rejected),
                            "rejection_reasons": "|".join(",".join(item["reasons"]) for item in rejected),
                        })
                        break
                    rejected.append({"counter": counter, "seed": value, "reasons": reasons})
                    counter += 1
                    if counter > 65536:
                        raise RuntimeError(f"seed search exhausted for {device} {presentation} {replicate}")
    return rows
