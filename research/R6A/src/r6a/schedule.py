"""Historical SVT-AV1 seed schedule. The sequence is not fitted to target metadata."""

from __future__ import annotations

import importlib.util

from .common import ROOT
from .protocol import PRIMARY_SCHEDULE_OFFSET, SEED_COUNT_FOR_BLOCKS, SESSION_FRAMES, WRONG_SCHEDULE_OFFSETS

R1B_COMMON = ROOT / "research" / "R1B" / "src" / "common.py"


class ScheduleDefect(RuntimeError):
    """The registered blocks are not disjoint. Stop for PI review."""


def load_historical_recurrence():
    spec = importlib.util.spec_from_file_location("priv12_r1b_common_frozen", R1B_COMMON)
    if spec is None or spec.loader is None:
        raise ScheduleDefect(f"cannot load historical recurrence from {R1B_COMMON}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def schedule_blocks(recurrence) -> list[dict]:
    values = [int(seed) for seed in recurrence(SEED_COUNT_FOR_BLOCKS)]
    if len(values) != SEED_COUNT_FOR_BLOCKS:
        raise ScheduleDefect(f"recurrence returned {len(values)} states")
    offsets = (PRIMARY_SCHEDULE_OFFSET,) + tuple(WRONG_SCHEDULE_OFFSETS)
    if len(offsets) != 16:
        raise ScheduleDefect(f"expected 16 schedule blocks, found {len(offsets)}")
    blocks = []
    for offset in offsets:
        block = values[offset : offset + SESSION_FRAMES]
        if len(block) != SESSION_FRAMES:
            raise ScheduleDefect(f"offset {offset} does not contain {SESSION_FRAMES} states")
        if len(set(block)) != SESSION_FRAMES:
            raise ScheduleDefect(f"offset {offset} repeats a seed inside the block: {block}")
        blocks.append(
            {
                "offset": int(offset),
                "role": "primary" if offset == PRIMARY_SCHEDULE_OFFSET else "wrong",
                "template_id": "primary" if offset == PRIMARY_SCHEDULE_OFFSET else f"wrong_{offset:04d}",
                "seeds": block,
            }
        )
    for index, left in enumerate(blocks):
        for right in blocks[index + 1 :]:
            shared = sorted(set(left["seeds"]).intersection(right["seeds"]))
            if shared:
                raise ScheduleDefect(
                    f"schedule blocks at offsets {left['offset']} and {right['offset']} share seeds {shared}"
                )
    return blocks


def linear_prefix(count: int, start: int, step: int) -> list[int]:
    return [(start + step * index) & 0xFFFF for index in range(count)]
