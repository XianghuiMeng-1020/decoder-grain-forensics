"""Locate the repository and expose the preserved implementations."""

from __future__ import annotations

import os
import sys
from pathlib import Path

_STAGE_SOURCES = (
    "R1A",
    "R2A",
    "R1B",
    "R2B",
    "R2BR",
    "R3A",
    "R4A",
    "R4AR",
    "R4B",
    "R5",
    "R6A",
    "R6A2",
    "R6A2_INTERFACE_CORRECTION",
    "R6B0",
    "R6B0R2",
    "R6B0R3",
    "R6B1",
    "R6B2",
    "R6CD",
    "R6CD_R",
    "R6E",
    "R7",
    "R7C",
    "R8A",
    "R8B",
)


def repository_root() -> Path:
    return Path(__file__).resolve().parents[2]


def configure(root: Path | None = None, output: Path | None = None) -> Path:
    """Put preserved packages on sys.path and record the workspace root.

    Mathematical modules keep their historical import names. ``output``
    redirects new media and score files away from the reference tree.
    """
    resolved = Path(root or os.environ.get("DGF_ROOT") or repository_root()).resolve()
    os.environ["DGF_ROOT"] = str(resolved)
    os.environ["PRIV12_WORKSPACE"] = str(resolved)
    if output is not None:
        os.environ["DGF_OUTPUT"] = str(Path(output).resolve())
    entries = [resolved / "research" / name / "src" for name in _STAGE_SOURCES]
    prnu = resolved / "research" / "R2A" / "third_party" / "prnu-python"
    if prnu.is_dir():
        entries.append(prnu)
    for path in reversed(entries):
        if not path.is_dir():
            continue
        text = str(path)
        if text in sys.path:
            sys.path.remove(text)
        sys.path.insert(0, text)
    return resolved
