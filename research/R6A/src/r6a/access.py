"""Input-level separation between identity, inference, and private evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .cohort import allowed_identity_paths, allowed_observed_paths, allowed_private_fingerprint_paths, allowed_private_metadata_paths
from .protocol import FORBIDDEN_PATH_TOKENS


class SeparationError(PermissionError):
    pass


class SeparationGate:
    def __init__(self):
        self.phase = "identity"
        self.events: list[dict] = []

    def _check_forbidden(self, path: Path) -> None:
        text = str(path)
        for token in FORBIDDEN_PATH_TOKENS:
            if token in text:
                raise SeparationError(f"forbidden cohort path: {path}")

    def load_fingerprint(self, path: Path, purpose: str) -> np.ndarray:
        path = Path(path)
        self._check_forbidden(path)
        resolved = str(path)
        if purpose == "identity":
            if self.phase != "identity" or resolved not in allowed_identity_paths():
                raise SeparationError(f"identity load refused for {path.name} in phase {self.phase}")
        elif purpose == "observed":
            if self.phase != "inference" or resolved not in allowed_observed_paths():
                raise SeparationError(f"observed load refused for {path.name} in phase {self.phase}")
        elif purpose == "private":
            if self.phase != "private" or resolved not in allowed_private_fingerprint_paths():
                raise SeparationError(f"private fingerprint load refused for {path.name} in phase {self.phase}")
        else:
            raise SeparationError(purpose)
        self.events.append({"phase": self.phase, "purpose": purpose, "path": resolved})
        return np.load(path)

    def load_metadata(self, path: Path) -> dict:
        path = Path(path)
        self._check_forbidden(path)
        resolved = str(path)
        if self.phase != "private" or resolved not in allowed_private_metadata_paths():
            raise SeparationError(f"metadata load refused for {path.name} in phase {self.phase}")
        self.events.append({"phase": self.phase, "purpose": "metadata", "path": resolved})
        return json.loads(path.read_text(encoding="utf-8"))
