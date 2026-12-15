"""Observed scoring. The loader rejects every path that is not on the frozen allowlist."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .common import sha256_file


class ObservedStore:
    def __init__(self, allowlist: dict[str, str]):
        self.allowlist = {str(Path(path).resolve()): digest for path, digest in allowlist.items()}

    def load(self, path: Path) -> np.ndarray:
        resolved = str(Path(path).resolve())
        if resolved not in self.allowlist:
            raise PermissionError(f"path rejected by observed allowlist: {resolved}")
        digest = sha256_file(Path(resolved))
        if digest != self.allowlist[resolved]:
            raise PermissionError(f"allowlist hash mismatch: {resolved}")
        return np.load(resolved)


def run_jobs(jobs: list[dict], allowlist: dict[str, str], bundles: dict, canary: Path) -> dict:
    store = ObservedStore(allowlist)
    os_rejected = False
    try:
        Path(canary).read_bytes()
    except OSError:
        os_rejected = True
    loader_rejected = False
    try:
        store.load(Path(canary))
    except PermissionError:
        loader_rejected = True
    scores = []
    for job in jobs:
        bundle = bundles[(job["hypothesis"], job["support"])]
        scored = score_job(store, Path(job["path"]), bundle)
        scores.append({"token": job["token"], "hypothesis": job["hypothesis"], "support": job["support"], **scored})
    return {"os_private_read_rejected": os_rejected, "loader_private_path_rejected": loader_rejected, "scores": scores}


def score_job(store: ObservedStore, path: Path, bundle: dict) -> dict:
    from r6a2.inference import score_fingerprint

    array = store.load(path)
    scored = score_fingerprint(array, bundle)
    return {
        "status": scored["status"],
        "primary_score": scored["primary_score"],
        "wrong_scores": scored.get("wrong_scores"),
        "phase_scores": scored.get("phase_scores"),
        "max_control_score": scored.get("max_control_score"),
        "margin": scored.get("margin"),
        "tie": scored.get("tie"),
        "empirical_score": scored.get("empirical_score"),
        "empirical_status": "UNAVAILABLE",
    }
