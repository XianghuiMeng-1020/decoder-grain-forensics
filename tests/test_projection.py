"""Projection identity on a synthetic array. This is not a scientific sample."""

from __future__ import annotations

import numpy as np

from decoder_grain_forensics import configure
from decoder_grain_forensics.runtime import repository_root


def test_projection_matches_orthogonal_residual_score():
    configure(repository_root())
    from r6b2.projection import project_scores

    generator = np.random.default_rng(0)
    reference = generator.normal(size=(32, 24))
    residual = generator.normal(size=(32, 24))
    template = generator.normal(size=(32, 24))
    result = project_scores(reference, residual, template)
    assert result["status"] == "DEFINED"
    assert result["identity_abs"] < 1e-8
    assert result["projected_ncc"] != result["observed_ncc"]
