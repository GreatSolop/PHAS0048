"""Shared fixtures.

All image data used by the tests is SYNTHETIC (see
``magnetic_tweezer_tracking.synthetic``): it checks that the software is
self-consistent and recovers known inputs, not experimental precision.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from magnetic_tweezer_tracking import build_lut
from magnetic_tweezer_tracking.synthetic import make_fixtures, quantise, render_bead


@pytest.fixture(scope="session")
def synthetic_dir(tmp_path_factory) -> Path:
    """Synthetic calibration + tracking data set (written once per session)."""
    return make_fixtures(tmp_path_factory.mktemp("synthetic data"))


@pytest.fixture(scope="session")
def truth(synthetic_dir) -> dict[str, np.ndarray]:
    with open(synthetic_dir / "truth.csv", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return {key: np.array([float(r[key]) for r in rows]) for key in rows[0]}


@pytest.fixture(scope="session")
def lut(synthetic_dir):
    """LUT built from the synthetic calibration scan with default settings."""
    return build_lut(synthetic_dir / "lut_scan.avi", synthetic_dir / "lut_table.xlsx", step_nm=10)


@pytest.fixture
def bead_image():
    """Factory for single synthetic 8-bit bead images."""

    def make(z_um=1.2, x0=49.6, y0=49.3, *, noise=0.0, seed=0, shape=(100, 100)):
        rng = np.random.default_rng(seed)
        return quantise(render_bead(z_um, x0, y0, shape=shape), rng, noise)

    return make
