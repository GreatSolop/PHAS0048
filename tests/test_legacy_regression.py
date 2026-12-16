"""Frame-by-frame regression against the archived reference implementation.

``legacy_code/solution/tracking_ref`` (the last version before this package) is
run unchanged through its own command line on the SYNTHETIC data set and its
CSV output is compared with this package's output for the same settings.

Expected differences
--------------------
* Lateral positions: identical algorithm; differences only from float32
  arithmetic and six-decimal rounding (< 1e-5 px).
* Heights: the reference samples profiles with ``cv2.remap`` on float32 images.
  With OpenCV >= 5 that is exact bilinear interpolation, as here, and heights
  agree to the CSV rounding (cosine matching to ~0.05 nm, because its scores lie
  within ~1e-5 of 1 and the reference evaluates them in float32). OpenCV 4.x
  rounds sample coordinates to 1/32 pixel, which changes heights by up to a few
  tenths of a nanometre on this data; only raw-profile modes are compared then,
  with a correspondingly looser bound.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from magnetic_tweezer_tracking import MatchSettings, ProfileSettings, build_lut, track_video

pytestmark = pytest.mark.legacy

LEGACY_DIR = Path(__file__).resolve().parents[1] / "legacy_code" / "solution"

CONFIGS = {
    "ncc_raw": [],
    "l1_raw": ["--match-mode", "l1"],
    "l2_raw": ["--match-mode", "l2"],
    "cosine_raw": ["--match-mode", "cosine"],
    "chi2sym_raw": ["--match-mode", "chi2_sym"],
    "chi2pearson_raw": ["--match-mode", "chi2_pearson"],
    "ncc_d1": ["--feature", "d1"],
    "ncc_d2": ["--feature", "d2"],
    "l2_raw_median": ["--match-mode", "l2", "--offset-mode", "median"],
    "ncc_raw_dr025": ["--dr", "0.25"],
}


def read_trace(path):
    data = np.genfromtxt(path, delimiter=",", names=True)
    assert data.dtype.names == ("frame", "x_px", "y_px", "z_um")
    return data


def match_from_args(args):
    opts = dict(zip(args[::2], args[1::2], strict=True))
    settings = MatchSettings(
        mode=opts.get("--match-mode", "ncc"),
        feature=opts.get("--feature", "raw"),
        offset=opts.get("--offset-mode", "none"),
    )
    return settings, float(opts.get("--dr", 0.15))


@pytest.fixture(scope="module")
def legacy_cli():
    if not (LEGACY_DIR / "tracking_ref" / "cli.py").is_file():
        pytest.skip("legacy_code/solution/tracking_ref not found")
    sys.path.insert(0, str(LEGACY_DIR))
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True  # keep the archive free of __pycache__ folders
    try:
        from tracking_ref import cli
    finally:
        sys.dont_write_bytecode = previous
        sys.path.remove(str(LEGACY_DIR))
    return cli


@pytest.fixture(scope="module")
def new_luts(synthetic_dir):
    cache = {}

    def get(dr):
        if dr not in cache:
            cache[dr] = build_lut(
                synthetic_dir / "lut_scan.avi",
                synthetic_dir / "lut_table.xlsx",
                step_nm=10,
                settings=ProfileSettings(dr_px=dr),
            )
        return cache[dr]

    return get


@pytest.mark.parametrize("name", list(CONFIGS))
def test_matches_reference_implementation(
    name, legacy_cli, new_luts, synthetic_dir, tmp_path, capsys
):
    import cv2

    args = CONFIGS[name]
    settings, dr = match_from_args(args)
    opencv5 = int(cv2.__version__.split(".")[0]) >= 5
    if not opencv5 and settings.feature != "raw":
        pytest.skip("OpenCV 4.x quantises the reference implementation's sampling")

    ref_csv = tmp_path / "reference.csv"
    legacy_cli.main(
        [
            "--track-video",
            str(synthetic_dir / "tracking.avi"),
            "--lut-video",
            str(synthetic_dir / "lut_scan.avi"),
            "--lut-table",
            str(synthetic_dir / "lut_table.xlsx"),
            "--lut-step-nm",
            "10",
            "--output",
            str(ref_csv),
            *args,
        ]
    )
    capsys.readouterr()
    new_csv = track_video(synthetic_dir / "tracking.avi", new_luts(dr), settings).to_csv(
        tmp_path / "new.csv"
    )

    ref, new = read_trace(ref_csv), read_trace(new_csv)
    np.testing.assert_array_equal(new["frame"], ref["frame"])
    for col in ("x_px", "y_px", "z_um"):
        np.testing.assert_array_equal(np.isnan(new[col]), np.isnan(ref[col]))
    assert np.nanmax(np.abs(new["x_px"] - ref["x_px"])) < 1e-5
    assert np.nanmax(np.abs(new["y_px"] - ref["y_px"])) < 1e-5

    dz_nm = np.abs(new["z_um"] - ref["z_um"]) * 1000.0
    if opencv5:
        limit = 0.05 if settings.mode == "cosine" else 0.005
        assert np.nanmax(dz_nm) < limit
    else:
        assert np.sqrt(np.nanmean(dz_nm**2)) < 0.25
        assert np.nanmax(dz_nm) < 2.5
