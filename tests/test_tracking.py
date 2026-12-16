"""End-to-end tracking on SYNTHETIC data and per-frame failure handling.

The accuracy thresholds below only check that known synthetic inputs are
recovered; they are not estimates of experimental precision.
"""

import csv
import math

import numpy as np
import pytest

from magnetic_tweezer_tracking import MatchSettings, TrackingWarning, track_frames, track_video
from magnetic_tweezer_tracking.tracking import (
    FLAG_NAMES,
    LATERAL_FAILED,
    LUT_EDGE,
    OUTSIDE_ROI,
    PROFILE_INVALID,
    REFINE_CLAMPED,
    REFINE_FALLBACK,
    describe_flags,
)


@pytest.fixture(scope="module")
def default_result(synthetic_dir, lut):
    return track_video(synthetic_dir / "tracking.avi", lut)


def test_synthetic_end_to_end_default(default_result, truth):
    res = default_result
    assert res.n_frames == 250 and res.frames_reported == 250
    np.testing.assert_array_equal(res.frame, np.arange(250))
    err_nm = (res.z_um - truth["z_true_um"]) * 1000
    assert np.sqrt(np.mean(err_nm**2)) < 1.0
    assert abs(np.mean(err_nm)) < 0.3
    xy_err = np.hypot(res.x_px - truth["x_true_px"], res.y_px - truth["y_true_px"])
    assert np.sqrt(np.mean(xy_err**2)) < 0.15
    assert not res.flags.any()
    assert res.match == MatchSettings()


def test_timing_is_reported_by_stage(default_result):
    t = default_result.timing_s
    assert set(t) == {"decode", "compute", "total"}
    assert all(v >= 0 for v in t.values()) and t["total"] >= t["compute"]


@pytest.mark.parametrize("mode", ["l1", "l2", "cosine", "chi2_sym", "chi2_pearson"])
def test_synthetic_end_to_end_other_modes(synthetic_dir, lut, truth, mode):
    res = track_video(synthetic_dir / "tracking.avi", lut, MatchSettings(mode=mode))
    err_nm = (res.z_um - truth["z_true_um"]) * 1000
    assert np.sqrt(np.mean(err_nm**2)) < 1.5


def test_standard_csv_columns(default_result, tmp_path):
    path = default_result.to_csv(tmp_path / "trace.csv")
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "frame,x_px,y_px,z_um"
    first = lines[1].split(",")
    assert first[0] == "0" and all(len(v.split(".")[1]) == 6 for v in first[1:])
    assert len(lines) == 251
    with pytest.raises(FileExistsError):
        default_result.to_csv(path)


def test_optional_csv_columns(default_result, tmp_path):
    path = default_result.to_csv(tmp_path / "x.csv", fps=40.0, pixel_size_nm=142.0, extended=True)
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert list(rows[0]) == [
        "frame",
        "x_px",
        "y_px",
        "z_um",
        "time_s",
        "x_nm",
        "y_nm",
        "z_discrete_um",
        "lut_index",
        "flags",
    ]
    assert float(rows[40]["time_s"]) == pytest.approx(1.0)
    assert float(rows[3]["x_nm"]) == pytest.approx(float(rows[3]["x_px"]) * 142.0, abs=1e-3)
    with pytest.raises(ValueError):
        default_result.table(fps=0)


def test_failed_frames_keep_their_rows(lut, bead_image):
    good = bead_image(1.2)
    blank = np.full((100, 100), 120, dtype=np.uint8)
    res = track_frames([good, blank, good], lut)
    assert res.n_frames == 3 and res.n_valid == 2
    assert math.isnan(res.z_um[1]) and math.isnan(res.x_px[1])
    assert describe_flags(res.flags[1]) == ["lateral_failed"]
    assert res.lut_index[1] == -1


def test_heights_beyond_the_lut_are_flagged_not_extrapolated(lut, bead_image):
    res = track_frames([bead_image(1.47), bead_image(0.95)], lut)
    assert all("lut_edge" in describe_flags(f) for f in res.flags)
    assert np.all((res.z_um >= lut.z_um[0]) & (res.z_um <= lut.z_um[-1]))


def test_off_centre_bead_is_flagged(lut, bead_image):
    res = track_frames([bead_image(1.2, 42.0, 49.3)], lut)  # circles reach x < 0
    assert "outside_roi" in describe_flags(res.flags[0])
    assert np.isfinite(res.z_um[0])


def test_a_truncated_video_gives_one_row_per_decoded_frame(synthetic_dir, lut, tmp_path):
    """An interrupted recording: rows stop at the last decodable frame, with a warning."""
    data = (synthetic_dir / "tracking.avi").read_bytes()
    short = tmp_path / "truncated.avi"
    short.write_bytes(data[: int(0.6 * len(data))])
    with pytest.warns(TrackingWarning, match="were decoded"):
        res = track_video(short, lut)
    assert res.frames_reported == 250 and 0 < res.n_frames < 250
    np.testing.assert_array_equal(res.frame, np.arange(res.n_frames))


def test_frame_shape_must_match_lut(lut):
    with pytest.raises(ValueError, match="does not match"):
        track_frames([np.zeros((80, 80), dtype=np.uint8)], lut)
    with pytest.raises(ValueError, match="no frames"):
        track_frames([], lut)


def test_flag_bits_are_distinct_powers_of_two():
    bits = [LATERAL_FAILED, PROFILE_INVALID, OUTSIDE_ROI, LUT_EDGE, REFINE_FALLBACK, REFINE_CLAMPED]
    assert all(b > 0 and b & (b - 1) == 0 for b in bits)
    assert len(set(bits)) == len(bits)
    assert sorted(FLAG_NAMES) == sorted(bits)
    assert len(set(FLAG_NAMES.values())) == len(bits)
