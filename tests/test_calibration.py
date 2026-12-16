"""LUT construction, plateau grouping, persistence and calibration-table parsing."""

import numpy as np
import pandas as pd
import pytest

from magnetic_tweezer_tracking import (
    LookupTable,
    MatchSettings,
    ProfileSettings,
    lut_from_frames,
    prepare_lut_profiles,
    track_frame,
)
from magnetic_tweezer_tracking.calibration import group_plateaus_by_step
from magnetic_tweezer_tracking.io import TrackingWarning, read_calibration_table
from magnetic_tweezer_tracking.synthetic import render_bead


def scan(levels, per_level=3, jitter_um=0.0, seed=0):
    """In-memory calibration frames (float images) and their table heights."""
    rng = np.random.default_rng(seed)
    frames, z = [], []
    for level in levels:
        for _ in range(per_level):
            frames.append(render_bead(level, 49.6 + rng.uniform(-0.2, 0.2), 49.3))
            z.append(level + rng.normal(0.0, jitter_um) if jitter_um else level)
    return frames, np.arange(len(frames)), np.array(z)


def test_group_plateaus_rounds_to_the_nominal_step():
    z = np.array([1.0, 1.0003, 1.0098, 1.0101, 1.0102, 1.02])
    assert group_plateaus_by_step(z, 10) == [(0, 1), (2, 4), (5, 5)]
    assert group_plateaus_by_step(np.array([]), 10) == []
    with pytest.raises(ValueError):
        group_plateaus_by_step(z, 0)


def test_lut_from_frames_averages_profiles_per_plateau():
    levels = 1.0 + 0.01 * np.arange(7)
    frames, idx, z = scan(levels, per_level=3, jitter_um=0.0002)
    lut = lut_from_frames(enumerate(frames), idx, z, step_nm=10)
    assert lut.n_levels == 7
    assert lut.profiles.shape == (7, 298)
    np.testing.assert_allclose(lut.z_um, z.reshape(7, 3).mean(axis=1))
    assert [p.n_used for p in lut.plateaus] == [3] * 7
    assert lut.roi_shape == (100, 100) and lut.n_angles == 64
    assert lut.settings == ProfileSettings()


def test_lut_round_trip_recovers_calibration_heights():
    levels = 1.0 + 0.01 * np.arange(9)
    frames, idx, z = scan(levels, per_level=2)
    lut = lut_from_frames(enumerate(frames), idx, z, step_nm=10)
    match = MatchSettings()
    lut_profiles, lut_norm = prepare_lut_profiles(lut, match)
    for level in (1.02, 1.05, 1.06):
        frame = render_bead(level, 49.7, 49.4)
        _, _, z_hat, z_disc, _, flags = track_frame(frame, lut, lut_profiles, lut_norm, match)
        assert abs(z_hat - level) < 0.5e-3 and z_disc == pytest.approx(level)
        assert flags == 0


def test_descending_scan_is_sorted_and_repeats_warn():
    levels = np.r_[1.0 + 0.01 * np.arange(5)[::-1], 1.02]
    frames, idx, z = scan(levels, per_level=2)
    with pytest.warns(TrackingWarning, match="more than one run"):
        lut = lut_from_frames(enumerate(frames), idx, z, step_nm=10)
    assert np.all(np.diff(lut.z_um) >= 0)
    assert lut.n_levels == 6


def test_short_transit_plateaus_are_kept_by_default_and_can_be_dropped():
    levels = 1.0 + 0.01 * np.arange(5)
    frames, idx, z = scan(levels, per_level=3)
    # A single frame logged at a distinct height between two plateaus (piezo in transit).
    frames.insert(6, render_bead(1.034, 49.6, 49.3))
    z = np.insert(z, 6, 1.034)
    idx = np.arange(len(frames))
    with pytest.warns(TrackingWarning) as caught:
        kept = lut_from_frames(enumerate(frames), idx, z, step_nm=10)
    messages = " ".join(str(w.message) for w in caught)
    # The transit frame rounds to the 1.03 um level, which therefore also occurs twice.
    assert "single frame" in messages and "more than one run" in messages
    assert kept.n_levels == 6 and kept.min_plateau_frames == 1
    with pytest.warns(TrackingWarning, match="dropped"):
        dropped = lut_from_frames(enumerate(frames), idx, z, step_nm=10, min_plateau_frames=2)
    assert dropped.n_levels == 5 and dropped.min_plateau_frames == 2
    with pytest.raises(ValueError):
        lut_from_frames(enumerate(frames), idx, z, step_nm=10, min_plateau_frames=0)


def test_frames_without_a_bead_are_excluded_and_counted():
    levels = 1.0 + 0.01 * np.arange(4)
    frames, idx, z = scan(levels, per_level=3)
    frames[4] = np.full((100, 100), 120.0)
    with pytest.warns(TrackingWarning, match="could not be localised"):
        lut = lut_from_frames(enumerate(frames), idx, z, step_nm=10)
    assert lut.plateaus[1].n_lateral_failed == 1 and lut.plateaus[1].n_used == 2


def test_calibration_errors_are_explicit():
    levels = 1.0 + 0.01 * np.arange(4)
    frames, idx, z = scan(levels, per_level=2)
    with pytest.raises(ValueError, match="not in the video"):
        lut_from_frames(enumerate(frames), np.r_[idx, 20], np.r_[z, 1.04], step_nm=10)
    with pytest.raises(ValueError, match="at least 3"):
        lut_from_frames(enumerate(frames[:4]), idx[:4], z[:4], step_nm=10)
    with pytest.raises(ValueError, match="strictly increasing"):
        lut_from_frames(enumerate(frames), idx[::-1], z, step_nm=10)
    with pytest.raises(ValueError, match="square"):
        lut_from_frames(enumerate([f[:, :90] for f in frames]), idx, z, step_nm=10)


def test_lut_save_load_round_trip(tmp_path):
    levels = 1.0 + 0.01 * np.arange(5)
    frames, idx, z = scan(levels, per_level=2)
    lut = lut_from_frames(
        enumerate(frames),
        idx,
        z,
        step_nm=10,
        settings=ProfileSettings(dr_px=0.25, margin_px=4.0),
        source={"note": "synthetic"},
    )
    path = tmp_path / "lut with space.npz"
    lut.save(path)
    back = LookupTable.load(path)
    np.testing.assert_array_equal(back.z_um, lut.z_um)
    np.testing.assert_array_equal(back.profiles, lut.profiles)
    np.testing.assert_array_equal(back.radii_px, lut.radii_px)
    assert back.settings == lut.settings and back.plateaus == lut.plateaus
    assert back.roi_shape == lut.roi_shape and back.step_nm == 10 and back.source == lut.source
    data = path.read_bytes()
    (tmp_path / "bogus.npz").write_bytes(b"not a lut")
    (tmp_path / "truncated.npz").write_bytes(data[: len(data) // 2])
    (tmp_path / "empty.npz").write_bytes(b"")
    np.save(tmp_path / "array.npy", np.arange(3.0))
    for name in ("bogus.npz", "truncated.npz", "empty.npz", "array.npy"):
        with pytest.raises(ValueError, match="not a LUT file"):
            LookupTable.load(tmp_path / name)


def test_lut_save_requires_explicit_overwrite(tmp_path):
    z = np.array([1.0, 1.01, 1.02])
    r = np.linspace(0, 10, 20)
    lut = LookupTable(z, np.ones((3, 20)), r, 64, (100, 100), ProfileSettings())
    path = tmp_path / "lut.npz"
    lut.save(path)
    before = path.read_bytes()
    lut.profiles *= 2
    with pytest.raises(FileExistsError, match="already exists"):
        lut.save(path)
    assert path.read_bytes() == before
    lut.save(path, overwrite=True)
    np.testing.assert_array_equal(LookupTable.load(path).profiles, lut.profiles)


def test_lookup_table_validation():
    r = np.linspace(0, 10, 20)
    with pytest.raises(ValueError, match="at least 3"):
        LookupTable(np.array([1.0, 1.01]), np.ones((2, 20)), r, 64, (100, 100), ProfileSettings())
    with pytest.raises(ValueError, match="ascending"):
        LookupTable(
            np.array([1.0, 1.02, 1.01]), np.ones((3, 20)), r, 64, (100, 100), ProfileSettings()
        )
    lut = LookupTable(
        np.array([1.0, 1.01, 1.02]), np.ones((3, 20)), r, 64, (100, 100), ProfileSettings()
    )
    with pytest.raises(ValueError, match="does not match"):
        lut.check_frame_shape((90, 90))


def write_table(path, frames, z, frame_col="Frame number", z_col="Piezo z position (microns)"):
    df = pd.DataFrame({frame_col: frames, z_col: z})
    if path.suffix == ".csv":
        df.to_csv(path, index=False)
    else:
        df.to_excel(path, index=False)
    return path


@pytest.mark.parametrize("suffix", [".xlsx", ".csv"])
def test_read_calibration_table(tmp_path, suffix):
    path = write_table(tmp_path / f"table{suffix}", [3, 1, 2], [1.02, 1.0, 1.01])
    idx, z = read_calibration_table(path)
    np.testing.assert_array_equal(idx, [0, 1, 2])
    np.testing.assert_allclose(z, [1.0, 1.01, 1.02])
    idx0, _ = read_calibration_table(path, one_indexed=False)
    np.testing.assert_array_equal(idx0, [1, 2, 3])


def test_read_calibration_table_errors(tmp_path):
    with pytest.raises(ValueError, match="duplicated"):
        read_calibration_table(write_table(tmp_path / "dup.csv", [1, 2, 2], [1.0, 1.0, 1.01]))
    with pytest.raises(ValueError, match="zero-indexed"):
        read_calibration_table(write_table(tmp_path / "zero.csv", [0, 1, 2], [1.0, 1.0, 1.01]))
    with pytest.raises(ValueError, match="integers"):
        read_calibration_table(write_table(tmp_path / "frac.csv", [1, 2.5, 3], [1.0, 1.0, 1.01]))
    with pytest.raises(ValueError, match="not found"):
        read_calibration_table(write_table(tmp_path / "cols.csv", [1, 2], [1.0, 1.0], z_col="z"))
    with pytest.raises(ValueError, match="unsupported"):
        read_calibration_table(
            write_table(tmp_path / "t.csv", [1], [1.0]).rename(tmp_path / "t.txt")
        )
    with pytest.raises(FileNotFoundError):
        read_calibration_table(tmp_path / "missing.xlsx")
    text = tmp_path / "text saved as.xlsx"  # CSV text with an Excel suffix
    text.write_text("Frame number,Piezo z position (microns)\n1,1.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="could not be read as an Excel workbook"):
        read_calibration_table(text)
    with pytest.raises(ValueError, match="must differ"):
        read_calibration_table(
            write_table(tmp_path / "same.csv", [1, 2], [1.0, 1.01]), z_column="Frame number"
        )


def test_lut_from_synthetic_video(lut):
    """SYNTHETIC calibration scan: 41 levels 10 nm apart, 6 frames each."""
    assert lut.n_levels == 41
    assert lut.z_um[0] == pytest.approx(1.0, abs=1e-3)
    assert lut.z_um[-1] == pytest.approx(1.4, abs=1e-3)
    assert all(p.n_used == 6 and p.n_lateral_failed == 0 for p in lut.plateaus)
    assert set(lut.source) == {"lut_video", "table", "table_options"}
    assert len(lut.source["lut_video"]["sha256"]) == 64
