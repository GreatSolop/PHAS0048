"""Fixed-bead metric conventions (one offset, settled plateaus, pooled scatter, RMS bias)."""

import math

import numpy as np
import pytest

from magnetic_tweezer_tracking.metrics import (
    PlateauStats,
    align_offset,
    evaluate_fixed_bead,
    piezo_on_frames,
    plateau_bounds,
    plateau_statistics,
    pooled_scatter,
    read_piezo_log,
    rms_bias,
    total_resolution,
)


def stats(n, sigma, bias):
    return PlateauStats(
        index=0,
        start=0,
        end=n - 1,
        n_frames=n,
        reference_mean_um=1.0,
        tracked_mean_um=1.0 + bias,
        residual_std_um=sigma,
    )


def test_single_offset_is_the_median_difference():
    t = np.array([1.0, 2.0, 3.0, np.nan, 10.0])
    r = np.array([0.5, 1.0, 1.0, 1.0, np.nan])
    assert align_offset(t, r) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        align_offset(np.array([np.nan]), np.array([1.0]))


def test_automatic_plateau_segmentation():
    z = np.r_[np.zeros(30), np.full(30, 0.005), np.zeros(30)]
    assert plateau_bounds(z, threshold_um=0.00375) == [0, 30, 60, 90]
    # A step spread over consecutive samples: the next plateau begins right after the first
    # large difference (the rest of the ramp is removed by the guard).
    ramp = np.r_[np.zeros(30), [0.002, 0.004], np.full(30, 0.005)]
    assert plateau_bounds(ramp, threshold_um=0.0015) == [0, 30, 62]
    assert plateau_bounds(np.zeros(10), threshold_um=0.001) == [0, 10]
    with pytest.raises(ValueError):
        plateau_bounds(z)


def test_manual_plateau_starts():
    z = np.zeros(90)
    assert plateau_bounds(z, starts=[60, 30, 30, 200]) == [0, 30, 60, 90]


def test_guard_and_minimum_length():
    rng = np.random.default_rng(0)
    ref = np.r_[np.zeros(30), np.full(60, 0.01)]
    trk = ref + rng.normal(0, 1e-3, ref.size)
    kept = plateau_statistics(ref, trk, [0, 30, 90], guard=10, min_len=20)
    assert [p.index for p in kept] == [1]
    assert (kept[0].start, kept[0].end, kept[0].n_frames) == (40, 79, 40)
    kept = plateau_statistics(ref, trk, [0, 30, 90], guard=10, min_len=5)
    assert [p.n_frames for p in kept] == [10, 40]
    assert kept[1].residual_std_um == pytest.approx(np.std(trk[40:80] - ref[40:80], ddof=1))


def test_pooled_scatter_is_dof_weighted():
    p = [stats(11, 1.0, 0.0), stats(21, 2.0, 0.0)]
    assert pooled_scatter(p) == pytest.approx(math.sqrt((10 * 1 + 20 * 4) / 30))


def test_evaluation_uses_sample_variance_for_unequal_plateaus():
    piezo = np.r_[np.zeros(4), np.full(8, 0.01)]
    tracked = piezo + 0.001 * np.array([-1, 1] * 2 + [-3, 3] * 4)
    m = evaluate_fixed_bead(tracked, piezo, plateau_starts=[0, 4], guard=0, min_len=1)
    assert [p.n_frames for p in m.plateaus] == [4, 8]
    assert m.scatter_um == pytest.approx(0.001 * math.sqrt((4 + 8 * 9) / 10))
    assert m.bias_rms_um == pytest.approx(0.0, abs=1e-15)


def test_rms_bias_is_frame_weighted_and_total_is_quadrature():
    p = [stats(10, 0.5, 1.0), stats(30, 0.5, -2.0)]
    assert rms_bias(p) == pytest.approx(math.sqrt((10 * 1 + 30 * 4) / 40))
    assert total_resolution(p) == pytest.approx(math.hypot(0.5, math.sqrt(130 / 40)))


def test_evaluate_fixed_bead_recovers_known_noise_and_bias():
    rng = np.random.default_rng(1)
    levels = [0.0, 0.005, 0.0, 0.005, 0.0, 0.010, 0.020]
    piezo = np.repeat(levels, 60)
    bias = np.repeat([0, 0, 0, 0, 0, 0.002, -0.002], 60)
    tracked = piezo + 0.3 + bias + rng.normal(0, 0.001, piezo.size)
    tracked[100] = np.nan
    m = evaluate_fixed_bead(tracked, piezo, min_step_nm=5)
    assert len(m.plateaus) == 7
    assert m.offset_um == pytest.approx(0.3, abs=5e-4)
    assert m.scatter_um == pytest.approx(0.001, rel=0.15)
    expected_bias = math.sqrt((2 * 40 * 0.002**2) / (7 * 40 - 1))
    assert m.bias_rms_um == pytest.approx(expected_bias, abs=3e-4)
    assert m.total_um == pytest.approx(math.hypot(m.scatter_um, m.bias_rms_um))
    s = m.summary_nm()
    assert s["n_plateaus"] == 7 and s["total_nm"] == pytest.approx(1000 * m.total_um)
    manual = evaluate_fixed_bead(tracked, piezo, plateau_starts=list(range(0, 420, 60)))
    assert len(manual.plateaus) == 7
    with pytest.raises(ValueError):
        evaluate_fixed_bead(tracked, piezo)


def test_piezo_interpolation_is_nan_outside_the_log():
    z = piezo_on_frames(np.array([2.0, 4.0]), np.array([1.0, 2.0]), 6)
    np.testing.assert_allclose(z[2:5], [1.0, 1.5, 2.0])
    assert np.isnan(z[[0, 1, 5]]).all()


def test_blank_piezo_heights_are_not_bridged_by_interpolation(tmp_path):
    """A blank log height gives no reference, so the step across it is still found.

    Interpolating across the blank would split a 5 nm step into two 2.5 nm
    increments, below the 3.75 nm threshold, and merge two plateaus.
    """
    levels = [1.150, 1.155] * 3
    z = np.repeat(levels, 50)
    rows = [f"{i + 1},{'' if i == 50 else v}" for i, v in enumerate(z)]
    log = tmp_path / "piezo.csv"
    log.write_text("Frame,Height\n" + "\n".join(rows) + "\n", encoding="utf-8")
    frames, z_log = read_piezo_log(log)
    assert frames[0] == 0 and np.isnan(z_log[50])
    piezo = piezo_on_frames(frames, z_log, z.size)
    assert np.isnan(piezo[50]) and np.isfinite(np.delete(piezo, 50)).all()
    tracked = z + 0.2 + np.random.default_rng(1).normal(0.0, 0.001, z.size)
    assert len(evaluate_fixed_bead(tracked, piezo, min_step_nm=5).plateaus) == len(levels)


def test_piezo_log_alignment_with_a_blank_first_height(tmp_path):
    log = tmp_path / "piezo.csv"
    log.write_text("Frame,Height\n1,\n2,1.0\n3,1.1\n,2.0\n", encoding="utf-8")
    frames, z = read_piezo_log(log)
    np.testing.assert_array_equal(frames, [0.0, 1.0, 2.0])  # log frame 2 -> video frame 1
    assert np.isnan(z[0]) and z[1] == 1.0 and z[2] == 1.1
    log.write_text("Frame,Height\n1,\n2,1.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="at least two rows"):
        read_piezo_log(log)


def test_synthetic_trace_against_its_piezo_log(synthetic_dir, lut):
    """SYNTHETIC: the metrics pipeline on the synthetic tracking video."""
    from magnetic_tweezer_tracking import track_video

    frames, z = read_piezo_log(synthetic_dir / "piezo_tracking.xlsx")
    assert frames[0] == 0 and frames.size == 250
    res = track_video(synthetic_dir / "tracking.avi", lut)
    m = evaluate_fixed_bead(
        res.z_um, piezo_on_frames(frames, z, res.n_frames), min_step_nm=5, guard=3, min_len=10
    )
    assert len(m.plateaus) == 10
    assert m.total_um * 1000 < 1.0
