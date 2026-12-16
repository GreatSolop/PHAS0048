"""Lateral localisation (centre of mass + 1D cross-correlation) on synthetic images."""

import math

import numpy as np
import pytest

from magnetic_tweezer_tracking.lateral import (
    compute_center_of_mass,
    extract_xy_strips,
    preprocess_frame,
    refine_coordinate_1d,
    strip_to_profile,
    track_bead_1dcc,
    track_bead_com,
)
from magnetic_tweezer_tracking.synthetic import render_bead


@pytest.mark.parametrize("x0, y0", [(50.0, 50.0), (49.0, 51.0), (47.0, 52.0)])
def test_integer_centres_are_recovered(x0, y0):
    img = render_bead(1.2, x0, y0)  # noise-free, not quantised
    x, y = track_bead_1dcc(img)
    assert x == pytest.approx(x0, abs=0.02)
    assert y == pytest.approx(y0, abs=0.02)


@pytest.mark.parametrize("x0, y0", [(49.6, 49.3), (50.25, 48.8), (48.4, 51.7), (51.13, 50.91)])
def test_subpixel_centres_are_recovered(x0, y0, bead_image):
    x, y = track_bead_1dcc(bead_image(1.2, x0, y0, noise=2.0, seed=3))
    assert abs(x - x0) < 0.15
    assert abs(y - y0) < 0.15


def test_axes_follow_numpy_indexing():
    """x is the column index and y the row index (pixel (0, 0) centred at 0, 0)."""
    img = render_bead(1.2, 44.0, 56.0)
    x, y = track_bead_1dcc(img)
    assert x == pytest.approx(44.0, abs=0.05)
    assert y == pytest.approx(56.0, abs=0.05)
    xc, yc = track_bead_com(img)
    assert abs(xc - 44.0) < 2 and abs(yc - 56.0) < 2


def test_symmetric_profile_centre_formula():
    """For a symmetric profile the centre is 0.5 * (N - 1) + lag / 2."""
    n = 41
    i = np.arange(n, dtype=float)
    for c in (20.0, 20.3, 19.6):
        prof = np.exp(-0.5 * ((i - c) / 3.0) ** 2)
        prof -= np.median(prof)
        assert refine_coordinate_1d(prof) == pytest.approx(c, abs=0.03)


def test_constant_image_reports_failure():
    x, y = track_bead_1dcc(np.full((100, 100), 120, dtype=np.uint8))
    assert math.isnan(x) and math.isnan(y)


def test_centre_of_mass_with_no_mass_is_nan():
    assert all(math.isnan(v) for v in compute_center_of_mass(np.zeros((10, 10))))


@pytest.mark.parametrize("profile", [np.zeros(31), np.full(31, np.nan)])
def test_refine_reports_degenerate_profiles(profile):
    """Flat (zero correlation) or non-finite profiles give NaN, not a guess."""
    assert math.isnan(refine_coordinate_1d(profile))


def test_refine_rejects_a_peak_extrapolated_beyond_the_fit():
    """A fitted vertex outside the seven fitted lags is not a measurement.

    This short-period profile (period 3.8 px) makes the parabola through the
    seven correlation points peak 3.8 lags from the maximum, outside the fit;
    the reference implementation returned a centre of 5.61 for it.
    """
    p = np.array([10, 0, -10, 2, 10, -3, -9, 5, 8, -6, -7, 7, 6, -8, -5], dtype=float)
    corr = np.correlate(p, p[::-1], mode="full")
    k = int(np.argmax(corr))
    a, b, _ = np.polyfit(np.arange(-3, 4), corr[k - 3 : k + 4], 2)
    assert a < 0 and abs(b / (2 * a)) > 3
    assert math.isnan(refine_coordinate_1d(p))


def test_refine_rejects_too_short_profiles():
    with pytest.raises(ValueError):
        refine_coordinate_1d(np.array([5.0]))


def test_invalid_images_raise():
    with pytest.raises(ValueError):
        track_bead_1dcc(np.zeros((2, 2)))
    with pytest.raises(ValueError):
        track_bead_1dcc(np.zeros((10, 10, 3)))


def test_strips_reject_non_finite_estimate():
    with pytest.raises(ValueError):
        extract_xy_strips(np.zeros((20, 20)), math.nan, 5.0)


@pytest.mark.parametrize(
    "x_est, y_est", [(10.0, -4.0), (10.0, -10.0), (-10.0, 10.0), (10.0, 23.0), (30.0, 10.0)]
)
def test_strips_reject_estimates_outside_the_image(x_est, y_est):
    """No strip row or column inside the image: an error, never a wrapped slice."""
    with pytest.raises(ValueError, match="outside the image"):
        extract_xy_strips(np.arange(400.0).reshape(20, 20), x_est, y_est)


def test_strips_are_clipped_at_the_edge():
    img = np.arange(400.0).reshape(20, 20)
    x_strip, y_strip = extract_xy_strips(img, 22.0, -3.0)  # strips overlap one row / column
    assert x_strip.shape == (1, 20) and y_strip.shape == (20, 1)
    px = strip_to_profile(x_strip, axis="x")
    py = strip_to_profile(y_strip, axis="y")
    assert np.allclose(px + np.median(img[0]), img[0])
    assert np.allclose(py + np.median(img[:, 19]), img[:, 19])


def test_strip_to_profile_averages_across_the_strip_and_removes_the_median():
    strip = np.array([[1.0, 2.0, 9.0], [3.0, 4.0, 11.0]])
    np.testing.assert_array_equal(strip_to_profile(strip, axis="x"), [-1.0, 0.0, 7.0])
    np.testing.assert_array_equal(strip_to_profile(strip, axis="y"), [-1.0, 1.0])
    with pytest.raises(ValueError, match="axis must be 'x' or 'y'"):
        strip_to_profile(strip, axis="z")


def test_preprocessing_threshold():
    """|I - mean| below mean / 3.2 is set to zero; dark and bright pixels count alike."""
    img = np.full((9, 9), 100.0)
    img[4, 4] = 135.0  # deviation just above the threshold: kept
    img[1, 7] = 128.0  # just below: set to zero
    img[6, 2] = 40.0  # dark pixel: kept, with weight |I - mean|
    mean = img.mean()
    assert 128.0 - mean < mean / 3.2 < 135.0 - mean
    expected = np.zeros_like(img)
    expected[4, 4] = 135.0 - mean
    expected[6, 2] = mean - 40.0
    np.testing.assert_allclose(
        preprocess_frame(img, decimation_factor=1), expected, rtol=0, atol=1e-12
    )
