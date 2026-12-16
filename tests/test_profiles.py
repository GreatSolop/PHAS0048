"""Radial grid, interpolation, radial profiles and feature transforms."""

import numpy as np
import pytest

from magnetic_tweezer_tracking.profiles import (
    ProfileSettings,
    bilinear_sample,
    check_circle_geometry,
    make_circle_maps,
    radial_grid,
    radial_profile,
    radial_profile_bilinear,
    subtract_profile_offset,
    transform_profile,
)


def legacy_uniform_grid(r_max, dr):
    """The reference implementation's r_gen('u', ...) in float64."""
    r = np.arange(0.0, r_max + dr, dr)
    r = r[r <= r_max]
    if r.size == 0 or not np.isclose(r[-1], r_max):
        r = np.append(r, r_max)
    return np.unique(r)


@pytest.mark.parametrize(
    "r_max, dr", [(44.5, 0.15), (44.5, 0.25), (10.0, 0.25), (1.0, 0.3), (44.5, 1.0), (3.0, 5.0)]
)
def test_radial_grid_matches_reference_definition(r_max, dr):
    r = radial_grid(r_max, dr)
    np.testing.assert_array_equal(r, legacy_uniform_grid(r_max, dr))
    assert r[0] == 0.0 and r[-1] == pytest.approx(r_max)
    assert np.all(np.diff(r) > 0)


def test_default_settings_for_a_100_px_roi():
    s = ProfileSettings()
    assert (s.dr_px, s.n_angles, s.margin_px, s.r_max_px) == (0.15, 64, 5.0, None)
    r = s.radii((100, 100))
    assert r.size == 298 and r[-1] == pytest.approx(44.5)


def test_profile_settings_validation():
    with pytest.raises(ValueError, match="square"):
        ProfileSettings().radii((100, 90))
    with pytest.raises(ValueError, match="exceeds"):
        ProfileSettings(r_max_px=46.0).radii((100, 100))
    with pytest.raises(ValueError):
        ProfileSettings(dr_px=0.0)
    with pytest.raises(ValueError):
        ProfileSettings(n_angles=0)
    with pytest.raises(ValueError, match="too small"):
        ProfileSettings(margin_px=60.0).radii((100, 100))
    truncated = ProfileSettings(r_max_px=20.0).radii((100, 100))
    assert truncated[-1] == pytest.approx(20.0)


def test_bilinear_is_exact_for_bilinear_functions():
    rng = np.random.default_rng(1)
    yy, xx = np.mgrid[0:40, 0:50].astype(float)
    img = 3.0 + 0.5 * xx - 0.25 * yy + 0.01 * xx * yy
    x = rng.uniform(0, 49, 1000)
    y = rng.uniform(0, 39, 1000)
    expected = 3.0 + 0.5 * x - 0.25 * y + 0.01 * x * y
    np.testing.assert_allclose(bilinear_sample(img, x, y), expected, rtol=0, atol=1e-12)


def test_bilinear_reflect101_border():
    img = np.arange(5.0 * 4).reshape(4, 5)  # value = 5 * row + col
    # x = -0.5 interpolates columns -1 (mirror of 1) and 0; y = 4.5 rows 4 (-> 2) and 5 (-> 1).
    v = bilinear_sample(img, np.array([-0.5]), np.array([0.0]))
    assert v[0] == pytest.approx(0.5 * (img[0, 1] + img[0, 0]))
    v = bilinear_sample(img, np.array([0.0]), np.array([3.5]))
    assert v[0] == pytest.approx(0.5 * (img[3, 0] + img[2, 0]))
    # Sample exactly on the last pixel: no mirrored contribution.
    v = bilinear_sample(img, np.array([4.0]), np.array([3.0]))
    assert v[0] == img[3, 4]


def test_bilinear_matches_opencv_remap_where_opencv_is_exact():
    cv2 = pytest.importorskip("cv2")
    if int(cv2.__version__.split(".")[0]) < 5:
        pytest.skip("OpenCV 4.x remap rounds coordinates to 1/32 pixel, so it is not exact")
    rng = np.random.default_rng(7)
    img = rng.integers(0, 256, (60, 60)).astype(np.float32)
    x = rng.uniform(-3, 62, (50, 40)).astype(np.float32)
    y = rng.uniform(-3, 62, (50, 40)).astype(np.float32)
    ref = cv2.remap(img, x, y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    ours = bilinear_sample(img, x.astype(np.float64), y.astype(np.float64))
    np.testing.assert_allclose(ours, ref, rtol=0, atol=2e-3)


def test_profile_of_bilinear_image_is_exact():
    """Angular averaging removes x, y and xy terms exactly (symmetric angle set)."""
    yy, xx = np.mgrid[0:100, 0:100].astype(float)
    xc, yc = 49.37, 50.81
    img = 7.0 + 0.3 * (xx - xc) - 0.2 * (yy - yc) + 0.05 * (xx - xc) * (yy - yc)
    r = ProfileSettings().radii(img.shape)
    prof = radial_profile(img, (xc, yc), r, n_angles=64)
    np.testing.assert_allclose(prof, 7.0, rtol=0, atol=1e-9)


def test_profile_reports_samples_outside_the_roi():
    r = ProfileSettings().radii((100, 100))
    img = np.ones((100, 100))
    map_x, map_y = make_circle_maps(49.5, 49.5, r, 64)
    assert radial_profile_bilinear(img, map_x, map_y)[1] is True
    map_x, map_y = make_circle_maps(43.0, 49.5, r, 64)  # x reaches -1.5
    assert radial_profile_bilinear(img, map_x, map_y)[1] is False


def test_circle_maps_layout():
    """Rows are radii, columns are angles 2 pi k / n_angles measured from +x towards +y."""
    r = np.array([0.0, 1.0, 2.5])
    map_x, map_y = make_circle_maps(10.0, 20.0, r, 4)
    assert map_x.shape == map_y.shape == (3, 4)
    np.testing.assert_allclose(map_x[2], [12.5, 10.0, 7.5, 10.0], atol=1e-12)
    np.testing.assert_allclose(map_y[2], [20.0, 22.5, 20.0, 17.5], atol=1e-12)
    np.testing.assert_array_equal(map_x[0], 10.0)
    np.testing.assert_array_equal(map_y[0], 20.0)


def test_circle_geometry_validation():
    with pytest.raises(ValueError, match="strictly increasing"):
        check_circle_geometry(np.array([0.0, 2.0, 1.0]), 64)
    with pytest.raises(ValueError, match="non-negative"):
        check_circle_geometry(np.array([-1.0, 0.0]), 64)
    with pytest.raises(ValueError, match="n_angles"):
        check_circle_geometry(np.array([0.0, 1.0]), 0)
    with pytest.raises(ValueError, match="strictly increasing"):
        make_circle_maps(5.0, 5.0, np.array([0.0, 2.0, 1.0]), 64)
    with pytest.raises(ValueError, match="finite"):
        make_circle_maps(np.nan, 5.0, np.array([0.0, 1.0]), 8)
    with pytest.raises(ValueError, match="finite"):
        radial_profile(np.ones((10, 10)), (np.nan, 5.0), np.array([0.0, 1.0]), n_angles=8)
    with pytest.raises(ValueError, match="2D"):
        radial_profile(np.ones((10, 10, 3)), (5.0, 5.0), np.array([0.0, 1.0]), n_angles=8)


def test_feature_transforms():
    i = np.arange(20, dtype=float)
    ramp = 2.0 + 0.5 * i
    np.testing.assert_allclose(transform_profile(ramp, "raw"), ramp)
    np.testing.assert_allclose(transform_profile(ramp, "d1"), 0.5)
    quad = 0.3 * i**2
    np.testing.assert_allclose(transform_profile(quad, "d2")[2:-2], 0.6)
    stack = np.vstack([ramp, 2 * ramp])
    np.testing.assert_allclose(transform_profile(stack, "d1"), [[0.5] * 20, [1.0] * 20])
    with pytest.raises(ValueError):
        transform_profile(ramp, "d3")


def test_offsets():
    p = np.array([[1.0, 2.0, 10.0], [4.0, 4.0, 4.0]])
    np.testing.assert_allclose(
        subtract_profile_offset(p, "median"), [[-1.0, 0.0, 8.0], [0.0, 0.0, 0.0]]
    )
    np.testing.assert_allclose(
        subtract_profile_offset(p, "mean"),
        [[-3.333333333333333, -2.333333333333333, 5.666666666666667], [0, 0, 0]],
    )
    np.testing.assert_array_equal(subtract_profile_offset(p, "none"), p)
    with pytest.raises(ValueError):
        subtract_profile_offset(p, "max")
