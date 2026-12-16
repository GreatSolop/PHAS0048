"""Profile matching modes and quadratic sub-step refinement."""

import numpy as np
import pytest

from magnetic_tweezer_tracking.matching import (
    MATCH_MODES,
    MAXIMISED_MODES,
    match_chi2_pearson,
    match_chi2_sym,
    match_cosine,
    match_l1,
    match_l2,
    match_ncc,
    match_profile,
    normalise_lut_profiles,
    profile_problem,
    refine_quadratic_window,
)
from magnetic_tweezer_tracking.profiles import subtract_profile_offset, transform_profile
from magnetic_tweezer_tracking.tracking import MatchSettings


def toy_lut(n_levels=21, n_r=120):
    """Positive, z-dependent ring profiles (index k <-> height 1 + 0.01 k)."""
    r = np.linspace(0, 40, n_r)
    z = 1.0 + 0.01 * np.arange(n_levels)
    lam = 6.0 + 2.0 * (z[:, None] - 1.0)
    profiles = 120 + 60 * np.exp(-((r / 22.0) ** 2)) * np.cos(2 * np.pi * r / lam)
    return z, profiles


@pytest.mark.parametrize("mode", MATCH_MODES)
def test_every_mode_finds_the_matching_entry(mode):
    _, lut = toy_lut()
    for k in (0, 7, 20):
        idx, scores = match_profile(lut, lut[k] + 0.01 * np.sin(np.arange(lut.shape[1])), mode)
        assert idx == k
        assert scores.shape == (lut.shape[0],)


def test_orientation_of_scores():
    _, lut = toy_lut()
    for mode in MATCH_MODES:
        _, s = match_profile(lut, lut[5], mode)
        assert (s[5] == s.max()) if mode in MAXIMISED_MODES else (s[5] == s.min())


@pytest.mark.parametrize("mode", MATCH_MODES)
def test_precomputed_lut_rows_give_identical_scores(mode):
    """Normalising the LUT once (as the tracker does) changes nothing."""
    _, lut = toy_lut()
    p = lut[8] + np.random.default_rng(1).normal(0, 0.5, lut.shape[1])
    i0, s = match_profile(lut, p, mode)
    i1, s1 = match_profile(lut, p, mode, lut_norm=normalise_lut_profiles(lut, mode))
    assert i0 == i1
    np.testing.assert_array_equal(s, s1)


def test_single_mode_functions_agree_with_the_dispatcher():
    _, lut = toy_lut()
    p = lut[12] + 0.01 * np.cos(np.arange(lut.shape[1]))
    functions = {
        "ncc": match_ncc,
        "l1": match_l1,
        "l2": match_l2,
        "cosine": match_cosine,
        "chi2_sym": match_chi2_sym,
        "chi2_pearson": match_chi2_pearson,
    }
    for mode, func in functions.items():
        i0, s = func(lut, p)
        i1, s1 = match_profile(lut, p, mode)
        assert i0 == i1 == 12
        np.testing.assert_array_equal(s, s1)


def test_ncc_is_invariant_to_offset_and_positive_scaling():
    _, lut = toy_lut()
    p = lut[9] + np.random.default_rng(0).normal(0, 0.5, lut.shape[1])
    _, base = match_ncc(lut, p)
    np.testing.assert_allclose(match_ncc(lut, 3.0 * p + 40.0)[1], base, rtol=1e-6, atol=1e-6)
    # Subtracting the median from LUT and profile leaves NCC unchanged.
    lut_med = subtract_profile_offset(lut, "median")
    _, s_med = match_ncc(lut_med, subtract_profile_offset(p, "median"))
    np.testing.assert_allclose(s_med, base, rtol=1e-9, atol=1e-6)


def test_ncc_definition():
    """Population-standardised dot product, not divided by the number of samples."""
    _, lut = toy_lut(n_levels=3)
    p = lut[1] * 1.1
    eps = 1e-6
    zs = lambda v: (v - v.mean()) / (v.std() + eps)  # noqa: E731
    expected = np.array([zs(row) @ zs(p) for row in lut])
    np.testing.assert_allclose(match_ncc(lut, p)[1], expected, rtol=1e-12)


def test_distance_definitions():
    lut = np.array([[1.0, 2.0, 3.0], [2.0, 2.0, 2.0], [3.0, 1.0, 4.0]])
    p = np.array([1.5, 2.0, 2.5])
    d = lut - p
    eps = 1e-6
    np.testing.assert_allclose(match_l2(lut, p)[1], (d**2).sum(1))
    np.testing.assert_allclose(match_l1(lut, p)[1], np.abs(d).sum(1))
    np.testing.assert_allclose(match_chi2_sym(lut, p)[1], 0.5 * (d**2 / (lut + p + eps)).sum(1))
    np.testing.assert_allclose(match_chi2_pearson(lut, p)[1], (d**2 / (lut + eps)).sum(1))
    unit_lut = lut / (np.linalg.norm(lut, axis=1, keepdims=True) + eps)
    cos = unit_lut @ (p / (np.linalg.norm(p) + eps))
    np.testing.assert_allclose(match_cosine(lut, p)[1], cos)


def test_degenerate_inputs_are_refused():
    _, lut = toy_lut()
    bad = lut.copy()
    bad[3] = 5.0
    with pytest.raises(ValueError, match="constant"):
        normalise_lut_profiles(bad, "ncc")
    with pytest.raises(ValueError, match="zero"):
        normalise_lut_profiles(np.vstack([lut, np.zeros(lut.shape[1])]), "cosine")
    with pytest.raises(ValueError, match="non-finite"):
        normalise_lut_profiles(np.where(lut > 170, np.nan, lut), "l2")
    with pytest.raises(ValueError, match="constant"):
        match_profile(bad, lut[0], "ncc")
    n_r = lut.shape[1]
    assert "constant" in profile_problem(np.full(n_r, 3.0), n_r, "ncc")
    assert "non-finite" in profile_problem(np.full(n_r, np.nan), n_r, "ncc")
    assert "shape" in profile_problem(np.ones(5), n_r, "ncc")
    assert profile_problem(lut[0], n_r, "ncc") is None
    with pytest.raises(ValueError, match="constant"):
        match_profile(lut, np.full(n_r, 3.0), "ncc")
    with pytest.raises(ValueError, match="match mode"):
        match_profile(lut, lut[0], "ssd")


@pytest.mark.parametrize("mode", ["chi2_sym", "chi2_pearson"])
def test_chi_squared_requires_non_negative_intensities(mode):
    _, lut = toy_lut()
    with pytest.raises(ValueError, match="chi-squared"):
        normalise_lut_profiles(subtract_profile_offset(lut, "median"), mode)
    with pytest.raises(ValueError, match="chi-squared"):
        normalise_lut_profiles(transform_profile(lut, "d1"), mode)
    assert "negative" in profile_problem(lut[0] - 200, lut.shape[1], mode)


@pytest.mark.parametrize(
    "feature, offset", [("d1", "none"), ("d2", "none"), ("raw", "median"), ("raw", "mean")]
)
def test_match_settings_reject_signed_data_with_chi_squared(feature, offset):
    for mode in ("chi2_sym", "chi2_pearson"):
        with pytest.raises(ValueError, match="chi-squared"):
            MatchSettings(mode=mode, feature=feature, offset=offset)
    MatchSettings(mode="ncc", feature=feature, offset=offset)  # fine for NCC


def test_match_settings_defaults_and_validation():
    s = MatchSettings()
    assert (s.mode, s.feature, s.offset, s.window) == ("ncc", "raw", "none", 5)
    for kwargs in (
        {"mode": "ssd"},
        {"feature": "d3"},
        {"offset": "max"},
        {"window": 4},
        {"window": 1},
    ):
        with pytest.raises(ValueError):
            MatchSettings(**kwargs)


@pytest.mark.parametrize("feature", ["raw", "d1", "d2"])
def test_features_match_correct_entry(feature):
    _, lut = toy_lut()
    t = transform_profile(lut, feature)
    idx, _ = match_profile(t, t[11], "ncc")
    assert idx == 11


# --- refinement ------------------------------------------------------------------


def test_refinement_recovers_exact_quadratic_vertex():
    z = np.linspace(1.0, 1.4, 41)
    true = 1.2137
    scores = 3.0 * (z - true) ** 2 + 0.5
    i = int(np.argmin(scores))
    z_ref, flags = refine_quadratic_window(scores, i, z, maximise=False)
    assert z_ref == pytest.approx(true, abs=1e-12)
    assert not any(flags.values())
    z_ref, flags = refine_quadratic_window(-scores, i, z, maximise=True)
    assert z_ref == pytest.approx(true, abs=1e-12)


def test_refinement_handles_non_uniform_heights():
    z = np.array([1.0, 1.01, 1.025, 1.03, 1.05, 1.08, 1.085, 1.1, 1.13])
    true = 1.0412
    scores = (z - true) ** 2
    z_ref, _ = refine_quadratic_window(scores, int(np.argmin(scores)), z, maximise=False)
    assert z_ref == pytest.approx(true, abs=1e-12)


def test_refinement_at_lut_edges_uses_shifted_window_and_never_extrapolates():
    z = np.linspace(1.0, 1.1, 11)
    scores = (z - 0.95) ** 2  # true minimum below the calibrated range
    z_ref, flags = refine_quadratic_window(scores, 0, z, maximise=False)
    assert flags["edge_adjusted"] and flags["z_clamped"]
    assert z_ref == pytest.approx(z[0])
    scores = (z - 1.098) ** 2
    z_ref, flags = refine_quadratic_window(scores, 10, z, maximise=False)
    assert flags["edge_adjusted"] and not flags["z_clamped"]
    assert z_ref == pytest.approx(1.098, abs=1e-12)


def test_refinement_falls_back_for_invalid_curvature_or_too_few_heights():
    z = np.linspace(1.0, 1.1, 11)
    wrong = -((z - 1.05) ** 2)
    z_ref, flags = refine_quadratic_window(wrong, 5, z, maximise=False)  # wrong curvature
    assert flags["bad_curvature"] and not flags["fit_failed"] and z_ref == z[5]
    z_ref, flags = refine_quadratic_window(np.ones(11), 5, z, maximise=False)  # flat
    assert flags["bad_curvature"] and z_ref == z[5]
    two = np.array([1.0, 1.01])
    z_ref, flags = refine_quadratic_window(np.array([1.0, 0.0]), 1, two, maximise=False)
    assert flags["fit_failed"] and z_ref == 1.01
    zdup = np.array([1.0, 1.0, 1.0, 1.01, 1.01])
    scores = np.array([3.0, 2.0, 1.0, 2.0, 3.0])
    z_ref, flags = refine_quadratic_window(scores, 2, zdup, maximise=False)
    assert flags["fit_failed"] and not flags["z_clamped"]


def test_refinement_argument_validation():
    z = np.linspace(1.0, 1.1, 11)
    with pytest.raises(ValueError):
        refine_quadratic_window(z, 3, z, maximise=False, window=4)
    with pytest.raises(ValueError):
        refine_quadratic_window(z, 11, z, maximise=False)
    with pytest.raises(ValueError):
        refine_quadratic_window(z[:5], 1, z, maximise=False)
