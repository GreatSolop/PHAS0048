"""
Profile matching against the look-up table (LUT) and quadratic sub-step refinement.

Derived from legacy_code/tracking_2/modular_matcher.py (same scores and function
names, without the confidence metrics or `match_and_refine`), computed in
float64 and with the input checks and score definitions described in
`match_profile`.
"""

import numpy as np

__all__ = [
    "EPS",
    "MATCH_MODES",
    "MAXIMISED_MODES",
    "match_chi2_pearson",
    "match_chi2_sym",
    "match_cosine",
    "match_l1",
    "match_l2",
    "match_ncc",
    "match_profile",
    "normalise_lut_profiles",
    "profile_problem",
    "refine_quadratic_window",
]

# -----------------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------------

# Supported matching modes (the first entry is the default)
MATCH_MODES = ("ncc", "l1", "l2", "cosine", "chi2_sym", "chi2_pearson")

# Modes whose score is a similarity (best = maximum); the others are distances
# (best = minimum)
MAXIMISED_MODES = frozenset({"ncc", "cosine"})

# Regularisation constant (eps in the score definitions) used in the
# normalisations and denominators
EPS = 1e-6


# -----------------------------------------------------------------------------
# Input checks and LUT normalisation
# -----------------------------------------------------------------------------


def _check_mode(mode):
    """Return `mode`, checking that it is one of `MATCH_MODES`."""
    if mode not in MATCH_MODES:
        raise ValueError(f"match mode must be one of {MATCH_MODES}; got {mode!r}")
    return mode


def normalise_lut_profiles(lut_profiles: np.ndarray, mode: str = "ncc") -> np.ndarray:
    """
    Check a LUT stack for a matching mode and precompute its normalised rows.

    This is done once per LUT: the rows are z-scored for "ncc" and divided by
    their norms for "cosine"; the distance modes use the profiles as they are.

    Parameters
    ----------
    lut_profiles : (n_levels, n_r) array-like
        LUT profiles in the representation used for matching (after any offset
        subtraction and feature transform).
    mode : str, default "ncc"
        One of `MATCH_MODES`.

    Returns
    -------
    lut_norm : (n_levels, n_r) np.ndarray of float64
        Normalised LUT rows for "ncc" and "cosine", the LUT profiles otherwise.

    Raises
    ------
    ValueError
        If the LUT is empty, non-finite, or incompatible with `mode` (constant
        rows for NCC, zero-norm rows for cosine, negative values for chi-squared,
        non-positive values for Pearson chi-squared).
    """
    mode = _check_mode(mode)
    P = np.asarray(lut_profiles, dtype=np.float64)  # (n_levels, n_r)
    if P.ndim != 2 or P.shape[0] == 0 or P.shape[1] < 2:
        raise ValueError("LUT profiles must form a non-empty 2D array (n_levels, n_r >= 2)")
    if not np.all(np.isfinite(P)):
        raise ValueError("LUT profiles contain non-finite values")

    if mode == "ncc":
        # Z-score LUT profiles row-wise (population standard deviation)
        std = P.std(axis=1)  # (n_levels,)
        if np.any(std <= EPS):
            raise ValueError("LUT contains constant profiles, for which NCC is undefined")
        return (P - P.mean(axis=1, keepdims=True)) / (std[:, None] + EPS)

    if mode == "cosine":
        # Divide each LUT row by its norm
        norm = np.linalg.norm(P, axis=1)  # (n_levels,)
        if np.any(norm <= EPS):
            raise ValueError("LUT contains zero profiles, for which cosine similarity is undefined")
        return P / (norm[:, None] + EPS)

    # Chi-squared weights need non-negative intensities (strictly positive for
    # Pearson chi-squared, which divides by the LUT value only)
    if mode == "chi2_sym" and np.any(P < 0):
        raise ValueError(
            "symmetric chi-squared matching requires non-negative LUT values; "
            "use raw intensities without offset subtraction"
        )
    if mode == "chi2_pearson" and np.any(P <= 0):
        raise ValueError(
            "Pearson chi-squared matching requires strictly positive LUT "
            "values; use raw intensities without offset subtraction"
        )

    # Distance modes: the profiles as they are
    return P


def profile_problem(frame_profile: np.ndarray, n_r: int, mode: str = "ncc") -> str | None:
    """
    Return the reason why a frame profile cannot be matched, or None if it can.

    Parameters
    ----------
    frame_profile : (n_r,) array-like
        Frame profile in the same representation as the LUT.
    n_r : int
        Number of radial samples of the LUT profiles.
    mode : str, default "ncc"
        One of `MATCH_MODES`.

    Returns
    -------
    reason : str or None
        Why the profile cannot be matched (wrong shape, non-finite values, a
        constant profile for NCC, a zero profile for cosine, negative values for
        chi-squared), or None.
    """
    mode = _check_mode(mode)
    p = np.asarray(frame_profile, dtype=np.float64)
    if p.shape != (n_r,):
        return f"profile has shape {p.shape}; expected ({n_r},)"
    if not np.all(np.isfinite(p)):
        return "profile contains non-finite values"

    # Mode-specific checks, as for the LUT rows (except that zeros are allowed
    # for Pearson chi-squared, which divides by the LUT value only)
    if mode == "ncc" and not p.std() > EPS:
        return "profile is constant (NCC undefined)"
    if mode == "cosine" and not np.linalg.norm(p) > EPS:
        return "profile is zero (cosine similarity undefined)"
    if mode in ("chi2_sym", "chi2_pearson") and np.any(p < 0):
        return "profile has negative values (chi-squared undefined)"
    return None


# -----------------------------------------------------------------------------
# Raw-intensity distances (no normalisation)
# -----------------------------------------------------------------------------


def match_l2(
    lut_profiles: np.ndarray, frame_profile: np.ndarray, lut_norm: np.ndarray | None = None
) -> tuple[int, np.ndarray]:
    """
    Match a frame profile against a LUT stack using the sum of squared
    differences (SSD).

    Distance: d[i] = sum_k (P[i, k] - p[k])^2 (lower is better).

    Parameters
    ----------
    lut_profiles : (n_levels, n_r) array-like
        LUT profile stack.
    frame_profile : (n_r,) array-like
        Profile from the current frame.
    lut_norm : (n_levels, n_r) np.ndarray of float64, optional
        `normalise_lut_profiles(lut_profiles, "l2")`, computed once when many
        frames are matched against the same LUT; computed (and checked) here if
        not given.

    Returns
    -------
    i0 : int
        Best LUT index (argmin).
    d : (n_levels,) np.ndarray of float64
        Distances (lower is better).
    """
    P = normalise_lut_profiles(lut_profiles, "l2") if lut_norm is None else lut_norm
    p = np.asarray(frame_profile, dtype=np.float64)  # (n_r,)

    # d[i] = sum_k (P[i,k] - p[k])^2
    diff = P - p[None, :]  # (n_levels, n_r)
    d = np.sum(diff * diff, axis=1)

    # Best LUT index
    i0 = int(np.argmin(d))
    return i0, d


def match_l1(
    lut_profiles: np.ndarray, frame_profile: np.ndarray, lut_norm: np.ndarray | None = None
) -> tuple[int, np.ndarray]:
    """
    Match a frame profile against a LUT stack using the sum of absolute
    differences (SAD).

    Distance: d[i] = sum_k |P[i, k] - p[k]| (lower is better).

    Parameters
    ----------
    lut_profiles : (n_levels, n_r) array-like
        LUT profile stack.
    frame_profile : (n_r,) array-like
        Profile from the current frame.
    lut_norm : (n_levels, n_r) np.ndarray of float64, optional
        `normalise_lut_profiles(lut_profiles, "l1")`; computed (and checked) here
        if not given.

    Returns
    -------
    i0 : int
        Best LUT index (argmin).
    d : (n_levels,) np.ndarray of float64
        Distances (lower is better).
    """
    P = normalise_lut_profiles(lut_profiles, "l1") if lut_norm is None else lut_norm
    p = np.asarray(frame_profile, dtype=np.float64)  # (n_r,)

    # d[i] = sum_k |P[i,k] - p[k]|
    diff = P - p[None, :]  # (n_levels, n_r)
    d = np.sum(np.abs(diff), axis=1)

    # Best LUT index
    i0 = int(np.argmin(d))
    return i0, d


# -----------------------------------------------------------------------------
# Normalised similarities (robust to gain/offset)
# -----------------------------------------------------------------------------


def match_cosine(
    lut_profiles: np.ndarray, frame_profile: np.ndarray, lut_norm: np.ndarray | None = None
) -> tuple[int, np.ndarray]:
    """
    Match a frame profile against a LUT stack using cosine similarity.

    Similarity: s[i] = <P[i] / (|P[i]| + eps), p / (|p| + eps)> (higher is better).

    Parameters
    ----------
    lut_profiles : (n_levels, n_r) array-like
        LUT profile stack.
    frame_profile : (n_r,) array-like
        Profile from the current frame.
    lut_norm : (n_levels, n_r) np.ndarray of float64, optional
        LUT rows divided by their norms, `normalise_lut_profiles(lut_profiles,
        "cosine")`; computed (and checked) here if not given.

    Returns
    -------
    i0 : int
        Best LUT index (argmax).
    s : (n_levels,) np.ndarray of float64
        Similarities (higher is better).
    """
    Pn = normalise_lut_profiles(lut_profiles, "cosine") if lut_norm is None else lut_norm
    p = np.asarray(frame_profile, dtype=np.float64)  # (n_r,)

    # Normalise frame profile
    pn = p / (np.linalg.norm(p) + EPS)

    # Scores (higher is better)
    s = Pn @ pn
    i0 = int(np.argmax(s))
    return i0, s


def match_ncc(
    lut_profiles: np.ndarray, frame_profile: np.ndarray, lut_norm: np.ndarray | None = None
) -> tuple[int, np.ndarray]:
    """
    Match a frame profile against a LUT stack using z-scored correlation (NCC).

    The frame profile and each LUT row are z-scored (subtract the mean, divide
    by the population standard deviation + eps), then scored by dot product.

    Similarity: s[i] = sum_k Z(P[i])_k Z(p)_k, with Z(v) = (v - mean v) / (std v + eps);
    not divided by n_r, so the maximum is about n_r (higher is better).

    Parameters
    ----------
    lut_profiles : (n_levels, n_r) array-like
        LUT profile stack.
    frame_profile : (n_r,) array-like
        Profile from the current frame.
    lut_norm : (n_levels, n_r) np.ndarray of float64, optional
        Z-scored LUT rows, `normalise_lut_profiles(lut_profiles, "ncc")`;
        computed (and checked) here if not given.

    Returns
    -------
    i0 : int
        Best LUT index (argmax).
    s : (n_levels,) np.ndarray of float64
        Correlation scores (higher is better).
    """
    Pz = normalise_lut_profiles(lut_profiles, "ncc") if lut_norm is None else lut_norm
    p = np.asarray(frame_profile, dtype=np.float64)  # (n_r,)

    # Z-score frame profile
    pz = (p - p.mean()) / (p.std() + EPS)

    # Scores (higher is better)
    s = Pz @ pz
    i0 = int(np.argmax(s))
    return i0, s


# -----------------------------------------------------------------------------
# Chi-squared distances (intensity-dependent weighting)
# -----------------------------------------------------------------------------


def match_chi2_sym(
    lut_profiles: np.ndarray, frame_profile: np.ndarray, lut_norm: np.ndarray | None = None
) -> tuple[int, np.ndarray]:
    """
    Match a frame profile against a LUT stack using the symmetric chi-squared
    distance (intensity-dependent weighting).

    Distance: d[i] = 0.5 * sum_k (P[i, k] - p[k])^2 / (P[i, k] + p[k] + eps)
    (lower is better); only meaningful for non-negative intensities.

    Parameters
    ----------
    lut_profiles : (n_levels, n_r) array-like
        LUT profile stack (non-negative).
    frame_profile : (n_r,) array-like
        Profile from the current frame (non-negative).
    lut_norm : (n_levels, n_r) np.ndarray of float64, optional
        `normalise_lut_profiles(lut_profiles, "chi2_sym")`; computed (and
        checked) here if not given.

    Returns
    -------
    i0 : int
        Best LUT index (argmin).
    d : (n_levels,) np.ndarray of float64
        Distances (lower is better).
    """
    P = normalise_lut_profiles(lut_profiles, "chi2_sym") if lut_norm is None else lut_norm
    p = np.asarray(frame_profile, dtype=np.float64)  # (n_r,)

    # d[i] = 0.5 * sum_k (P[i,k] - p[k])^2 / (P[i,k] + p[k] + eps)
    diff = P - p[None, :]  # (n_levels, n_r)
    d = 0.5 * np.sum(diff * diff / (P + p[None, :] + EPS), axis=1)

    # Best LUT index
    i0 = int(np.argmin(d))
    return i0, d


def match_chi2_pearson(
    lut_profiles: np.ndarray, frame_profile: np.ndarray, lut_norm: np.ndarray | None = None
) -> tuple[int, np.ndarray]:
    """
    Match a frame profile against a LUT stack using Pearson's chi-squared
    distance (weighted by the LUT intensity).

    Distance: d[i] = sum_k (P[i, k] - p[k])^2 / (P[i, k] + eps) (lower is
    better); only meaningful for positive LUT intensities.

    Parameters
    ----------
    lut_profiles : (n_levels, n_r) array-like
        LUT profile stack (strictly positive).
    frame_profile : (n_r,) array-like
        Profile from the current frame (non-negative).
    lut_norm : (n_levels, n_r) np.ndarray of float64, optional
        `normalise_lut_profiles(lut_profiles, "chi2_pearson")`; computed (and
        checked) here if not given.

    Returns
    -------
    i0 : int
        Best LUT index (argmin).
    d : (n_levels,) np.ndarray of float64
        Distances (lower is better).
    """
    P = normalise_lut_profiles(lut_profiles, "chi2_pearson") if lut_norm is None else lut_norm
    p = np.asarray(frame_profile, dtype=np.float64)  # (n_r,)

    # d[i] = sum_k (P[i,k] - p[k])^2 / (P[i,k] + eps)
    diff = P - p[None, :]  # (n_levels, n_r)
    d = np.sum(diff * diff / (P + EPS), axis=1)

    # Best LUT index
    i0 = int(np.argmin(d))
    return i0, d


# -----------------------------------------------------------------------------
# Dispatcher
# -----------------------------------------------------------------------------


def match_profile(
    lut_profiles: np.ndarray,
    frame_profile: np.ndarray,
    mode: str = "ncc",
    lut_norm: np.ndarray | None = None,
) -> tuple[int, np.ndarray]:
    """
    Unified matcher wrapper for LUT matching.

    Parameters
    ----------
    lut_profiles : (n_levels, n_r) array-like
        LUT profile stack, in the same representation as the frame profile.
    frame_profile : (n_r,) array-like
        Profile from the current frame.
    mode : {"ncc", "l1", "l2", "cosine", "chi2_sym", "chi2_pearson"}, default "ncc"
        Matching mode.
        - Distance modes (lower is better): l2, l1, chi2_sym, chi2_pearson
        - Score modes (higher is better): cosine, ncc
    lut_norm : (n_levels, n_r) np.ndarray of float64, optional
        `normalise_lut_profiles(lut_profiles, mode)`, computed once when many
        frames are matched against the same LUT. If not given, the LUT is checked
        and normalised here.

    Returns
    -------
    i0 : int
        Best LUT index (argmin for distance modes, argmax for score modes).
    scores : (n_levels,) np.ndarray of float64
        Distance or score curve for all LUT entries.

    Raises
    ------
    ValueError
        If `mode` is unknown, the LUT cannot be matched in this mode (checked
        only when `lut_norm` is not given), or the frame profile cannot be
        matched (see `profile_problem`).

    Notes
    -----
    Each score is defined in the docstring of its function (`match_l2`,
    `match_l1`, `match_cosine`, `match_ncc`, `match_chi2_sym`,
    `match_chi2_pearson`), for LUT profiles P[i] (one per calibration height)
    and a frame profile p, each with n_r samples, and eps = `EPS` (1e-6).
    These are the definitions of the reference implementation and of the
    dissertation (eqs. 7-12). Chi-squared modes are only meaningful for
    non-negative intensities, so they are refused for signed data.
    """
    mode = _check_mode(mode)

    # Check the LUT and normalise its rows, unless this was done once already
    if lut_norm is None:
        lut_norm = normalise_lut_profiles(lut_profiles, mode)

    # Check the frame profile
    reason = profile_problem(frame_profile, lut_norm.shape[1], mode)
    if reason is not None:
        raise ValueError(reason)

    # ---- distance modes ----
    if mode == "l2":
        return match_l2(lut_profiles, frame_profile, lut_norm=lut_norm)
    if mode == "l1":
        return match_l1(lut_profiles, frame_profile, lut_norm=lut_norm)
    if mode == "chi2_sym":
        return match_chi2_sym(lut_profiles, frame_profile, lut_norm=lut_norm)
    if mode == "chi2_pearson":
        return match_chi2_pearson(lut_profiles, frame_profile, lut_norm=lut_norm)

    # ---- score modes ----
    if mode == "cosine":
        return match_cosine(lut_profiles, frame_profile, lut_norm=lut_norm)
    return match_ncc(lut_profiles, frame_profile, lut_norm=lut_norm)


# -----------------------------------------------------------------------------
# Parabolic fit
# -----------------------------------------------------------------------------


def refine_quadratic_window(
    scores: np.ndarray, index: int, z_um: np.ndarray, *, maximise: bool, window: int = 5
) -> tuple[float, dict[str, bool]]:
    """
    Refine the best LUT height with a quadratic fitted to the scores of
    `window` neighbouring LUT entries.

    Algorithm
    ---------
    1) Window. The `window` LUT entries centred on `index` are used; at the
       ends of the LUT the window is shifted inwards.
    2) Fit. A least-squares quadratic is fitted to their scores as a function
       of their actual heights, not their indices, so unevenly spaced LUTs are
       handled. Similarity scores are negated first, so the optimum is always
       a minimum.
    3) Vertex. The vertex of the parabola is the refined height. A vertex
       outside the window is clamped to the window, so the result never
       extrapolates beyond the calibrated range.
    4) Fallback. If fewer than three distinct heights are available, the fit
       fails, or the fitted parabola does not open towards the optimum, the
       discrete height is kept.

    Parameters
    ----------
    scores : (n_levels,) array-like
        Score curve from `match_profile`.
    index : int
        Best discrete index.
    z_um : (n_levels,) array-like
        LUT heights in micrometres, sorted ascending (need not be uniform).
    maximise : bool
        True for similarity scores (the parabola must open downwards).
    window : int, default 5
        Number of LUT entries in the fit (odd, at least 3).

    Returns
    -------
    z_refined : float
        Refined height in micrometres, or the discrete height z_um[index] if no
        valid quadratic could be fitted.
    flags : dict
        - "edge_adjusted": the window was shifted inwards because `index` is
          within window // 2 entries of either end of the LUT.
        - "fit_failed": fewer than three distinct heights in the window, or the
          fit failed or gave non-finite coefficients.
        - "bad_curvature": the parabola is flat (|a| < 1e-12) or does not open
          towards the optimum.
        - "z_clamped": the vertex lay outside the window and was clamped to the
          nearest window height.
    """
    # A parabola needs at least three points, and an odd window can be centred
    # on the best index
    if isinstance(window, bool) or int(window) != window or window < 3 or window % 2 == 0:
        raise ValueError(f"window must be an odd integer >= 3; got {window!r}")
    s = np.asarray(scores, dtype=np.float64)
    z = np.asarray(z_um, dtype=np.float64)
    n = s.size
    if z.shape != s.shape or n == 0:
        raise ValueError("scores and z_um must be non-empty 1D arrays of equal length")
    if not 0 <= index < n:
        raise ValueError(f"index {index} out of range for {n} LUT levels")

    # Refinement flags, returned with the height
    flags = {
        "edge_adjusted": False,
        "fit_failed": False,
        "bad_curvature": False,
        "z_clamped": False,
    }

    # --- 1) Window of LUT entries around the best index ---
    half = int(window) // 2
    lo, hi = index - half, index + half + 1
    # Shift the window inwards at the ends of the LUT
    if lo < 0:
        lo, hi = 0, min(n, int(window))
        flags["edge_adjusted"] = True
    if hi > n:
        lo, hi = max(0, n - int(window)), n
        flags["edge_adjusted"] = True
    z_win = z[lo:hi]
    z_discrete = float(z[index])

    # --- 2) Quadratic fit of the scores against height ---
    # A parabola needs at least three distinct heights
    if z_win.size < 3 or np.unique(z_win).size < 3:
        flags["fit_failed"] = True
        return z_discrete, flags

    # Similarity scores are negated, so the optimum is always a minimum
    y_win = -s[lo:hi] if maximise else s[lo:hi]

    # Fit relative to the discrete height for conditioning (the vertex is unchanged)
    try:
        a, b, _ = np.polyfit(z_win - z_discrete, y_win, 2)
    except (np.linalg.LinAlgError, ValueError):
        flags["fit_failed"] = True
        return z_discrete, flags
    if not (np.isfinite(a) and np.isfinite(b)):
        flags["fit_failed"] = True
        return z_discrete, flags

    # The parabola must open upwards, towards the minimum
    if abs(a) < 1e-12 or a <= 0.0:
        flags["bad_curvature"] = True
        return z_discrete, flags

    # --- 3) Vertex of parabola: z* = z_discrete - b / (2a), kept inside the window ---
    z_star = z_discrete - b / (2.0 * a)
    z_lo, z_hi = float(z_win.min()), float(z_win.max())
    if not z_lo <= z_star <= z_hi:
        z_star = min(max(z_star, z_lo), z_hi)
        flags["z_clamped"] = True

    return float(z_star), flags
