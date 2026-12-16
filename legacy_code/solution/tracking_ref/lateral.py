"""
Lateral bead tracking
======================

Find the lateral (x, y) centre of a bead inside a square ROI frame.

Two estimators are provided:

- :func:`track_bead_com`  : intensity-weighted centre of mass (coarse).
- :func:`track_bead_1dcc` : centre of mass followed by a 1D cross-correlation
  (CC) refinement against the mirror of each axis profile, with a sub-pixel
  quadratic peak fit. This is the method used by the radial profiler.

Coordinate convention
----------------------
``x`` indexes columns (increases to the right), ``y`` indexes rows (increases
downward). Coordinates are returned in full-resolution pixel units even when an
internal decimation is used for the coarse CoM estimate.
"""

import numpy as np

__all__ = [
    "track_bead_com",
    "track_bead_1dcc",
]


# ---------------------------------------------------------------------------
# Coarse stage: preprocessing + centre of mass
# ---------------------------------------------------------------------------

def preprocess_frame(img, decimate_value=3, alpha_factor=3.2):
    """Decimate, mean-subtract, rectify and threshold a frame.

    The result emphasises the bright diffraction ring relative to background so
    the centre-of-mass estimate is robust.

    Parameters
    ----------
    img : 2D np.ndarray
        Input frame.
    decimate_value : int
        Keep every ``decimate_value``-th pixel in x and y (1 disables it).
    alpha_factor : float
        Threshold is ``mean / alpha_factor``; values below it are zeroed.

    Returns
    -------
    processed : 2D np.ndarray (float32)
    """
    if decimate_value > 1:
        img = img[::decimate_value, ::decimate_value]

    mean_val = img.mean(dtype=np.float32)
    img = img - mean_val
    img = np.abs(img)

    alpha = mean_val / np.float32(alpha_factor)
    img[img < alpha] = np.float32(0)
    return img


def compute_center_of_mass(img, decimation_factor=3):
    """Intensity-weighted centre of mass, rescaled to full-resolution pixels.

    Parameters
    ----------
    img : 2D np.ndarray
        Preprocessed image.
    decimation_factor : int
        Decimation factor that was applied when building ``img`` (1 if none).

    Returns
    -------
    (x_cm, y_cm) : tuple of float
        Centre-of-mass coordinates in full-resolution pixels, or
        ``(nan, nan)`` if the image carries no positive mass.
    """
    y_indices, x_indices = np.indices(img.shape, dtype=np.float32)
    total_mass = img.sum(dtype=np.float32)

    if not np.isfinite(total_mass) or total_mass <= 0:
        return np.nan, np.nan

    x_cm_dec = (img * x_indices).sum(dtype=np.float32) / total_mass
    y_cm_dec = (img * y_indices).sum(dtype=np.float32) / total_mass

    return x_cm_dec * decimation_factor, y_cm_dec * decimation_factor


# ---------------------------------------------------------------------------
# Refinement stage: 1D cross-correlation against the mirror profile
# ---------------------------------------------------------------------------

def extract_xy_strips(img, x_est, y_est, strip_width=7):
    """Extract a horizontal and a vertical strip around an (x, y) estimate.

    The horizontal strip (rows around ``y_est``, all columns) is collapsed to a
    1D profile used to refine ``x``; the vertical strip refines ``y``.

    Returns
    -------
    (x_strip, y_strip) : tuple of 2D np.ndarray
    """
    n_rows, n_cols = img.shape
    x0 = int(round(x_est))
    y0 = int(round(y_est))
    half = strip_width // 2

    y_start = max(0, y0 - half)
    y_end = min(n_rows, y0 + half + 1)
    x_strip = img[y_start:y_end, :]

    x_start = max(0, x0 - half)
    x_end = min(n_cols, x0 + half + 1)
    y_strip = img[:, x_start:x_end]

    return x_strip, y_strip


def strip_to_profile(strip, axis="x"):
    """Collapse a strip to a 1D, median-subtracted profile.

    Parameters
    ----------
    strip : 2D np.ndarray
        Strip from :func:`extract_xy_strips`.
    axis : {"x", "y"}
        ``"x"`` averages over rows (keeps the x variation); ``"y"`` averages
        over columns.

    Returns
    -------
    profile : 1D np.ndarray
    """
    if axis == "x":
        profile = strip.mean(axis=0)
    elif axis == "y":
        profile = strip.mean(axis=1)
    else:
        raise ValueError("axis must be 'x' or 'y'")

    return profile - np.median(profile)


def refine_coordinate_1d(profile, window_radius=3):
    """Sub-pixel centre of a symmetric profile via mirror cross-correlation.

    The profile is cross-correlated with its reverse; a quadratic is fit to a
    small window around the correlation peak and its vertex gives a sub-pixel
    lag, which maps back to a centre coordinate in index units.

    Parameters
    ----------
    profile : 1D np.ndarray
        Median-subtracted intensity profile.
    window_radius : int
        Points on each side of the peak used for the quadratic fit
        (3 -> 7 points).

    Returns
    -------
    coord : float
        Sub-pixel centre position in index units (0 .. N-1).

    Raises
    ------
    ValueError
        If the quadratic fit is ill-conditioned (near-zero curvature).
    """
    N = len(profile)
    p_mirror = profile[::-1]

    cc = np.correlate(profile, p_mirror, mode="full")
    lags = np.arange(-N + 1, N)

    idx_max = int(np.argmax(cc))
    i_min = max(0, idx_max - window_radius)
    i_max = min(len(cc), idx_max + window_radius + 1)

    x_win = lags[i_min:i_max]
    y_win = cc[i_min:i_max]

    a, b, _ = np.polyfit(x_win, y_win, 2)

    a_tol = 1e-12
    if not np.isfinite(a) or abs(a) < a_tol:
        raise ValueError(
            f"Quadratic fit is ill-conditioned (a~0). "
            f"a={a}, b={b}, window_radius={window_radius}, N={N}"
        )

    lag_peak = -b / (2 * a)
    # For a profile vs. its mirror the centre maps as below.
    return 0.5 * ((N - 1) + lag_peak)


def _require_2d(frame):
    """Return ``frame`` as float32, raising if it is not 2D."""
    img = np.asarray(frame, dtype=np.float32)
    if img.ndim != 2:
        raise ValueError(
            f"frame must be 2D (H, W); got ndim={img.ndim} with shape {img.shape}"
        )
    return img


def track_bead_1dcc(
    frame,
    decimation_factor=3,
    alpha_factor=3.2,
    strip_width=7,
    window_radius=3,
):
    """Lateral centre via centre of mass + 1D cross-correlation refinement.

    Parameters
    ----------
    frame : 2D np.ndarray
        Raw ROI frame.
    decimation_factor, alpha_factor : see :func:`preprocess_frame`.
    strip_width : int
        Width of the x/y strips in pixels.
    window_radius : int
        CC quadratic-fit window radius.

    Returns
    -------
    (x_cc, y_cc) : tuple of float
        Refined centre in full-resolution pixels, or ``(nan, nan)`` if the
        coarse CoM is undefined.
    """
    img = _require_2d(frame)

    img_proc = preprocess_frame(
        img, decimate_value=decimation_factor, alpha_factor=alpha_factor
    )
    x_cm, y_cm = compute_center_of_mass(img_proc, decimation_factor=decimation_factor)

    # Guard: extract_xy_strips would call int(round(nan)) and crash.
    if not np.isfinite(x_cm) or not np.isfinite(y_cm):
        return np.nan, np.nan

    x_strip, y_strip = extract_xy_strips(img, x_cm, y_cm, strip_width=strip_width)
    profile_x = strip_to_profile(x_strip, axis="x")
    profile_y = strip_to_profile(y_strip, axis="y")

    x_cc = refine_coordinate_1d(profile_x, window_radius=window_radius)
    y_cc = refine_coordinate_1d(profile_y, window_radius=window_radius)
    return x_cc, y_cc


def track_bead_com(frame, decimation_factor=3, alpha_factor=3.2):
    """Lateral centre via centre of mass only (coarse).

    Parameters
    ----------
    frame : 2D np.ndarray
        Raw ROI frame.
    decimation_factor, alpha_factor : see :func:`preprocess_frame`.

    Returns
    -------
    (x_com, y_com) : tuple of float
        Centre in full-resolution pixels.
    """
    img = _require_2d(frame)
    img_proc = preprocess_frame(
        img, decimate_value=decimation_factor, alpha_factor=alpha_factor
    )
    return compute_center_of_mass(img_proc, decimation_factor=decimation_factor)
