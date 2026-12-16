"""
Lateral (x, y) bead localisation: centre of mass refined by 1D cross-correlation.

Derived from legacy_code/tracking_2/modular_xy.py (same steps and function
names), computed in float64 and with the failure checks described in
`track_bead_1dcc`.
"""

import numpy as np

__all__ = [
    "compute_center_of_mass",
    "extract_xy_strips",
    "preprocess_frame",
    "refine_coordinate_1d",
    "strip_to_profile",
    "track_bead_1dcc",
    "track_bead_com",
]


def _as_image(img):
    """Return `img` as a 2D float64 array, checking its shape."""
    img = np.asarray(img, dtype=np.float64)

    # Require 2D only, and at least 3 pixels per axis for the 3-point fit
    if img.ndim != 2:
        raise ValueError(f"expected a 2D greyscale image (H, W); got shape {img.shape}")
    if img.shape[0] < 3 or img.shape[1] < 3:
        raise ValueError(f"image is too small for localisation: shape {img.shape}")

    return img


def preprocess_frame(
    img: np.ndarray, decimation_factor: int = 3, alpha_factor: float = 3.2
) -> np.ndarray:
    """
    Preprocess a 2D image for the centre-of-mass estimate.

    Parameters
    ----------
    img : (H, W) array-like
        Raw ROI intensities (any real dtype; converted to float64).
    decimation_factor : int, default 3
        How much to reduce resolution: 3 keeps every 3rd pixel in x and y,
        1 disables decimation.
    alpha_factor : float, default 3.2
        The constant used to compute the threshold alpha = mean / alpha_factor,
        where mean is the mean of the decimated raw image.

    Returns
    -------
    processed : (ceil(H / decimation_factor), ceil(W / decimation_factor)) np.ndarray of float64
        Non-negative weights |I - mean|, with values below alpha set to zero,
        for `compute_center_of_mass`.
    """
    if int(decimation_factor) != decimation_factor or decimation_factor < 1:
        raise ValueError(f"decimation_factor must be a positive integer; got {decimation_factor!r}")
    if not alpha_factor > 0:
        raise ValueError(f"alpha_factor must be positive; got {alpha_factor!r}")
    img = _as_image(img)

    # Decimate
    # Only apply if decimation_factor > 1
    if decimation_factor > 1:
        img = img[:: int(decimation_factor), :: int(decimation_factor)]

    # Mean of all pixels
    mean_val = float(img.mean())

    # Subtract mean
    processed = img - mean_val

    # Take modulus (absolute value): dark and bright deviations count alike
    processed = np.abs(processed)

    # Compute alpha threshold
    alpha = mean_val / float(alpha_factor)

    # Zero out values below alpha
    processed[processed < alpha] = 0.0

    return processed


def compute_center_of_mass(img: np.ndarray, decimation_factor: int = 3) -> tuple[float, float]:
    """
    Compute the intensity-weighted center of mass (CoM) of a 2D image.

    Coordinates are returned in full-resolution pixel units.

    Parameters
    ----------
    img : (h, w) array-like
        Preprocessed image (non-negative weights), e.g. from `preprocess_frame`.
    decimation_factor : int, default 3
        Decimation factor used when creating `img`.
        - Use 1 if no decimation.
        - Use d if img = full_image[::d, ::d].

    Returns
    -------
    x_cm_full, y_cm_full : float
        CoM in pixels from the left (x, column) and from the top (y, row) of the
        full-resolution image, or (nan, nan) if the total mass is not positive
        and finite.
    """
    img = np.asarray(img, dtype=np.float64)

    # Create index grids: y_indices and x_indices match the shape of img
    # y_indices[y, x] = y coordinate (row), x_indices[y, x] = x coordinate (column)
    y_indices, x_indices = np.indices(img.shape, dtype=np.float64)

    # Total "mass" = sum of all intensities
    total_mass = float(img.sum())

    if not np.isfinite(total_mass) or total_mass <= 0.0:
        # If the image is completely zero, CoM is undefined: return NaNs
        return np.nan, np.nan

    # Center of mass in decimated coordinates
    x_cm_dec = float((img * x_indices).sum() / total_mass)
    y_cm_dec = float((img * y_indices).sum() / total_mass)

    # Scale back up to full-resolution pixel coordinates
    x_cm_full = x_cm_dec * decimation_factor
    y_cm_full = y_cm_dec * decimation_factor

    return x_cm_full, y_cm_full


def extract_xy_strips(
    img: np.ndarray, x_est: float, y_est: float, strip_width: int = 7
) -> tuple[np.ndarray, np.ndarray]:
    """
    Extract x- and y-strips around a (x_est, y_est) estimate.

    Parameters
    ----------
    img : (H, W) array-like
        Raw ROI intensities.
    x_est, y_est : float
        Estimated coordinates in pixels (x = column, y = row). They are rounded
        to the nearest pixel with Python's `round` (half to even) to place the
        strips.
    strip_width : int, default 7
        Total strip width in pixels.

    Returns
    -------
    x_strip : (n, W) np.ndarray of float64
        Horizontal strip used to refine x, with n <= strip_width rows (fewer
        where the strip is cut by the image edge).
    y_strip : (H, n) np.ndarray of float64
        Vertical strip used to refine y, with n <= strip_width columns.

    Raises
    ------
    ValueError
        If the estimate is not finite, or lies so far outside the image that a
        strip would not overlap it.
    """
    img = _as_image(img)
    if not (np.isfinite(x_est) and np.isfinite(y_est)):
        raise ValueError("coarse centre estimate must be finite")
    if int(strip_width) != strip_width or strip_width < 1:
        raise ValueError(f"strip_width must be a positive integer; got {strip_width!r}")

    # Rows and columns of image
    n_rows, n_cols = img.shape

    # Round CoM estimates to nearest pixel index (Python round: half to even, returns int)
    x0 = round(float(x_est))
    y0 = round(float(y_est))

    half = int(strip_width) // 2

    # A strip must overlap the image by at least one row or column
    # (checking here also keeps negative indices out of the slices below)
    if not (-half <= y0 <= n_rows - 1 + half and -half <= x0 <= n_cols - 1 + half):
        raise ValueError("coarse centre estimate lies outside the image")

    # ----- x_strip: horizontal strip (for x refinement) -----
    # vary y around y0, keep all x
    y_start = max(0, y0 - half)
    y_end = min(n_rows, y0 + half + 1)  # +1 because slice end is exclusive
    x_strip = img[y_start:y_end, :]

    # ----- y_strip: vertical strip (for y refinement) -----
    # vary x around x0, keep all y
    x_start = max(0, x0 - half)
    x_end = min(n_cols, x0 + half + 1)
    y_strip = img[:, x_start:x_end]

    return x_strip, y_strip


def strip_to_profile(strip: np.ndarray, axis: str = "x") -> np.ndarray:
    """
    Convert a 2D strip into a 1D profile by averaging over the narrow
    dimension, then subtract the median.

    Parameters
    ----------
    strip : 2D array-like
        `x_strip` or `y_strip` from `extract_xy_strips`.
    axis : {"x", "y"}, default "x"
        "x" -> strip is for refining x (x_strip)
        "y" -> strip is for refining y (y_strip)

    Returns
    -------
    profile : (W,) or (H,) np.ndarray of float64
        Median-subtracted 1D profile.
    """
    strip = np.asarray(strip, dtype=np.float64)
    if strip.ndim != 2:
        raise ValueError(f"strip must be 2D; got shape {strip.shape}")

    # Average across the narrow dimension
    if axis == "x":
        profile = strip.mean(axis=0)  # rows -> collapse, keep x variation
    elif axis == "y":
        profile = strip.mean(axis=1)  # columns -> collapse, keep y variation
    else:
        raise ValueError("axis must be 'x' or 'y'")

    # Subtract median
    med = np.median(profile)
    profile = profile - med

    return profile


def refine_coordinate_1d(profile: np.ndarray, window_radius: int = 3) -> float:
    """
    Given a 1D intensity profile (already median-subtracted), use
    cross-correlation with its mirror + quadratic fit around the peak to find
    a sub-pixel centre coordinate.

    Parameters
    ----------
    profile : (N,) array-like
        Median-subtracted intensity profile.
    window_radius : int, default 3
        Number of points on each side of the max CC peak to use for the
        quadratic fit (3 -> 7 points total, fewer at the ends of the CC).

    Returns
    -------
    coord : float
        Estimated centre position in index units (0 .. N-1), or nan if the CC
        maximum is flat or not a maximum, if the fitted peak lies outside the
        fitted points (an extrapolation the data do not support), or if the
        centre falls outside the profile.
    """
    profile = np.asarray(profile, dtype=np.float64)
    if profile.ndim != 1 or profile.size < 3:
        raise ValueError("profile must be 1D with at least 3 samples")
    if int(window_radius) != window_radius or window_radius < 1:
        raise ValueError(f"window_radius must be a positive integer; got {window_radius!r}")
    if not np.all(np.isfinite(profile)):
        return np.nan

    N = profile.size

    # Cross-correlation with mirror image
    p_mirror = profile[::-1]  # mirrored array

    # Full cross-correlation: length = 2N - 1, lags from -(N-1) .. (N-1)
    cc = np.correlate(profile, p_mirror, mode="full")
    lags = np.arange(-N + 1, N)

    # Find max in CC and select a small window around it
    idx_max = int(np.argmax(cc))

    i_min = max(0, idx_max - int(window_radius))
    i_max = min(cc.size, idx_max + int(window_radius) + 1)  # +1 because slice end is exclusive
    if i_max - i_min < 3:
        return np.nan

    # Lag values in window, relative to the integer peak lag for numerical
    # conditioning (this does not change the fitted vertex)
    x_win = (lags[i_min:i_max] - lags[idx_max]).astype(np.float64)
    y_win = cc[i_min:i_max]  # CC values in window

    # Quadratic fit y = a x^2 + b x + c
    a, b, _ = np.polyfit(x_win, y_win, 2)

    # Reject a flat or inverted peak (it would blow up the vertex of the parabola)
    if not (np.isfinite(a) and np.isfinite(b)) or abs(a) < 1e-12 or a > 0.0:
        return np.nan

    # Vertex of parabola: x_peak = -b / (2a), relative to the integer peak lag
    vertex = -b / (2.0 * a)

    # A vertex outside the fitted points is an extrapolation and is rejected
    # (the reference implementation accepted it)
    if not x_win[0] <= vertex <= x_win[-1]:
        return np.nan

    # Sub-pixel lag where CC is maximal
    lag_peak = lags[idx_max] + vertex

    # Convert lag to a coordinate along the original profile.
    # For profile vs mirror, centre index is:
    #   coord = (N - 1)/2 + lag_peak / 2
    coord = 0.5 * ((N - 1) + lag_peak)
    if not 0.0 <= coord <= N - 1:
        return np.nan

    return float(coord)


def track_bead_com(
    frame: np.ndarray, decimation_factor: int = 3, alpha_factor: float = 3.2
) -> tuple[float, float]:
    """
    Give the bead centre in a frame by the thresholded centre of mass method.

    Parameters
    ----------
    frame : (H, W) array-like
        Raw ROI intensities (e.g. uint8).
    decimation_factor, alpha_factor
        See `preprocess_frame`.

    Returns
    -------
    x_com, y_com : float
        Centre in pixels (x = column, y = row), or (nan, nan) if it is undefined.
    """
    # --- 1) Decimate, subtract the mean and threshold ---
    img_proc = preprocess_frame(
        frame, decimation_factor=decimation_factor, alpha_factor=alpha_factor
    )

    # --- 2) CoM estimate, in full-resolution pixels ---
    x_com, y_com = compute_center_of_mass(img_proc, decimation_factor=decimation_factor)

    return x_com, y_com


def track_bead_1dcc(
    frame: np.ndarray,
    decimation_factor: int = 3,
    alpha_factor: float = 3.2,
    strip_width: int = 7,
    window_radius: int = 3,
) -> tuple[float, float]:
    """
    Give the bead centre in a frame by the centre of mass refined with 1D
    cross-correlation (1DCC).

    Coordinate convention
    ---------------------
    - Coordinates are in pixels of the region of interest (ROI); no pixel-size
      conversion is applied here.
    - x is the column index and y the row index (NumPy image indexing).
    - The centre of pixel frame[0, 0] is (x, y) = (0, 0).
    - x increases to the right, y increases downward.

    Algorithm
    ---------
    1) Coarse estimate (centre of mass). The ROI is optionally decimated (every
       `decimation_factor`-th pixel in x and y), its mean is subtracted, the
       absolute value is taken and values below mean / alpha_factor (mean of the
       decimated raw ROI) are set to zero. The intensity-weighted centre of mass
       of the result is scaled back to full-resolution pixel coordinates.
    2) Refinement (1D cross-correlation). A horizontal and a vertical strip of
       `strip_width` pixels, centred on the rounded coarse estimate, are averaged
       across their width into 1D profiles taken from the raw ROI. Each profile
       has its median subtracted and is cross-correlated with its mirror image.
       A quadratic fitted to 2 * window_radius + 1 points around the correlation
       maximum gives the sub-pixel lag L and the centre 0.5 * ((N - 1) + L) for
       a profile of length N.

    Parameters
    ----------
    frame : (H, W) array-like
        Raw ROI intensities (e.g. uint8); converted to float64.
    decimation_factor, alpha_factor
        See `preprocess_frame`.
    strip_width
        See `extract_xy_strips`.
    window_radius
        See `refine_coordinate_1d`.

    Returns
    -------
    x_cc, y_cc : float
        Refined centre in pixels, or (nan, nan) if either the CoM estimate or
        the refinement fails.

    Notes
    -----
    The defaults (decimation 3, threshold factor 3.2, strip width 7 px,
    seven-point fit) are those of the reference implementation, which followed
    the laboratory procedure described in section 4.1 of the dissertation.

    Failures are reported as (nan, nan) rather than guessed: no positive mass
    after thresholding, a flat or inverted correlation peak, a fitted peak
    outside the fitted correlation points, or a refined centre outside the ROI.
    These checks cannot detect every biased estimate. When a bead comes within
    roughly the radius of its ring pattern of the ROI edge, the strips cut off
    part of the pattern and the cross-correlation pulls the centre towards the
    middle of the ROI, by several pixels, without failing.
    """
    img = _as_image(frame)

    # --- 1) CoM stage ---
    img_proc = preprocess_frame(img, decimation_factor=decimation_factor, alpha_factor=alpha_factor)
    x_cm, y_cm = compute_center_of_mass(img_proc, decimation_factor=decimation_factor)

    # Guard: without a CoM estimate there is nothing to refine
    if not (np.isfinite(x_cm) and np.isfinite(y_cm)):
        return np.nan, np.nan

    # --- 2) Extract strips around CoM estimate ---
    x_strip, y_strip = extract_xy_strips(img, x_cm, y_cm, strip_width=strip_width)

    # --- 3) Convert strips -> 1D profiles (median-subtracted inside) ---
    profile_x = strip_to_profile(x_strip, axis="x")
    profile_y = strip_to_profile(y_strip, axis="y")

    # --- 4) 1DCC refinement on each profile ---
    x_cc = refine_coordinate_1d(profile_x, window_radius=window_radius)
    y_cc = refine_coordinate_1d(profile_y, window_radius=window_radius)

    # Both coordinates must be refined, otherwise the frame has no centre
    if not (np.isfinite(x_cc) and np.isfinite(y_cc)):
        return np.nan, np.nan

    return x_cc, y_cc
