import numpy as np

__all__ = [
    "track_bead_com",
    "track_bead_1dcc",
]

def preprocess_frame(img, decimate_value=3, alpha_factor=3.2):
    """
    Preprocess a 2D image
    Parameters
    ----------
    img : 2D numpy array
        Input frame to preprocess.
    decimate_value : int
        How much to reduce resolution.
        Example: 3 means keep every 3rd pixel in x and y.
    alpha_factor : float
        The constant used to compute the threshold alpha (mean/alpha_factor).

    Returns
    -------
    processed : 2D numpy array
    """

    # Decimate
    # Only apply if decimate_value > 1
    if decimate_value > 1:
        img = img[::decimate_value, ::decimate_value]

    # Mean of all pixels
    mean_val = img.mean(dtype=np.float32)

    # Subtract mean
    img = img - mean_val

    # Take modulus (absolute value)
    img = np.abs(img)

    # Compute alpha threshold
    alpha = mean_val / np.float32(alpha_factor)

    # Zero out values below alpha
    img[img < alpha] = np.float32(0)

    return img

def compute_center_of_mass(img, decimation_factor=3):
    """
    Compute the intensity-weighted center of mass (CoM) of a 2D image.

    Coordinates are returned in FULL-RESOLUTION pixel units

    Parameters
    ----------
    img : 2D numpy array
        Preprocessed image
    decimation_factor : int, optional
        Decimation factor used when creating `img`.
        - Use 1 if no decimation.
        - Use d if img = full_image[::d, ::d].

    Returns
    -------
    x_cm_full : float
        CoM x-position in pixels from the LEFT of the original full image.
    y_cm_full : float
        CoM y-position in pixels from the TOP of the original full image.
    """
    # Create index grids: y_indices and x_indices match the shape of img
    # y_indices[y, x] = y coordinate, x_indices[y, x] = x coordinate
    y_indices, x_indices = np.indices(img.shape, dtype=np.float32)

    # Total "mass" = sum of all intensities
    total_mass = img.sum(dtype=np.float32)

    if not np.isfinite(total_mass) or total_mass <= 0:
        # If the image is completely zero, CoM is undefined.
        # return NaNs.
        return np.nan, np.nan


    # Center of mass in DECIMATED coordinates
    x_cm_dec = (img * x_indices).sum(dtype=np.float32) / total_mass
    y_cm_dec = (img * y_indices).sum(dtype=np.float32) / total_mass

    # Scale back up to FULL-RESOLUTION pixel coordinates
    x_cm_full = x_cm_dec * decimation_factor
    y_cm_full = y_cm_dec * decimation_factor

    return x_cm_full, y_cm_full

def extract_xy_strips(img, x_est, y_est, strip_width=7):
    """
    Extract x- and y-strips around a (x_est, y_est) estimate.

    Parameters
    ----------
    img : 2D np.ndarray
        The image (e.g. your 32-bit frame).
    x_est, y_est : float
        Estimated coordinates (x = columns, y = rows).
    strip_width : int
        Total strip width in pixels (e.g. 7).

    Returns
    -------
    x_strip : 2D np.ndarray
        Strip used to refine x, shape ~ (strip_width, img.shape[1]).
    y_strip : 2D np.ndarray
        Strip used to refine y, shape ~ (img.shape[0], strip_width).
    """

    # Rows and columns of image
    n_rows, n_cols = img.shape

    # Round CoM estimates to nearest pixel index
    x0 = int(round(x_est))
    y0 = int(round(y_est))

    half = strip_width // 2

    # ----- x_strip: horizontal strip (for x refinement) -----
    # vary y around y0, keep all x
    y_start = max(0, y0 - half)
    y_end   = min(n_rows, y0 + half + 1)  # +1 because slice end is exclusive
    x_strip = img[y_start:y_end, :]

    # ----- y_strip: vertical strip (for y refinement) -----
    # vary x around x0, keep all y
    x_start = max(0, x0 - half)
    x_end   = min(n_cols, x0 + half + 1)
    y_strip = img[:, x_start:x_end]

    return x_strip, y_strip

def strip_to_profile(strip, axis="x"):
    """
    Convert a 2D strip into a 1D profile by averaging over the narrow 
    dimension, then subtract the median.

    Parameters
    ----------
    strip : 2D np.ndarray
        x_strip or y_strip from extract_xy_strips.
    axis : {"x", "y"}
        "x" -> strip is for refining x (x_strip)
        "y" -> strip is for refining y (y_strip)

    Returns
    -------
    profile : 1D np.ndarray
        Median-subtracted 1D profile.
    """

    # average across the narrow dimension
    if axis == "x":
        profile = strip.mean(axis=0)   # rows → collapse, keep x variation
    elif axis == "y":
        profile = strip.mean(axis=1)   # columns → collapse, keep y variation
    else:
        raise ValueError("axis must be 'x' or 'y'")

    # subtract median
    med = np.median(profile)
    profile = profile - med

    return profile

def refine_coordinate_1d(profile, window_radius=3):
    """
    Given a 1D intensity profile (already median-subtracted),
    use cross-correlation with its mirror + quadratic fit around
    the peak to find a subpixel centre coordinate.

    Parameters
    ----------
    profile : 1D np.ndarray
        Median-subtracted intensity profile.
    window_radius : int
        Number of points on each side of the max CC peak to use
        for the quadratic fit (3 -> 7 points total).

    Returns
    -------
    coord : float
        Estimated centre position in index units (0 .. N-1).
    """
    N = len(profile)

    # cross-correlation with mirror image
    p_mirror = profile[::-1]  # mirrored array

    # full cross-correlation: length = 2N - 1, lags from -(N-1) .. (N-1)
    cc = np.correlate(profile, p_mirror, mode='full')
    lags = np.arange(-N + 1, N)


    # find max in CC and select a small window around it
    idx_max = int(np.argmax(cc))

    i_min = max(0, idx_max - window_radius)
    i_max = min(len(cc), idx_max + window_radius + 1)  # +1 because slice end is exclusive

    x_win = lags[i_min:i_max]   # lag values in window
    y_win = cc[i_min:i_max]     # CC values in window

    # quadratic fit y = a x^2 + b x + c
    a, b, _ = np.polyfit(x_win, y_win, 2)

    # Avoid blowing the vertex of parabola
    a_tol=1e-12
    if not np.isfinite(a) or abs(a) < a_tol:
        raise ValueError(
            f"Quadratic fit is ill-conditioned (a≈0)."
            f"a={a}, b={b}, window_radius={window_radius}, N={N}"
        )

    # vertex of parabola: x_peak = -b / (2a)
    lag_peak = -b / (2 * a)    # subpixel lag where CC is maximal

    # Convert lag to a coordinate along the original profile.
    # For profile vs mirror, centre index is:
    #   coord = (N - 1)/2 + lag_peak / 2
    coord = 0.5 * ((N - 1) + lag_peak)

    return coord

def track_bead_1dcc(
    frame,
    decimation_factor=3,
    alpha_factor=3.2,
    strip_width=7,
    window_radius=3,
):
    """
    Gives centre of frame that is passed through cross-correlation method.

    Parameters
    ----------
    frame : 2D np.ndarray
        Raw frame (e.g. uint8).
    decimation_factor : int
        Passed through to your CoM routine.
    alpha_factor : float
        Passed through to your preprocess_frame/CoM if you use it there.
    strip_width : int
        Width of the x/y strips in pixels (e.g. 7).
    window_radius : int
        Number of CC points on each side of the peak for quadratic fit.
        (3 -> 7 points total, i.e. 6 around the max.)

    Returns
    -------
    x_cc, y_cc : float
        Refined x, y coordinates from the 1DCC method.
    """
    img = np.asarray(frame, dtype=np.float32)

    # Require 2D only
    if img.ndim == 3:
        raise ValueError(f"frame must be 2D (H, W); got 3D with shape {img.shape}")
    elif img.ndim != 2:
        raise ValueError(f"frame must be 2D (H, W); got ndim={img.ndim} with shape {img.shape}")

    # --- CoM stage ---
    # Convert to 32-bit signed + any other preprocessing you add later
    img_proc = preprocess_frame(img, decimate_value=decimation_factor,
                              alpha_factor=alpha_factor)

    # Get CoM estimate (uses img_32 and decimation_factor internally)
    x_cm, y_cm = compute_center_of_mass(img_proc,
                                        decimation_factor=decimation_factor)
    
    # Guard to stop function from crashing as extract_xy_strips will int(round(...))
    if not np.isfinite(x_cm) or not np.isfinite(y_cm):
        return np.nan, np.nan

    # --- 2) Extract strips around CoM estimate ---
    x_strip, y_strip = extract_xy_strips(img, x_cm, y_cm,
                                         strip_width=strip_width)

    # --- 3) Convert strips → 1D profiles (median-subtracted inside) ---
    profile_x = strip_to_profile(x_strip, axis="x")
    profile_y = strip_to_profile(y_strip, axis="y")

    # --- 4) 1DCC refinement on each profile ---
    x_cc = refine_coordinate_1d(profile_x, window_radius=window_radius)
    y_cc = refine_coordinate_1d(profile_y, window_radius=window_radius)

    return x_cc, y_cc

def track_bead_com(
    frame,
    decimation_factor=3,
    alpha_factor=3.2,
):
    """
    Gives centre of frame that is passed through centre of mass method.

    Parameters
    ----------
    img : 2D np.ndarray
        Raw frame (e.g. uint8).
    decimation_factor : int
        Passed through to your CoM routine.
    alpha_factor : float
        Passed through to your preprocess_frame/CoM if you use it there.

    Returns
    -------
    x_com, y_com : float
        x, y coordinates from the COM method.
    """

    img = np.asarray(frame, dtype=np.float32)

    # Require 2D only
    if img.ndim == 3:
        raise ValueError(f"frame must be 2D (H, W); got 3D with shape {img.shape}")
    elif img.ndim != 2:
        raise ValueError(f"frame must be 2D (H, W); got ndim={img.ndim} with shape {img.shape}")

    # --- 1) CoM stage (you already implemented these) ---
    # Convert to 32-bit signed + any other preprocessing you add later
    img_proc = preprocess_frame(img, decimate_value=decimation_factor,
                              alpha_factor=alpha_factor)

    # Get CoM estimate (uses img_32 and decimation_factor internally)
    x_com, y_com = compute_center_of_mass(img_proc,
                                        decimation_factor=decimation_factor)

    return x_com, y_com