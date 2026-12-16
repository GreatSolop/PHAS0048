"""
Radial intensity profiles and the feature representations used for matching.

Derived from legacy_code/tracking_2/modular_profile_builder.py (same steps, with
`radial_grid` for the uniform grid of `r_gen` and `radial_profile_bilinear` for
`radial_profile_cv2`), modular_feature_transform.py (features) and
modular_tethered_track.py (offsets), computed in float64 with the exact bilinear
interpolation described in `bilinear_sample`.
"""

import math
from dataclasses import dataclass

import numpy as np

__all__ = [
    "FEATURES",
    "OFFSET_MODES",
    "ProfileSettings",
    "bilinear_sample",
    "check_circle_geometry",
    "make_circle_maps",
    "radial_grid",
    "radial_profile",
    "radial_profile_bilinear",
    "subtract_profile_offset",
    "transform_profile",
]

# -----------------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------------

# Profile representations: raw intensity, first and second radial differences
FEATURES = ("raw", "d1", "d2")

# Per-profile constant offsets that can be subtracted before matching
OFFSET_MODES = ("none", "median", "mean")


# -----------------------------------------------------------------------------
# Sampling settings and radial grid
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class ProfileSettings:
    """
    Define the sampling of radial profiles, and hence of the LUT built from them.

    Changing any of these values changes the profiles, so a LUT must be built
    with the same settings that are used for tracking.

    Attributes
    ----------
    dr_px : float, default 0.15
        Radial sampling step in pixels.
    n_angles : int, default 64
        Number of equally spaced angles per circle.
    margin_px : float, default 5.0
        Clearance in pixels between the outermost circle and the ROI edge for a
        bead at the ROI centre. Sets the outer radius when `r_max_px` is `None`
        and limits an explicit `r_max_px`.
    r_max_px : float, optional
        Explicit outer radius in pixels (for example to truncate the profile);
        must not exceed 0.5 * (side - 1) - margin_px, with side the ROI side in
        pixels.
    """

    dr_px: float = 0.15
    n_angles: int = 64
    margin_px: float = 5.0
    r_max_px: float | None = None

    def __post_init__(self) -> None:
        """Check that the settings are valid."""
        # Radial step: a positive, finite number of pixels
        if not (
            isinstance(self.dr_px, (int, float)) and math.isfinite(self.dr_px) and self.dr_px > 0
        ):
            raise ValueError(f"dr_px must be a positive finite number; got {self.dr_px!r}")

        # Angles per circle: a positive integer (a bool is refused)
        if (
            isinstance(self.n_angles, bool)
            or int(self.n_angles) != self.n_angles
            or self.n_angles < 1
        ):
            raise ValueError(f"n_angles must be a positive integer; got {self.n_angles!r}")

        # Margin: zero or more pixels
        if not (math.isfinite(self.margin_px) and self.margin_px >= 0):
            raise ValueError(f"margin_px must be a non-negative number; got {self.margin_px!r}")

        # Explicit outer radius: positive and finite (None selects the default radius)
        if self.r_max_px is not None and not (math.isfinite(self.r_max_px) and self.r_max_px > 0):
            raise ValueError(f"r_max_px must be positive and finite; got {self.r_max_px!r}")

    def radius_limit(self, roi_shape: tuple[int, int]) -> float:
        """
        Compute the largest permitted outer radius for a square ROI.

        Parameters
        ----------
        roi_shape : (H, W) tuple of int
            ROI shape in pixels; the ROI must be square (H == W).

        Returns
        -------
        limit : float
            0.5 * (H - 1) - margin_px, in pixels: the radius of the largest circle
            that stays at least `margin_px` pixels inside the ROI when the bead is
            at the ROI centre. It is zero or negative when the ROI is too small
            for the margin (`outer_radius` then raises).

        Raises
        ------
        ValueError
            If the ROI is not square.
        """
        H, W = (int(v) for v in roi_shape)

        # Radial profiles are defined on a square ROI only
        if H != W:
            raise ValueError(
                f"radial profiles require a square ROI; got {H}x{W} pixels. "
                "Crop the bead ROI to a square (as in the ImageJ preparation step)."
            )

        # Distance (H - 1) / 2 from the ROI centre to the outermost pixel centres,
        # less the margin
        return 0.5 * (H - 1) - self.margin_px

    def outer_radius(self, roi_shape: tuple[int, int]) -> float:
        """
        Compute the outer sampling radius for a square ROI.

        By default (`r_max_px` is `None`) this is the limit of `radius_limit`,
        0.5 * (side - 1) - margin_px: the radius of the largest circle that stays
        at least `margin_px` pixels inside a square ROI when the bead is at the
        ROI centre. An explicit `r_max_px` can truncate the profile but not
        extend it.

        Parameters
        ----------
        roi_shape : (H, W) tuple of int
            ROI shape in pixels; the ROI must be square (H == W).

        Returns
        -------
        r_max : float
            Outer radius in pixels.

        Raises
        ------
        ValueError
            If the ROI is not square, is too small for the margin, or is too small
            for an explicit `r_max_px`.
        """
        limit = self.radius_limit(roi_shape)

        # The margin must leave a positive radius
        if limit <= 0:
            raise ValueError(
                f"ROI of {roi_shape[0]}x{roi_shape[1]} pixels is too small for a margin of "
                f"{self.margin_px} px"
            )

        # Default: the largest radius the ROI and margin allow (no truncation)
        if self.r_max_px is None:
            return limit

        # An explicit radius may truncate the profile but not extend it
        # (1e-6 px tolerance, as for max(r) in the reference implementation)
        if self.r_max_px > limit + 1e-6:
            raise ValueError(
                f"r_max_px={self.r_max_px} exceeds the limit {limit:.3f} px for a "
                f"{roi_shape[0]}x{roi_shape[1]} ROI with margin {self.margin_px} px"
            )

        return float(self.r_max_px)

    def radii(self, roi_shape: tuple[int, int]) -> np.ndarray:
        """
        Build the radial grid for a square ROI.

        Parameters
        ----------
        roi_shape : (H, W) tuple of int
            ROI shape in pixels; the ROI must be square (H == W).

        Returns
        -------
        r : (n_r,) np.ndarray of float64
            Radii in pixels, 0, dr_px, 2 dr_px, ... up to `outer_radius` (see
            `radial_grid`), with n_r >= 3.

        Raises
        ------
        ValueError
            If the ROI is not square or too small (see `outer_radius`), or the
            grid has fewer than three radii.
        """
        # Uniform grid from 0 to the outer radius
        r = radial_grid(self.outer_radius(roi_shape), self.dr_px)

        # A profile needs at least three radii
        if r.size < 3:
            raise ValueError(
                f"the radial grid has only {r.size} radii; use a smaller dr_px or a larger "
                "outer radius"
            )

        return r


def radial_grid(r_max_px: float, dr_px: float) -> np.ndarray:
    """
    Build a uniform radial grid from 0 to `r_max_px` inclusive.

    The radii are 0, dr, 2 dr, ... up to the outer radius, with the outer radius
    appended when it is not already on the grid. This is identical to the
    reference implementation's `r_gen("u", ...)` (uniform mode, endpoint
    included).

    Parameters
    ----------
    r_max_px : float
        Outer radius in pixels (> 0).
    dr_px : float
        Radial step in pixels (> 0).

    Returns
    -------
    r : (n_r,) np.ndarray of float64
        Radii in pixels, strictly increasing: 0, dr, 2 dr, ... up to `r_max_px`,
        with `r_max_px` appended if the last grid point is not (numerically)
        equal to it.

    Raises
    ------
    ValueError
        If `r_max_px` or `dr_px` is not positive and finite.
    """
    if not (math.isfinite(r_max_px) and r_max_px > 0):
        raise ValueError(f"r_max_px must be positive and finite; got {r_max_px!r}")
    if not (math.isfinite(dr_px) and dr_px > 0):
        raise ValueError(f"dr_px must be positive and finite; got {dr_px!r}")

    # Uniform grid 0, dr, 2 dr, ... (the stop r_max + dr lets the grid reach r_max)
    r = np.arange(0.0, r_max_px + dr_px, dr_px, dtype=np.float64)

    # Drop the points beyond r_max
    r = r[r <= r_max_px]

    # Include r_max exactly, unless the last grid point already matches it
    if r.size == 0 or not np.isclose(r[-1], r_max_px):
        r = np.append(r, r_max_px)

    # Sorted, unique radii
    return np.unique(r)


# -----------------------------------------------------------------------------
# Bilinear interpolation
# -----------------------------------------------------------------------------


def _reflect101(index, n):
    """Map integer pixel indices into [0, n) with reflect-101 borders."""
    # A single pixel is its own mirror image
    if n == 1:
        return np.zeros_like(index)

    # Reflect-101 mirrors about the first and last pixels without repeating them,
    #   ... 2 1 | 0 1 2 ... n-1 | n-2 n-3 ...
    # so the indices repeat with period 2 (n - 1) and are symmetric about 0
    period = 2 * (n - 1)
    index = np.abs(index) % period

    # The second half of each period runs back down from n - 2
    return np.where(index >= n, period - index, index)


def bilinear_sample(image: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    Compute bilinearly interpolated intensities at real-valued pixel coordinates.

    Parameters
    ----------
    image : (H, W) array-like
        Intensities, any real dtype; converted to float64.
    x, y : array-like of float, same shape
        Column (x) and row (y) coordinates in pixels, with pixel centres at
        integer coordinates.

    Returns
    -------
    values : np.ndarray of float64, same shape as `x`
        Interpolated intensities. Neighbours outside the image are mirrored with
        the reflect-101 rule (... 2 1 | 0 1 2 ... n-1 | n-2 ...).

    Notes
    -----
    The reflect-101 rule is OpenCV's BORDER_REFLECT_101, the border mode with
    which the reference implementation called `cv2.remap`.

    The interpolation is computed exactly in float64. The historical code used
    `cv2.remap` on float32 images: OpenCV 4.x evaluates that with sample
    coordinates rounded to 1/32 pixel, OpenCV 5.x without rounding, so the
    historical profiles depended slightly on the installed OpenCV version. This
    implementation is independent of OpenCV and matches the unrounded result.
    """
    img = np.asarray(image, dtype=np.float64)
    H, W = img.shape

    # Top-left neighbour (x0, y0) of each sample, and the fractional offsets from it
    x0f = np.floor(x)
    y0f = np.floor(y)
    fx = x - x0f
    fy = y - y0f
    x0 = x0f.astype(np.intp)
    y0 = y0f.astype(np.intp)

    # Pixel (row, col) of the image is flat[row * W + col]
    flat = img.ravel()

    # Neighbour values: v00 at (y0, x0), v01 at (y0, x0 + 1),
    # v10 at (y0 + 1, x0) and v11 at (y0 + 1, x0 + 1)
    if x0.min() >= 0 and y0.min() >= 0 and x0.max() < W - 1 and y0.max() < H - 1:
        # Fast path: all four neighbours lie inside the image, where reflect-101
        # leaves the indices unchanged, so index directly (same values as the
        # general branch, without the border arithmetic)
        i00 = y0 * W + x0
        v00, v01 = flat[i00], flat[i00 + 1]
        v10, v11 = flat[i00 + W], flat[i00 + W + 1]
    else:
        # Some neighbours lie outside the image: mirror them back inside
        xa = _reflect101(x0, W)
        xb = _reflect101(x0 + 1, W)
        ya = _reflect101(y0, H) * W  # row offsets in flat
        yb = _reflect101(y0 + 1, H) * W
        v00, v01 = flat[ya + xa], flat[ya + xb]
        v10, v11 = flat[yb + xa], flat[yb + xb]

    # Interpolate along x on the upper and lower rows, then along y between them
    top = v00 * (1.0 - fx) + v01 * fx
    bottom = v10 * (1.0 - fx) + v11 * fx

    return top * (1.0 - fy) + bottom * fy


# -----------------------------------------------------------------------------
# Radial profile
# -----------------------------------------------------------------------------


def check_circle_geometry(r: np.ndarray, n_angles: int) -> tuple[np.ndarray, int]:
    """
    Check the radii and the number of angles used for circular sampling.

    Parameters
    ----------
    r : (n_r,) array-like
        Radii in pixels: finite, non-negative and strictly increasing.
    n_angles : int
        Number of angles uniformly spaced on [0, 2*pi).

    Returns
    -------
    r : (n_r,) np.ndarray of float64
        The radii as a float64 array.
    n_angles : int
        The number of angles as a Python int.

    Raises
    ------
    ValueError
        If the radii or the number of angles are invalid.
    """
    r = np.asarray(r, dtype=np.float64)

    # Radii: a non-empty 1D array of finite, non-negative values
    if r.ndim != 1 or r.size == 0:
        raise ValueError("radii must be a non-empty 1D array")
    if not np.all(np.isfinite(r)) or np.any(r < 0):
        raise ValueError("radii must be finite and non-negative")

    # Enforce sorted + unique (do not silently sort or remove duplicates)
    if np.any(np.diff(r) <= 0):
        raise ValueError("radii must be strictly increasing")

    # Angles: a positive integer (a bool is refused)
    if isinstance(n_angles, bool) or int(n_angles) != n_angles or n_angles < 1:
        raise ValueError(f"n_angles must be a positive integer; got {n_angles!r}")

    return r, int(n_angles)


def make_circle_maps(
    x0: float, y0: float, r: np.ndarray, n_angles: int
) -> tuple[np.ndarray, np.ndarray]:
    """
    Create coordinate maps (map_x, map_y) for circular sampling around a
    sub-pixel centre.

    Coordinate convention
    ---------------------
    - Pixel centres are at integer coordinates, as in `lateral`: the centre of
      pixel img[0, 0] is (x, y) = (0, 0), x is the column and y the row index.
    - x increases to the right, y increases downward (image coordinates).
    - Angles are defined in image coordinates:
        theta = 0      -> +x (right)
        theta = +pi/2  -> +y (down)

    Sampling layout
    ---------------
    Output maps have shape (n_r, n_angles):
      - each row corresponds to one radius r[i]
      - each column corresponds to one angle theta[k] = 2*pi*k / n_angles
    A radial profile is the average across angles: I(r[i]) = mean_k samples[i, k].

    Parameters
    ----------
    x0, y0 : float
        Sub-pixel centre in pixels (x = column, y = row).
    r : (n_r,) array-like
        Radii in pixels (finite, non-negative, strictly increasing), e.g. from
        `ProfileSettings.radii`.
    n_angles : int
        Number of angles uniformly spaced on [0, 2*pi).

    Returns
    -------
    map_x, map_y : (n_r, n_angles) np.ndarray of float64
        Column (x) and row (y) coordinates of every sample.

    Raises
    ------
    ValueError
        If the radii or `n_angles` are invalid, or the centre is not finite.
    """
    # Check the radii, the number of angles and the centre
    r, n_angles = check_circle_geometry(r, n_angles)
    x0, y0 = float(x0), float(y0)
    if not (np.isfinite(x0) and np.isfinite(y0)):
        raise ValueError("the bead centre must be finite to sample a radial profile")

    # Angles uniformly spaced on [0, 2*pi)
    theta = np.linspace(0.0, 2.0 * np.pi, n_angles, endpoint=False)  # (n_angles,)

    cos_t = np.cos(theta)[None, :]  # (1, n_angles)
    sin_t = np.sin(theta)[None, :]  # (1, n_angles)

    rr = r[:, None]  # (n_r, 1)

    # Sample coordinates: x = x0 + r cos(theta), y = y0 + r sin(theta)
    map_x = x0 + rr * cos_t  # (n_r, n_angles)
    map_y = y0 + rr * sin_t  # (n_r, n_angles)

    return map_x, map_y


def radial_profile_bilinear(
    img: np.ndarray, map_x: np.ndarray, map_y: np.ndarray
) -> tuple[np.ndarray, bool]:
    """
    Compute a 1D radial intensity profile I(r) from a single 2D frame using
    exact bilinear interpolation.

    Parameters
    ----------
    img : (H, W) array-like
        Input image (single frame), any real dtype; converted to float64.
    map_x, map_y : (n_r, n_angles) array-like
        Coordinate maps from `make_circle_maps`.

    Returns
    -------
    I_r : (n_r,) np.ndarray of float64
        Radial profile: mean interpolated intensity at each radius (average over
        angles).
    inside : bool
        True if every sample's interpolation footprint lies inside the image
        (no mirrored border pixels contribute). Callers use it to flag frames
        whose profile includes mirrored pixels.
    """
    img = np.asarray(img, dtype=np.float64)
    if img.ndim != 2:
        raise ValueError(f"expected a 2D image; got shape {img.shape}")
    map_x = np.asarray(map_x, dtype=np.float64)
    map_y = np.asarray(map_y, dtype=np.float64)

    # Every sample is inside if all coordinates lie in [0, W - 1] x [0, H - 1]
    H, W = img.shape
    inside = bool(
        map_x.min() >= 0.0 and map_y.min() >= 0.0 and map_x.max() <= W - 1 and map_y.max() <= H - 1
    )

    # Bilinear interpolation at all requested coordinates (reflect-101 borders)
    samples = bilinear_sample(img, map_x, map_y)  # (n_r, n_angles)

    # Average across angles (columns) to get I(r) per radius (row)
    I_r = samples.mean(axis=1)

    return I_r, inside


def radial_profile(
    frame: np.ndarray,
    centre: tuple[float, float],
    radii: np.ndarray,
    n_angles: int = 64,
) -> np.ndarray:
    """
    Compute the radial intensity profile of a frame about a bead centre.

    Pipeline
    --------
    1) Check the radii and `n_angles` (`check_circle_geometry`), then the image.
    2) Coordinates of n_angles points on each circle (`make_circle_maps`).
    3) Bilinear interpolation of the pixel values at these points, averaged over
       angles (`radial_profile_bilinear`). For a bead centred at (x_c, y_c):

         I(r_j) = (1 / n_angles) * sum_k I(x_c + r_j cos(theta_k), y_c + r_j sin(theta_k))

       with theta_k = 2 pi k / n_angles for k = 0 .. n_angles - 1.

    Parameters
    ----------
    frame : (H, W) array-like
        ROI intensities; converted to float64.
    centre : (x, y) tuple of float
        Bead centre (x_c, y_c) in pixels (x = column, y = row), in the
        convention of `lateral` (e.g. from `track_bead_1dcc`).
    radii : (n_r,) array-like
        Radii r_j in pixels, e.g. from `ProfileSettings.radii`.
    n_angles : int, default 64
        Angular samples per circle.

    Returns
    -------
    I_r : (n_r,) np.ndarray of float64
        Mean bilinearly interpolated intensity on each circle.

    Raises
    ------
    ValueError
        If the radii, `n_angles` or the image shape are invalid, or the centre is
        not finite.

    Notes
    -----
    Samples whose interpolation footprint extends beyond the ROI use mirrored
    pixels (reflect-101, as in the reference implementation; see
    `bilinear_sample`). `radial_profile_bilinear` reports such frames so that
    callers can flag them; this function does not.
    """
    # --- 1) Check the sampling geometry, then the image ---
    radii, n_angles = check_circle_geometry(radii, n_angles)
    img = np.asarray(frame, dtype=np.float64)
    if img.ndim != 2:
        raise ValueError(f"expected a 2D image; got shape {img.shape}")

    # --- 2) Circle coordinates about the centre ---
    x0, y0 = (float(v) for v in centre)
    map_x, map_y = make_circle_maps(x0, y0, radii, n_angles)

    # --- 3) Interpolate and average over angles ---
    I_r, _ = radial_profile_bilinear(img, map_x, map_y)

    return I_r


# -----------------------------------------------------------------------------
# Feature transforms and offsets
# -----------------------------------------------------------------------------


def transform_profile(profiles: np.ndarray, feature: str) -> np.ndarray:
    """
    Transform a profile (1D) or LUT profile stack (2D) into a feature space.

    Pipeline
    --------
    1) Check the input: a profile (1D) or LUT stack (2D) with at least two
       radial samples, converted to float64.
    2) Feature transform along the radius (last axis): raw / d1 / d2.

    Parameters
    ----------
    profiles : (n_r,) or (n_levels, n_r) array-like
        Input profile (1D) or LUT stack (2D), radius along the last axis.
    feature : {"raw", "d1", "d2"}
        - "raw": the intensities, unchanged.
        - "d1": first derivative with respect to the radial sample index.
        - "d2": second derivative (gradient of gradient).

    Returns
    -------
    y : np.ndarray of float64
        Transformed output with the same shape as `profiles`:
        - (n_r,) -> (n_r,)
        - (n_levels, n_r) -> (n_levels, n_r)

    Raises
    ------
    ValueError
        If `profiles` is not 1D or 2D with at least two radial samples, or
        `feature` is not one of `FEATURES`.

    Notes
    -----
    Derivatives are taken with respect to the radial sample index (deriv_wrt
    "index" in modular_feature_transform.py) with `numpy.gradient`: central
    differences inside, one-sided differences at the ends. A 2D stack is
    transformed in one call along its last axis, which gives the same values as
    transforming row by row. No smoothing is applied.
    """
    p = np.asarray(profiles, dtype=np.float64)
    if p.ndim not in (1, 2) or p.shape[-1] < 2:
        raise ValueError("profiles must be 1D or 2D with at least two radial samples")

    # Raw intensities, unchanged
    if feature == "raw":
        return p

    # First derivative along the radius (last axis)
    if feature == "d1":
        return np.gradient(p, axis=-1)

    # Second derivative: gradient of gradient
    if feature == "d2":
        return np.gradient(np.gradient(p, axis=-1), axis=-1)

    raise ValueError(f"feature must be one of {FEATURES}; got {feature!r}")


def subtract_profile_offset(profiles: np.ndarray, offset_mode: str) -> np.ndarray:
    """
    Subtract a scalar offset (the median or the mean) from each profile.

    Parameters
    ----------
    profiles : (n_r,) or (n_levels, n_r) array-like
        Input profile or LUT stack, radius along the last axis.
    offset_mode : {"none", "median", "mean"}
        Offset estimator. With "none" the profiles are returned unchanged (as
        float64).

    Returns
    -------
    out : np.ndarray of float64
        Offset-subtracted profile(s), same shape as `profiles`.

    Raises
    ------
    ValueError
        If `offset_mode` is not one of `OFFSET_MODES`.

    Notes
    -----
    In tracking the offset is subtracted before the feature transform
    (`transform_profile`), as in modular_tethered_track.py.

    NCC standardises each profile, so a constant offset leaves NCC scores
    unchanged (up to rounding); it does affect L1, L2 and cosine matching, and it
    makes intensities signed, which chi-squared matching does not allow.
    """
    p = np.asarray(profiles, dtype=np.float64)

    # No offset: the profiles as they are
    if offset_mode == "none":
        return p

    # Median of each profile (last axis), kept as a column for broadcasting
    if offset_mode == "median":
        return p - np.median(p, axis=-1, keepdims=True)

    # Mean of each profile
    if offset_mode == "mean":
        return p - np.mean(p, axis=-1, keepdims=True)

    raise ValueError(f"offset_mode must be one of {OFFSET_MODES}; got {offset_mode!r}")
