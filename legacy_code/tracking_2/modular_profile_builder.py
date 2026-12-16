import numpy as np
import cv2
from .modular_xy import track_bead_1dcc

__all__ = [
    "r_gen",
    "radial_profile",
]
def r_gen(mode, r_max, *, include_endpoint=True, dr=1.0, n=200, skew=0.5,
          r_split=None, dr1=0.25, dr2=1.0, r_list=None):
    """
    Generate a 1D array of radii r (pixels) on [0, r_max].

    Modes
    -----
    mode="u"  (uniform):
        r = 0, dr, 2dr, ... up to r_max (optionally include r_max exactly)

    mode="e"  (exponential / skewed):
        Returns exactly n radii between 0 and r_max (endpoints included if include_endpoint=True).
        skew in [-1, 1]:
            skew > 0  -> denser near r=0
            skew < 0  -> denser near r=r_max
            skew = 0  -> close to uniform

    mode="p"  (piecewise):
        Uniform step dr1 up to r_split, then uniform step dr2 up to r_max.
        If r_split is None, uses r_max/3.

    mode="c"  (custom):
        Uses r_list (filtered to [0, r_max]), then sorts and removes duplicates.
        Endpoints are enforced if include_endpoint=True.

    Parameters
    ----------
    r_max : float
        Maximum radius.
    include_endpoint : bool
        If True, ensure 0 and r_max are included.
    dr : float
        Uniform step for mode="u".
    n : int
        Number of radii for mode="e" (exact output length).
    skew : float
        Skew strength for mode="e", in [-1, 1].
    r_split : float or None
        Split point for mode="p".
    dr1, dr2 : float
        Steps for mode="p".
    r_list : array-like or None
        Radii for mode="c".

    Returns
    -------
    r : (M,) np.ndarray
        Sorted, unique radii in [0, r_max].
        For mode="e", M == n exactly.
    """
    mode = mode.lower()

    if mode == "u":
        r = np.arange(0.0, r_max + dr, dr, dtype=float)
        r = r[r <= r_max]
        if include_endpoint and (r.size == 0 or not np.isclose(r[-1], r_max)):
            r = np.append(r, r_max)


    elif mode == "e":
        # Wide-range skew control: skew in ~[-100, 100] gives usable gradual changes.
        # p grows slowly with |skew| so you get lots of control.
        skew_scale = 40.0   # bigger => more gentle
        curve = 2.0         # 2 = gentle near 0; 1 = more sensitive; 3 = even gentler
        p_cap = 12.0        # safety cap; raise for stronger extreme clumping

        a = abs(skew) / skew_scale
        p = 1.0 + (a ** curve)
        if p > p_cap:
            p = p_cap

        t = np.linspace(0.0, 1.0, n, endpoint=include_endpoint, dtype=np.float32)

        # Always generate with "positive" warp (dense near 0)
        s = t ** np.float32(p)
        r = (r_max * s).astype(np.float32, copy=False)

        # For negative skew, mirror so density is near r_max
        if skew < 0:
            r = np.float32(r_max) - r[::-1]

        if include_endpoint:
            r[0]  = np.float32(0.0)
            r[-1] = np.float32(r_max)

        # Robust duplicate-proofing in float32 without changing n:
        # ensure strict monotonic increase using next representable float32
        for i in range(1, n):
            if r[i] <= r[i - 1]:
                r[i] = np.nextafter(r[i - 1], np.float32(np.inf))

        # Re-apply endpoint (and keep inside bounds)
        if include_endpoint:
            r[0]  = np.float32(0.0)
            r[-1] = np.float32(r_max)


    elif mode == "p":
        if r_split is None:
            r_split = r_max / 3.0
        r_a = np.arange(0.0, r_split + dr1, dr1, dtype=float)
        r_b = np.arange(r_split, r_max + dr2, dr2, dtype=float)
        r = np.unique(np.concatenate([r_a, r_b]))
        r = r[r <= r_max]
        if include_endpoint:
            r = np.unique(np.append(r, [0.0, r_max]))

    elif mode == "c":
        if r_list is None:
            raise ValueError("mode='c' requires r_list.")
        r = np.asarray(r_list, dtype=float)
        r = r[(r >= 0.0) & (r <= r_max)]
        if include_endpoint:
            r = np.append(r, [0.0, r_max])
        r = np.unique(r)

    else:
        raise ValueError("mode must be one of: 'u', 'e', 'p', 'c'.")

    if mode != "e":
        r = np.unique(r)
    return r

def make_circle_maps(x0, y0, r, n_angles):
    """
    Create OpenCV-friendly coordinate maps (map_x, map_y) for circular sampling
    around a subpixel center.

    Coordinate convention
    ---------------------
    - Pixel centers are at integer coordinates.
    - x increases to the right.
    - y increases downward (image coordinates).
    - Angles are defined in image coordinates:
        theta = 0      -> +x (right)
        theta = +pi/2  -> +y (down)

    Sampling layout
    ---------------
    Output maps have shape (n_r, n_angles):
      - each row corresponds to one radius r[i]
      - each column corresponds to one angle theta[k]
    This is ideal for cv2.remap, and for reducing to a radial profile by
    averaging across angles: I(r[i]) = mean_k samples[i, k].

    Parameters
    ----------
    x0, y0 : float
        Subpixel center position.
    r : array-like
        1D radii (pixels). Typically from r_gen(...).
    n_angles : int
        Number of angles uniformly spaced on [0, 2*pi).

    Returns
    -------
    map_x : (n_r, n_angles) np.ndarray, dtype float32
        X-coordinate map for cv2.remap.
    map_y : (n_r, n_angles) np.ndarray, dtype float32
        Y-coordinate map for cv2.remap.
    """
    r = np.asarray(r, dtype=np.float32)  # shape (n_r,)
    theta = np.linspace(0.0, 2.0 * np.pi, n_angles, endpoint=False, dtype=np.float32)  # (n_angles,)

    cos_t = np.cos(theta)[None, :]  # (1, n_angles)
    sin_t = np.sin(theta)[None, :]  # (1, n_angles)

    rr = r[:, None]  # (n_r, 1)

    map_x = (x0 + rr * cos_t).astype(np.float32)  # (n_r, n_angles)
    map_y = (y0 + rr * sin_t).astype(np.float32)  # (n_r, n_angles)

    return map_x, map_y

def radial_profile_cv2(img, map_x, map_y, *, border_mode=cv2.BORDER_REFLECT_101, border_value=0.0):
    """
    Compute a 1D radial intensity profile I(r) from a single 2D frame using OpenCV bilinear interpolation.

    Parameters
    ----------
    img : 2D np.ndarray
        Input image (single frame), any numeric dtype.
    map_x, map_y : np.ndarray
        Coordinate maps for cv2.remap, same shape (n_r, n_angles), typically float32.
        Each entry specifies an (x, y) location in the input image to sample.
    border_mode : int, default cv2.BORDER_REFLECT_101
        OpenCV border handling mode used by cv2.remap if any coordinates fall out of bounds.
    border_value : float, default 0.0
        Fill value used only if border_mode == cv2.BORDER_CONSTANT.

    Returns
    -------
    I_r : (n_r,) np.ndarray, dtype float32
        Radial profile: mean intensity at each radius (average over angles).
    samples : (n_r, n_angles) np.ndarray, dtype float32
        The raw interpolated samples before averaging (useful for debugging).
    """
    # Interpolate in float32 for stable math
    img_f = img.astype(np.float32, copy=False)

    # Ensure maps are float32 (OpenCV-friendly)
    map_x_f = map_x.astype(np.float32, copy=False)
    map_y_f = map_y.astype(np.float32, copy=False)

    # Bilinear interpolation at all requested coordinates
    samples = cv2.remap(
        img_f,
        map_x_f,
        map_y_f,
        interpolation=cv2.INTER_LINEAR,
        borderMode=border_mode,
        borderValue=float(border_value),
    )

    # Average across angles (columns) to get I(r) per radius (row)
    I_r = samples.mean(axis=1)

    return I_r, samples


def radial_profile(
    frame,
    r,
    *,
    margin=1.0,
    n_angles=64,
    border_mode=cv2.BORDER_REFLECT_101,
    border_value=0.0,
    return_center=False,
    return_r=False,
    return_samples=False,
):
    """
    Compute a 1D radial intensity profile I(r) from a single 2D square ROI frame.

    This version is designed for strict LUT compatibility:
      - `r` must be provided (no internal r generation)
      - a fixed r_max is derived only from ROI size and `margin` (independent of tracked center)
      - raises if max(r) exceeds this fixed r_max (no clipping)

    Parameters
    ----------
    frame : array-like
        2D square ROI frame (H, W) with H == W. Converted to float32 internally.
    r : array-like
        1D radii (pixels). Must be strictly increasing, finite, and >= 0.
    margin : float, default 1.0
        Safety margin used to define the fixed maximum radius:
        r_max_fixed = 0.5*(ROI_SIDE - 1) - margin.
    n_angles : int, default 64
        Number of angles used to sample each radius (uniform on [0, 2*pi)).
    border_mode : int, default cv2.BORDER_REFLECT_101
        OpenCV border mode passed to cv2.remap.
        Note: with reflected border modes, if the tracked center is near an edge, some samples may come from reflected pixels.
    border_value : float, default 0.0
        Used only if border_mode == cv2.BORDER_CONSTANT.
    return_center : bool, default False
        If True, also return (x0, y0).
    return_r : bool, default False
        If True, also return the radii array `r` (float32).
    return_samples : bool, default False
        If True, also return the raw samples array of shape (n_r, n_angles).

    Returns
    -------
    I_r : (n_r,) np.ndarray, dtype float32
        Radial profile (mean over angles for each radius).
    r : (n_r,) np.ndarray, dtype float32
        Returned if return_r=True.
    center : tuple of float
        (x0, y0) returned if return_center=True.
    samples : (n_r, n_angles) np.ndarray, dtype float32
        Returned if return_samples=True.
    """
    img = np.asarray(frame, dtype=np.float32)

    # Require 2D only
    if img.ndim == 3:
        raise ValueError(f"frame must be 2D (H, W); got 3D with shape {img.shape}")
    elif img.ndim != 2:
        raise ValueError(f"frame must be 2D (H, W); got ndim={img.ndim} with shape {img.shape}")

    # Getting ROI size
    H, W = img.shape[:2]
    if H != W:
        raise ValueError(
            f"radial_profile expects a square ROI, got {H}x{W}. "
            f"Either crop to a square ROI, or adapt the definition of r_max_fixed."
        )

    ROI_SIDE = H  # infer from frame size

    # 1) Fixed maximum radius based only on ROI geometry (independent of x0,y0 jitters)
    r_max_fixed = 0.5 * (ROI_SIDE - 1) - float(margin)
    if r_max_fixed < 0:
        r_max_fixed = 0.0

    # 2) Center from track_bead_1dcc
    x0, y0 = track_bead_1dcc(img)

    # 3) Radii: MUST be provided and checked
    if r is None:
        raise ValueError("`r` must be provided for strict LUT compatibility.")
    r = np.asarray(r, dtype=np.float32)
    if r.ndim != 1 or r.size == 0:
        raise ValueError("`r` must be a non-empty 1D array.")
    if np.any(~np.isfinite(r)):
        raise ValueError("`r` must contain only finite values.")
    if np.any(r < 0):
        raise ValueError("`r` must contain only non-negative radii.")
    # Enforce sorted + unique (don’t silently sort/unique)
    if np.any(np.diff(r) <= 0):
        raise ValueError("`r` must be strictly increasing (sorted, unique).")
    # For strict LUT comparability, we don't want silent clipping.
    if float(r.max()) > float(r_max_fixed) + 1e-6:
        raise ValueError(
            f"max(r)={float(r.max()):.3f} exceeds fixed r_max={float(r_max_fixed):.3f} "
            f"(ROI_SIDE={ROI_SIDE}, margin={margin})."
        )
    
    # 4) Coordinate maps
    map_x, map_y = make_circle_maps(x0, y0, r, n_angles)

    # 5) Interpolate + average
    I_r, samples = radial_profile_cv2(
        img, map_x, map_y, border_mode=border_mode, border_value=border_value
    )

    # 6) outputs
    out = (I_r,)
    if return_r:
        out += (r,)
    if return_center:
        out += ((x0, y0),)
    if return_samples:
        out += (samples,)

    return out[0] if len(out) == 1 else out


# Use cases
# I_r= radial_profile(frame0, r=r)
