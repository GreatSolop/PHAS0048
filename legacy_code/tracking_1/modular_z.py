import numpy as np
import cv2
from .modular_xy import track_bead_1dcc

def compute_r_max(img_shape, x0, y0, margin=1.0):
    """
    Compute a conservative r_max (in pixels) so that full-circle sampling around (x0, y0)
    stays inside the image *with a bilinear-sampling safety margin*.

    Parameters
    ----------
    img_shape : tuple
        Image shape as (H, W).
    x0, y0 : float
        Subpixel center in "imshow convention 1" coordinates (pixel centers at integers).
    margin : float, default 1.0
        Safety buffer in pixels. margin=1.0 is a conservative choice for bilinear interpolation
        that needs a 2x2 neighborhood around each sample point.

    Returns
    -------
    r_max : float
        Maximum usable radius (>= 0).
    """
    H, W = img_shape[:2]

    left   = x0
    right  = (W - 1) - x0
    top    = y0
    bottom = (H - 1) - y0

    r_max = min(left, right, top, bottom) - margin
    return float(max(0.0, r_max))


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
        if include_endpoint and (r.size == 0 or r[-1] != r_max):
            r = np.append(r, r_max)

    elif mode == "e":
        # Map |skew| to power in [1, 10] for a simple "strength" scale
        p = 1.0 + 9.0 * abs(skew)
        t = np.linspace(0.0, 1.0, n, dtype=float)
        if skew > 0:
            s = t**p
        elif skew < 0:
            s = 1.0 - (1.0 - t)**p
        else:
            s = t
        r = r_max * s
        if include_endpoint:
            r[0] = 0.0
            r[-1] = r_max

        # remove duplicates (rare, but keeps the "no duplicates" promise)
        r = np.unique(r)
        if r.size != n:
            raise ValueError("Duplicate radii produced in exponential mode; reduce n or |skew|.")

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
        r = np.asarray(r_list, dtype=float)
        r = r[(r >= 0.0) & (r <= r_max)]
        if include_endpoint:
            r = np.append(r, [0.0, r_max])
        r = np.unique(r)

    else:
        raise ValueError("mode must be one of: 'u', 'e', 'p', 'c'.")

    return r


def make_circle_maps(x0, y0, r, n_angles):
    """
    Create OpenCV-friendly coordinate maps (map_x, map_y) for circular sampling
    around a subpixel center.

    Coordinate convention
    ---------------------
    - Pixel centers are at integer coordinates (Convention 1).
    - x increases to the right.
    - y increases downward (image coordinates, like imshow(origin='upper')).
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

    This function assumes you already generated OpenCV-friendly sampling maps with shape (n_r, n_angles),
    e.g. from make_circle_maps(...). It then:
      1) bilinear-samples the image at each (x, y) in (map_x, map_y) via cv2.remap
      2) averages over angles for each radius (row-wise mean)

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
    *,
    channel=0,
    margin=1.0,
    r_mode="u",
    r_kwargs=None,
    r=None,
    n_angles=64,
    border_mode=cv2.BORDER_REFLECT_101,
    border_value=0.0,
    return_center=False,
    return_r=False,
    return_samples=False,
):
    """
    Compute a 1D radial intensity profile I(r) from a single ROI frame.

    This version is designed for LUT-style matching where you want *strictly comparable*
    profiles frame-to-frame:
      - r_max is fixed from a fixed ROI size (NOT computed from the tracked (x0, y0))
      - you can pass a precomputed radii array `r` to guarantee an identical grid

    Fixed ROI size
    --------------
    Set ROI_SIDE below (currently 90). When you switch to 100×100 ROIs, change it to 100.
    """
    # Copy so we don't mutate the caller's dict when we pop keys
    if r_kwargs is None:
        r_kwargs = {}
    else:
        r_kwargs = dict(r_kwargs)

    # 1) Extract 2D image
    if frame.ndim == 3:
        img = frame[:, :, channel]
    else:
        img = frame

    # ---------------- Fixed ROI settings (AUTO) ----------------
    H, W = img.shape[:2]
    if H != W:
        raise ValueError(
            f"radial_profile expects a square ROI, got {H}x{W}. "
            f"Either crop to a square ROI, or adapt the definition of r_max_fixed."
        )

    ROI_SIDE = H  # infer from frame size

    # Fixed maximum radius based only on ROI geometry (independent of x0,y0 jitters)
    r_max_fixed = 0.5 * (ROI_SIDE - 1) - float(margin)
    if r_max_fixed < 0:
        r_max_fixed = 0.0
    # -----------------------------------------------------------

    # 2) Center from your existing tracker
    x0, y0 = track_bead_1dcc(frame)

    # 3) Radii
    if r is not None:
        r = np.asarray(r, dtype=np.float32)
        if r.ndim != 1 or r.size == 0:
            raise ValueError("`r` must be a non-empty 1D array.")
        if np.any(r < 0):
            raise ValueError("`r` must contain only non-negative radii.")
        # For strict LUT comparability, we don't want silent clipping.
        if float(r.max()) > float(r_max_fixed) + 1e-6:
            raise ValueError(
                f"max(r)={float(r.max()):.3f} exceeds fixed r_max={float(r_max_fixed):.3f} "
                f"(ROI_SIDE={ROI_SIDE}, margin={margin})."
            )
    else:
        # Don't force include_endpoint=True.
        include_endpoint = r_kwargs.pop("include_endpoint", None)
        if include_endpoint is None:
            include_endpoint = (str(r_mode).lower() != "c")  # keep custom r_list untouched by default
        r = r_gen(r_mode, r_max_fixed, include_endpoint=include_endpoint, **r_kwargs).astype(np.float32)

    # 4) Coordinate maps
    map_x, map_y = make_circle_maps(x0, y0, r, n_angles=n_angles)

    # 5) Interpolate + average
    I_r, samples = radial_profile_cv2(
        img, map_x, map_y, border_mode=border_mode, border_value=border_value
    )

    # outputs
    out = (I_r,)
    if return_r:
        out += (r,)
    if return_center:
        out += ((x0, y0),)
    if return_samples:
        out += (samples,)

    return out[0] if len(out) == 1 else out



# Use cases
# I_r, r = radial_profile(frame0, return_r=True, r_mode="u", r_kwargs={"dr": 0.25})
# I_r = radial_profile(frame_i, r=r)


# I_r, r = mz.radial_profile(img_32_500, return_r=True, r_mode="e", r_kwargs={"n": 250, "skew": 0.7})

# I_r, r = mz.radial_profile(
#     img_32_500,
#     return_r=True,
#     r_mode="p",
#     r_kwargs={"r_split": 8.0, "dr1": 0.2, "dr2": 1.0}
# )

# custom_r = np.array([0, 0.2, 0.4, 0.8, 1.6, 3.2, 6.4, 10.0], dtype=float)
# I_r, r = mz.radial_profile(img_32_500, return_r=True, r_mode="c", r_kwargs={"r_list": custom_r})
