"""
Radial intensity profiles
==========================

Generate a 1D radial intensity profile ``I(r)`` from a single square ROI frame
by sampling concentric circles around the bead centre and averaging over angle.

Pipeline:

1. :func:`r_gen` builds the radii grid (uniform / exponential / piecewise /
   custom). For strict LUT comparability the *same* grid must be reused for the
   LUT build and for tracking.
2. The bead centre is located with :func:`tracking_ref.lateral.track_bead_1dcc`.
3. :func:`make_circle_maps` builds ``cv2.remap`` coordinate maps.
4. ``cv2.remap`` (bilinear) samples the frame; angular mean yields ``I(r)``.
"""

import numpy as np
import cv2

from .lateral import track_bead_1dcc

__all__ = [
    "r_gen",
    "radial_profile",
]


def r_gen(mode, r_max, *, include_endpoint=True, dr=1.0, n=200, skew=0.5,
          r_split=None, dr1=0.25, dr2=1.0, r_list=None):
    """Generate a 1D array of radii (pixels) on ``[0, r_max]``.

    Modes
    -----
    ``"u"`` uniform
        ``0, dr, 2*dr, ...`` up to ``r_max``.
    ``"e"`` exponential / skewed
        Exactly ``n`` radii; ``skew > 0`` packs samples near ``r=0``,
        ``skew < 0`` near ``r_max``, ``skew = 0`` is near-uniform.
    ``"p"`` piecewise
        Uniform step ``dr1`` up to ``r_split`` (default ``r_max/3``), then
        ``dr2`` to ``r_max``.
    ``"c"`` custom
        Sort + unique of ``r_list`` filtered to ``[0, r_max]``.

    Returns
    -------
    r : (M,) np.ndarray
        Sorted, unique radii. For mode ``"e"`` exactly ``n`` long.
    """
    mode = mode.lower()

    if mode == "u":
        r = np.arange(0.0, r_max + dr, dr, dtype=float)
        r = r[r <= r_max]
        if include_endpoint and (r.size == 0 or not np.isclose(r[-1], r_max)):
            r = np.append(r, r_max)

    elif mode == "e":
        # |skew| ~ [0, 100] gives gentle, controllable clumping.
        skew_scale = 40.0   # bigger => gentler
        curve = 2.0
        p_cap = 12.0        # safety cap on the warp exponent

        a = abs(skew) / skew_scale
        p = 1.0 + (a ** curve)
        if p > p_cap:
            p = p_cap

        t = np.linspace(0.0, 1.0, n, endpoint=include_endpoint, dtype=np.float32)
        s = t ** np.float32(p)                      # dense near 0
        r = (r_max * s).astype(np.float32, copy=False)

        if skew < 0:                                # mirror -> dense near r_max
            r = np.float32(r_max) - r[::-1]

        if include_endpoint:
            r[0] = np.float32(0.0)
            r[-1] = np.float32(r_max)

        # Force strict monotonicity in float32 without changing n.
        for i in range(1, n):
            if r[i] <= r[i - 1]:
                r[i] = np.nextafter(r[i - 1], np.float32(np.inf))

        if include_endpoint:
            r[0] = np.float32(0.0)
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
    """Build ``cv2.remap`` coordinate maps for circular sampling.

    Output maps have shape ``(n_r, n_angles)``: row ``i`` is radius ``r[i]``,
    column ``k`` is angle ``theta[k]`` uniformly spaced on ``[0, 2*pi)``.
    Angles follow image coordinates (``theta=0`` -> +x, ``theta=+pi/2`` -> +y).

    Returns
    -------
    (map_x, map_y) : tuple of (n_r, n_angles) np.ndarray, float32
    """
    r = np.asarray(r, dtype=np.float32)
    theta = np.linspace(0.0, 2.0 * np.pi, n_angles, endpoint=False, dtype=np.float32)

    cos_t = np.cos(theta)[None, :]
    sin_t = np.sin(theta)[None, :]
    rr = r[:, None]

    map_x = (x0 + rr * cos_t).astype(np.float32)
    map_y = (y0 + rr * sin_t).astype(np.float32)
    return map_x, map_y


def radial_profile_cv2(img, map_x, map_y, *,
                       border_mode=cv2.BORDER_REFLECT_101, border_value=0.0):
    """Sample ``img`` at the given maps (bilinear) and average over angle.

    Returns
    -------
    I_r : (n_r,) np.ndarray, float32
        Radial profile (angular mean).
    samples : (n_r, n_angles) np.ndarray, float32
        Raw interpolated samples (useful for debugging).
    """
    img_f = img.astype(np.float32, copy=False)
    map_x_f = map_x.astype(np.float32, copy=False)
    map_y_f = map_y.astype(np.float32, copy=False)

    samples = cv2.remap(
        img_f, map_x_f, map_y_f,
        interpolation=cv2.INTER_LINEAR,
        borderMode=border_mode,
        borderValue=float(border_value),
    )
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
    """Compute ``I(r)`` from a single square ROI frame (strict LUT mode).

    ``r`` must be supplied (no internal generation). The maximum radius is fixed
    by ROI geometry alone -- ``r_max_fixed = 0.5*(ROI_SIDE - 1) - margin`` -- so
    it does not drift with the tracked centre; ``max(r)`` exceeding it raises
    instead of silently clipping, which keeps LUT and tracking profiles
    comparable.

    Parameters
    ----------
    frame : 2D np.ndarray
        Square ROI frame (H == W).
    r : 1D array-like
        Strictly increasing, finite, non-negative radii (pixels).
    margin : float
        Safety margin (pixels) used to define ``r_max_fixed``.
    n_angles : int
        Number of angular samples per radius.
    border_mode, border_value
        Forwarded to ``cv2.remap``.
    return_center, return_r, return_samples : bool
        Optionally also return ``(x0, y0)``, ``r``, and/or the raw samples.

    Returns
    -------
    I_r [, r] [, (x0, y0)] [, samples]
        ``I_r`` always first; extras appended in the order listed above.
    """
    img = np.asarray(frame, dtype=np.float32)

    if img.ndim != 2:
        raise ValueError(
            f"frame must be 2D (H, W); got ndim={img.ndim} with shape {img.shape}"
        )

    H, W = img.shape[:2]
    if H != W:
        raise ValueError(
            f"radial_profile expects a square ROI, got {H}x{W}."
        )
    ROI_SIDE = H

    # 1) Fixed maximum radius from ROI geometry only.
    r_max_fixed = 0.5 * (ROI_SIDE - 1) - float(margin)
    if r_max_fixed < 0:
        r_max_fixed = 0.0

    # 2) Bead centre.
    x0, y0 = track_bead_1dcc(img)

    # 3) Validate radii (no silent sort/unique/clip for LUT comparability).
    if r is None:
        raise ValueError("`r` must be provided for strict LUT compatibility.")
    r = np.asarray(r, dtype=np.float32)
    if r.ndim != 1 or r.size == 0:
        raise ValueError("`r` must be a non-empty 1D array.")
    if np.any(~np.isfinite(r)):
        raise ValueError("`r` must contain only finite values.")
    if np.any(r < 0):
        raise ValueError("`r` must contain only non-negative radii.")
    if np.any(np.diff(r) <= 0):
        raise ValueError("`r` must be strictly increasing (sorted, unique).")
    if float(r.max()) > float(r_max_fixed) + 1e-6:
        raise ValueError(
            f"max(r)={float(r.max()):.3f} exceeds fixed r_max={float(r_max_fixed):.3f} "
            f"(ROI_SIDE={ROI_SIDE}, margin={margin})."
        )

    # 4) Coordinate maps, 5) interpolate + average.
    map_x, map_y = make_circle_maps(x0, y0, r, n_angles)
    I_r, samples = radial_profile_cv2(
        img, map_x, map_y, border_mode=border_mode, border_value=border_value
    )

    out = (I_r,)
    if return_r:
        out += (r,)
    if return_center:
        out += ((x0, y0),)
    if return_samples:
        out += (samples,)
    return out[0] if len(out) == 1 else out
