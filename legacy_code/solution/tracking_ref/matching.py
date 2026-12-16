"""
LUT matching and sub-step refinement
====================================

Match a frame's radial profile against a LUT stack and refine the discrete
z estimate with a local quadratic fit.

Matching metrics
----------------
Distance metrics (lower is better): ``l1``, ``l2``, ``chi2_sym``,
``chi2_pearson``. Score metrics (higher is better): ``ncc``, ``cosine``.

Refinement
----------
:func:`refine_quadratic_window` fits a parabola to a window of the
distance/score curve around the best index and returns the vertex in z-space.
It works for non-uniform ``z_um``.
"""

import numpy as np

__all__ = [
    "confidence_1d",
    "match_profile",
    "refine_quadratic_window",
    "match_and_refine",
]


def confidence_1d(vals, i0, mode="min"):
    """Simple confidence metrics from a 1D distance/score curve.

    Parameters
    ----------
    vals : (n_steps,) array-like
        Distance curve (``mode="min"``) or score curve (``mode="max"``).
    i0 : int
        Best index.
    mode : {"min", "max"}
        Whether lower or higher is better.

    Returns
    -------
    conf : dict
        ``"gap"``       : separation between best and second-best (or None).
        ``"sharpness"`` : discrete curvature at ``i0`` (or None at an edge).
    """
    v = np.asarray(vals)
    n = v.size

    if n >= 2:
        if mode == "min":
            two = np.partition(v, 1)[:2]
            gap = float(two.max() - two.min())
        elif mode == "max":
            two = np.partition(v, n - 2)[n - 2:]
            gap = float(two.max() - two.min())
        else:
            raise ValueError("mode must be 'min' or 'max'")
    else:
        gap = None

    if 0 < i0 < (n - 1):
        curv = float(v[i0 - 1] - 2.0 * v[i0] + v[i0 + 1])
        sharpness = curv if mode == "min" else -curv
    else:
        sharpness = None

    return {"gap": gap, "sharpness": sharpness}


# ---------------------------------------------------------------------------
# Individual metrics
# ---------------------------------------------------------------------------

def match_l2(lut_profiles, frame_profile):
    """L2 / SSD distance. Returns ``(i0, d)`` (lower is better)."""
    P = np.asarray(lut_profiles, dtype=np.float32)
    p = np.asarray(frame_profile, dtype=np.float32)
    diff = P - p[None, :]
    d = np.sum(diff * diff, axis=1)
    return int(np.argmin(d)), d


def match_l1(lut_profiles, frame_profile):
    """L1 / SAD distance. Returns ``(i0, d)`` (lower is better)."""
    P = np.asarray(lut_profiles, dtype=np.float32)
    p = np.asarray(frame_profile, dtype=np.float32)
    d = np.sum(np.abs(P - p[None, :]), axis=1)
    return int(np.argmin(d)), d


def match_cosine(lut_profiles, frame_profile, eps=1e-6):
    """Cosine similarity (L2-normalised dot). Returns ``(i0, s)`` (higher better)."""
    P = np.asarray(lut_profiles, dtype=np.float32)
    p = np.asarray(frame_profile, dtype=np.float32)
    pn = p / (np.linalg.norm(p) + eps)
    P_norms = np.linalg.norm(P, axis=1) + eps
    Pn = P / P_norms[:, None]
    s = Pn @ pn
    return int(np.argmax(s)), s


def match_ncc(lut_profiles, frame_profile, eps=1e-6):
    """Z-scored correlation (NCC-like). Returns ``(i0, s)`` (higher is better)."""
    P = np.asarray(lut_profiles, dtype=np.float32)
    p = np.asarray(frame_profile, dtype=np.float32)
    pz = (p - p.mean()) / (p.std() + eps)
    Pz = (P - P.mean(axis=1, keepdims=True)) / (P.std(axis=1, keepdims=True) + eps)
    s = Pz @ pz
    return int(np.argmax(s)), s


def match_chi2_sym(lut_profiles, frame_profile, eps=1e-6):
    """Symmetric chi-squared distance. Returns ``(i0, d)`` (lower is better).

    ``d[i] = 0.5 * sum_k (P[i,k] - p[k])^2 / (P[i,k] + p[k] + eps)``.
    """
    P = np.asarray(lut_profiles, dtype=np.float32)
    p = np.asarray(frame_profile, dtype=np.float32)
    denom = P + p[None, :] + eps
    diff = P - p[None, :]
    d = 0.5 * np.sum((diff * diff) / denom, axis=1)
    return int(np.argmin(d)), d


def match_chi2_pearson(lut_profiles, frame_profile, eps=1e-6):
    """Pearson chi-squared distance. Returns ``(i0, d)`` (lower is better).

    ``d[i] = sum_k (P[i,k] - p[k])^2 / (P[i,k] + eps)``.
    """
    P = np.asarray(lut_profiles, dtype=np.float32)
    p = np.asarray(frame_profile, dtype=np.float32)
    diff = P - p[None, :]
    d = np.sum((diff * diff) / (P + eps), axis=1)
    return int(np.argmin(d)), d


# Metric registry: name -> (function, confidence-mode)
_DISTANCE_METRICS = {
    "l1": (match_l1, "min"),
    "l2": (match_l2, "min"),
    "chi2_sym": (match_chi2_sym, "min"),
    "chi2_pearson": (match_chi2_pearson, "min"),
}
_SCORE_METRICS = {
    "cosine": (match_cosine, "max"),
    "ncc": (match_ncc, "max"),
}


def match_profile(lut_profiles, frame_profile, mode="ncc",
                  return_confidence=True, eps=1e-6):
    """Unified matcher dispatch.

    Parameters
    ----------
    lut_profiles : (n_steps, n_r) array-like
    frame_profile : (n_r,) array-like
    mode : {"l1","l2","chi2_sym","chi2_pearson","cosine","ncc"}
    return_confidence : bool
        Also return :func:`confidence_1d` output.
    eps : float
        Forwarded to metrics that need it.

    Returns
    -------
    i0 : int
    vals : (n_steps,) np.ndarray
    conf : dict, optional

    Raises
    ------
    ValueError
        If ``mode`` is unknown.
    """
    mode = str(mode).lower()

    if mode in _DISTANCE_METRICS:
        fn, conf_mode = _DISTANCE_METRICS[mode]
        i0, vals = fn(lut_profiles, frame_profile, eps=eps) if mode.startswith("chi2") \
            else fn(lut_profiles, frame_profile)
    elif mode in _SCORE_METRICS:
        fn, conf_mode = _SCORE_METRICS[mode]
        i0, vals = fn(lut_profiles, frame_profile, eps=eps)
    else:
        raise ValueError(f"Unknown mode: {mode!r}")

    if not return_confidence:
        return i0, vals
    return i0, vals, confidence_1d(vals, i0, mode=conf_mode)


# ---------------------------------------------------------------------------
# Quadratic refinement
# ---------------------------------------------------------------------------

def refine_quadratic_window(vals, i0, z_um, mode="min", window=5,
                            clamp_to_window=True, eps=1e-12, return_flags=False):
    """Quadratic refinement in z-space over a local window of ``window`` points.

    Works for non-uniform ``z_um``.

    - ``mode="min"``: fit ``vals`` directly (find the minimum).
    - ``mode="max"``: fit ``-vals`` (find the maximum).

    Returns
    -------
    z_refined : float
    delta : float
        Index-like offset of the vertex from ``i0`` (for logging only;
        meaningful only for roughly uniform z spacing).
    flags : dict, optional
        Returned when ``return_flags=True``.
    """
    v = np.asarray(vals, dtype=float)
    z = np.asarray(z_um, dtype=float)
    n = v.size

    if window < 3:
        raise ValueError("window must be >= 3")
    if window % 2 == 0:
        raise ValueError("window must be odd (e.g., 5, 7)")

    flags = {
        "edge_adjusted": False,
        "bad_curvature": False,
        "fit_failed": False,
        "z_clamped": False,
        "refined": False,
        "used_points": 0,
    }

    # Local window around i0, shifted inward at the edges.
    r = window // 2
    lo = i0 - r
    hi = i0 + r + 1
    if lo < 0:
        lo = 0
        hi = min(n, window)
        flags["edge_adjusted"] = True
    if hi > n:
        hi = n
        lo = max(0, n - window)
        flags["edge_adjusted"] = True

    idx = np.arange(lo, hi)
    zz = z[idx]

    if idx.size < 3 or np.unique(zz).size < 3:
        flags["fit_failed"] = True
        return (float(z[i0]), 0.0, flags) if return_flags else (float(z[i0]), 0.0)

    yy = v[idx]
    if mode == "max":
        yy = -yy
    elif mode != "min":
        raise ValueError("mode must be 'min' or 'max'")

    flags["used_points"] = int(idx.size)

    a, b, c = np.polyfit(zz, yy, deg=2)

    # A genuine minimum in yy requires an upward parabola.
    if abs(a) < eps or a <= 0.0:
        flags["bad_curvature"] = True
        return (float(z[i0]), 0.0, flags) if return_flags else (float(z[i0]), 0.0)

    z_star = -b / (2.0 * a)

    if clamp_to_window:
        zmin = float(np.min(zz))
        zmax = float(np.max(zz))
        if z_star < zmin or z_star > zmax:
            flags["z_clamped"] = True
            z_star = float(np.clip(z_star, zmin, zmax))

    delta = 0.0
    if 0 < i0 < n - 1:
        dz_local = 0.5 * (abs(z[i0] - z[i0 - 1]) + abs(z[i0 + 1] - z[i0]))
        if dz_local > eps:
            delta = float((z_star - z[i0]) / dz_local)

    flags["refined"] = True
    return (float(z_star), float(delta), flags) if return_flags else (float(z_star), float(delta))


def match_and_refine(lut_profiles, frame_profile, z_um, mode="ncc", window=5,
                     return_confidence=True, return_flags=False,
                     refine=True,
                     eps_match=1e-6, eps_refine=1e-12,
                     gap_min=None, sharpness_min=None):
    """Match a profile to the LUT and optionally refine with a parabola.

    Wraps :func:`match_profile` then (optionally)
    :func:`refine_quadratic_window`.

    Parameters
    ----------
    lut_profiles : (n_steps, n_r) array-like
    frame_profile : (n_r,) array-like
    z_um : (n_steps,) array-like
        LUT z positions (micrometres).
    mode : matching metric (see :func:`match_profile`).
    window : int
        Number of points in the quadratic refinement window (odd, >= 3).
    return_confidence, return_flags : bool
        Include the confidence dict / flags dict in the return tuple.
    refine : bool
        If False, return ``z_hat = z_um[i0]`` and ``delta = 0``.
    eps_match, eps_refine : float
        Epsilons for matching and refinement.
    gap_min, sharpness_min : float or None
        When ``return_flags=True``, add ``low_gap`` / ``low_sharpness`` flags.

    Returns
    -------
    z_hat : float
    i0 : int
    delta : float
    vals : (n_steps,) np.ndarray
    conf : dict, optional   (if ``return_confidence``)
    flags : dict, optional  (if ``return_flags``)
    """
    mode_l = str(mode).lower()
    refine_mode = "max" if mode_l in ("cosine", "ncc") else "min"
    conf_mode = refine_mode

    need_conf = return_confidence or (
        return_flags and (gap_min is not None or sharpness_min is not None)
    )

    if need_conf:
        i0, vals, conf = match_profile(
            lut_profiles, frame_profile, mode=mode_l,
            return_confidence=True, eps=eps_match,
        )
    else:
        i0, vals = match_profile(
            lut_profiles, frame_profile, mode=mode_l,
            return_confidence=False, eps=eps_match,
        )
        conf = None

    def _add_confidence_flags(flags):
        if gap_min is not None:
            g = conf["gap"] if conf is not None else \
                confidence_1d(vals, i0, mode=conf_mode)["gap"]
            flags["low_gap"] = (g is None) or (g < gap_min)
        if sharpness_min is not None:
            sh = conf["sharpness"] if conf is not None else \
                confidence_1d(vals, i0, mode=conf_mode)["sharpness"]
            flags["low_sharpness"] = (sh is None) or (sh < sharpness_min)
        return flags

    # ---- no refinement ----
    if not refine:
        z_hat = float(np.asarray(z_um)[i0])
        delta = 0.0
        if return_flags:
            flags = _add_confidence_flags({"refine_skipped": True})
            if return_confidence:
                return z_hat, i0, delta, vals, conf, flags
            return z_hat, i0, delta, vals, flags
        if return_confidence:
            return z_hat, i0, delta, vals, conf
        return z_hat, i0, delta, vals

    # ---- parabolic refinement ----
    if return_flags:
        z_hat, delta, flags = refine_quadratic_window(
            vals, i0, z_um, window=window,
            mode=refine_mode, eps=eps_refine, return_flags=True,
        )
        flags = _add_confidence_flags(flags)
        if return_confidence:
            return z_hat, i0, delta, vals, conf, flags
        return z_hat, i0, delta, vals, flags

    z_hat, delta = refine_quadratic_window(
        vals, i0, z_um, window=window,
        mode=refine_mode, eps=eps_refine, return_flags=False,
    )
    if return_confidence:
        return z_hat, i0, delta, vals, conf
    return z_hat, i0, delta, vals
