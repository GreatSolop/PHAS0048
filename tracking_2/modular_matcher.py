import numpy as np

'''
Modes:
l2 - SSD
l1 - SAD
ncc
cosine
chi2_sym
chi2_pearson
'''


def confidence_1d(vals, i0, mode="min"):
    """
    Compute simple confidence metrics from a 1D distance/score curve.

    Parameters
    ----------
    vals : (n_steps,) array-like
        1D curve of distances (lower is better) or scores (higher is better).
    i0 : int
        Best index (argmin for distance curves, argmax for score curves).
    mode : {"min", "max"}, default "min"
        Interpretation of `vals`: "min" means lower is better, "max" means higher is better.

    Returns
    -------
    conf : dict
        Dictionary with:
        - "gap" : float or None
            Separation between the best and second-best value.
            For mode="min": gap = second_best - best.
            For mode="max": gap = best - second_best.
            None if n_steps < 2.
        - "sharpness" : float or None
            Local curvature at i0 using the discrete second derivative.
            For mode="min": +curvature indicates a sharper minimum.
            For mode="max": +(-curvature) indicates a sharper maximum.
            None if i0 is at an edge.
    """
    v = np.asarray(vals)
    n = v.size

    # gap: best vs second best
    if n >= 2:
        if mode == "min":
            two = np.partition(v, 1)[:2]                 # two smallest
            gap = float(two.max() - two.min())
        elif mode == "max":
            two = np.partition(v, n - 2)[n - 2:]         # two largest
            gap = float(two.max() - two.min())
        else:
            raise ValueError("mode must be 'min' or 'max'")
    else:
        gap = None

    # sharpness: local curvature magnitude around best index
    if 0 < i0 < (n - 1):
        curv = float(v[i0 - 1] - 2.0 * v[i0] + v[i0 + 1])
        # for a minimum, curv should be positive; for a maximum, curv should be negative
        sharpness = curv if mode == "min" else -curv
    else:
        sharpness = None

    return {"gap": gap, "sharpness": sharpness}


# ---------------------------
# Raw-intensity distances (no normalization)
# ---------------------------

def match_l2(lut_profiles, frame_profile, return_confidence=False):
    """
    Match a frame profile against a LUT stack using L2 / SSD distance.

    Parameters
    ----------
    lut_profiles : (n_steps, n_r) array-like
        LUT profile stack.
    frame_profile : (n_r,) array-like
        Profile from the current frame.
    return_confidence : bool, default False
        If True, also return confidence metrics computed from the distance curve.

    Returns
    -------
    i0 : int
        Best LUT index (argmin).
    d : (n_steps,) np.ndarray
        SSD distances for each LUT step (lower is better).
    conf : dict, optional
        Only returned if return_confidence=True. See `confidence_1d(..., mode="min")`.
    """
    P = np.asarray(lut_profiles, dtype=np.float32)   # (n_steps, n_r)
    p = np.asarray(frame_profile, dtype=np.float32)  # (n_r,)

    # d[i] = ||P[i] - p||^2
    diff = P - p[None, :]
    d = np.sum(diff * diff, axis=1)

    # Best LUT index
    i0 = int(np.argmin(d))

    if not return_confidence:
        return i0, d

    conf = confidence_1d(d, i0, mode="min")
    return i0, d, conf

def match_l1(lut_profiles, frame_profile, return_confidence=False):
    """
    Match a frame profile against a LUT stack using L1 / SAD distance.

    Parameters
    ----------
    lut_profiles : (n_steps, n_r) array-like
        LUT profile stack.
    frame_profile : (n_r,) array-like
        Profile from the current frame.
    return_confidence : bool, default False
        If True, also return confidence metrics computed from the distance curve.

    Returns
    -------
    i0 : int
        Best LUT index (argmin).
    d : (n_steps,) np.ndarray
        SAD distances for each LUT step (lower is better).
    conf : dict, optional
        Only returned if return_confidence=True. See `confidence_1d(..., mode="min")`.
    """
    # Ensure numpy arrays 
    P = np.asarray(lut_profiles, dtype=np.float32)   # (n_steps, n_r)
    p = np.asarray(frame_profile, dtype=np.float32)  # (n_r,)

    # d[i] = sum_k |P[i,k] - p[k]|
    d = np.sum(np.abs(P - p[None, :]), axis=1)  # lower is better

    # Best LUT index
    i0 = int(np.argmin(d))

    if not return_confidence:
        return i0, d

    conf = confidence_1d(d, i0, mode="min")
    return i0, d, conf


# ---------------------------------
# Normalized similarity (robust to gain/offset)
# ---------------------------------
def match_cosine(lut_profiles, frame_profile, return_confidence=False, eps=1e-6):
    """
    Match a frame profile against a LUT stack using cosine similarity.

    Each LUT row and the frame profile are L2-normalized, then scored by dot product.
    Higher score means a better match.

    Parameters
    ----------
    lut_profiles : (n_steps, n_r) array-like
        LUT profile stack.
    frame_profile : (n_r,) array-like
        Profile from the current frame.
    return_confidence : bool, default False
        If True, also return confidence metrics computed from the score curve.
    eps : float, default 1e-6
        Small constant to avoid divide-by-zero when norms are tiny.

    Returns
    -------
    i0 : int
        Best LUT index (argmax).
    s : (n_steps,) np.ndarray
        Cosine similarity scores (higher is better).
    conf : dict, optional
        Only returned if return_confidence=True. See `confidence_1d(..., mode="max")`.
    """
    # Ensure numpy arrays (cheap if already arrays)
    P = np.asarray(lut_profiles, dtype=np.float32)      # (n_steps, n_r)
    p = np.asarray(frame_profile, dtype=np.float32)     # (n_r,)

    # Normalize frame profile to unit length
    pn = p / (np.linalg.norm(p) + eps)

    # Normalize each LUT profile to unit length
    P_norms = np.linalg.norm(P, axis=1) + eps          # (n_steps,)
    Pn = P / P_norms[:, None]                           # (n_steps, n_r)

    # Cosine similarity scores (higher is better)
    s = Pn @ pn                                         # (n_steps,)
    i0 = int(np.argmax(s))

    if not return_confidence:
        return i0, s

    conf = confidence_1d(s, i0, mode="max")
    return i0, s, conf

def match_ncc(lut_profiles, frame_profile, return_confidence=False, eps=1e-6):
    """
    Match a frame profile against a LUT stack using z-scored correlation (NCC-like).

    The frame profile and each LUT row are z-scored (subtract mean, divide by std),
    then scored by dot product. Higher score means a better match.

    Parameters
    ----------
    lut_profiles : (n_steps, n_r) array-like
        LUT profile stack.
    frame_profile : (n_r,) array-like
        Profile from the current frame.
    return_confidence : bool, default False
        If True, also return confidence metrics computed from the score curve.
    eps : float, default 1e-6
        Small constant to avoid divide-by-zero when standard deviation is tiny.

    Returns
    -------
    i0 : int
        Best LUT index (argmax).
    s : (n_steps,) np.ndarray
        Correlation-like scores (higher is better).
    conf : dict, optional
        Only returned if return_confidence=True. See `confidence_1d(..., mode="max")`.
    """
    P = np.asarray(lut_profiles, dtype=np.float32)
    p = np.asarray(frame_profile, dtype=np.float32)

    # Z-score frame profile
    pz = (p - p.mean()) / (p.std() + eps)

    # Z-score LUT profiles row-wise
    Pz = (P - P.mean(axis=1, keepdims=True)) / (P.std(axis=1, keepdims=True) + eps)

    # Scores (higher is better)
    s = Pz @ pz
    i0 = int(np.argmax(s))

    if not return_confidence:
        return i0, s

    return i0, s, confidence_1d(s, i0, mode="max")

# ----------------------------------------------------
# χ²-weighted distances (intensity-dependent weighting)
# ----------------------------------------------------

def match_chi2_sym(lut_profiles, frame_profile, return_confidence=False, eps=1e-6):
    """
    Match a frame profile against a LUT stack using symmetric chi-squared distance.

    Distance:
        d[i] = 0.5 * sum_k ( (P[i,k] - p[k])^2 / (P[i,k] + p[k] + eps) )

    Parameters
    ----------
    lut_profiles : (n_steps, n_r) array-like
        LUT profile stack.
    frame_profile : (n_r,) array-like
        Profile from the current frame.
    return_confidence : bool, default False
        If True, also return confidence metrics computed from the distance curve.
    eps : float, default 1e-6
        Small constant to avoid divide-by-zero when denominators are tiny.

    Returns
    -------
    i0 : int
        Best LUT index (argmin).
    d : (n_steps,) np.ndarray
        Symmetric chi-squared distances (lower is better).
    conf : dict, optional
        Only returned if return_confidence=True. See `confidence_1d(..., mode="min")`.
    """
    P = np.asarray(lut_profiles, dtype=np.float32)
    p = np.asarray(frame_profile, dtype=np.float32)

    # denom is (n_steps, n_r) via broadcasting
    denom = P + p[None, :] + eps

    # Symmetric chi^2 distance per LUT step
    diff = P - p[None, :]
    d = 0.5 * np.sum((diff * diff) / denom, axis=1)

    i0 = int(np.argmin(d))

    if not return_confidence:
        return i0, d

    return i0, d, confidence_1d(d, i0, mode="min")

def match_chi2_pearson(lut_profiles, frame_profile, return_confidence=False, eps=1e-6):
    """
    Match a frame profile against a LUT stack using Pearson (standard) chi-squared distance.

    Distance:
        d[i] = sum_k ( (P[i,k] - p[k])^2 / (P[i,k] + eps) )

    Parameters
    ----------
    lut_profiles : (n_steps, n_r) array-like
        LUT profile stack.
    frame_profile : (n_r,) array-like
        Profile from the current frame.
    return_confidence : bool, default False
        If True, also return confidence metrics computed from the distance curve.
    eps : float, default 1e-6
        Small constant to avoid divide-by-zero when LUT values are tiny.

    Returns
    -------
    i0 : int
        Best LUT index (argmin).
    d : (n_steps,) np.ndarray
        Pearson chi-squared distances (lower is better).
    conf : dict, optional
        Only returned if return_confidence=True. See `confidence_1d(..., mode="min")`.
    """
    P = np.asarray(lut_profiles, dtype=np.float32)
    p = np.asarray(frame_profile, dtype=np.float32)

    diff = P - p[None, :]
    d = np.sum((diff * diff) / (P + eps), axis=1)

    i0 = int(np.argmin(d))

    if not return_confidence:
        return i0, d

    return i0, d, confidence_1d(d, i0, mode="min")

# -----------------------------------------------
# Matcher
# -----------------------------------------------


def match_profile(lut_profiles, frame_profile, mode="l2", return_confidence=True, eps=1e-6):
    """
    Unified matcher wrapper for LUT matching.

    Parameters
    ----------
    lut_profiles : (n_steps, n_r) array-like
        LUT profile stack.
    frame_profile : (n_r,) array-like
        Profile from the current frame.
    mode : {"l2","l1","cosine","ncc","chi2_sym","chi2_pearson"}, default "l2"
        Matching mode.
        - Distance modes (lower is better): l2, l1, chi2_sym, chi2_pearson
        - Score modes (higher is better): cosine, ncc
    return_confidence : bool, default True
        If True, also return confidence metrics computed from the curve.
    eps : float, default 1e-6
        Small constant forwarded to cosine/ncc/chi2 modes where needed.

    Returns
    -------
    i0 : int
        Best LUT index (argmin for distance modes, argmax for score modes).
    vals : (n_steps,) np.ndarray
        Distance or score curve for all LUT steps.
    conf : dict, optional
        Only returned if return_confidence=True. Output of `confidence_1d`
        with mode="min" for distance modes or mode="max" for score modes.

    Raises
    ------
    ValueError
        If `mode` is unknown.
    """

    mode = str(mode).lower()

    # ---- distance modes ----
    if mode == "l2":
        i0, vals = match_l2(lut_profiles, frame_profile, return_confidence=False)

        if not return_confidence:
            return i0, vals
        return i0, vals, confidence_1d(vals, i0, mode="min")

    if mode == "l1":
        i0, vals = match_l1(lut_profiles, frame_profile, return_confidence=False)

        if not return_confidence:
            return i0, vals
        return i0, vals, confidence_1d(vals, i0, mode="min")

    if mode == "chi2_sym":
        i0, vals = match_chi2_sym(lut_profiles, frame_profile, return_confidence=False, eps=eps)

        if not return_confidence:
            return i0, vals
        return i0, vals, confidence_1d(vals, i0, mode="min")

    if mode == "chi2_pearson":
        i0, vals = match_chi2_pearson(lut_profiles, frame_profile, return_confidence=False, eps=eps)

        if not return_confidence:
            return i0, vals
        return i0, vals, confidence_1d(vals, i0, mode="min")

    # ---- score modes ----
    if mode == "cosine":
        # use your cosine scorer, but don't ask it for confidence (we compute it here)
        i0, vals = match_cosine(lut_profiles, frame_profile, return_confidence=False, eps=eps)

        if not return_confidence:
            return i0, vals
        return i0, vals, confidence_1d(vals, i0, mode="max")

    if mode == "ncc":
        i0, vals = match_ncc(lut_profiles, frame_profile, return_confidence=False, eps=eps)

        if not return_confidence:
            return i0, vals
        return i0, vals, confidence_1d(vals, i0, mode="max")

    raise ValueError(f"Unknown mode: {mode!r}")


# -------------------------
# Parabolic fit
# -------------------------

def refine_quadratic_window(vals, i0, z_um, mode="min", window=5,
                            clamp_to_window=True, eps=1e-12, return_flags=False):
    """
    Quadratic refinement in z-space using a local least-squares fit over `window` points.
    Works for nonuniform z_um.

    - mode="min": fit vals directly (minimize)
    - mode="max": fit -vals (maximize original by minimizing negative)

    Returns:
      z_refined, dz_equiv_or_none, flags(optional)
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

    # choose local indices around i0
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

    # need at least 3 distinct z points
    if idx.size < 3 or np.unique(zz).size < 3:
        flags["fit_failed"] = True
        out = (float(z[i0]), 0.0, flags) if return_flags else (float(z[i0]), 0.0)
        return out

    yy = v[idx]
    if mode == "max":
        yy = -yy
    elif mode != "min":
        raise ValueError("mode must be 'min' or 'max'")

    flags["used_points"] = int(idx.size)

    # Fit y(z) = a z^2 + b z + c by least squares
    try:
        a, b, c = np.polyfit(zz, yy, deg=2)
    except Exception:
        flags["fit_failed"] = True
        out = (float(z[i0]), 0.0, flags) if return_flags else (float(z[i0]), 0.0)
        return out

    # For a minimum in yy, require a > 0 (parabola opens upward)
    if abs(a) < eps or a <= 0.0:
        flags["bad_curvature"] = True
        out = (float(z[i0]), 0.0, flags) if return_flags else (float(z[i0]), 0.0)
        return out

    z_star = -b / (2.0 * a)

    if clamp_to_window:
        zmin = float(np.min(zz))
        zmax = float(np.max(zz))
        if z_star < zmin or z_star > zmax:
            flags["z_clamped"] = True
            z_star = float(np.clip(z_star, zmin, zmax))

    # optional "delta" output: represent refinement as an index-like offset
    # (only for logging/compat; not meaningful if z spacing is nonuniform)
    delta = 0.0
    if 0 < i0 < n - 1:
        # local scale: average neighbor spacing around i0
        dz_local = 0.5 * (abs(z[i0] - z[i0 - 1]) + abs(z[i0 + 1] - z[i0]))
        if dz_local > eps:
            delta = float((z_star - z[i0]) / dz_local)

    flags["refined"] = True
    out = (float(z_star), float(delta), flags) if return_flags else (float(z_star), float(delta))
    return out



def match_and_refine(lut_profiles, frame_profile, z_um, mode="l2", window = 5,
                     return_confidence=True, return_flags=False,
                     refine=True,
                     eps_match=1e-6, eps_refine=1e-12,
                     gap_min=None, sharpness_min=None):
    """
    Match a profile to a LUT (discrete) and optionally refine the estimate with a parabola.

    This is a convenience wrapper around:
      1) `match_profile`  -> returns best index i0 and curve vals
      2) `refine_parabola` (optional) -> returns refined z and sub-index delta

    Parameters
    ----------
    lut_profiles : (n_steps, n_r) array-like
        LUT profile stack.
    frame_profile : (n_r,) array-like
        Profile from the current frame.
    z_um : (n_steps,) array-like
        Z positions (micrometers), assumed uniformly spaced for refinement.
    mode : {"l2","l1","cosine","ncc","chi2_sym","chi2_pearson"}, default "l2"
        Matching mode (see `match_profile`).
    window : int
        This says how many points to fit the parabola
    return_confidence : bool, default True
        If True, include confidence dict from `confidence_1d`.
    return_flags : bool, default False
        If True, include a flags dict (confidence threshold flags and/or refinement flags).
    refine : bool, default True
        If False, skip parabolic refinement and return z_hat=z_um[i0], delta=0.
    eps_match : float, default 1e-6
        Epsilon passed to matchers that need it.
    clamp : float, default 0.5
        Clamp for the parabolic sub-index delta.
    eps_refine : float, default 1e-12
        Epsilon used inside refinement.
    gap_min : float or None, default None
        If set and return_flags=True, flag low gap confidence as "low_gap".
    sharpness_min : float or None, default None
        If set and return_flags=True, flag low sharpness confidence as "low_sharpness".

    Returns
    -------
    z_hat : float
        Estimated z (micrometers). Refined if refine=True and refinement succeeds.
    i0 : int
        Best discrete LUT index.
    delta : float
        Sub-index offset from i0 (in index units). 0.0 if refine=False or refinement not applied.
    vals : (n_steps,) np.ndarray
        Distance or score curve over LUT steps.
    conf : dict, optional
        Returned if return_confidence=True. See `confidence_1d`.
    flags : dict, optional
        Returned if return_flags=True. May include:
        - "refine_skipped" : bool
        - "low_gap" : bool
        - "low_sharpness" : bool
        and/or refinement flags from `refine_parabola`.
    """

    mode_l = str(mode).lower()
    refine_mode = "max" if mode_l in ("cosine", "ncc") else "min"
    conf_mode = "max" if refine_mode == "max" else "min"

    # Only compute confidence if user wants it OR flags need it
    need_conf = return_confidence or (return_flags and (gap_min is not None or sharpness_min is not None))

    if need_conf:
        i0, vals, conf = match_profile(
            lut_profiles, frame_profile,
            mode=mode_l, return_confidence=True, eps=eps_match
        )
    else:
        i0, vals = match_profile(
            lut_profiles, frame_profile,
            mode=mode_l, return_confidence=False, eps=eps_match
        )
        conf = None

    # -------- optional refinement ----------
    if not refine:
        z_hat = float(np.asarray(z_um)[i0])
        delta = 0.0

        if return_flags:
            flags = {"refine_skipped": True}

            # Add confidence-based flags if thresholds provided
            if gap_min is not None:
                g = conf["gap"] if conf is not None else confidence_1d(vals, i0, mode=conf_mode)["gap"]
                flags["low_gap"] = (g is None) or (g < gap_min)

            if sharpness_min is not None:
                sh = conf["sharpness"] if conf is not None else confidence_1d(vals, i0, mode=conf_mode)["sharpness"]
                flags["low_sharpness"] = (sh is None) or (sh < sharpness_min)

            if return_confidence:
                return z_hat, i0, delta, vals, conf, flags
            return z_hat, i0, delta, vals, flags

        if return_confidence:
            return z_hat, i0, delta, vals, conf
        return z_hat, i0, delta, vals

    # -------- parabolic refinement ----------
    if return_flags:
        z_hat, delta, flags = refine_quadratic_window(
            vals, i0, z_um, window=window,
            mode=refine_mode, eps=eps_refine, return_flags=True
        )

        # Add confidence-based flags if thresholds provided
        if gap_min is not None:
            g = conf["gap"] if conf is not None else confidence_1d(vals, i0, mode=conf_mode)["gap"]
            flags["low_gap"] = (g is None) or (g < gap_min)

        if sharpness_min is not None:
            sh = conf["sharpness"] if conf is not None else confidence_1d(vals, i0, mode=conf_mode)["sharpness"]
            flags["low_sharpness"] = (sh is None) or (sh < sharpness_min)

        if return_confidence:
            return z_hat, i0, delta, vals, conf, flags
        return z_hat, i0, delta, vals, flags

    z_hat, delta = refine_quadratic_window(
        vals, i0, z_um, window = window,
        mode=refine_mode, eps=eps_refine, return_flags=False
    )

    if return_confidence:
        return z_hat, i0, delta, vals, conf
    return z_hat, i0, delta, vals


'''
# simplest: no flags, with confidence
z_hat, i0, delta, vals, conf = match_and_refine(P, p, z_um, mode="ncc")

# include parabola flags only
z_hat, i0, delta, vals, flags = match_and_refine(P, p, z_um, mode="ncc",
                                                 return_confidence=False, return_flags=True)

# include parabola flags + confidence flags (you choose thresholds)
z_hat, i0, delta, vals, conf, flags = match_and_refine(P, p, z_um, mode="ncc",
                                                       return_confidence=True, return_flags=True,
                                                       gap_min=0.02, sharpness_min=0.5)
'''






