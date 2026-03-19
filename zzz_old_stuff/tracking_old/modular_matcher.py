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

    Inputs
      vals: (n_steps,) array
      i0: best index
      mode: "min" if lower is better (distances), "max" if higher is better (scores)

    Returns
      conf = {
        "gap": separation between best and 2nd best (bigger = clearer winner),
        "sharpness": local peak/minimum sharpness near i0 (bigger = clearer peak/min),
      }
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
    Case A1: L2 / SSD matching.

    Inputs
      lut_profiles: (n_steps, n_r)  LUT profile stack
      frame_profile: (n_r,)         profile from the current frame

    Returns
      i0: best LUT index (argmin)
      d:  (n_steps,) SSD distances (lower is better)

      If return_confidence=True:
        conf = {
          "gap": d(second_best) - d(best),              # bigger = clearer winner
          "sharpness": d[i0-1] - 2*d[i0] + d[i0+1],     # bigger = sharper minimum (None at edges)
        }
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
    Case A2: L1 / SAD matching.

    Inputs
      lut_profiles: (n_steps, n_r)  LUT profile stack
      frame_profile: (n_r,)         profile from the current frame

    Returns
      i0: best LUT index (argmin)
      d:  (n_steps,) SAD distances (lower is better)

      If return_confidence=True:
        conf = {
          "gap": d(second_best) - d(best),              # bigger = clearer winner
          "sharpness": d[i0-1] - 2*d[i0] + d[i0+1],     # bigger = sharper minimum (None at edges)
        }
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
    Case B1: Cosine similarity matching.

    Idea:
      - Normalize the frame profile and each LUT profile to unit length (L2 norm)
      - Score with dot product (cosine similarity)
      - Higher score = better match

    Inputs
      lut_profiles: (n_steps, n_r)  LUT profile stack
      frame_profile: (n_r,)         profile from the current frame
      eps: small number to avoid divide-by-zero

    Returns
      i0: best LUT index (argmax)
      s:  (n_steps,) cosine scores (higher is better)

      If return_confidence=True:
        conf = {
          "gap": s(best) - s(second_best),              # bigger = clearer winner
          "sharpness": 2*s[i0] - s[i0-1] - s[i0+1],     # bigger = sharper peak (None at edges)
        }
    """
    # Ensure numpy arrays (cheap if already arrays)
    P = np.asarray(lut_profiles)      # (n_steps, n_r)
    p = np.asarray(frame_profile)     # (n_r,)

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
    Case B2: NCC / z-scored correlation matching.

    Idea:
      - Z-score the frame profile: (p - mean(p)) / (std(p) + eps)
      - Z-score each LUT profile row the same way
      - Score with dot product
      - Higher score = better match

    Inputs
      lut_profiles: (n_steps, n_r)
      frame_profile: (n_r,)
      eps: small number to avoid divide-by-zero when std is tiny

    Returns
      i0: best LUT index (argmax)
      s:  (n_steps,) scores (higher is better)

      If return_confidence=True:
        conf = confidence_1d(s, i0, mode="max")
    """
    P = np.asarray(lut_profiles)
    p = np.asarray(frame_profile)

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
    Case C1: Symmetric Chi-Squared distance matching.

    Distance:
      d[i] = 0.5 * sum_k ( (P[i,k] - p[k])^2 / (P[i,k] + p[k] + eps) )

    Inputs
      lut_profiles: (n_steps, n_r)  LUT profile stack
      frame_profile: (n_r,)         profile from the current frame
      eps: small number to avoid divide-by-zero when denominator is tiny

    Returns
      i0: best LUT index (argmin)
      d:  (n_steps,) chi^2 distances (lower is better)

      If return_confidence=True:
        conf = confidence_1d(d, i0, mode="min")
    """
    P = np.asarray(lut_profiles)
    p = np.asarray(frame_profile)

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
    Case C2: Pearson Chi-Squared distance matching (standard).

    Distance:
      d[i] = sum_k ( (P[i,k] - p[k])^2 / (P[i,k] + eps) )

    Inputs
      lut_profiles: (n_steps, n_r)  LUT profile stack
      frame_profile: (n_r,)         profile from the current frame
      eps: small number to avoid divide-by-zero when LUT values are tiny

    Returns
      i0: best LUT index (argmin)
      d:  (n_steps,) chi^2 distances (lower is better)

      If return_confidence=True:
        conf = confidence_1d(d, i0, mode="min")
    """
    P = np.asarray(lut_profiles)
    p = np.asarray(frame_profile)

    diff = P - p[None, :]
    d = np.sum((diff * diff) / (P + eps), axis=1)

    i0 = int(np.argmin(d))

    if not return_confidence:
        return i0, d

    return i0, d, confidence_1d(d, i0, mode="min")

# -----------------------------------------------
# Derivative/feature matching (often very robust)
# -----------------------------------------------
# ----------------------------
# Smoothing helpers (3 modes)
# ----------------------------

def _conv_reflect(x, k):
    """1D convolution with reflect padding, output same length as x."""
    x = np.asarray(x)
    k = np.asarray(k)
    r = (k.size - 1) // 2
    if r <= 0:
        return x
    xpad = np.pad(x, r, mode="reflect")
    # 'valid' gives length len(xpad) - len(k) + 1 = len(x)
    return np.convolve(xpad, k, mode="valid")

def smooth_none(x, **kwargs):
    """No smoothing."""
    return np.asarray(x)

def smooth_ma(x, win=5, **kwargs):
    """Moving-average smoothing (win must be odd)."""
    x = np.asarray(x)
    if win <= 1:
        return x
    if win % 2 == 0:
        raise ValueError("moving-average win must be odd")
    k = np.ones(win, dtype=float) / float(win)
    return _conv_reflect(x, k)

def smooth_gaussian(x, sigma=1.0, radius=None, **kwargs):
    """
    Gaussian smoothing with reflect padding.
    - sigma in samples (bins)
    - radius defaults to ceil(3*sigma)
    """
    x = np.asarray(x)
    if sigma is None or sigma <= 0:
        return x
    if radius is None:
        radius = int(np.ceil(3.0 * float(sigma)))
    if radius <= 0:
        return x
    t = np.arange(-radius, radius + 1, dtype=float)
    k = np.exp(-0.5 * (t / float(sigma)) ** 2)
    k /= k.sum()
    return _conv_reflect(x, k)

def smooth_1d(x, mode="gaussian", **params):
    """Dispatch smoothing."""
    if mode is None or mode == "none":
        return smooth_none(x)
    if mode in ("ma", "moving_average"):
        return smooth_ma(x, **params)
    if mode in ("gaussian", "gauss"):
        return smooth_gaussian(x, **params)
    raise ValueError(f"Unknown smoothing mode: {mode!r}")


# ----------------------------
# Feature helpers (raw / d1 / d2 / highpass)
# ----------------------------

def _grad(y, deriv_wrt="index", r=None):
    """Derivative helper."""
    if deriv_wrt == "index":
        return np.gradient(y)
    if deriv_wrt == "r":
        if r is None:
            raise ValueError("deriv_wrt='r' requires r array")
        return np.gradient(y, r)
    raise ValueError("deriv_wrt must be 'index' or 'r'")

def feature_raw(x, **kwargs):
    """Return x unchanged."""
    return np.asarray(x)

def feature_d1(x, deriv_wrt="index", r=None, **kwargs):
    """First derivative."""
    return _grad(np.asarray(x), deriv_wrt=deriv_wrt, r=r)

def feature_d2(x, deriv_wrt="index", r=None, **kwargs):
    """Second derivative (gradient of gradient)."""
    y = np.asarray(x)
    return _grad(_grad(y, deriv_wrt=deriv_wrt, r=r), deriv_wrt=deriv_wrt, r=r)

def feature_highpass(x, smooth_mode="gaussian", smooth_params=None, **kwargs):
    """
    High-pass / baseline removed:
      highpass(x) = x - smooth(x)

    Uses its own smoothing settings (smooth_mode, smooth_params).
    """
    y = np.asarray(x)
    if smooth_params is None:
        smooth_params = {}
    baseline = smooth_1d(y, mode=smooth_mode, **smooth_params)
    return y - baseline

def apply_feature_1d(x, feature="raw", *, deriv_wrt="index", r=None,
                     hp_smooth_mode="gaussian", hp_smooth_params=None):
    """Dispatch feature transform for 1D array."""
    if feature is None or feature == "raw":
        return feature_raw(x)
    if feature in ("d1", "1", 1):
        return feature_d1(x, deriv_wrt=deriv_wrt, r=r)
    if feature in ("d2", "2", 2):
        return feature_d2(x, deriv_wrt=deriv_wrt, r=r)
    if feature in ("highpass", "hp", "baseline"):
        return feature_highpass(
            x,
            smooth_mode=hp_smooth_mode,
            smooth_params=hp_smooth_params,
        )
    raise ValueError(f"Unknown feature: {feature!r}")


# ----------------------------
# Main transform (works for 1D profile or 2D LUT stack)
# ----------------------------

def transform_profile(
    x,
    *,
    feature="d1",
    smooth_mode="gaussian",
    smooth_params=None,
    deriv_wrt="index",
    r=None,
    # highpass has its own baseline smoothing controls (separate from the main smooth)
    hp_smooth_mode="gaussian",
    hp_smooth_params=None,
):
    """
    Transform a profile (1D) or profile stack (2D) into a feature space.

    Steps:
      1) main smoothing: smooth_1d(x, smooth_mode, **smooth_params)
      2) feature: raw / d1 / d2 / highpass

    Notes:
      - If feature='d1' or 'd2' and your r grid is non-uniform, set deriv_wrt='r' and pass r.
      - If feature='highpass', this does:
            y = smooth(x)
            out = y - smooth(y)   (baseline removed)
        where the baseline smoothing is controlled by hp_smooth_mode/hp_smooth_params.
        (Yes, that’s two smooths; it’s simple and robust.)

    Returns same shape as input:
      - (n_r,) -> (n_r,)
      - (n_steps, n_r) -> (n_steps, n_r)
    """
    if smooth_params is None:
        smooth_params = {}
    if hp_smooth_params is None:
        hp_smooth_params = {}

    arr = np.asarray(x)

    if arr.ndim == 1:
        y = smooth_1d(arr, mode=smooth_mode, **smooth_params)
        return apply_feature_1d(
            y,
            feature=feature,
            deriv_wrt=deriv_wrt,
            r=r,
            hp_smooth_mode=hp_smooth_mode,
            hp_smooth_params=hp_smooth_params,
        )

    if arr.ndim == 2:
        out = np.empty_like(arr, dtype=float)
        # Apply row-by-row (simple + clear; fine for LUT precompute)
        for i in range(arr.shape[0]):
            y = smooth_1d(arr[i], mode=smooth_mode, **smooth_params)
            out[i] = apply_feature_1d(
                y,
                feature=feature,
                deriv_wrt=deriv_wrt,
                r=r,
                hp_smooth_mode=hp_smooth_mode,
                hp_smooth_params=hp_smooth_params,
            )
        return out

    raise ValueError("x must be 1D (profile) or 2D (LUT stack)")

def match_profile(lut_profiles, frame_profile, mode="l2", return_confidence=True, eps=1e-6):
    """
    Unified matcher wrapper.

    Inputs
      lut_profiles: (n_steps, n_r)
      frame_profile: (n_r,)
      mode:
        - "l2"            (A1) distance, lower better
        - "l1"            (A2) distance, lower better
        - "cosine"        (B1) score, higher better
        - "ncc"           (B2) score, higher better
        - "chi2_sym"      (C1) distance, lower better
        - "chi2_pearson"  (C2) distance, lower better
      return_confidence: if True, returns conf=confidence_1d(...)
      eps: used for cosine/ncc/chi2 modes

    Returns
      i0, vals, conf   (if return_confidence=True)
      i0, vals         (if return_confidence=False)

    Notes
      - For distance modes, vals = d (lower is better), i0 = argmin(vals)
      - For score modes, vals = s (higher is better), i0 = argmax(vals)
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

def refine_parabola(vals, i0, z_um, mode="min", clamp=0.5, eps=1e-12, return_flags=False):
    """
    Parabolic sub-step refinement around the best LUT index.

    Assumes z_um is uniformly spaced (constant delta-z).

    Inputs
      vals: (n_steps,) distance (mode="min") or score (mode="max")
      i0: best discrete index
      z_um: (n_steps,) uniformly spaced z positions
      mode: "min" for distances, "max" for scores
      clamp: clamp delta to [-clamp, +clamp] (default 0.5)
      eps: small number to avoid divide-by-zero when curvature is tiny
      return_flags: if True, also returns a flags dict

    Returns
      z_refined, delta
      or (if return_flags=True)
      z_refined, delta, flags

    flags:
      edge_hit: True if i0 at boundary (no neighbors)
      bad_curvature: True if parabola is unstable or curvature sign is wrong
      delta_clamped: True if delta was clamped to +/- clamp
      refined: True if refinement actually applied
    """
    v = np.asarray(vals, dtype=float)
    z = np.asarray(z_um, dtype=float)

    n = v.size

    flags = {
        "edge_hit": False,
        "bad_curvature": False,
        "delta_clamped": False,
        "refined": False,
    }

    # Default: no refinement
    if i0 <= 0 or i0 >= n - 1:
        flags["edge_hit"] = True
        out = (float(z[i0]), 0.0, flags) if return_flags else (float(z[i0]), 0.0)
        return out

    vm = float(v[i0 - 1])
    v0 = float(v[i0])
    vp = float(v[i0 + 1])

    denom = (vm - 2.0 * v0 + vp)

    # Denom relates to curvature. Too small => unstable.
    if abs(denom) < eps:
        flags["bad_curvature"] = True
        out = (float(z[i0]), 0.0, flags) if return_flags else (float(z[i0]), 0.0)
        return out

    # Curvature sign check (optional but prevents nonsense):
    # min => denom > 0, max => denom < 0
    if mode == "min":
        if denom <= 0.0:
            flags["bad_curvature"] = True
            out = (float(z[i0]), 0.0, flags) if return_flags else (float(z[i0]), 0.0)
            return out
    elif mode == "max":
        if denom >= 0.0:
            flags["bad_curvature"] = True
            out = (float(z[i0]), 0.0, flags) if return_flags else (float(z[i0]), 0.0)
            return out
    else:
        raise ValueError("mode must be 'min' or 'max'")

    # Vertex offset in index units
    delta_raw = 0.5 * (vm - vp) / denom

    # Clamp delta to keep refinement local
    delta = float(delta_raw)
    if clamp is not None and abs(delta_raw) > clamp:
        flags["delta_clamped"] = True
        delta = float(np.clip(delta_raw, -clamp, clamp))

    dz = float(z[1] - z[0])  # constant spacing assumption
    z_refined = float(z[i0] + delta * dz)
    flags["refined"] = True

    out = (z_refined, delta, flags) if return_flags else (z_refined, delta)
    return out


def match_and_refine(lut_profiles, frame_profile, z_um, mode="l2",
                     return_confidence=True, return_flags=False,
                     refine=True,
                     eps_match=1e-6, clamp=0.5, eps_refine=1e-12,
                     gap_min=None, sharpness_min=None):
    """
    Wrapper: match (discrete) + optional parabolic refinement (+ optional flags).

    If refine=False:
      - z_hat = z_um[i0]
      - delta = 0.0
      - refine_parabola is not called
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
        z_hat, delta, flags = refine_parabola(
            vals, i0, z_um,
            mode=refine_mode, clamp=clamp, eps=eps_refine, return_flags=True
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

    z_hat, delta = refine_parabola(
        vals, i0, z_um,
        mode=refine_mode, clamp=clamp, eps=eps_refine, return_flags=False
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