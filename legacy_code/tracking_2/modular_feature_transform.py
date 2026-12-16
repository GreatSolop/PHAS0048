import numpy as np

# -----------------------------------------------
# Derivative/feature matching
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
    Transform a profile (1D) or LUT profile stack (2D) into a feature space.

    Pipeline:
      1) main smoothing: smooth_1d(..., mode=smooth_mode, **smooth_params)
      2) feature transform: raw / d1 / d2 / highpass

    Notes
    -----
    If you use non-uniform radii and want derivatives with respect to radius,
    set deriv_wrt="r" and pass the same `r` grid used to build the profiles.

    Parameters
    ----------
    x : (n_r,) or (n_steps, n_r) array-like
        Input profile (1D) or LUT stack (2D).
    feature : str or int or None, default "d1"
        Feature to apply (see `apply_feature_1d`).
    smooth_mode : str or None, default "gaussian"
        Main smoothing mode applied before the feature transform.
    smooth_params : dict or None, default None
        Parameters forwarded to the main smoother.
    deriv_wrt : {"index","r"}, default "index"
        Derivative coordinate used for "d1"/"d2".
    r : (n_r,) array-like or None, default None
        Radii grid used when deriv_wrt="r".
    hp_smooth_mode : str, default "gaussian"
        Baseline smoother used for the "highpass" feature.
    hp_smooth_params : dict or None, default None
        Parameters for the high-pass baseline smoother.

    Returns
    -------
    y : np.ndarray
        Transformed output with the same shape as `x`:
        - (n_r,) -> (n_r,)
        - (n_steps, n_r) -> (n_steps, n_r)

    Raises
    ------
    ValueError
        If `x` is not 1D or 2D.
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
        out = np.empty_like(arr)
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
