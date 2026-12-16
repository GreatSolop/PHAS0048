"""
Profile feature transforms
==========================

Transform a radial profile (1D) or a LUT stack (2D) into a feature space before
matching. Pipeline per profile:

1. optional main smoothing (none / moving-average / Gaussian),
2. a feature: ``raw`` / ``d1`` / ``d2`` / ``highpass``.

The ``highpass`` feature has its own independent baseline smoother.
"""

import numpy as np

__all__ = [
    "smooth_1d",
    "apply_feature_1d",
    "transform_profile",
]


# ---------------------------------------------------------------------------
# Smoothing
# ---------------------------------------------------------------------------

def _conv_reflect(x, k):
    """1D convolution with reflect padding; output length equals ``len(x)``."""
    x = np.asarray(x)
    k = np.asarray(k)
    r = (k.size - 1) // 2
    if r <= 0:
        return x
    xpad = np.pad(x, r, mode="reflect")
    return np.convolve(xpad, k, mode="valid")


def smooth_ma(x, win=5, **kwargs):
    """Moving-average smoothing (``win`` must be odd)."""
    x = np.asarray(x)
    if win <= 1:
        return x
    if win % 2 == 0:
        raise ValueError("moving-average win must be odd")
    k = np.ones(win, dtype=float) / float(win)
    return _conv_reflect(x, k)


def smooth_gaussian(x, sigma=1.0, radius=None, **kwargs):
    """Gaussian smoothing with reflect padding.

    ``sigma`` is in samples (bins); ``radius`` defaults to ``ceil(3*sigma)``.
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
    """Dispatch 1D smoothing by ``mode``.

    ``mode`` in ``{None, "none", "ma"/"moving_average", "gaussian"/"gauss"}``.
    """
    if mode is None or mode == "none":
        return np.asarray(x)
    if mode in ("ma", "moving_average"):
        return smooth_ma(x, **params)
    if mode in ("gaussian", "gauss"):
        return smooth_gaussian(x, **params)
    raise ValueError(f"Unknown smoothing mode: {mode!r}")


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------

def _grad(y, deriv_wrt="index", r=None):
    """Numerical gradient with respect to index or to the radius grid ``r``."""
    if deriv_wrt == "index":
        return np.gradient(y)
    if deriv_wrt == "r":
        if r is None:
            raise ValueError("deriv_wrt='r' requires r array")
        return np.gradient(y, r)
    raise ValueError("deriv_wrt must be 'index' or 'r'")


def apply_feature_1d(x, feature="raw", *, deriv_wrt="index", r=None,
                     hp_smooth_mode="gaussian", hp_smooth_params=None):
    """Apply a single feature transform to a 1D profile.

    Parameters
    ----------
    x : 1D array-like
        Input profile (already smoothed if desired).
    feature : {"raw", "d1", "d2", "highpass"} (aliases accepted)
        - ``raw``      : unchanged.
        - ``d1``       : first derivative.
        - ``d2``       : second derivative.
        - ``highpass`` : ``x - smooth(x)`` using the hp baseline smoother.
    deriv_wrt : {"index", "r"}
        Derivative coordinate for ``d1``/``d2``.
    r : 1D array-like or None
        Radii grid required when ``deriv_wrt="r"``.
    hp_smooth_mode, hp_smooth_params
        Baseline smoother config for ``highpass``.

    Returns
    -------
    y : np.ndarray
    """
    x = np.asarray(x)

    if feature is None or feature == "raw":
        return x
    if feature in ("d1", "1", 1):
        return _grad(x, deriv_wrt=deriv_wrt, r=r)
    if feature in ("d2", "2", 2):
        return _grad(_grad(x, deriv_wrt=deriv_wrt, r=r), deriv_wrt=deriv_wrt, r=r)
    if feature in ("highpass", "hp", "baseline"):
        if hp_smooth_params is None:
            hp_smooth_params = {}
        baseline = smooth_1d(x, mode=hp_smooth_mode, **hp_smooth_params)
        return x - baseline

    raise ValueError(f"Unknown feature: {feature!r}")


def transform_profile(
    x,
    *,
    feature="d1",
    smooth_mode="gaussian",
    smooth_params=None,
    deriv_wrt="index",
    r=None,
    hp_smooth_mode="gaussian",
    hp_smooth_params=None,
):
    """Smooth then feature-transform a profile (1D) or LUT stack (2D).

    For a 2D input the transform is applied row by row (clear and adequate for
    LUT precompute).

    Parameters
    ----------
    x : (n_r,) or (n_steps, n_r) array-like
        Profile or LUT stack.
    feature : see :func:`apply_feature_1d`.
    smooth_mode, smooth_params
        Main smoother applied before the feature.
    deriv_wrt, r
        Derivative coordinate and radii grid.
    hp_smooth_mode, hp_smooth_params
        Baseline smoother for the ``highpass`` feature.

    Returns
    -------
    y : np.ndarray
        Same shape as ``x``.

    Raises
    ------
    ValueError
        If ``x`` is not 1D or 2D.
    """
    if smooth_params is None:
        smooth_params = {}
    if hp_smooth_params is None:
        hp_smooth_params = {}

    arr = np.asarray(x)

    if arr.ndim == 1:
        y = smooth_1d(arr, mode=smooth_mode, **smooth_params)
        return apply_feature_1d(
            y, feature=feature, deriv_wrt=deriv_wrt, r=r,
            hp_smooth_mode=hp_smooth_mode, hp_smooth_params=hp_smooth_params,
        )

    if arr.ndim == 2:
        out = np.empty_like(arr)
        for i in range(arr.shape[0]):
            y = smooth_1d(arr[i], mode=smooth_mode, **smooth_params)
            out[i] = apply_feature_1d(
                y, feature=feature, deriv_wrt=deriv_wrt, r=r,
                hp_smooth_mode=hp_smooth_mode, hp_smooth_params=hp_smooth_params,
            )
        return out

    raise ValueError("x must be 1D (profile) or 2D (LUT stack)")
