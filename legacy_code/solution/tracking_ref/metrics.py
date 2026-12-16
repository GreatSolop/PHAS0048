"""
Fixed-bead evaluation metrics
=============================

Clean utility functions for evaluating a tracked z trace against a known piezo
reference, distilled from the original notebook evaluation code.

Definitions (all in the same length unit as the inputs, typically micrometres):

- **pooled scatter** : within-plateau residual std pooled across plateaus
  (degrees-of-freedom weighted) -- the random component of resolution.
- **RMS bias**       : frame-weighted RMS of per-plateau mean residuals --
  the systematic component, without sign cancellation across plateaus.
- **total resolution** : ``sqrt(pooled_scatter^2 + rms_bias^2)``.

These operate on already-aligned arrays / per-plateau statistics; loading,
interpolation and plotting are intentionally left to callers.
"""

import numpy as np

__all__ = [
    "plateau_residuals",
    "pooled_scatter",
    "rms_bias",
    "total_resolution",
]


def plateau_residuals(piezo_z, tracked_z, bounds, *, guard=10, min_len=20, ddof=1):
    """Per-plateau residual statistics from aligned z traces.

    For each plateau ``[s, e)`` (from ``bounds``) a ``guard`` margin is trimmed
    from both ends and plateaus shorter than ``min_len`` (after trimming) are
    skipped. Within each kept plateau the residual ``tracked - piezo`` std and
    the per-plateau means are computed.

    Parameters
    ----------
    piezo_z, tracked_z : 1D array-like
        Aligned reference and tracked z (same shape).
    bounds : sequence of int
        Plateau boundaries; plateau ``k`` is ``[bounds[k], bounds[k+1])``.
    guard : int
        Frames trimmed from each plateau end before computing statistics.
    min_len : int
        Minimum trimmed-plateau length to keep.
    ddof : int
        Delta degrees of freedom for the std estimates.

    Returns
    -------
    plateaus : list of dict
        Each with ``n_frames``, ``piezo_mean``, ``tracked_mean``,
        ``residual_std``, and the trimmed ``start_frame``/``end_frame``.
    """
    piezo_z = np.asarray(piezo_z, dtype=float)
    tracked_z = np.asarray(tracked_z, dtype=float)
    if piezo_z.shape != tracked_z.shape:
        raise ValueError("piezo_z and tracked_z must have the same shape")

    plateaus = []
    for k in range(len(bounds) - 1):
        s, e = int(bounds[k]), int(bounds[k + 1])
        s2, e2 = s + guard, e - guard
        if e2 - s2 < min_len:
            continue

        seg_p = piezo_z[s2:e2]
        seg_t = tracked_z[s2:e2]
        seg_r = seg_t - seg_p

        plateaus.append({
            "plateau_index": k,
            "start_frame": int(s2),
            "end_frame": int(e2 - 1),
            "n_frames": int(e2 - s2),
            "piezo_mean": float(np.mean(seg_p)),
            "tracked_mean": float(np.mean(seg_t)),
            "residual_std": float(np.std(seg_r, ddof=ddof)),
        })
    return plateaus


def pooled_scatter(plateaus):
    """Degrees-of-freedom weighted pooled within-plateau residual std.

    Parameters
    ----------
    plateaus : list of dict
        As returned by :func:`plateau_residuals` (needs ``n_frames`` and
        ``residual_std``).

    Returns
    -------
    float
        Pooled scatter, or NaN if there are no usable degrees of freedom.
    """
    if not plateaus:
        return float("nan")
    n_k = np.array([p["n_frames"] for p in plateaus], dtype=float)
    sigma_k = np.array([p["residual_std"] for p in plateaus], dtype=float)

    dof = n_k - 1.0
    denom = float(np.sum(dof))
    if denom <= 0:
        return float("nan")
    return float(np.sqrt(np.sum(dof * (sigma_k ** 2)) / denom))


def rms_bias(plateaus):
    """Frame-weighted RMS of per-plateau mean residuals (no sign cancellation).

    Parameters
    ----------
    plateaus : list of dict
        As returned by :func:`plateau_residuals`.

    Returns
    -------
    float
        RMS bias, or NaN if there are no frames.
    """
    if not plateaus:
        return float("nan")
    n_k = np.array([p["n_frames"] for p in plateaus], dtype=float)
    bias_k = np.array([p["tracked_mean"] - p["piezo_mean"] for p in plateaus], dtype=float)

    n_sum = float(np.sum(n_k))
    if n_sum <= 0:
        return float("nan")
    return float(np.sqrt(np.sum(n_k * (bias_k ** 2)) / n_sum))


def total_resolution(plateaus):
    """Total resolution ``sqrt(pooled_scatter^2 + rms_bias^2)``.

    Parameters
    ----------
    plateaus : list of dict
        As returned by :func:`plateau_residuals`.

    Returns
    -------
    float
        Total resolution, or NaN if either component is undefined.
    """
    s = pooled_scatter(plateaus)
    b = rms_bias(plateaus)
    if not (np.isfinite(s) and np.isfinite(b)):
        return float("nan")
    return float(np.sqrt(s ** 2 + b ** 2))
