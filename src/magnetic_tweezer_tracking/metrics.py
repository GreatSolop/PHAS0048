"""
Accuracy metrics for fixed (surface-attached) beads moved by a piezo stage.

Derived from legacy_code/tracking_2/modular_evaluate.py (_load_piezo_excel,
plateau_std_from_piezo, and the alignment and metrics in track_and_plot) and
legacy_code/solution/tracking_ref/metrics.py (same metric names), without the
plotting. The conventions are listed in the Notes of `evaluate_fixed_bead`.
"""

import math
import os
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

__all__ = [
    "FixedBeadMetrics",
    "PlateauStats",
    "align_offset",
    "evaluate_fixed_bead",
    "piezo_on_frames",
    "plateau_bounds",
    "plateau_statistics",
    "pooled_scatter",
    "read_piezo_log",
    "rms_bias",
    "total_resolution",
]


# -----------------------------------------------------------------------------
# Result records
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class PlateauStats:
    """
    Store the statistics of the settled samples of one plateau (heights in
    micrometres).

    Attributes
    ----------
    index : int
        Plateau number k in the segmentation, counting the plateaus skipped as
        too short.
    start, end : int
        First and last settled sample (inclusive), as frame indices on the
        original frame axis.
    n_frames : int
        Number of settled samples n_k.
    reference_mean_um : float
        Mean reference height mean(z_ref) in micrometres.
    tracked_mean_um : float
        Mean tracked height mean(z_tracked) in micrometres.
    residual_std_um : float
        Residual standard deviation sigma_k = std(z_tracked - z_ref) in
        micrometres.
    """

    index: int
    start: int
    end: int
    n_frames: int
    reference_mean_um: float
    tracked_mean_um: float
    residual_std_um: float

    @property
    def bias_um(self) -> float:
        """Return the plateau bias in micrometres, mean tracked minus mean reference height."""
        # b_k = mean(z_tracked) - mean(z_ref)
        return self.tracked_mean_um - self.reference_mean_um


@dataclass(frozen=True)
class FixedBeadMetrics:
    """
    Store the fixed-bead metrics of one tracked trace, as returned by
    `evaluate_fixed_bead` (heights in micrometres).

    Attributes
    ----------
    offset_um : float
        Single constant offset median(z_tracked - z_piezo), added to the piezo
        heights to give the reference z_ref.
    plateaus : tuple of PlateauStats
        Statistics of the kept plateaus, in order.
    scatter_um : float
        Pooled scatter sigma (see `pooled_scatter`).
    bias_rms_um : float
        Frame-weighted RMS bias b_RMS (see `rms_bias`).
    total_um : float
        Total resolution sqrt(sigma^2 + b_RMS^2) (see `total_resolution`).
    bias_mean_um : float
        Frame-weighted mean bias sum n_k b_k / sum n_k. It is signed, so plateau
        biases of opposite sign cancel.
    """

    offset_um: float
    plateaus: tuple[PlateauStats, ...]
    scatter_um: float
    bias_rms_um: float
    total_um: float
    bias_mean_um: float

    def summary_nm(self) -> dict[str, float | int]:
        """
        Return the headline numbers in nanometres.

        Returns
        -------
        summary : dict
            "n_plateaus" and "n_frames" (int): the number of kept plateaus and
            their total number of settled samples. "scatter_nm", "bias_rms_nm",
            "total_nm" and "bias_mean_nm" (float): the metrics converted from
            micrometres.
        """
        return {
            # Kept plateaus and their settled samples
            "n_plateaus": len(self.plateaus),
            "n_frames": int(sum(p.n_frames for p in self.plateaus)),
            # Micrometres -> nanometres
            "scatter_nm": 1000.0 * self.scatter_um,
            "bias_rms_nm": 1000.0 * self.bias_rms_um,
            "total_nm": 1000.0 * self.total_um,
            "bias_mean_nm": 1000.0 * self.bias_mean_um,
        }


# -----------------------------------------------------------------------------
# Piezo log
# -----------------------------------------------------------------------------


def read_piezo_log(
    path: str | os.PathLike,
    *,
    frame_column: str | None = None,
    z_column: str | None = None,
    sheet: int | str = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Read a piezo log: frame numbers and commanded heights in micrometres.

    By default the first column holds frame numbers and the second the height,
    as in the project's piezo_*.xlsx files. Frame numbers are shifted so that
    the first logged frame is frame 0; this assumes the log starts at the first
    frame of the tracked video. Rows without a frame number are ignored. A row
    whose height is blank keeps a NaN height, so that frame gets no reference
    height, as in the evaluation code behind Table 1.

    Parameters
    ----------
    path : str or os.PathLike
        Log file: a .csv file, or else an Excel workbook (read with openpyxl).
    frame_column : str, optional
        Name of the frame-number column; the first column if not given.
    z_column : str, optional
        Name of the height column (micrometres); the second column if not given.
    sheet : int or str, default 0
        Excel sheet index or name; ignored for .csv files.

    Returns
    -------
    frames : (n,) np.ndarray of float64
        Zero-based frame positions, increasing.
    z_um : (n,) np.ndarray of float64
        Heights in micrometres; NaN where the log has none.

    Raises
    ------
    ValueError
        If fewer than two rows have both a frame number and a height.
    """
    p = os.fspath(path)

    # Read the table: .csv as text, anything else as an Excel workbook
    if p.lower().endswith(".csv"):
        df = pd.read_csv(p)
    else:
        df = pd.read_excel(p, sheet_name=sheet, engine="openpyxl")

    # Frame numbers: the named column, else the first column
    if frame_column:
        frames = df[frame_column].to_numpy(dtype=np.float64)
    else:
        frames = df.iloc[:, 0].to_numpy(dtype=np.float64)

    # Heights: the named column, else the second column
    if z_column:
        z_um = df[z_column].to_numpy(dtype=np.float64)
    else:
        z_um = df.iloc[:, 1].to_numpy(dtype=np.float64)

    # Ignore rows without a frame number (a blank height stays NaN)
    has_frame = np.isfinite(frames)
    frames = frames[has_frame]
    z_um = z_um[has_frame]

    # At least two heights are needed to interpolate between them
    if np.count_nonzero(np.isfinite(z_um)) < 2:
        raise ValueError(
            f"{os.path.basename(p)}: the piezo log needs at least two rows with a frame "
            "number and a height"
        )

    # Sort by frame number (stable: rows with the same frame keep their order)
    order = np.argsort(frames, kind="stable")
    frames = frames[order]
    z_um = z_um[order]

    # Shift so that the first logged frame is frame 0
    return frames - frames[0], z_um


def piezo_on_frames(frames: np.ndarray, z_um: np.ndarray, n_frames: int) -> np.ndarray:
    """
    Interpolate a piezo log onto the video frames 0 .. n_frames - 1.

    Parameters
    ----------
    frames : (n,) array-like
        Zero-based frame positions of the log, strictly increasing, e.g. from
        `read_piezo_log`.
    z_um : (n,) array-like
        Logged heights in micrometres; NaN where the log has none.
    n_frames : int
        Number of frames in the tracked video.

    Returns
    -------
    z_frames : (n_frames,) np.ndarray of float64
        Linearly interpolated heights in micrometres; NaN outside the logged
        frame range, at logged frames whose height is NaN and between such a
        frame and its logged neighbours.

    Raises
    ------
    ValueError
        If `frames` and `z_um` are not 1D arrays of equal length >= 2, or if
        `frames` is not strictly increasing.
    """
    f = np.asarray(frames, dtype=np.float64)
    z = np.asarray(z_um, dtype=np.float64)
    if f.ndim != 1 or f.shape != z.shape or f.size < 2:
        raise ValueError("frames and z_um must be 1D arrays of equal length >= 2")
    if np.any(np.diff(f) <= 0):
        raise ValueError("piezo log frames must be strictly increasing")

    # Frame axis of the tracked video
    x = np.arange(int(n_frames), dtype=np.float64)  # (n_frames,)

    # Linear interpolation, NaN outside the log. A NaN height also gives NaN
    # between it and its neighbours, so a blank is never bridged (bridging
    # could hide a step)
    return np.interp(x, f, z, left=np.nan, right=np.nan)


# -----------------------------------------------------------------------------
# Alignment and plateaus
# -----------------------------------------------------------------------------


def align_offset(tracked_z: np.ndarray, reference_z: np.ndarray) -> float:
    """
    Compute the single alignment offset: the median of tracked_z - reference_z
    over the frames where both are finite.

    Parameters
    ----------
    tracked_z : (n,) array-like
        Tracked heights in micrometres; NaN for missing frames.
    reference_z : (n,) array-like
        Reference (piezo) heights on the same frames, in micrometres.

    Returns
    -------
    offset : float
        Median difference in micrometres; reference_z + offset is aligned with
        the tracked heights.

    Raises
    ------
    ValueError
        If the shapes differ or no frame has both heights.
    """
    t = np.asarray(tracked_z, dtype=np.float64)
    r = np.asarray(reference_z, dtype=np.float64)
    if t.shape != r.shape:
        raise ValueError("tracked_z and reference_z must have the same shape")

    # Frames with both a tracked and a reference height
    m = np.isfinite(t) & np.isfinite(r)
    if not np.any(m):
        raise ValueError("no frames with both a tracked and a reference height")

    # offset = median(z_tracked - z_piezo): one constant, no per-plateau or
    # drift correction
    return float(np.median(t[m] - r[m]))


def plateau_bounds(
    reference_z: np.ndarray,
    *,
    starts: Sequence[int] | None = None,
    threshold_um: float | None = None,
) -> list[int]:
    """
    Compute the plateau boundaries [0, s_1, ..., n] of a reference trace.

    Plateau k covers the samples s_k <= i < s_(k+1), with s_0 = 0.

    Parameters
    ----------
    reference_z : (n,) array-like
        Reference heights in micrometres (no NaN).
    starts : sequence of int, optional
        Manual plateau start indices; 0 is added if absent and out-of-range
        values are ignored.
    threshold_um : float, optional
        Step threshold in micrometres for automatic segmentation, required
        without `starts`. A plateau starts after every run of consecutive
        samples with |diff(reference_z)| > threshold_um.

    Returns
    -------
    bounds : list of int
        Increasing boundaries, from 0 to n.

    Raises
    ------
    ValueError
        If `starts` is not given and `threshold_um` is missing, not finite or
        not positive.
    """
    z = np.asarray(reference_z, dtype=np.float64)
    n = int(z.size)

    # ----- Manual segmentation: plateau starts given by the caller -----
    if starts is not None:
        # Unique and sorted, inside the trace
        s = sorted({int(v) for v in starts if 0 <= int(v) < n})

        # The first plateau starts at sample 0
        if not s or s[0] != 0:
            s = [0, *s]

        # The last plateau ends at n
        return [*s, n]

    # ----- Automatic segmentation: a new plateau after every step -----
    if threshold_um is None or not (math.isfinite(threshold_um) and threshold_um > 0):
        raise ValueError("give plateau starts or a positive step threshold")

    # Samples i followed by a step: |z[i+1] - z[i]| > threshold_um
    step_idx = np.flatnonzero(np.abs(np.diff(z)) > threshold_um)

    # No step: the whole trace is one plateau
    if step_idx.size == 0:
        return [0, n]

    # First sample of each run of consecutive steps: a step spread over several
    # samples starts a single plateau (the guard later removes the rest of the ramp)
    first_of_run = step_idx[np.r_[True, np.diff(step_idx) != 1]]

    # +1 because the new plateau starts on the sample after the step
    return [0] + [int(c) + 1 for c in first_of_run] + [n]


def plateau_statistics(
    reference_z: np.ndarray,
    tracked_z: np.ndarray,
    bounds: Sequence[int],
    *,
    guard: int = 10,
    min_len: int = 20,
    frame_index: np.ndarray | None = None,
) -> list[PlateauStats]:
    """
    Compute the statistics of the settled samples of every plateau (see the
    Notes of `evaluate_fixed_bead`).

    Parameters
    ----------
    reference_z : (n,) array-like
        Aligned reference heights in micrometres.
    tracked_z : (n,) array-like
        Tracked heights on the same samples, in micrometres.
    bounds : sequence of int
        Plateau boundaries, e.g. from `plateau_bounds`; plateau k covers the
        samples bounds[k] <= i < bounds[k + 1].
    guard : int, default 10
        Samples discarded at each end of every plateau, so that only its
        settled part is used.
    min_len : int, default 20
        Fewest settled samples for a plateau to be kept; shorter plateaus, and
        plateaus with fewer than two settled samples, are skipped.
    frame_index : (n,) array-like of int, optional
        Original frame number of each sample (identity if None); used only for
        the reported `start` and `end`.

    Returns
    -------
    plateaus : list of PlateauStats
        One entry per kept plateau, in order.

    Raises
    ------
    ValueError
        If `reference_z` and `tracked_z` are not 1D arrays of equal length.
    """
    ref = np.asarray(reference_z, dtype=np.float64)
    trk = np.asarray(tracked_z, dtype=np.float64)
    if ref.shape != trk.shape or ref.ndim != 1:
        raise ValueError("reference_z and tracked_z must be 1D arrays of equal length")

    # Sample position -> original frame number
    idx = np.arange(ref.size) if frame_index is None else np.asarray(frame_index)

    plateaus = []
    for k in range(len(bounds) - 1):
        # Plateau k is [bounds[k], bounds[k+1]); its settled part, without
        # guard samples at each end, is [s, e)
        s, e = int(bounds[k]) + guard, int(bounds[k + 1]) - guard

        # The sample standard deviation needs at least two settled samples
        if e - s < min_len or e - s <= 1:
            continue

        # Reference and tracked heights of the settled samples
        seg_r, seg_t = ref[s:e], trk[s:e]

        plateaus.append(
            PlateauStats(
                index=k,
                start=int(idx[s]),
                end=int(idx[e - 1]),  # -1 because the end is inclusive
                n_frames=int(e - s),
                reference_mean_um=float(seg_r.mean()),
                tracked_mean_um=float(seg_t.mean()),
                # sigma_k = std(z_tracked - z_ref)
                residual_std_um=float(np.std(seg_t - seg_r, ddof=1)),
            )
        )

    return plateaus


# -----------------------------------------------------------------------------
# Pooled scatter, RMS bias and total resolution
# -----------------------------------------------------------------------------


def pooled_scatter(plateaus: Sequence[PlateauStats]) -> float:
    """
    Compute the pooled scatter: the degrees-of-freedom-weighted pooled residual
    standard deviation of the plateaus.

    Parameters
    ----------
    plateaus : sequence of PlateauStats
        Plateau statistics, e.g. from `plateau_statistics`.

    Returns
    -------
    scatter : float
        sqrt(sum (n_k - 1) sigma_k^2 / sum (n_k - 1)) in micrometres, over the
        plateaus with n_k > 1; NaN if there are none.
    """
    # Settled samples n_k and residual standard deviation sigma_k of each plateau
    n_k = np.array([p.n_frames for p in plateaus], dtype=np.float64)
    sigma_k = np.array([p.residual_std_um for p in plateaus], dtype=np.float64)

    # Degrees of freedom; plateaus without any carry no weight
    dof = n_k - 1.0
    valid = dof > 0
    if not np.any(valid):
        return np.nan

    # Pooled variance: sum (n_k - 1) sigma_k^2 / sum (n_k - 1)
    pooled_var = np.sum(dof[valid] * sigma_k[valid] ** 2) / np.sum(dof[valid])

    # Pooled scatter: sigma = sqrt(pooled variance)
    return float(np.sqrt(pooled_var))


def rms_bias(plateaus: Sequence[PlateauStats]) -> float:
    """
    Compute the frame-weighted root-mean-square plateau bias.

    Parameters
    ----------
    plateaus : sequence of PlateauStats
        Plateau statistics, e.g. from `plateau_statistics`.

    Returns
    -------
    bias_rms : float
        sqrt(sum n_k b_k^2 / sum n_k) in micrometres, with b_k the bias of
        plateau k; NaN if the plateaus hold no frames.
    """
    # Settled samples n_k of each plateau; no frames, no bias
    n_k = np.array([p.n_frames for p in plateaus], dtype=np.float64)
    if n_k.sum() <= 0:
        return np.nan

    # Bias of each plateau: b_k = mean(z_tracked) - mean(z_ref)
    b_k = np.array([p.bias_um for p in plateaus], dtype=np.float64)

    # b_RMS = sqrt(sum n_k b_k^2 / sum n_k): biases of opposite sign cannot cancel
    return float(np.sqrt(np.sum(n_k * b_k * b_k) / n_k.sum()))


def total_resolution(plateaus: Sequence[PlateauStats]) -> float:
    """
    Compute the total resolution: pooled scatter and RMS bias added in quadrature.

    Parameters
    ----------
    plateaus : sequence of PlateauStats
        Plateau statistics, e.g. from `plateau_statistics`.

    Returns
    -------
    total : float
        sqrt(scatter^2 + bias_rms^2) in micrometres, from `pooled_scatter` and
        `rms_bias`; NaN if either is NaN and the other finite.
    """
    # Random and systematic components
    scatter = pooled_scatter(plateaus)
    bias = rms_bias(plateaus)

    # total = sqrt(scatter^2 + bias^2)
    return float(math.hypot(scatter, bias))


# -----------------------------------------------------------------------------
# Fixed-bead evaluation
# -----------------------------------------------------------------------------


def evaluate_fixed_bead(
    tracked_z: np.ndarray,
    piezo_z: np.ndarray,
    *,
    plateau_starts: Sequence[int] | None = None,
    min_step_nm: float | None = None,
    guard: int = 10,
    min_len: int = 20,
) -> FixedBeadMetrics:
    """
    Compute the fixed-bead metrics of one tracked trace against the piezo
    reference.

    Parameters
    ----------
    tracked_z : (n,) array-like
        Tracked heights in micrometres, one per frame; NaN for missing frames.
    piezo_z : (n,) array-like
        Piezo heights on the same frames in micrometres, e.g. from
        `piezo_on_frames`; NaN where there is no reference height.
    plateau_starts : sequence of int, optional
        Plateau start frames on the original frame axis. Frames outside the
        trace are ignored, and a start frame without both heights moves to the
        next frame that has them (or to the last such frame if none follows).
    min_step_nm : float, optional
        Smallest commanded step in nanometres; automatic segmentation uses a
        threshold of 0.75 * min_step_nm. Required when `plateau_starts` is not
        given.
    guard : int, default 10
        Samples discarded at each end of every plateau (Notes, item 5).
    min_len : int, default 20
        Fewest settled samples for a plateau to be kept (Notes, item 5).

    Returns
    -------
    metrics : FixedBeadMetrics
        Offset, kept plateaus, pooled scatter, RMS bias, total resolution and
        mean bias, in micrometres.

    Raises
    ------
    ValueError
        If the traces differ in shape or have no frame with both heights, if
        neither `plateau_starts` nor a positive, finite `min_step_nm` is given,
        or if no plateau has enough settled frames.

    Notes
    -----
    These are the conventions of the evaluation code that produced Table 1 of
    the dissertation (legacy_code/tracking_2/modular_evaluate.py):

    1) The piezo log is interpolated linearly onto the tracked frame axis (see
       `piezo_on_frames`). Frames outside the logged range, and frames whose
       logged height is blank, get no reference height; a blank is never
       bridged by interpolation, which could hide a step.
    2) A single constant offset aligns the two coordinate systems:
       offset = median(z_tracked - z_piezo) over the frames where both are
       finite, and the reference is z_ref = z_piezo + offset. No per-plateau or
       drift correction is applied.
    3) Frames without both heights are dropped before segmentation; the sample
       counts below refer to the remaining frames.
    4) Plateaus start at user-supplied frames, or automatically after every run
       of consecutive samples with |diff(z_ref)| > threshold. The threshold used
       for the project was 0.75 times the smallest commanded step
       (5 nm -> 3.75 nm).
    5) Only the settled part of each plateau is used: `guard` samples are
       discarded at both ends, and plateaus with fewer than `min_len` remaining
       samples are skipped (project values: 10 and 20).
    6) For plateau k with n_k samples: residual standard deviation
       sigma_k = std(z_tracked - z_ref, ddof=1) and bias
       b_k = mean(z_tracked) - mean(z_ref).
    7) Pooled scatter sigma = sqrt(sum (n_k - 1) sigma_k^2 / sum (n_k - 1)),
       frame-weighted RMS bias b_RMS = sqrt(sum n_k b_k^2 / sum n_k) and total
       resolution sqrt(sigma^2 + b_RMS^2).

    All heights are in micrometres; `FixedBeadMetrics.summary_nm` converts the
    headline numbers to nanometres.
    """
    t = np.asarray(tracked_z, dtype=np.float64)
    pz = np.asarray(piezo_z, dtype=np.float64)

    # --- 1) Single constant offset: median(z_tracked - z_piezo) ---
    offset = align_offset(t, pz)

    # --- 2) Keep the frames with both heights; z_ref = z_piezo + offset ---
    keep = np.flatnonzero(np.isfinite(t) & np.isfinite(pz))  # kept sample -> frame index
    ref = pz[keep] + offset
    trk = t[keep]

    # --- 3) Plateau boundaries on the kept samples ---
    if plateau_starts is not None:
        # Start frames inside the trace -> kept samples: a dropped start frame
        # moves to the next kept frame
        starts = sorted(
            {int(np.searchsorted(keep, int(f))) for f in plateau_starts if 0 <= int(f) < t.size}
        )

        # A start after the last kept frame moves onto that frame
        starts = [min(s, keep.size - 1) for s in starts]
        bounds = plateau_bounds(ref, starts=starts)
    else:
        if min_step_nm is None:
            raise ValueError("give plateau_starts or min_step_nm for automatic segmentation")

        # threshold = 0.75 * smallest step, nanometres -> micrometres (5 nm -> 3.75 nm)
        bounds = plateau_bounds(ref, threshold_um=0.75 * float(min_step_nm) / 1000.0)

    # --- 4) Statistics of the settled part of each plateau ---
    plateaus = plateau_statistics(ref, trk, bounds, guard=guard, min_len=min_len, frame_index=keep)
    if not plateaus:
        raise ValueError(
            "no plateau has enough settled frames; check the segmentation, guard and min_len"
        )

    # --- 5) Pooled scatter, RMS bias and total resolution ---
    scatter = pooled_scatter(plateaus)
    bias_rms = rms_bias(plateaus)
    total = total_resolution(plateaus)

    # Frame-weighted mean bias: sum n_k b_k / sum n_k (signed, so biases can cancel)
    n_k = np.array([p.n_frames for p in plateaus], dtype=np.float64)
    b_k = np.array([p.bias_um for p in plateaus], dtype=np.float64)
    bias_mean = float(np.sum(n_k * b_k) / n_k.sum())

    return FixedBeadMetrics(
        offset_um=offset,
        plateaus=tuple(plateaus),
        scatter_um=scatter,
        bias_rms_um=bias_rms,
        total_um=total,
        bias_mean_um=bias_mean,
    )
