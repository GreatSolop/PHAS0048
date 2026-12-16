"""
End-to-end z tracking
=====================

Track the axial position ``z`` (and lateral centre ``x, y``) of a bead across a
video by matching each frame's radial profile against an axial LUT.

Per frame:

1. read the frame, take a single channel,
2. find the lateral centre and radial profile (via :func:`radial_profile`,
   which internally calls the CoM + 1DCC lateral tracker),
3. optional scalar offset subtraction,
4. optional feature transform (raw / d1 / d2 / highpass),
5. match against the LUT and refine z with a local quadratic fit.

Frames that fail to decode produce ``NaN`` rows so that the output has exactly
one row per input frame.
"""

import time

import cv2
import numpy as np

from .radial_profile import radial_profile
from .features import transform_profile
from .matching import match_and_refine

__all__ = [
    "subtract_profile_offset",
    "track_z_video",
]


def subtract_profile_offset(profiles, offset_mode):
    """Subtract a scalar offset from each profile.

    Parameters
    ----------
    profiles : (n_r,) or (n_steps, n_r) array-like
        A single profile or a LUT stack.
    offset_mode : {None, "median", "mean"}
        Offset estimator. ``None`` returns the input unchanged.

    Returns
    -------
    out : np.ndarray (float32)
        Offset-subtracted profile(s), same shape as the input.
    """
    if offset_mode is None:
        return np.asarray(profiles, dtype=np.float32)

    mode = str(offset_mode).lower()
    arr = np.asarray(profiles, dtype=np.float32)

    if mode == "median":
        reducer = np.median
    elif mode == "mean":
        reducer = np.mean
    else:
        raise ValueError("offset_mode must be None, 'median', or 'mean'")

    if arr.ndim == 1:
        return arr - np.float32(reducer(arr))
    if arr.ndim == 2:
        offsets = reducer(arr, axis=1, keepdims=True).astype(np.float32)
        return arr - offsets
    raise ValueError("profiles must be 1D or 2D")


def track_z_video(
    track_video_path,
    lut_profiles,
    z_um,
    r,
    mode="ncc",
    *,
    match_mode="ncc",
    window=5,
    feature="raw",
    offset_mode=None,
    smooth_mode=None,
    smooth_params=None,
    deriv_wrt="index",
    hp_smooth_mode="gaussian",
    hp_smooth_params=None,
    margin=1.0,
    n_angles=64,
    border_mode=cv2.BORDER_REFLECT_101,
    border_value=0.0,
):
    """Track ``z`` (and lateral ``x, y``) across a video.

    Parameters
    ----------
    track_video_path : str
        Tracking video path.
    lut_profiles : (n_steps, n_r) array-like
        LUT profile stack (raw, untransformed).
    z_um : (n_steps,) array-like
        LUT z positions (micrometres).
    r : 1D array-like
        Radii grid (must match the one used to build the LUT).
    mode : str
        Matching metric, or ``"feature"`` to enable a feature transform on both
        the LUT and frame profiles before matching with ``match_mode``.
    match_mode : str
        Metric used when ``mode == "feature"``.
    window : int
        Quadratic refinement window (odd, >= 3).
    feature : {"raw","d1","d2","highpass"}
        Feature transform used when ``mode == "feature"``.
    offset_mode : {None,"median","mean"}
        Scalar offset subtraction applied to LUT and frame profiles.
    smooth_mode, smooth_params, deriv_wrt, hp_smooth_mode, hp_smooth_params
        Forwarded to :func:`transform_profile` when ``mode == "feature"``.
    margin, n_angles, border_mode, border_value
        Forwarded to :func:`radial_profile`.

    Returns
    -------
    z_refined : (n_frames,) float32
        Quadratically refined z per frame (NaN for unreadable frames).
    z_discrete : (n_frames,) float32
        Nearest discrete LUT z per frame.
    x_px, y_px : (n_frames,) float32
        Lateral bead centre in ROI pixels (NaN where unavailable).
    n_frames : int
        Number of frames reported by the video.
    time_taken_s : float
        Wall-clock time spent in the tracking loop.
    """
    mode = str(mode).lower()
    use_feature = (mode == "feature")
    matcher_mode = str(match_mode).lower() if use_feature else mode

    # Apply optional offset to the LUT, then optionally feature-transform it once.
    lut_profiles = subtract_profile_offset(lut_profiles, offset_mode)
    if use_feature:
        lut_profiles_use = transform_profile(
            lut_profiles, feature=feature, smooth_mode=smooth_mode,
            smooth_params=smooth_params, deriv_wrt=deriv_wrt, r=r,
            hp_smooth_mode=hp_smooth_mode, hp_smooth_params=hp_smooth_params,
        )
    else:
        lut_profiles_use = lut_profiles

    z_um = np.asarray(z_um)

    cap = cv2.VideoCapture(track_video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {track_video_path!r}")

    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    z_discrete = np.full(n_frames, np.nan, dtype=np.float32)
    z_refined = np.full(n_frames, np.nan, dtype=np.float32)
    x_px = np.full(n_frames, np.nan, dtype=np.float32)
    y_px = np.full(n_frames, np.nan, dtype=np.float32)

    t0 = time.perf_counter()

    for k in range(n_frames):
        ret, frame = cap.read()
        if not ret or frame is None:
            # Predictable bad/short frame: leave NaNs, keep row alignment.
            continue

        img = frame[:, :, 0] if frame.ndim == 3 else frame
        img = np.asarray(img, dtype=np.float32)

        frame_profile, center = radial_profile(
            img, r=r, margin=float(margin), n_angles=int(n_angles),
            border_mode=border_mode, border_value=float(border_value),
            return_center=True,
        )
        x_px[k], y_px[k] = np.float32(center[0]), np.float32(center[1])

        frame_profile = subtract_profile_offset(frame_profile, offset_mode)
        if use_feature:
            frame_profile = transform_profile(
                frame_profile, feature=feature, smooth_mode=smooth_mode,
                smooth_params=smooth_params, deriv_wrt=deriv_wrt, r=r,
                hp_smooth_mode=hp_smooth_mode, hp_smooth_params=hp_smooth_params,
            )

        z_hat, i0, delta, vals = match_and_refine(
            lut_profiles_use, frame_profile, z_um,
            window=int(window), mode=matcher_mode,
            refine=True, return_confidence=False, return_flags=False,
        )
        z_refined[k] = np.float32(z_hat)
        z_discrete[k] = np.float32(z_um[int(i0)])

    cap.release()
    time_taken_s = time.perf_counter() - t0

    return z_refined, z_discrete, x_px, y_px, n_frames, time_taken_s
