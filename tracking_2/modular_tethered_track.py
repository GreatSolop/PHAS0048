import time
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .modular_lut_builder import build_lut_profiles
from .modular_profile_builder import radial_profile
from .modular_feature_transform import transform_profile
from .modular_matcher import match_and_refine


def _subtract_profile_offset(profiles, offset_mode):
    """
    Subtract a scalar offset from each profile.

    Parameters
    ----------
    profiles : (n_r,) or (n_steps, n_r) array-like
        Input profile or LUT stack.
    offset_mode : {None, "median", "mean"}
        Offset estimator. If None, profiles are returned unchanged.

    Returns
    -------
    out : np.ndarray
        Offset-subtracted profile(s), same shape as input.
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


def track_tethered_bead(
    lut_video_path,
    lut_excel_path,
    track_video_path,
    r,
    piezo_step_nm,
    *,
    title="Tethered bead tracking",
    mode="l1",
    match_mode="l1",
    feature="raw",
    offset_mode=None,
    window=5,
    smooth_mode=None,
    smooth_params=None,
    deriv_wrt="index",
    hp_smooth_mode="gaussian",
    hp_smooth_params=None,
    margin=5.0,
    n_angles=64,
    border_mode=cv2.BORDER_REFLECT_101,
    border_value=0.0,
    show=True,
):
    """
    Track a tethered bead video and plot x, y, z traces.

    Parameters
    ----------
    lut_video_path : str
        LUT video path.
    lut_excel_path : str
        LUT Excel path.
    track_video_path : str
        Tethered bead tracking video path.
    r : (n_r,) array-like
        Radii used for radial profile generation.
    piezo_step_nm : float
        LUT piezo step size in nm.
    title : str, default "Tethered bead tracking"
        Plot title prefix.
    mode : {"l1","l2","ncc","cosine","chi2_sym","chi2_pearson","feature"}, default "l1"
        Matching mode. Use mode="feature" to enable feature-space matching.
    match_mode : {"l1","l2","ncc","cosine","chi2_sym","chi2_pearson"}, default "l1"
        Matcher used only when mode="feature".
    feature : {"raw","d1","d2","highpass"}, default "raw"
        Feature transform used only when mode="feature".
    offset_mode : {None, "median", "mean"}, default None
        Optional scalar offset subtraction applied to both LUT and frame profiles
        before matching / feature transform.
    window : int, default 5
        Quadratic refinement window passed to match_and_refine.
    smooth_mode, smooth_params, deriv_wrt, hp_smooth_mode, hp_smooth_params
        Passed through to transform_profile when mode="feature".
    margin : float, default 5.0
        Margin in pixels for radial_profile / LUT building.
    n_angles : int, default 64
        Number of angular samples per radius.
    border_mode, border_value
        Passed through to radial_profile.
    show : bool, default True
        If True, call plt.show().

    Returns
    -------
    fig, axes, results
        fig, axes : matplotlib figure and axes
        results : dict with arrays and a dataframe:
            - frames
            - x_px
            - y_px
            - z_refined_um
            - z_discrete_um
            - data (DataFrame)
            - timing / parameter metadata
    """
    mode = str(mode).lower()
    matcher_mode = str(match_mode).lower()

    lut = build_lut_profiles(
    lut_video_path=lut_video_path,
    lut_excel_path=lut_excel_path,
    piezo_step_nm=piezo_step_nm,
    frame_col="Frame number",
    z_col="Piezo z position",
    margin=float(margin),
    r=r,
    n_angles=int(n_angles),
    border_mode=border_mode,
    border_value=float(border_value),
    )

    r = np.asarray(lut["r"], dtype=np.float32)
    z_um = np.asarray(lut["z_um"], dtype=np.float64)
    lut_profiles_raw = np.asarray(lut["profiles"], dtype=np.float32)
    lut_profiles_off = _subtract_profile_offset(lut_profiles_raw, offset_mode)

    use_feature = (mode == "feature")
    if use_feature:
        lut_profiles_use = transform_profile(
            lut_profiles_off,
            feature=feature,
            smooth_mode=smooth_mode,
            smooth_params=smooth_params,
            deriv_wrt=deriv_wrt,
            r=r,
            hp_smooth_mode=hp_smooth_mode,
            hp_smooth_params=hp_smooth_params,
        )
        matcher_to_use = matcher_mode
    else:
        lut_profiles_use = lut_profiles_off
        matcher_to_use = mode

    cap = cv2.VideoCapture(track_video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {track_video_path!r}")

    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = np.arange(n_frames, dtype=int)

    x_px = np.full(n_frames, np.nan, dtype=np.float32)
    y_px = np.full(n_frames, np.nan, dtype=np.float32)
    z_refined_um = np.full(n_frames, np.nan, dtype=np.float32)
    z_discrete_um = np.full(n_frames, np.nan, dtype=np.float32)

    t0 = time.perf_counter()

    for k in range(n_frames):
        ok, frame = cap.read()
        if not ok or frame is None:
            continue

        img = frame[:, :, 0] if frame.ndim == 3 else frame
        img = np.asarray(img, dtype=np.float32)

        try:
            frame_profile, center = radial_profile(
                img,
                r=r,
                margin=float(margin),
                n_angles=int(n_angles),
                border_mode=border_mode,
                border_value=float(border_value),
                return_center=True,
            )
        except Exception:
            continue

        x_px[k], y_px[k] = np.float32(center[0]), np.float32(center[1])

        frame_profile = _subtract_profile_offset(frame_profile, offset_mode)

        if use_feature:
            frame_profile = transform_profile(
                frame_profile,
                feature=feature,
                smooth_mode=smooth_mode,
                smooth_params=smooth_params,
                deriv_wrt=deriv_wrt,
                r=r,
                hp_smooth_mode=hp_smooth_mode,
                hp_smooth_params=hp_smooth_params,
            )

        try:
            z_hat, i0, delta, vals = match_and_refine(
                lut_profiles_use,
                frame_profile,
                z_um,
                mode=matcher_to_use,
                window=int(window),
                refine=True,
                return_confidence=False,
                return_flags=False,
            )
        except Exception:
            continue

        z_refined_um[k] = np.float32(z_hat)
        z_discrete_um[k] = np.float32(z_um[int(i0)])

    cap.release()
    time_taken_s = time.perf_counter() - t0
    fps = (n_frames / time_taken_s) if time_taken_s > 0 else float("inf")

    data = pd.DataFrame({
        "frame": frames,
        "x_px": x_px,
        "y_px": y_px,
        "z_refined_um": z_refined_um,
        "z_discrete_um": z_discrete_um,
    })

    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)

    axes[0].plot(frames, x_px)
    axes[0].set_ylabel("x (px)")
    axes[0].set_title(
        f"{title}\n"
        f"mode={mode}, matcher={matcher_to_use}, feature={feature}, "
        f"offset={offset_mode}, fps={fps:.1f}"
    )

    axes[1].plot(frames, y_px)
    axes[1].set_ylabel("y (px)")

    axes[2].plot(frames, z_refined_um, label="z_refined")
    axes[2].set_xlabel("Frame")
    axes[2].set_ylabel("z (um)")
    axes[2].legend(loc="best")

    plt.tight_layout()
    if show:
        plt.show()

    results = {
        "title": title,
        "lut_video_path": lut_video_path,
        "lut_excel_path": lut_excel_path,
        "track_video_path": track_video_path,
        "frames": frames,
        "x_px": x_px,
        "y_px": y_px,
        "z_refined_um": z_refined_um,
        "z_discrete_um": z_discrete_um,
        "data": data,
        "r": r,
        "z_um": z_um,
        "lut_profiles_raw": lut_profiles_raw,
        "lut_profiles_used": np.asarray(lut_profiles_use),
        "mode": mode,
        "match_mode": matcher_mode,
        "matcher_used": matcher_to_use,
        "feature": feature,
        "offset_mode": offset_mode,
        "window": int(window),
        "margin": float(margin),
        "n_angles": int(n_angles),
        "time_s": float(time_taken_s),
        "max_fps": float(fps),
        "n_frames": int(n_frames),
        "n_valid_xyz": int(np.sum(
            np.isfinite(x_px) & np.isfinite(y_px) & np.isfinite(z_refined_um)
        )),
    }

    return fig, axes, results