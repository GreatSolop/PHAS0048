import os, cv2
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import time


import sys
sys.path.append("..")      # one level up

from tracking_2.modular_lut_builder import build_lut_profiles
from tracking_2.modular_track import track_z_video



def track_video(
    lut_path,
    lut_excel,
    tracked_path,
    r,
    piezo_step_nm,
    MARGIN_PX = 5,
    *,
    match_mode="l1",          # metric after feature transform
    feature="d1",             # "raw" | "d1" | "d2" | "highpass"
    deriv_wrt="index",        # "index" | "r"
):

    margin = float(MARGIN_PX)
    n_angles = 64

    lut = build_lut_profiles(
        lut_video_path=lut_path,
        lut_excel_path=lut_excel,
        piezo_step_nm=piezo_step_nm,
        margin=margin,
        r=r,
        n_angles=n_angles
    )

    lut_profiles = lut["profiles"]
    z_um = lut["z_um"]

    t0 = time.perf_counter()
    z_refined, z_discrete, num_of_frames = track_z_video(
        tracked_path,
        lut_profiles,
        z_um,
        r,
        mode="feature",
        match_mode=match_mode,
        feature=feature,
        smooth_mode=None,
        smooth_params=None,
        deriv_wrt=deriv_wrt,
        hp_smooth_mode=None,
        hp_smooth_params=None,
        margin=margin,
        n_angles=n_angles
    )
    time_taken_s = time.perf_counter() - t0

    return z_refined, z_discrete, num_of_frames, z_um, time_taken_s


def _load_piezo_excel(piezo_excel):
    """
    Minimal loader for piezo xlsx.

    Expects:
      - column 0: frame index (often starts at 1)
      - column 1: piezo height (typically already min-shifted to 0)
    """
    df = pd.read_excel(piezo_excel)

    if "frame" in df.columns:
        frames = df["frame"].to_numpy(dtype=float)
    else:
        frames = df.iloc[:, 0].to_numpy(dtype=float)

    values = df.iloc[:, 1].to_numpy(dtype=float)

    # Convert to 0-based frame indices to match the tracker plots (x starts at 0).
    frames = frames - np.nanmin(frames)
    return frames, values


def track_and_plot(
    lut_path,
    lut_excel,
    tracked_path,
    title,
    r,
    possible_modes,
    piezo_step,
    piezo_excel=None,
    *,
    feature,
):
    """
    feature: e.g. "raw", "d1", "d2", "highpass"
    possible_modes: e.g. ["l1", "l2", "cos", "ncc", ...]

    piezo_excel:
        Optional path to an .xlsx file containing piezo motor data (frame, height).
        If provided, it is plotted on top of the tracked z, after shifting it into the
        same reference frame as the tracked data (median offset over the overlap).
    """
    results = []

    piezo_frames = None
    piezo_vals = None
    if piezo_excel is not None:
        piezo_frames, piezo_vals = _load_piezo_excel(piezo_excel)

    for mode in possible_modes:
        z_refined, z_discrete, num_of_frames, z_um, time_taken_s = track_video(
            lut_path,
            lut_excel,
            tracked_path,
            r,
            piezo_step_nm=piezo_step,
            match_mode=mode,
            feature=feature,
        )

        n_frames_eff = len(z_refined) if len(z_refined) > 0 else (int(num_of_frames) + 1)
        max_fps = (n_frames_eff / time_taken_s) if time_taken_s > 0 else float("inf")

        results.append({
            "mode": mode,
            "z_refined": np.asarray(z_refined),
            "z_discrete": np.asarray(z_discrete),
            "num": int(num_of_frames),
            "time_s": float(time_taken_s),
            "max_fps": float(max_fps),
        })

    n_modes = len(results)
    fig, axes = plt.subplots(
        nrows=n_modes, ncols=2,
        figsize=(10, 3 * max(n_modes, 1)),
        sharex=False, sharey=False,
        squeeze=False
    )

    for i, res in enumerate(results):
        mode = res["mode"]
        zr = res["z_refined"]
        zd = res["z_discrete"]
        max_fps = res.get("max_fps", float("nan"))
        fps_txt = f"max {max_fps:.1f} fps" if np.isfinite(max_fps) else "max fps inf"

        n_frames = len(zr) if len(zr) > 0 else (res["num"] + 1)
        x = np.arange(n_frames)

        # ---- z_refined ----
        axL = axes[i, 0]
        if len(zr) > 0:
            x_zr = x[:len(zr)]
            axL.plot(
                x_zr, zr,
                label="tracked",
                color="tab:blue",
                linewidth=1.8,
                alpha=0.3,
                zorder=3,
            )


            if piezo_frames is not None:
                pz = np.interp(x_zr, piezo_frames, piezo_vals, left=np.nan, right=np.nan)
                mask = (~np.isnan(pz)) & (~np.isnan(zr))
                # offset = np.nanmin(zr) - np.nanmin(pz) if instead it is done based on minimum
                offset = np.nanmedian(zr[mask] - pz[mask]) if np.any(mask) else 0.0
                axL.plot(
                    x_zr, pz + offset,
                    label="piezo (aligned)",
                    color="k",          # black
                    linewidth=1.4,
                    alpha=0.5,
                    linestyle="--",
                    zorder=2,
                )

        axL.set_title(f"{title} - {mode}, z_refined\nfeature={feature}, step={piezo_step} nm, {fps_txt}")
        axL.set_xlabel("Frame")
        axL.set_ylabel("z (um)")
        if piezo_frames is not None and len(zr) > 0:
            axL.legend(loc="best")

        # ---- z_discrete ----
        axR = axes[i, 1]
        if len(zd) > 0:
            x_zd = x[:len(zd)]
            axR.plot(x_zd, zd, label="tracked")

        axR.set_title(f"{title} - {mode}, z_discrete\nfeature={feature}, step={piezo_step} nm, {fps_txt}")
        axR.set_xlabel("Frame")
        axR.set_ylabel("z (um)")
        if piezo_frames is not None and len(zd) > 0:
            axR.legend(loc="best")

    plt.tight_layout()
    plt.show()
    return fig, axes, results





























import numpy as np

def plateau_std_from_piezo(piezo_z, tracked_z, dz_thresh=None, guard=3, min_len=20, k_noise=6, ddof=1):
    """
    Plateaus from piezo_z step edges, then std of tracked and residual per plateau.

    dz_thresh: threshold on abs(diff(piezo_z)).
      If None, estimate noise with MAD and set dz_thresh = k_noise * sigma_robust.
    """
    piezo_z = np.asarray(piezo_z, dtype=float)
    tracked_z = np.asarray(tracked_z, dtype=float)
    if piezo_z.shape != tracked_z.shape:
        raise ValueError("piezo_z and tracked_z must have the same shape")

    dz = np.diff(piezo_z)
    adz = np.abs(dz)

    # Auto threshold from diff-noise (does not depend on step size, only on noise)
    if dz_thresh is None:
        med = np.median(dz)
        mad = np.median(np.abs(dz - med))
        sigma = 1.4826 * mad
        dz_thresh = k_noise * sigma

    step_idx = np.where(adz > dz_thresh)[0]
    n = len(piezo_z)

    # No steps found, one plateau
    if len(step_idx) == 0:
        bounds = [0, n]
    else:
        # Merge consecutive indices into single transitions
        cuts = [step_idx[0]]
        for i in range(1, len(step_idx)):
            if step_idx[i] != step_idx[i-1] + 1:
                cuts.append(step_idx[i])
        # Convert step indices to boundary positions (between i and i+1)
        bounds = [0] + [c + 1 for c in cuts] + [n]

    plateaus = []
    for k in range(len(bounds) - 1):
        s, e = bounds[k], bounds[k + 1]     # [s, e)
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
            "tracked_std": float(np.std(seg_t, ddof=ddof)),
            "residual_std": float(np.std(seg_r, ddof=ddof)),
        })

    return plateaus, float(dz_thresh)