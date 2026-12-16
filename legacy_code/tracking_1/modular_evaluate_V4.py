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
    plot_plateau = False,
    manual_plateau_starts_frames=None,  # NEW: optional manual starts in FRAME indices
    print_plateau_starts=False,         # NEW: prints start/end arrays
):
    """
    Same behaviour as before, plus:
      - draws plateau START and END lines when piezo_excel is provided
      - stores plateau arrays into each results[i] dict so the notebook can reuse them
      - optional manual_plateau_starts_frames overrides plateau segmentation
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

            # NEW: piezo traces (filled later if piezo is available)
            # - *_source are the raw arrays loaded from the Excel file
            # - *_by_frame are interpolated onto the tracker frame index (0..n_frames-1)
            # - *_by_frame_aligned includes the per-mode offset used for plotting/plateaus
            "piezo_frames_source": None,
            "piezo_vals_source": None,
            "piezo_by_frame": None,
            "piezo_by_frame_aligned": None,
            "piezo_offset": None,
            "piezo_valid_mask": None,


            # NEW: global metrics over USED plateau frames (filled if piezo is available and plateaus are found)
            "scatter_pooled_um": None,   # pooled within-plateau residual std (um)
            "bias_global_um": None,      # mean residual over used plateau frames (um)
            "rmse_global_um": None,      # sqrt(bias_global^2 + scatter_pooled^2) (um)

            # NEW: filled later if piezo is available
            "plateaus": None,
            "plateau_starts_raw_frames": None,
            "plateau_ends_raw_frames": None,
            "plateau_start_end_raw_frames": None,
            "plateau_starts_used_frames": None,
            "plateau_ends_used_frames": None,
            "plateau_start_end_used_frames": None,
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

        std_txt = ""

        # ---- piezo interpolation onto frame axis (store into results) ----
        pz_full = None
        pz_zr = None
        mask_zr = None
        offset = None
        if piezo_frames is not None:
            pz_full = np.interp(x, piezo_frames, piezo_vals, left=np.nan, right=np.nan)

            res["piezo_frames_source"] = np.asarray(piezo_frames)
            res["piezo_vals_source"] = np.asarray(piezo_vals)
            res["piezo_by_frame"] = np.asarray(pz_full)
            res["piezo_valid_mask"] = np.asarray(~np.isnan(pz_full), dtype=bool)

            if len(zr) > 0:
                pz_zr = pz_full[:len(zr)]
                mask_zr = (~np.isnan(pz_zr)) & (~np.isnan(zr))
                offset = np.nanmedian(zr[mask_zr] - pz_zr[mask_zr]) if np.any(mask_zr) else 0.0
            else:
                offset = 0.0

            res["piezo_offset"] = float(offset)
            res["piezo_by_frame_aligned"] = np.asarray(pz_full + offset)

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
                pz = pz_zr
                mask = mask_zr

                axL.plot(
                    x_zr, pz + offset,
                    label="piezo (aligned)",
                    color="k",
                    linewidth=1.4,
                    alpha=0.5,
                    linestyle="--",
                    zorder=2,
                )

                # ---- plateau detection ----
                min_step_nm = 5.0
                dz_thresh_um = 0.75 * (min_step_nm / 1000.0)

                pz_aligned = pz + offset
                pz_use = pz_aligned[mask]
                zr_use = zr[mask]
                idx_map = np.where(mask)[0]  # masked-index -> frame-index

                manual_starts_masked = None
                if manual_plateau_starts_frames is not None and len(idx_map) > 0:
                    starts_f = np.asarray(manual_plateau_starts_frames, dtype=int).tolist()
                    starts_f = sorted(set(starts_f))
                    starts_f = [s for s in starts_f if 0 <= s < len(x_zr)]
                    if len(starts_f) == 0 or starts_f[0] != 0:
                        starts_f = [0] + starts_f

                    frame_to_masked = {int(f): j for j, f in enumerate(idx_map)}
                    manual_starts_masked = []
                    for f in starts_f:
                        if f in frame_to_masked:
                            manual_starts_masked.append(frame_to_masked[f])
                        else:
                            j = int(np.searchsorted(idx_map, f))
                            j = min(max(j, 0), len(idx_map) - 1)
                            manual_starts_masked.append(j)

                    manual_starts_masked = sorted(set(manual_starts_masked))

                plateaus, _dz_used, bounds = plateau_std_from_piezo(
                    pz_use,
                    zr_use,
                    dz_thresh=dz_thresh_um,
                    guard=10,
                    min_len=20,
                    plateau_starts=manual_starts_masked,
                    return_bounds=True,
                )

                # raw bounds in frame indices
                if len(idx_map) > 0 and len(bounds) >= 2:
                    starts_raw_frames = np.array([int(idx_map[b]) for b in bounds[:-1]], dtype=int)
                    ends_raw_frames = np.array([int(idx_map[b - 1]) for b in bounds[1:]], dtype=int)
                    start_end_raw = np.column_stack([starts_raw_frames, ends_raw_frames])
                else:
                    starts_raw_frames = np.array([], dtype=int)
                    ends_raw_frames = np.array([], dtype=int)
                    start_end_raw = np.zeros((0, 2), dtype=int)

                # used (after guard) in frame indices, only for kept plateaus
                starts_used_frames = np.array([int(idx_map[p["start_idx"]]) for p in plateaus], dtype=int) if len(plateaus) else np.array([], dtype=int)
                ends_used_frames = np.array([int(idx_map[p["end_idx"]]) for p in plateaus], dtype=int) if len(plateaus) else np.array([], dtype=int)
                start_end_used = np.column_stack([starts_used_frames, ends_used_frames]) if len(plateaus) else np.zeros((0, 2), dtype=int)

                # store into results so notebook can reuse
                res["plateaus"] = plateaus
                res["plateau_starts_raw_frames"] = starts_raw_frames
                res["plateau_ends_raw_frames"] = ends_raw_frames
                res["plateau_start_end_raw_frames"] = start_end_raw
                res["plateau_starts_used_frames"] = starts_used_frames
                res["plateau_ends_used_frames"] = ends_used_frames
                res["plateau_start_end_used_frames"] = start_end_used

                if print_plateau_starts:
                    print(f"[{title} | {mode}] starts_raw_frames =", starts_raw_frames)
                    print(f"[{title} | {mode}] ends_raw_frames   =", ends_raw_frames)
                    print(f"[{title} | {mode}] start_end_raw     =\n{start_end_raw}")

                # draw start and end lines (used region)
                if plot_plateau:
                    for p in plateaus:
                        s_used = int(idx_map[p["start_idx"]])
                        e_used = int(idx_map[p["end_idx"]])
                        axL.axvline(s_used, color="r", linewidth=1.5, alpha=0.85, linestyle="-")
                        axL.axvline(e_used, color="r", linewidth=1.5, alpha=0.85, linestyle="--")

                if len(plateaus) > 0:
                    n_k = np.array([p["n_frames"] for p in plateaus], dtype=float)
                    sig_k = np.array([p["residual_std"] for p in plateaus], dtype=float)
                    bias_k = np.array([(p["tracked_mean"] - p["piezo_mean"]) for p in plateaus], dtype=float)

                    dof = n_k - 1.0
                    valid = dof > 0
                    denom = float(np.sum(dof[valid]))
                    pooled_var = (float(np.sum(dof[valid] * (sig_k[valid] ** 2))) / denom) if denom > 0 else float("nan")
                    scatter_pooled = float(np.sqrt(pooled_var)) if np.isfinite(pooled_var) else float("nan")

                    n_sum = float(np.sum(n_k))
                    bias_global = (float(np.sum(n_k * bias_k)) / n_sum) if n_sum > 0 else float("nan")

                    rmse_global = float(np.sqrt(bias_global**2 + scatter_pooled**2)) if (np.isfinite(bias_global) and np.isfinite(scatter_pooled)) else float("nan")

                    res["scatter_pooled_um"] = scatter_pooled
                    res["bias_global_um"] = bias_global
                    res["rmse_global_um"] = rmse_global

                    std_txt = (
                        f", σ_pooled={scatter_pooled*1000.0:.2f} nm"
                        f", bias={bias_global*1000.0:.2f} nm"
                        f", RMSE={rmse_global*1000.0:.2f} nm"
                    )
                else:
                    res["scatter_pooled_um"] = None
                    res["bias_global_um"] = None
                    res["rmse_global_um"] = None
                    std_txt = ", σ_pooled=NA, bias=NA, RMSE=NA, nP=0"

        axL.set_title(f"{title} - {mode}, z_refined\nfeature={feature}, step={piezo_step} nm, {fps_txt}\n{std_txt}")
        axL.set_xlabel("Frame")
        axL.set_ylabel("z (um)")
        if piezo_frames is not None and len(zr) > 0:
            axL.legend(loc="best")

        # ---- z_discrete ----
        axR = axes[i, 1]
        if len(zd) > 0:
            x_zd = x[:len(zd)]
            axR.plot(x_zd, zd, label="tracked")

        axR.set_title(f"{title} - {mode}, z_discrete\nfeature={feature}, step={piezo_step} nm, {fps_txt}\n{std_txt}")
        axR.set_xlabel("Frame")
        axR.set_ylabel("z (um)")
        if piezo_frames is not None and len(zd) > 0:
            axR.legend(loc="best")

    plt.tight_layout()
    plt.show()
    return fig, axes, results




























def plateau_std_from_piezo(
    piezo_z,
    tracked_z,
    dz_thresh=None,
    guard=10,
    min_len=20,
    k_noise=6,
    ddof=1,
    *,
    plateau_starts=None,   # optional manual starts (index space of piezo_z)
    return_bounds=False,   # if True also returns bounds
):
    """
    Plateaus from piezo_z step edges (or manual plateau_starts), then std of tracked and residual per plateau.

    plateau_starts:
        Optional iterable of integer indices indicating the START of each plateau.
        Plateaus are [start_k, start_{k+1}), last plateau ends at n.

    return_bounds:
        If True, returns (plateaus, dz_used, bounds).
        Otherwise returns (plateaus, dz_used).
    """
    piezo_z = np.asarray(piezo_z, dtype=float)
    tracked_z = np.asarray(tracked_z, dtype=float)
    if piezo_z.shape != tracked_z.shape:
        raise ValueError("piezo_z and tracked_z must have the same shape")

    n = len(piezo_z)

    # ---- bounds (manual or auto) ----
    if plateau_starts is not None:
        starts = np.asarray(plateau_starts, dtype=int).tolist()
        starts = sorted(set(starts))
        starts = [s for s in starts if 0 <= s < n]
        if len(starts) == 0 or starts[0] != 0:
            starts = [0] + starts
        bounds = starts + ([n] if starts[-1] != n else [])
        dz_used = dz_thresh  # not meaningful in manual mode

    else:
        dz = np.diff(piezo_z)
        adz = np.abs(dz)

        if dz_thresh is None:
            med = np.median(dz)
            mad = np.median(np.abs(dz - med))
            sigma = 1.4826 * mad
            dz_thresh = k_noise * sigma

        step_idx = np.where(adz > dz_thresh)[0]

        if len(step_idx) == 0:
            bounds = [0, n]
        else:
            cuts = [step_idx[0]]
            for i in range(1, len(step_idx)):
                if step_idx[i] != step_idx[i - 1] + 1:
                    cuts.append(step_idx[i])
            bounds = [0] + [c + 1 for c in cuts] + [n]

        dz_used = float(dz_thresh)

    # ---- stats per plateau (with guard) ----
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
            "start_idx": int(s2),
            "end_idx": int(e2 - 1),
            "bound_start": int(s),
            "bound_end": int(e),
        })

    if return_bounds:
        return plateaus, dz_used, bounds
    return plateaus, dz_used