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

    z_refined, z_discrete, num_of_frames, time_taken_s = track_z_video(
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
    show_plot = True,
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
            "bias_rms_um": None,        # RMS plateau bias over used plateau frames (um)
            "rmse_global_um": None,      # RMSE over used plateau frames: sqrt(mean(residual^2)) (um)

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

                    # RMS plateau bias (prevents cancellation from z-dependent bias):
                    bias_rms = float(np.sqrt(np.sum(n_k * (bias_k ** 2)) / n_sum)) if n_sum > 0 else float("nan")

                    # "Total resolution" / RMSE-style scalar using within-plateau scatter and RMS bias:
                    #   total_res = sqrt( scatter_pooled^2 + bias_rms^2 )
                    # This keeps the QI-style form while penalising plateau-dependent bias.
                    rmse_global = float(np.sqrt((scatter_pooled ** 2) + (bias_rms ** 2))) if (np.isfinite(scatter_pooled) and np.isfinite(bias_rms)) else float("nan")
                    res["scatter_pooled_um"] = scatter_pooled
                    res["bias_global_um"] = bias_global
                    res["bias_rms_um"] = bias_rms
                    res["rmse_global_um"] = rmse_global

                    std_txt = (
                        f", σ_pooled={scatter_pooled*1000.0:.2f} nm"
                        f", bias_mean={bias_global*1000.0:.2f} nm"
                        f", bias_rms={bias_rms*1000.0:.2f} nm\n"
                        f", RMSE={rmse_global*1000.0:.2f} nm"
                    )
                else:
                    res["scatter_pooled_um"] = None
                    res["bias_global_um"] = None
                    res["bias_rms_um"] = None
                    res["rmse_global_um"] = None
                    std_txt = ", σ_pooled=NA, bias_mean=NA, bias_rms=NA, RMSE=NA"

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

        axR.set_title(f"{title} - {mode}, z_discrete\nfeature={feature}, step={piezo_step} nm")
        axR.set_xlabel("Frame")
        axR.set_ylabel("z (um)")
        if piezo_frames is not None and len(zd) > 0:
            axR.legend(loc="best")

    plt.tight_layout()
    if show_plot:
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


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def _interp_with_nan(x_new, x, y):
    """1D linear interp with NaNs outside [min(x), max(x)]."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x_new = np.asarray(x_new, dtype=float)

    out = np.full_like(x_new, np.nan, dtype=float)
    if len(x) < 2:
        return out

    lo, hi = np.nanmin(x), np.nanmax(x)
    m = (x_new >= lo) & (x_new <= hi) & np.isfinite(x_new)
    if np.any(m):
        out[m] = np.interp(x_new[m], x, y)
    return out


def _load_tracking_excel_generic(tracking_excel, frame_col=None, z_col=None):
    """
    Robust-ish loader for supervisor tracking export.
    Returns (frames_0based, z).
    """
    df = pd.read_excel(tracking_excel)

    # frames
    if frame_col is not None and frame_col in df.columns:
        frames = df[frame_col].to_numpy(dtype=float)
    elif "frame" in df.columns:
        frames = df["frame"].to_numpy(dtype=float)
    else:
        # If the first column looks like an index, use it; else synthesize.
        c0 = df.iloc[:, 0].to_numpy()
        if np.issubdtype(np.asarray(c0).dtype, np.number) and len(c0) > 1:
            frames = np.asarray(c0, dtype=float)
        else:
            frames = np.arange(len(df), dtype=float)

    # z
    if z_col is not None and z_col in df.columns:
        z = df[z_col].to_numpy(dtype=float)
    else:
        # Prefer a column containing 'z'
        z_candidates = [c for c in df.columns if isinstance(c, str) and ("z" in c.lower())]
        if len(z_candidates) > 0:
            z = df[z_candidates[0]].to_numpy(dtype=float)
        else:
            # Fallback: second column if exists, else first column
            if df.shape[1] >= 2:
                z = df.iloc[:, 1].to_numpy(dtype=float)
            else:
                z = df.iloc[:, 0].to_numpy(dtype=float)

    # convert frames to 0-based
    frames = frames - np.nanmin(frames)
    return frames, z


def plot_supervisor_vs_piezo(
    tracking_excel,
    piezo_excel,
    title,
    *,
    plateau_starts_frames=None,   # optional manual plateau starts in FRAME indices (0-based)
    guard=10,
    min_len=20,
    k_noise=6,
    ddof=1,
    plot_plateaus=True,
    frame_col=None,               # optional override for tracking frame column name
    z_col=None,                   # optional override for tracking z column name
):
    """
    Plots supervisor tracking vs piezo and reports:
      - scatter_pooled (within-plateau pooled residual std)
      - bias_global (signed mean residual over used plateau frames)
      - bias_rms (RMS plateau bias, frame-weighted)
      - total_resolution = sqrt(scatter_pooled^2 + bias_rms^2)

    Requires plateau_std_from_piezo(...) and _load_piezo_excel(...) to exist in scope.
    """

    # --- load tracking ---
    tr_frames, tr_z_raw = _load_tracking_excel_generic(
        tracking_excel, frame_col=frame_col, z_col=z_col
    )

    # Build a dense 0..N-1 axis for plotting/metrics
    # (If tr_frames is already 0..N-1, this is identical.)
    n = len(tr_z_raw)
    x = np.arange(n, dtype=float)

    # If tracking frames are not 0..N-1, resample tracking onto x for consistency
    # (keeps function stable for odd exports)
    if not np.allclose(tr_frames, x):
        tr_z = _interp_with_nan(x, tr_frames, tr_z_raw)
    else:
        tr_z = np.asarray(tr_z_raw, dtype=float)

    # --- load piezo and interpolate onto tracking frames ---
    pz_frames_src, pz_vals_src = _load_piezo_excel(piezo_excel)
    pz_by_frame = _interp_with_nan(x, pz_frames_src, pz_vals_src)

    # Determine contiguous valid region where piezo exists
    valid_idx = np.where(np.isfinite(pz_by_frame) & np.isfinite(tr_z))[0]
    if len(valid_idx) == 0:
        raise ValueError("No overlap between tracking and piezo after interpolation.")

    i0, i1 = int(valid_idx[0]), int(valid_idx[-1] + 1)

    # --- align tracking upward to match piezo (robust constant offset) ---
    offset = float(np.nanmedian(pz_by_frame[i0:i1] - tr_z[i0:i1]))
    tr_z_aligned = tr_z + offset

    # --- plateau starts (optional) in the index space of the sliced arrays ---
    starts_idx = None
    if plateau_starts_frames is not None:
        starts_idx = []
        for s in plateau_starts_frames:
            s = int(s)
            if i0 <= s < i1:
                starts_idx.append(s - i0)

    # --- compute plateau stats on the valid slice ---
    pz_seg = pz_by_frame[i0:i1]
    tr_seg = tr_z_aligned[i0:i1]

    plateaus, dz_used, bounds = plateau_std_from_piezo(
        pz_seg,
        tr_seg,
        dz_thresh=None,
        guard=guard,
        min_len=min_len,
        k_noise=k_noise,
        ddof=ddof,
        plateau_starts=starts_idx,
        return_bounds=True,
    )

    # --- compute global metrics from plateau dicts ---
    scatter_pooled_um = np.nan
    bias_global_um = np.nan
    bias_rms_um = np.nan
    total_resolution_um = np.nan

    if len(plateaus) > 0:
        n_k = np.array([p["n_frames"] for p in plateaus], dtype=float)
        sigma_k = np.array([p["residual_std"] for p in plateaus], dtype=float)
        bias_k = np.array([p["tracked_mean"] - p["piezo_mean"] for p in plateaus], dtype=float)

        denom = np.sum(n_k - 1.0)
        if denom > 0:
            scatter_pooled_um = float(np.sqrt(np.sum((n_k - 1.0) * (sigma_k ** 2)) / denom))

        N = np.sum(n_k)
        if N > 0:
            bias_global_um = float(np.sum(n_k * bias_k) / N)                # signed mean
            bias_rms_um = float(np.sqrt(np.sum(n_k * (bias_k ** 2)) / N))   # RMS (no cancellation)

        if np.isfinite(scatter_pooled_um) and np.isfinite(bias_rms_um):
            total_resolution_um = float(np.sqrt(scatter_pooled_um**2 + bias_rms_um**2))

    # --- plot ---
    fig, ax = plt.subplots(1, 1, figsize=(11, 4))
    ax.plot(x, tr_z_aligned, label="tracking (aligned)")
    ax.plot(x, pz_by_frame, label="piezo")

    if plot_plateaus and len(plateaus) > 0:
        # Draw USED plateau start/end (after guard) in global frame indices
        for p in plateaus:
            s_used = i0 + int(p["start_idx"])
            e_used = i0 + int(p["end_idx"])
            ax.axvline(s_used, linewidth=1, alpha=0.35)
            ax.axvline(e_used, linewidth=1, alpha=0.35)

    # Title metrics (nm)
    def um_to_nm(v):
        return v * 1000.0 if np.isfinite(v) else np.nan

    ax.set_title(
        f"{title}\n"
        f"σ_pooled={um_to_nm(scatter_pooled_um):.1f} nm, "
        f"bias={um_to_nm(bias_global_um):.1f} nm, "
        f"bias_rms={um_to_nm(bias_rms_um):.1f} nm, "
        f"total_res={um_to_nm(total_resolution_um):.1f} nm"
    )
    ax.set_xlabel("frame")
    ax.set_ylabel("z (um)")
    ax.legend(loc="best")
    plt.tight_layout()
    plt.show()

    results = {
        "title": title,
        "tracking_excel": tracking_excel,
        "piezo_excel": piezo_excel,
        "offset_um": offset,
        "frames": x,
        "tracking_z_raw": tr_z,
        "tracking_z_aligned": tr_z_aligned,
        "piezo_frames_source": pz_frames_src,
        "piezo_vals_source": pz_vals_src,
        "piezo_by_frame": pz_by_frame,
        "valid_range_frames": (i0, i1),
        "dz_thresh_used": dz_used,
        "bounds_in_valid_slice": bounds,
        "plateaus": plateaus,
        "scatter_pooled_um": scatter_pooled_um,
        "bias_global_um": bias_global_um,
        "bias_rms_um": bias_rms_um,
        "total_resolution_um": total_resolution_um,
    }

    return fig, ax, results