from .modular_profile_builder import radial_profile
from .modular_lut_builder import build_lut_profiles
from .modular_matcher import match_and_refine

import cv2
import numpy as np
import pandas as pd

def track_z_video(
    track_video_path,
    lut_profiles,
    z_um,
    r,
    mode="l1",
    *,
    margin=1.0,
    n_angles=64,
    border_mode=cv2.BORDER_REFLECT_101,
    border_value=0.0,
):
    cap = cv2.VideoCapture(track_video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {track_video_path!r}")

    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    z_discrete = np.empty(n_frames, dtype=np.float32)
    z_refined  = np.empty(n_frames, dtype=np.float32)

    for k in range(n_frames):
        ret, frame = cap.read()
        if not ret or frame is None:
            z_discrete[k] = np.nan
            z_refined[k]  = np.nan
            continue

        # channels are identical, take [:, :, 0]
        if frame.ndim == 3:
            img = frame[:, :, 0]
        else:
            img = frame  # already 2D

        img = np.asarray(img, dtype=np.float32)

        frame_profile = radial_profile(
            img,
            r=r,
            margin=float(margin),
            n_angles=int(n_angles),
            border_mode=border_mode,
            border_value=float(border_value),
        )

        z_hat, i0, delta, vals = match_and_refine(
            lut_profiles,
            frame_profile,
            z_um,
            window=5,
            mode=mode,
            refine=True,
            return_confidence=False,
            return_flags=False,
        )

        z_refined[k]  = np.float32(z_hat)
        z_discrete[k] = np.float32(z_um[i0])

    cap.release()
    return z_refined, z_discrete, n_frames




def evaluate_z_tracking(
    lut_excel_path,
    z_refined,
    z_discrete,
    *,
    frame_col="Frame number",
    z_col="Piezo z position (microns)",
    one_indexed_frames=True,
    return_error=False,
    return_parity=False,
    return_series=False,
):
    """
    Evaluate tracked z arrays against Excel ground truth.

    Returns
    -------
    metrics_out : dict
        {
          "Refined":  {"MAE_um", "RMSE_um", "Bias_um", "Std_um", "N"},
          "Discrete": {"MAE_um", "RMSE_um", "Bias_um", "Std_um", "N"},
        }

    Optional extra returns (as a second dict) depending on flags:
      - return_error:  err_refined, err_discrete, frame_idx0, z_true_um
      - return_parity: z_true_um, z_est_refined, (and z_est_discrete if you want it)
      - return_series: frame_idx0, z_true_um, z_est_refined, z_est_discrete
    """

    # --- 1) Load ground-truth from Excel ---
    df = pd.read_excel(lut_excel_path, engine="openpyxl")
    df = df[[frame_col, z_col]].dropna()

    frame_idx0 = df[frame_col].astype(int).to_numpy()
    if one_indexed_frames:
        frame_idx0 = frame_idx0 - 1
    z_true_um = df[z_col].astype(float).to_numpy()

    # sort by frame index
    order = np.argsort(frame_idx0)
    frame_idx0 = frame_idx0[order]
    z_true_um  = z_true_um[order]

    # Align to frames that exist in your tracked video
    n_frames = len(z_refined)
    keep = (frame_idx0 >= 0) & (frame_idx0 < n_frames)
    frame_idx0 = frame_idx0[keep]
    z_true_um  = z_true_um[keep]

    z_est_refined  = z_refined[frame_idx0]
    z_est_discrete = z_discrete[frame_idx0]

    # --- 2) Errors ---
    err_refined  = z_est_refined  - z_true_um
    err_discrete = z_est_discrete - z_true_um

    def metrics(e):
        e = e[np.isfinite(e)]
        return {
            "MAE_um":  float(np.mean(np.abs(e))) if e.size else float("nan"),
            "RMSE_um": float(np.sqrt(np.mean(e * e))) if e.size else float("nan"),
            "Bias_um": float(np.mean(e)) if e.size else float("nan"),
            "Std_um":  float(np.std(e)) if e.size else float("nan"),
            "N":       int(e.size),
        }

    metrics_out = {
        "Refined":  metrics(err_refined),
        "Discrete": metrics(err_discrete),
    }

    extras = {}
    if return_error:
        extras.update({
            "frame_idx0": frame_idx0,
            "z_true_um": z_true_um,
            "err_refined": err_refined,
            "err_discrete": err_discrete,
        })

    if return_parity:
        extras.update({
            "z_true_um": z_true_um,
            "z_est_refined": z_est_refined,
            "z_est_discrete": z_est_discrete,
        })

    if return_series:
        extras.update({
            "frame_idx0": frame_idx0,
            "z_true_um": z_true_um,
            "z_est_refined": z_est_refined,
            "z_est_discrete": z_est_discrete,
        })

    return (metrics_out, extras) if extras else metrics_out

def track_and_evaluate_modes(
    track_video_path,
    lut_profiles,
    z_um,
    modes,
    r,
    lut_excel_path,
    *,
    margin=1.0, 
    n_angles=64,
    border_mode=cv2.BORDER_REFLECT_101, 
    border_value=0.0,
    one_indexed_frames=True,
    return_error=False,
    return_parity=False,
    return_series=False,
    return_traces=False,   # if True: also include full z_refined/z_discrete for each mode
):
    """
    Requires these to already exist (same as your current setup):
      - track_z_video(track_video_path, lut_profiles, z_um, mode=...)
      - evaluate_z_tracking(lut_excel_path, z_refined, z_discrete, ...)
    """

    # allow a single string mode too
    if isinstance(modes, str):
        modes = [modes]

    results = {}

    for mode in modes:
        # --- 1) Track ---
        z_refined, z_discrete, _ = track_z_video(
            track_video_path,
            lut_profiles,
            z_um,
            r=r,
            mode=mode,
            margin=margin,
            n_angles=n_angles,
            border_mode=border_mode,
            border_value=border_value,
        )

        # --- 2) Evaluate ---
        eval_out = evaluate_z_tracking(
            lut_excel_path,
            z_refined,
            z_discrete,
            one_indexed_frames=one_indexed_frames,
            return_error=return_error,
            return_parity=return_parity,
            return_series=return_series,
        )

        # evaluate_z_tracking returns either metrics OR (metrics, extras)
        if isinstance(eval_out, tuple):
            metrics_out, extras = eval_out
        else:
            metrics_out, extras = eval_out, {}

        pack = {
            "metrics": metrics_out,  # {"Refined": {...}, "Discrete": {...}}
        }

        if extras:
            pack["extras"] = extras

        if return_traces:
            pack["z_refined"] = z_refined
            pack["z_discrete"] = z_discrete

        results[mode] = pack

    return results


def print_metrics(out):
    try:
        from IPython.display import display
        _has_display = True
    except Exception:
        _has_display = False

    rows_refined, rows_discrete = [], []
    for mode, pack in out.items():
        m_ref = pack["metrics"]["Refined"]
        m_dis = pack["metrics"]["Discrete"]
        rows_refined.append({"mode": mode, **m_ref})
        rows_discrete.append({"mode": mode, **m_dis})

    df_refined  = pd.DataFrame(rows_refined).set_index("mode")
    df_discrete = pd.DataFrame(rows_discrete).set_index("mode")

    cols = ["MAE_um", "RMSE_um", "Bias_um", "Std_um", "N"]
    df_refined  = df_refined.reindex(columns=cols)
    df_discrete = df_discrete.reindex(columns=cols)

    print("\n=== Refined metrics ===")
    df_r = df_refined.sort_values("RMSE_um")
    if _has_display: display(df_r)
    else: print(df_r.to_string())

    print("\n=== Discrete metrics ===")
    df_d = df_discrete.sort_values("RMSE_um")
    if _has_display: display(df_d)
    else: print(df_d.to_string())

    def best_mode(df, col, kind):
        s = pd.to_numeric(df[col], errors="coerce")
        s = s[np.isfinite(s)]
        if s.empty:
            return None, np.nan
        if kind == "min":
            i = s.idxmin()
            return i, float(s.loc[i])
        else:
            i = (s.abs()).idxmin()
            return i, float(s.loc[i])

    print("\n=== Best modes (Refined) ===")
    best, val = best_mode(df_refined, "MAE_um", "min")
    print(f"Lowest MAE:      {best}  ({val:.6g} um)")
    best, val = best_mode(df_refined, "RMSE_um", "min")
    print(f"Lowest RMSE:     {best}  ({val:.6g} um)")
    best, val = best_mode(df_refined, "Bias_um", "absmin")
    print(f"Smallest |Bias|: {best}  ({val:.6g} um)")
    best, val = best_mode(df_refined, "Std_um", "min")
    print(f"Lowest Std:      {best}  ({val:.6g} um)")

    print("\nN (Refined):")
    ndf = df_refined[["N"]].sort_values("N", ascending=False)
    if _has_display: display(ndf)
    else: print(ndf.to_string())





def track_evaluate(file_path, lut_video_path, lut_excel_path, r, modes,
                   *,
                   MARGIN_PX = 5,
                   N_ANGLES  = 64,
                   piezo_step_nm = 20,
                   one_indexed_frames=True,
                   return_error=False,
                   return_parity=False,
                   return_series=False,
                   return_traces=False,   # if True: also include full z_refined/z_discrete for each mode
):
    """
    Build LUT radial profiles from (lut_video_path, lut_excel_path) on a fixed radii grid `r`,
    then track z in `file_path` for each mode in `modes` and evaluate vs the Excel truth.

    Returns
    -------
    out : dict
        Results are keyed by mode:
            out[mode]["metrics"]["Refined"]  -> dict with MAE_um, RMSE_um, Bias_um, Std_um, N
            out[mode]["metrics"]["Discrete"] -> same metrics for nearest-grid (no refinement)

        Example access:
            out["l2"]["metrics"]["Refined"]["MAE_um"]
            out["chi2_sym"]["metrics"]["Discrete"]["RMSE_um"]

        Optional extras (only if requested via flags):
            - if return_error/return_parity/return_series:
                out[mode]["extras"][...]  # arrays at the evaluated Excel frames
            - if return_traces:
                out[mode]["z_refined"]    # (n_frames,) full per-frame trace in µm
                out[mode]["z_discrete"]   # (n_frames,) full per-frame trace in µm

    Notes
    -----
    `MARGIN_PX` reduces max usable radius to avoid border sampling; `r` must be valid for
    the ROI size and chosen margin. `one_indexed_frames` controls Excel frame indexing.
    """
    lut = build_lut_profiles(
        lut_video_path=lut_video_path,
        lut_excel_path=lut_excel_path,
        piezo_step_nm=piezo_step_nm,      # <-- set this to your real step (nm)
        one_indexed_frames=one_indexed_frames, # <-- set to False if your Excel frame numbers are 0-based
        # radial profile settings
        margin=float(MARGIN_PX), # must match how r_std was generated
        r=r,                 # force identical r grid
        n_angles=int(N_ANGLES),
    )

    lut_profiles = lut["profiles"]
    z_um = lut["z_um"]

    out = track_and_evaluate_modes(
        file_path, lut_profiles, z_um, modes,
        r=r,
        lut_excel_path=lut_excel_path,
        margin=float(MARGIN_PX),
        n_angles=int(N_ANGLES),
        one_indexed_frames=one_indexed_frames,
        return_error=return_error,
        return_parity=return_parity,
        return_series=return_series,
        return_traces=return_traces,
    )

    return out