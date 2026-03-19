"""modular_lut_build_pandas_simple.py

A *simple* LUT builder for Magnetic Tweezers Z-tracking.

Why plateau averaging?
----------------------
Your Excel z column can fluctuate slightly frame-to-frame due to vibration/noise,
even when the piezo is physically at the same commanded height. This builder:

1) computes I(r) for each listed frame
2) splits consecutive frames into plateaus when z jumps by (jump_fraction * step)
3) averages I(r) and z within each plateau

It intentionally keeps the public API small. If you want to tweak plateau
settings, edit the constants near the top of the file.

Typical use
-----------
    from modular_lut_build_pandas_simple import build_lut_profiles

    lut = build_lut_profiles(
        lut_video_path="LUT.avi",
        lut_excel_path="LUT table.xlsx",
        piezo_step_nm=20.0,
        channel=0,
        dr=0.25,
        n_angles=64,
    )

    r        = lut["r"]
    profiles = lut["profiles"]
    z_um     = lut["z_um"]

Dependencies
------------
- numpy
- pandas (and openpyxl as the Excel engine)
- opencv-python
- your modular_z.radial_profile
"""

import warnings

import numpy as np
import cv2
import pandas as pd

# -----------------------------------------------------------------------------
# Simple, editable defaults (keep the function signature clean)
# -----------------------------------------------------------------------------

# Plateau split threshold: split when |z[i]-z[i-1]| >= JUMP_FRACTION * (step_um)
JUMP_FRACTION = 0.75

# Minimum plateau length (in frames). Shorter plateaus are still returned, but
# this value is used to optionally warn / filter if you change behavior later.
MIN_PLATEAU_LEN = 1

# Quality-control warning: if within-plateau z range exceeds this fraction of
# the step size, emit a warning.
MAX_WITHIN_STEP_FRACTION = 1.2

# When reading frames: use sequential read if the requested frames are dense.
DENSITY_FOR_SEQUENTIAL = 0.5


# -----------------------------------------------------------------------------
# Import radial_profile (package-relative)
# -----------------------------------------------------------------------------

from .modular_z import radial_profile


# -----------------------------------------------------------------------------
# Excel + video IO
# -----------------------------------------------------------------------------

def _load_lut_excel(
    excel_path,
    sheet_name=0,
    frame_col="Frame number",
    z_col="Piezo z position (microns)",
    one_indexed_frames=True,
):
    """Return (frame_idx0, z_um) sorted by frame index."""
    df = pd.read_excel(excel_path, sheet_name=sheet_name, engine="openpyxl")

    if frame_col not in df.columns or z_col not in df.columns:
        raise ValueError(
            f"Excel missing required columns. Found {list(df.columns)}, "
            f"need {frame_col!r} and {z_col!r}."
        )

    df = df[[frame_col, z_col]].copy()
    df = df.dropna(subset=[frame_col, z_col])

    frame = df[frame_col].astype(int).to_numpy()
    z_um = df[z_col].astype(float).to_numpy()

    frame_idx0 = frame - 1 if one_indexed_frames else frame

    keep = frame_idx0 >= 0
    frame_idx0 = frame_idx0[keep].astype(np.int64)
    z_um = z_um[keep].astype(np.float64)

    order = np.argsort(frame_idx0)
    return frame_idx0[order], z_um[order]


def _read_frames(cap, frame_indices):
    """Read specific frames from an OpenCV VideoCapture.

    A tiny bit of robustness without exposing a giant public API.

    NOTE: This version always returns single-channel frames (2D arrays).
    """
    frame_indices = np.asarray(frame_indices, dtype=np.int64)
    if frame_indices.ndim != 1 or frame_indices.size == 0:
        return []
    if np.any(np.diff(frame_indices) < 0):
        raise ValueError("frame_indices must be sorted ascending.")

    max_idx = int(frame_indices[-1])
    density = frame_indices.size / float(max_idx + 1)

    # Use sequential reading when we are going to touch a big fraction anyway.
    use_sequential = density >= float(DENSITY_FOR_SEQUENTIAL)

    frames = []

    if not use_sequential:
        # Seek-per-frame (simple)
        for idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if ok and frame is not None and frame.ndim == 3:
                frame = frame[:, :, 0]   # <-- single channel
            if not ok or frame is None:
                raise RuntimeError(f"Failed to read frame {int(idx)} from video.")
            frames.append(frame)
        return frames

    # Sequential read up to max needed
    need = set(int(i) for i in frame_indices.tolist())
    got = {}

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    current = 0
    while current <= max_idx:
        ok, frame = cap.read()
        if ok and frame is not None and frame.ndim == 3:
            frame = frame[:, :, 0]       # <-- single channel
        if not ok or frame is None:
            raise RuntimeError(
                f"Failed while reading sequentially at frame {current} "
                f"(needed up to {max_idx})."
            )
        if current in need:
            got[current] = frame
            if len(got) == len(need):
                break
        current += 1

    for idx in frame_indices.tolist():
        if int(idx) not in got:
            raise RuntimeError(f"Frame {int(idx)} was requested but not read successfully.")
        frames.append(got[int(idx)])

    return frames

# -----------------------------------------------------------------------------
# Plateau grouping
# -----------------------------------------------------------------------------

def _group_plateaus_by_step(z_um, piezo_step_nm):
    """Return list of (start_i, end_i) inclusive plateau ranges."""
    z_um = np.asarray(z_um, dtype=np.float64)
    if z_um.ndim != 1 or z_um.size == 0:
        return []
    if piezo_step_nm <= 0:
        raise ValueError("piezo_step_nm must be > 0.")

    step_um = float(piezo_step_nm) / 1000.0
    jump_um = step_um * float(JUMP_FRACTION)

    starts = [0]
    for i in range(1, z_um.size):
        if abs(z_um[i] - z_um[i - 1]) >= jump_um:
            starts.append(i)
    starts.append(int(z_um.size))

    plateaus = []
    for s, e_next in zip(starts[:-1], starts[1:]):
        e = e_next - 1
        plateaus.append((int(s), int(e)))

    # Optional: if you ever want to filter, this is where it would happen.
    # Right now: keep everything.
    if MIN_PLATEAU_LEN > 1:
        plateaus = [(s, e) for (s, e) in plateaus if (e - s + 1) >= int(MIN_PLATEAU_LEN)]

    return plateaus


# -----------------------------------------------------------------------------
# Public API
# -----------------------------------------------------------------------------

def build_lut_profiles(
    lut_video_path,
    lut_excel_path,
    *,
    piezo_step_nm=20.0,
    sheet_name=0,
    frame_col="Frame number",
    z_col="Piezo z position (microns)",
    one_indexed_frames=True,
    # radial profile settings (EXPOSE ALL THE ONES radial_profile ACCEPTS THAT WON'T BREAK THIS PIPELINE)
    channel=0,
    margin=1.0,
    r_mode="u",
    r_kwargs=None,
    r=None,
    n_angles=64,
    border_mode=cv2.BORDER_REFLECT_101,
    border_value=0.0,
    # keep dr for convenience (used only if r_kwargs is None)
    dr=0.25,
):
    """Build a LUT library of (I(r), z) entries.

    Returns a dict with:
        r        : (n_r,) float32
        profiles : (n_steps, n_r) float32 (plateau-averaged)
        z_um     : (n_steps,) float64 (plateau-averaged)
        counts   : (n_steps,) int64 number of frames averaged per step
        plateaus : list of dicts with plateau metadata

    Notes
    -----
    - This function always performs plateau averaging (the recommended LUT build).
    - If you want to change plateau behavior, edit JUMP_FRACTION / MIN_PLATEAU_LEN
      at the top of the module.
    - Do NOT pass return_r/return_center/return_samples via kwargs; this function
      expects I_r to be a 1D array per frame.
    """

    # Load mapping
    frame_idx0, z_um = _load_lut_excel(
        lut_excel_path,
        sheet_name=sheet_name,
        frame_col=frame_col,
        z_col=z_col,
        one_indexed_frames=one_indexed_frames,
    )
    if frame_idx0.size == 0:
        raise ValueError("No valid (frame, z) rows found in the Excel LUT table.")

    # Deduplicate frame indices (keep first occurrence)
    uniq_frame, first_pos = np.unique(frame_idx0, return_index=True)
    frame_idx0 = frame_idx0[first_pos]
    z_um = z_um[first_pos]

    # Open video
    cap = cv2.VideoCapture(lut_video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open LUT video: {lut_video_path!r}")

    # Read frames and compute profiles
    frames = _read_frames(cap, frame_idx0)
    cap.release()

    profiles_list = []

    # If user supplied r, lock it in immediately; else we'll learn it from first frame.
    r_out = np.asarray(r, dtype=np.float32) if r is not None else None

    # Default r_kwargs if user didn't supply it
    if r_kwargs is None:
        r_kwargs = {"dr": float(dr)}

    for frame in frames:
        if r_out is None:
            # First frame: let radial_profile generate r, and capture it
            I_r, r_first = radial_profile(
                frame,
                channel=channel,
                margin=margin,
                r_mode=r_mode,
                r_kwargs=r_kwargs,
                r=None,
                n_angles=int(n_angles),
                border_mode=border_mode,
                border_value=border_value,
                return_r=True,
            )
            r_out = np.asarray(r_first, dtype=np.float32)
        else:
            # All other frames: force same r grid
            I_r = radial_profile(
                frame,
                channel=channel,
                margin=margin,
                r_mode=r_mode,       # ignored when r is provided, but harmless
                r_kwargs=r_kwargs,   # ignored when r is provided, but harmless
                r=r_out,
                n_angles=int(n_angles),
                border_mode=border_mode,
                border_value=border_value,
            )

        profiles_list.append(np.asarray(I_r, dtype=np.float32))

    if r_out is None:
        raise RuntimeError("Internal error: failed to determine radii grid `r`.")

    frame_profiles = np.stack(profiles_list, axis=0)  # (N, n_r)

    # Plateau grouping + averaging
    plateaus = _group_plateaus_by_step(z_um, piezo_step_nm=float(piezo_step_nm))

    step_um = float(piezo_step_nm) / 1000.0

    profs_out = []
    z_out = []
    counts_out = []
    plateau_info = []

    for pi, (a, b) in enumerate(plateaus):
        zz = z_um[a : b + 1]
        pp = frame_profiles[a : b + 1]
        if pp.size == 0:
            continue

        z_mean = float(np.mean(zz))
        z_std = float(np.std(zz))
        z_range = float(np.max(zz) - np.min(zz))
        n = int(pp.shape[0])

        if step_um > 0 and z_range > float(MAX_WITHIN_STEP_FRACTION) * step_um:
            warnings.warn(
                f"Plateau {pi} has z_range={z_range*1000:.1f} nm which exceeds "
                f"{MAX_WITHIN_STEP_FRACTION:.2f} * step ({piezo_step_nm:.1f} nm). "
                f"If this is unexpected, consider lowering JUMP_FRACTION.",
                RuntimeWarning,
            )

        profs_out.append(pp.mean(axis=0))
        z_out.append(z_mean)
        counts_out.append(n)

        plateau_info.append(
            dict(
                plateau_index=int(pi),
                start_i=int(a),
                end_i=int(b),
                start_frame_idx0=int(frame_idx0[a]),
                end_frame_idx0=int(frame_idx0[b]),
                n_frames=int(n),
                z_mean_um=float(z_mean),
                z_std_um=float(z_std),
                z_range_um=float(z_range),
            )
        )

    profiles = np.stack(profs_out, axis=0).astype(np.float32)
    z_levels = np.asarray(z_out, dtype=np.float64)
    counts = np.asarray(counts_out, dtype=np.int64)

    return {
        "r": r_out,
        "profiles": profiles,
        "z_um": z_levels,
        "counts": counts,
        "plateaus": plateau_info,
    }


# from tracking.modular_lut_build import build_lut_profiles

# lut = build_lut_profiles(
#     lut_video_path="Relavent_Data/10nm_shift_every_5s_manually/ROI_1.avi",
#     lut_excel_path="Relavent_Data/10nm_shift_every_5s_manually/LUT_table.xlsx",
#     piezo_step_nm=20.0,
#     # radial profile settings
#     channel=0,
#     margin=1.0,
#     r_mode="u",
#     r_kwargs={"dr": 0.25},
#     n_angles=64,
# )

# r = lut["r"]
# profiles = lut["profiles"]
# z_um = lut["z_um"]
# counts = lut["counts"]
# plateaus = lut["plateaus"]


# # build once
# lut0 = build_lut_profiles(..., r_mode="u", r_kwargs={"dr": 0.25})
# r_std = lut0["r"]

# # later builds: force identical radii grid
# lut1 = build_lut_profiles(..., r=r_std)
# lut2 = build_lut_profiles(..., r=r_std)


# plateau_info.append(dict(
#     plateau_index=...,
#     start_i=...,
#     end_i=...,
#     start_frame_idx0=...,
#     end_frame_idx0=...,
#     n_frames=...,
#     z_mean_um=...,
#     z_std_um=...,
#     z_range_um=...,
# ))

# for p in plateaus[:10]:
#     print(
#         p["plateau_index"],
#         "frames", (p["start_frame_idx0"], p["end_frame_idx0"]),
#         "n=", p["n_frames"],
#         "z_mean_um=", p["z_mean_um"],
#         "z_range_nm=", p["z_range_um"] * 1000,
#     )

# k = 0
# print("Step z:", z_um[k], "um")
# print("Frames averaged:", plateaus[k]["n_frames"])
# print("Profile length:", profiles[k].shape)  # (n_r,)


# Own R:
# import numpy as np

# r_std = np.arange(0.0, 40.0, 0.25, dtype=np.float32)  # example
# lut = build_lut_profiles(
#     lut_video_path=".../ROI_1.avi",
#     lut_excel_path=".../LUT_table.xlsx",
#     piezo_step_nm=20.0,
#     r=r_std,     # <-- this forces identical radii grid
#     n_angles=64,
# )
