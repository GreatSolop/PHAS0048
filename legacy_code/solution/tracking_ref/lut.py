"""
Axial LUT construction
======================

Build a per-bead axial look-up table (LUT) of ``(I(r), z)`` entries from a
calibration video plus an Excel piezo table.

Steps:

1. :func:`_load_lut_excel` reads ``(frame, z)`` rows and sorts them.
2. :func:`_read_frames` reads exactly those frames from the video.
3. A radial profile is computed per frame on a fixed radii grid.
4. :func:`_group_plateaus_by_step` groups frames into z plateaus (one piezo
   step each) and the profiles within a plateau are averaged.

The result is a dict with the radii grid, averaged profiles, plateau z levels,
per-plateau frame counts and plateau metadata.
"""

import numpy as np
import cv2
import pandas as pd

from .radial_profile import radial_profile

# --- editable defaults (kept out of the signature) -------------------------

# Minimum plateau length in frames. Shorter plateaus are kept unless this is
# raised above 1, in which case they are filtered out.
MIN_PLATEAU_LEN = 1

# Read frames sequentially (rather than seek-per-frame) once the requested
# frames cover at least this fraction of the span.
DENSITY_FOR_SEQUENTIAL = 0.5


# ---------------------------------------------------------------------------
# Excel + video IO
# ---------------------------------------------------------------------------

def _load_lut_excel(excel_path, sheet_name=0,
                    frame_col="Frame number",
                    z_col="Piezo z position (microns)",
                    one_indexed_frames=True):
    """Load ``(frame_idx0, z_um)`` from the calibration Excel, sorted by frame.

    Parameters
    ----------
    excel_path : str
    sheet_name : int or str
    frame_col, z_col : str
        Column names for the frame number and piezo z position.
    one_indexed_frames : bool
        If True, the Excel frame numbers are 1-based and converted to 0-based.

    Returns
    -------
    (frame_idx0, z_um) : tuple of np.ndarray
        0-based frame indices (int64) and z positions (float64).
    """
    df = pd.read_excel(excel_path, sheet_name=sheet_name, engine="openpyxl")

    if frame_col not in df.columns or z_col not in df.columns:
        raise ValueError(
            f"Excel missing required columns. Found {list(df.columns)}, "
            f"need {frame_col!r} and {z_col!r}."
        )

    df = df[[frame_col, z_col]].copy().dropna(subset=[frame_col, z_col])

    frame = df[frame_col].astype(int).to_numpy()
    z_um = df[z_col].astype(float).to_numpy()

    frame_idx0 = frame - 1 if one_indexed_frames else frame

    keep = frame_idx0 >= 0
    frame_idx0 = frame_idx0[keep].astype(np.int64)
    z_um = z_um[keep].astype(np.float64)

    order = np.argsort(frame_idx0)
    return frame_idx0[order], z_um[order]


def _read_frames(cap, frame_indices):
    """Read specific frames from an OpenCV ``VideoCapture`` as 2D arrays.

    Uses seek-per-frame for sparse requests and a single sequential pass when
    the requested frames are dense (cheaper than many seeks). All frames are
    returned single-channel (float32).

    Parameters
    ----------
    cap : cv2.VideoCapture
    frame_indices : 1D array-like
        Sorted-ascending 0-based frame indices.

    Returns
    -------
    frames : list of 2D np.ndarray
    """
    frame_indices = np.asarray(frame_indices, dtype=np.int64)
    if frame_indices.ndim != 1 or frame_indices.size == 0:
        return []
    if np.any(np.diff(frame_indices) < 0):
        raise ValueError("frame_indices must be sorted ascending.")

    max_idx = int(frame_indices[-1])
    density = frame_indices.size / float(max_idx + 1)
    use_sequential = density >= float(DENSITY_FOR_SEQUENTIAL)

    frames = []

    if not use_sequential:
        for idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if not ok or frame is None:
                raise RuntimeError(f"Failed to read frame {int(idx)} from video.")
            if frame.ndim == 3:
                frame = frame[:, :, 0]  # channels identical; take 0
            frames.append(np.asarray(frame, dtype=np.float32))
        return frames

    # Sequential pass up to the largest requested frame.
    need = set(int(i) for i in frame_indices.tolist())
    got = {}

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    current = 0
    while current <= max_idx:
        ok, frame = cap.read()
        if not ok or frame is None:
            raise RuntimeError(
                f"Failed while reading sequentially at frame {current} "
                f"(needed up to {max_idx})."
            )
        if frame.ndim == 3:
            frame = frame[:, :, 0]
        if current in need:
            got[current] = np.asarray(frame, dtype=np.float32)
            if len(got) == len(need):
                break
        current += 1

    for idx in frame_indices.tolist():
        if int(idx) not in got:
            raise RuntimeError(f"Frame {int(idx)} was requested but not read successfully.")
        frames.append(got[int(idx)])

    return frames


# ---------------------------------------------------------------------------
# Plateau grouping
# ---------------------------------------------------------------------------

def _group_plateaus_by_step(z_um, piezo_step_nm):
    """Group consecutive frames into z plateaus.

    Each frame is assigned a step index ``round(z / step)``; a plateau is a run
    of frames with the same step index.

    Parameters
    ----------
    z_um : 1D array-like
        Per-frame z positions (micrometres).
    piezo_step_nm : float
        Nominal piezo step size (nm).

    Returns
    -------
    plateaus : list of (start_i, end_i)
        Inclusive index ranges into the per-frame arrays.
    """
    z_um = np.asarray(z_um, dtype=np.float64)
    if z_um.ndim != 1 or z_um.size == 0:
        return []

    step_um = float(piezo_step_nm) / 1000.0
    lvl = np.round(z_um / step_um).astype(np.int64)        # step index per frame

    change = np.flatnonzero(np.diff(lvl) != 0) + 1
    starts = np.r_[0, change, z_um.size]
    plateaus = [(int(s), int(e - 1)) for s, e in zip(starts[:-1], starts[1:])]

    if MIN_PLATEAU_LEN > 1:
        plateaus = [(s, e) for (s, e) in plateaus if (e - s + 1) >= int(MIN_PLATEAU_LEN)]
    return plateaus


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def build_lut_profiles(
    lut_video_path,
    lut_excel_path,
    *,
    piezo_step_nm=20.0,
    sheet_name=0,
    frame_col="Frame number",
    z_col="Piezo z position (microns)",
    one_indexed_frames=True,
    # radial profile settings
    r,
    margin=1.0,
    n_angles=64,
    border_mode=cv2.BORDER_REFLECT_101,
    border_value=0.0,
):
    """Build a LUT library of plateau-averaged ``(I(r), z)`` entries.

    Parameters
    ----------
    lut_video_path : str
        Calibration video path.
    lut_excel_path : str
        Calibration Excel path (frame -> piezo z).
    piezo_step_nm : float
        Nominal piezo step size (nm), used for plateau grouping.
    sheet_name, frame_col, z_col, one_indexed_frames
        Excel-reading options (see :func:`_load_lut_excel`).
    r : 1D array-like
        Radii grid (pixels). Reuse the same grid for tracking.
    margin, n_angles, border_mode, border_value
        Radial profile options (see :func:`radial_profile`).

    Returns
    -------
    dict with keys:
        ``r``        : (n_r,) float32 radii grid.
        ``profiles`` : (n_steps, n_r) float32 plateau-averaged profiles.
        ``z_um``     : (n_steps,) float64 plateau-averaged z levels (sorted).
        ``counts``   : (n_steps,) int64 frames averaged per step.
        ``plateaus`` : list of per-plateau metadata dicts.
    """
    frame_idx0, z_um = _load_lut_excel(
        lut_excel_path, sheet_name=sheet_name, frame_col=frame_col,
        z_col=z_col, one_indexed_frames=one_indexed_frames,
    )
    if frame_idx0.size == 0:
        raise ValueError("No valid (frame, z) rows found in the Excel LUT table.")

    # Deduplicate frame indices (keep first occurrence), then sort.
    uniq_frame, first_pos = np.unique(frame_idx0, return_index=True)
    frame_idx0 = frame_idx0[first_pos]
    z_um = z_um[first_pos]
    order = np.argsort(frame_idx0)
    frame_idx0 = frame_idx0[order]
    z_um = z_um[order]

    cap = cv2.VideoCapture(lut_video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open LUT video: {lut_video_path!r}")

    frames = _read_frames(cap, frame_idx0)
    cap.release()

    r_out = np.asarray(r, dtype=np.float32)

    profiles_list = []
    for frame in frames:
        I_r = radial_profile(
            frame, r=r_out, margin=margin, n_angles=int(n_angles),
            border_mode=border_mode, border_value=border_value,
        )
        profiles_list.append(np.asarray(I_r, dtype=np.float32))

    frame_profiles = np.stack(profiles_list, axis=0)        # (N, n_r)

    # Group into plateaus and average within each.
    plateaus = _group_plateaus_by_step(z_um, piezo_step_nm=float(piezo_step_nm))

    profs_out, z_out, counts_out, plateau_info = [], [], [], []

    for pi, (a, b) in enumerate(plateaus):
        zz = z_um[a:b + 1]
        pp = frame_profiles[a:b + 1]
        if pp.size == 0:
            continue

        z_mean = float(np.mean(zz))
        z_std = float(np.std(zz))
        z_range = float(np.max(zz) - np.min(zz))
        n = int(pp.shape[0])

        profs_out.append(pp.mean(axis=0))
        z_out.append(z_mean)
        counts_out.append(n)
        plateau_info.append(dict(
            plateau_index=int(pi),
            start_i=int(a), end_i=int(b),
            start_frame_idx0=int(frame_idx0[a]),
            end_frame_idx0=int(frame_idx0[b]),
            n_frames=int(n),
            z_mean_um=float(z_mean),
            z_std_um=float(z_std),
            z_range_um=float(z_range),
        ))

    profiles = np.stack(profs_out, axis=0).astype(np.float32)
    z_levels = np.asarray(z_out, dtype=np.float64)
    counts = np.asarray(counts_out, dtype=np.int64)

    # Sort all outputs by ascending z for a monotone LUT axis.
    order = np.argsort(z_levels)
    z_levels = z_levels[order]
    profiles = profiles[order]
    counts = counts[order]
    plateau_info = [plateau_info[i] for i in order.tolist()]

    return {
        "r": r_out,
        "profiles": profiles,
        "z_um": z_levels,
        "counts": counts,
        "plateaus": plateau_info,
    }
