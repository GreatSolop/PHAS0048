"""
modular_lut_build.py

Build a LUT "library" of radial intensity profiles I(r) vs known Z from:
  1) an AVI (ROI video)
  2) an Excel table mapping frame numbers -> piezo z (microns)

This module does NOT do matching yet; it only builds/returns the LUT arrays.

Why plateau averaging?
---------------------
Your Excel z column contains small frame-to-frame fluctuations (vibrations), e.g.
45.397, 45.402, 45.398 µm for what is physically the same piezo height. The
recommended LUT build is therefore:

  - group consecutive frames into "plateaus" (same commanded Z step)
  - average z within each plateau
  - average I(r) within each plateau

This yields a cleaner, less noisy LUT library for later SSE matching.

Expected workflow
-----------------
lut = build_lut_profiles(
    lut_video_path="LUT.avi",
    lut_excel_path="LUT table.xlsx",
    piezo_step_nm=20.0,
    group_mode="plateau",
    r_mode="u",
    r_kwargs={"dr": 0.25},
    n_angles=64,
)
profiles = lut["profiles"]   # (n_steps, n_r)
z_um     = lut["z_um"]       # (n_steps,)
r        = lut["r"]          # (n_r,)

Then reuse `r` for every experimental frame:
    I_r = radial_profile(frame, r=r)
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple, List, Any, Literal
import warnings

import numpy as np
import cv2

# Flexible imports: work whether you're using a package (relative imports)
# or flat files in a notebook directory.
from .modular_z import radial_profile

def _load_lut_excel(
    excel_path: str,
    *,
    sheet_name: int | str = 0,
    frame_col: str = "Frame number",
    z_col: str = "Piezo z position (microns)",
    one_indexed_frames: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load a LUT mapping table from Excel.

    Returns
    -------
    frame_idx0 : (N,) int64
        0-based frame indices (OpenCV convention).
    z_um : (N,) float64
        Piezo Z positions in microns.
    """
    # Try pandas first (simplest)
    try:
        import pandas as pd  # type: ignore
        df = pd.read_excel(excel_path, sheet_name=sheet_name)
        if frame_col not in df.columns or z_col not in df.columns:
            raise ValueError(
                f"Excel missing required columns. Found {list(df.columns)}, "
                f"need {frame_col!r} and {z_col!r}."
            )
        df = df[[frame_col, z_col]].copy()
        df = df.dropna(subset=[frame_col, z_col])
        frame = df[frame_col].astype(int).to_numpy()
        z_um = df[z_col].astype(float).to_numpy()
    except ImportError:
        # Fallback: openpyxl only
        from openpyxl import load_workbook  # type: ignore
        wb = load_workbook(excel_path, data_only=True)
        if isinstance(sheet_name, int):
            ws = wb.worksheets[sheet_name]
        else:
            ws = wb[sheet_name]

        rows = list(ws.iter_rows(values_only=True))
        if not rows:
            raise ValueError("Excel sheet is empty.")

        header = list(rows[0])
        try:
            i_frame = header.index(frame_col)
            i_z = header.index(z_col)
        except ValueError as e:
            raise ValueError(
                f"Excel missing required columns. Found {header}, "
                f"need {frame_col!r} and {z_col!r}."
            ) from e

        frame_list: List[int] = []
        z_list: List[float] = []
        for row in rows[1:]:
            f = row[i_frame]
            z = row[i_z]
            if f is None or z is None:
                continue
            try:
                frame_list.append(int(f))
                z_list.append(float(z))
            except Exception:
                continue

        frame = np.asarray(frame_list, dtype=int)
        z_um = np.asarray(z_list, dtype=float)

    # Excel is typically 1-based (Frame 1 is the first frame),
    # OpenCV is 0-based (frame index 0 is the first frame).
    frame_idx0 = frame - 1 if one_indexed_frames else frame

    # Clean: ensure non-negative, sorted by frame index
    keep = frame_idx0 >= 0
    frame_idx0 = frame_idx0[keep].astype(np.int64)
    z_um = z_um[keep].astype(np.float64)

    order = np.argsort(frame_idx0)
    return frame_idx0[order], z_um[order]


def _read_frames_by_index(
    cap: cv2.VideoCapture,
    frame_indices: np.ndarray,
    *,
    read_strategy: Literal["auto", "sequential", "seek"] = "auto",
) -> List[np.ndarray]:
    """
    Read specific frames from an OpenCV VideoCapture.

    Parameters
    ----------
    cap:
        Open cv2.VideoCapture
    frame_indices:
        0-based indices, must be sorted ascending.
    read_strategy:
        - "sequential": read from frame 0 up to max(frame_indices) and pick the needed ones
        - "seek": cap.set(CAP_PROP_POS_FRAMES, idx) for each idx, then cap.read()
        - "auto": choose based on sparsity

    Returns
    -------
    frames : list of np.ndarray
        Same length/order as frame_indices.
    """
    frame_indices = np.asarray(frame_indices, dtype=np.int64)
    if frame_indices.ndim != 1:
        raise ValueError("frame_indices must be a 1D array.")
    if frame_indices.size == 0:
        return []
    if np.any(np.diff(frame_indices) < 0):
        raise ValueError("frame_indices must be sorted ascending.")

    max_idx = int(frame_indices[-1])

    if read_strategy == "auto":
        density = frame_indices.size / float(max_idx + 1)
        # If we're going to read a large fraction of the early video anyway,
        # sequential is usually faster and more reliable than repeated seeking.
        read_strategy = "sequential" if density >= 0.5 else "seek"

    frames: List[np.ndarray] = []

    if read_strategy == "seek":
        for idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if not ok or frame is None:
                raise RuntimeError(f"Failed to read frame {int(idx)} from video.")
            frames.append(frame)
        return frames

    # sequential
    needed = set(int(i) for i in frame_indices.tolist())
    wanted_order = [int(i) for i in frame_indices.tolist()]

    got: Dict[int, np.ndarray] = {}
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    current = 0
    while current <= max_idx:
        ok, frame = cap.read()
        if not ok or frame is None:
            raise RuntimeError(
                f"Failed while reading sequentially at frame {current} "
                f"(needed up to {max_idx})."
            )
        if current in needed:
            got[current] = frame
            if len(got) == len(needed):
                break
        current += 1

    for idx in wanted_order:
        if idx not in got:
            raise RuntimeError(f"Frame {idx} was requested but not read successfully.")
        frames.append(got[idx])

    return frames


def _group_plateaus_by_step(
    z_um: np.ndarray,
    *,
    piezo_step_nm: float,
    jump_fraction: float = 0.75,
    min_len: int = 1,
) -> List[Tuple[int, int]]:
    """
    Group consecutive indices into plateaus based on Z jumps.

    We start a new plateau when:
        abs(z[i] - z[i-1]) >= jump_threshold

    where:
        jump_threshold = (piezo_step_nm / 1000) * jump_fraction   [microns]

    Parameters
    ----------
    z_um:
        (N,) z values in microns, ordered by time/frame.
    piezo_step_nm:
        Smallest commanded step (nm). Your lab example: 20 nm.
    jump_fraction:
        Fraction of step used as jump detector. 0.75 is a robust default when
        there is noticeable vibration/noise but steps are still clearly larger.
    min_len:
        Minimum plateau length (in frames). Shorter plateaus are still returned,
        but you can use this to post-filter if desired.

    Returns
    -------
    plateaus : list of (start, end) inclusive index ranges
    """
    z_um = np.asarray(z_um, dtype=np.float64)
    if z_um.ndim != 1 or z_um.size == 0:
        return []
    if piezo_step_nm <= 0:
        raise ValueError("piezo_step_nm must be > 0.")
    if not (0.0 < jump_fraction <= 1.5):
        raise ValueError("jump_fraction should be a sensible fraction like 0.5–1.0.")

    step_um = float(piezo_step_nm) / 1000.0
    jump_um = step_um * float(jump_fraction)

    starts = [0]
    for i in range(1, z_um.size):
        if abs(z_um[i] - z_um[i - 1]) >= jump_um:
            starts.append(i)
    starts.append(int(z_um.size))

    plateaus: List[Tuple[int, int]] = []
    for s, e_next in zip(starts[:-1], starts[1:]):
        e = e_next - 1
        if (e - s + 1) >= int(min_len):
            plateaus.append((int(s), int(e)))
        else:
            # keep it anyway (caller can decide), but still record it
            plateaus.append((int(s), int(e)))

    return plateaus


def build_lut_profiles(
    lut_video_path: str,
    lut_excel_path: str,
    *,
    sheet_name: int | str = 0,
    frame_col: str = "Frame number",
    z_col: str = "Piezo z position (microns)",
    one_indexed_frames: bool = True,
    # radial profile settings
    r_mode: str = "u",
    r_kwargs: Optional[Dict[str, Any]] = None,
    r: Optional[np.ndarray] = None,
    n_angles: int = 64,
    channel: int = 0,
    margin: float = 1.0,
    # grouping / aggregation
    group_mode: Literal["none", "unique_z", "plateau"] = "plateau",
    z_round_decimals: Optional[int] = None,
    piezo_step_nm: float = 20.0,
    jump_fraction: float = 0.75,
    min_plateau_len: int = 1,
    max_within_step_fraction: float = 1.2,
    # IO/debug
    read_strategy: Literal["auto", "sequential", "seek"] = "auto",
    return_frame_profiles: bool = False,
) -> Dict[str, Any]:
    """
    Build a LUT library of radial profiles.

    Parameters
    ----------
    lut_video_path, lut_excel_path:
        Paths to AVI and Excel mapping frame->z.
    r_mode, r_kwargs:
        Used only if `r` is None. Passed to radial_profile(...) for the first processed frame.
    r:
        Optional precomputed radius grid to force strict comparability.
        If provided, it will be reused for all frames.
    group_mode:
        - "none": return one profile per frame (no averaging)
        - "unique_z": group by equal z values (optionally after rounding decimals)
        - "plateau": group consecutive frames into steps using piezo_step_nm + jump_fraction,
                     then average z and profiles within each plateau (recommended for your LUT)
    piezo_step_nm:
        The smallest commanded step of your piezo (nm). Used only in group_mode="plateau".
    jump_fraction:
        New plateau is detected if consecutive frames jump by >= jump_fraction * step.
        (0.75 is a robust default for your "vibration" style data.)
    max_within_step_fraction:
        QC threshold. If a plateau's (max-min) z range exceeds
        max_within_step_fraction * step, a warning is emitted.
    return_frame_profiles:
        If True, include the raw per-frame profiles too (useful for debugging).

    Returns
    -------
    lut : dict with keys
        r : (n_r,) float32 radii
        profiles : (M, n_r) float32 (M depends on grouping)
        z_um : (M,) float64 z values corresponding to profiles
        counts : (M,) int64 number of frames averaged into each entry (all ones if group_mode="none")

        If group_mode="plateau":
            plateaus : list of dicts with start/end frame and z stats

        If return_frame_profiles=True:
            frame_idx0 : (N,) int64 frame indices used (0-based)
            frame_z_um : (N,) float64 z value for each frame
            frame_profiles : (N, n_r) float32 profile for each frame (in frame order)
    """
    if r_kwargs is None:
        r_kwargs = {}

    # Load mapping table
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

    # Read required frames (in ascending frame order)
    frames = _read_frames_by_index(cap, frame_idx0, read_strategy=read_strategy)

    # Compute profiles; determine r on first call if needed
    profiles_list: List[np.ndarray] = []
    r_out: Optional[np.ndarray] = None

    for frame in frames:
        if (r is None) and (r_out is None):
            I_r, r_first = radial_profile(
                frame,
                channel=channel,
                margin=margin,
                r_mode=r_mode,
                r_kwargs=r_kwargs,
                n_angles=n_angles,
                return_r=True,
            )
            r_out = np.asarray(r_first, dtype=np.float32)
            profiles_list.append(np.asarray(I_r, dtype=np.float32))
        else:
            r_use = r if r is not None else r_out
            I_r = radial_profile(
                frame,
                channel=channel,
                margin=margin,
                r=r_use,
                n_angles=n_angles,
            )
            profiles_list.append(np.asarray(I_r, dtype=np.float32))

    cap.release()

    if r is not None:
        r_out = np.asarray(r, dtype=np.float32)

    if r_out is None:
        raise RuntimeError("Internal error: failed to determine radii grid `r`.")

    frame_profiles = np.stack(profiles_list, axis=0)  # (N, n_r)

    # ----------------- GROUPING / AGGREGATION -----------------
    group_mode = str(group_mode).lower()
    if group_mode == "none":
        lut = {
            "r": r_out,
            "profiles": frame_profiles,
            "z_um": z_um.astype(np.float64),
            "counts": np.ones_like(z_um, dtype=np.int64),
        }
        if return_frame_profiles:
            lut.update(
                frame_idx0=frame_idx0.astype(np.int64),
                frame_z_um=z_um.astype(np.float64),
                frame_profiles=frame_profiles,
            )
        return lut

    if group_mode == "unique_z":
        # Group by z values (optionally rounded)
        if z_round_decimals is not None:
            z_key = np.round(z_um, decimals=int(z_round_decimals))
        else:
            z_key = z_um.copy()

        uniq_z = np.unique(z_key)
        uniq_z.sort()

        profs_by_z = []
        counts = []
        z_levels = []

        for z_val in uniq_z:
            mask = (z_key == z_val)
            profs = frame_profiles[mask]
            if profs.size == 0:
                continue
            profs_by_z.append(profs.mean(axis=0))
            counts.append(int(mask.sum()))
            z_levels.append(float(z_um[mask].mean()))

        profiles = np.stack(profs_by_z, axis=0).astype(np.float32)
        z_levels = np.asarray(z_levels, dtype=np.float64)
        counts = np.asarray(counts, dtype=np.int64)

        lut = {
            "r": r_out,
            "profiles": profiles,
            "z_um": z_levels,
            "counts": counts,
        }
        if return_frame_profiles:
            lut.update(
                frame_idx0=frame_idx0.astype(np.int64),
                frame_z_um=z_um.astype(np.float64),
                frame_profiles=frame_profiles,
            )
        return lut

    if group_mode != "plateau":
        raise ValueError("group_mode must be one of: 'none', 'unique_z', 'plateau'.")

    # Plateau grouping using step size
    step_um = float(piezo_step_nm) / 1000.0
    plateaus = _group_plateaus_by_step(
        z_um,
        piezo_step_nm=piezo_step_nm,
        jump_fraction=jump_fraction,
        min_len=min_plateau_len,
    )

    profs_out: List[np.ndarray] = []
    z_out: List[float] = []
    counts_out: List[int] = []
    plateau_info: List[Dict[str, Any]] = []

    for pi, (a, b) in enumerate(plateaus):
        zz = z_um[a : b + 1]
        pp = frame_profiles[a : b + 1]

        if pp.size == 0:
            continue

        z_mean = float(np.mean(zz))
        z_std = float(np.std(zz))
        z_range = float(np.max(zz) - np.min(zz))
        n = int(pp.shape[0])

        # QC: if within-plateau spread is comparable to a step, warn
        if step_um > 0 and z_range > float(max_within_step_fraction) * step_um:
            warnings.warn(
                f"Plateau {pi} (frames {int(frame_idx0[a])}..{int(frame_idx0[b])}) "
                f"has z_range={z_range*1000:.1f} nm which exceeds "
                f"{max_within_step_fraction:.2f} * step ({piezo_step_nm:.1f} nm). "
                f"Consider adjusting jump_fraction or inspecting the LUT Excel.",
                RuntimeWarning,
            )

        profs_out.append(pp.mean(axis=0))
        z_out.append(z_mean)
        counts_out.append(n)

        plateau_info.append(
            dict(
                plateau_index=pi,
                start_i=int(a),
                end_i=int(b),
                start_frame_idx0=int(frame_idx0[a]),
                end_frame_idx0=int(frame_idx0[b]),
                n_frames=n,
                z_mean_um=z_mean,
                z_std_um=z_std,
                z_range_um=z_range,
            )
        )

    profiles = np.stack(profs_out, axis=0).astype(np.float32)
    z_levels = np.asarray(z_out, dtype=np.float64)
    counts = np.asarray(counts_out, dtype=np.int64)

    lut = {
        "r": r_out,
        "profiles": profiles,
        "z_um": z_levels,
        "counts": counts,
        "plateaus": plateau_info,
    }

    if return_frame_profiles:
        lut.update(
            frame_idx0=frame_idx0.astype(np.int64),
            frame_z_um=z_um.astype(np.float64),
            frame_profiles=frame_profiles,
        )

    return lut
