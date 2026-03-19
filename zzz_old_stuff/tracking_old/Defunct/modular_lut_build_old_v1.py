
"""
modular_lut_build.py

Build a LUT "library" of radial intensity profiles I(r) vs known Z from:
  1) an AVI (ROI video)
  2) an Excel table mapping frame numbers -> piezo z (microns)

This module does NOT do matching yet; it only builds/returns the LUT arrays.

Expected workflow
-----------------
lut = build_lut_profiles(
    lut_video_path="LUT.avi",
    lut_excel_path="LUT table.xlsx",
    r_mode="u",
    r_kwargs={"dr": 0.25},
    n_angles=64,
    average_by_z=True,
)
profiles = lut["profiles"]   # (n_z, n_r)
z_um     = lut["z_um"]       # (n_z,)
r        = lut["r"]          # (n_r,)

Then reuse `r` for every experimental frame:
    I_r = radial_profile(frame, r=r)

Notes
-----
- Your radial_profile() should already enforce a fixed ROI size internally and allow passing `r=...`
  so that all profiles share exactly the same radius grid.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple, List, Any, Literal

import numpy as np
import cv2

# Flexible imports: work whether you're using a package (relative imports)
# or flat files in a notebook directory.
try:
    from .modular_z import radial_profile
except Exception:  # pragma: no cover
    from modular_z import radial_profile  # type: ignore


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

        # Find header row and column indices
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

    if one_indexed_frames:
        frame_idx0 = frame - 1
    else:
        frame_idx0 = frame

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
            # early stop if we've collected everything
            if len(got) == len(needed):
                break
        current += 1

    # Return in original sorted order
    for idx in wanted_order:
        if idx not in got:
            raise RuntimeError(f"Frame {idx} was requested but not read successfully.")
        frames.append(got[idx])

    return frames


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
    # output / aggregation
    average_by_z: bool = True,
    z_round_decimals: Optional[int] = None,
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
    average_by_z:
        If True, average all frames that share the same z (after optional rounding)
        into one profile per unique z.
    z_round_decimals:
        If not None, z values are rounded to this many decimals before grouping/averaging.
        (Useful if your Excel has tiny float differences that should be treated as the same step.)
    return_frame_profiles:
        If True, include the raw per-frame profiles too (useful for debugging).

    Returns
    -------
    lut : dict with keys
        r : (n_r,) float32 radii
        profiles : (n_z, n_r) float32 averaged profiles (or per-frame if average_by_z=False)
        z_um : (n_z,) float64 z values corresponding to profiles
        counts : (n_z,) int64 number of frames averaged into each z entry (all ones if average_by_z=False)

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

    for i, frame in enumerate(frames):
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

    # Aggregate
    if not average_by_z:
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

    # Group by z (optionally rounded)
    if z_round_decimals is not None:
        z_key = np.round(z_um, decimals=int(z_round_decimals))
    else:
        z_key = z_um.copy()

    # Get unique z levels in increasing order (by z, not by frame)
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
        # Map back to representative z: use the *mean of original z_um* in this group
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
