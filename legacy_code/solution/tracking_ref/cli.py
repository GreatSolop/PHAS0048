"""
Command-line interface
=====================

Reusable CLI for the magnetic-tweezers bead tracker. Builds an axial LUT from a
calibration video + piezo Excel table, tracks a bead through a video, and writes
a frame-by-frame CSV with columns::

    frame,x_px,y_px,z_um

``frame`` is zero-indexed and there is exactly one row per input video frame.
All inputs are supplied via flags; nothing is hard-coded.

This module is what gets materialized as the standalone ``/app/track_beads.py``
program, so it must run as ``python track_beads.py --track-video ... --output ...``.
"""

import argparse
import csv

import numpy as np

from .radial_profile import r_gen
from .lut import build_lut_profiles
from .tracker import track_z_video

# Matching metrics accepted by the matcher (excluding the "feature" wrapper).
_BASE_METRICS = ("l1", "l2", "ncc", "cosine", "chi2_sym", "chi2_pearson")
_FEATURES = ("raw", "d1", "d2", "highpass")


def build_parser():
    """Construct the argument parser for the tracker CLI."""
    p = argparse.ArgumentParser(
        prog="track_beads.py",
        description="Magnetic-tweezers bead tracker: build an axial LUT and "
                    "track a bead video to a frame-by-frame CSV "
                    "(frame,x_px,y_px,z_um).",
    )

    # --- required input/output paths ---
    p.add_argument("--track-video", required=True,
                   help="Path to the cropped bead ROI tracking video.")
    p.add_argument("--lut-video", required=True,
                   help="Path to the LUT calibration video.")
    p.add_argument("--lut-table", required=True,
                   help="Path to the LUT Excel table (frame number + piezo z).")
    p.add_argument("--output", "--out-csv", dest="output", required=True,
                   help="Path to the output CSV file.")

    # --- LUT / piezo options ---
    p.add_argument("--lut-step-nm", "--piezo-step-nm", dest="lut_step_nm",
                   type=float, default=20.0,
                   help="Nominal LUT piezo step size in nm (default: 20).")
    p.add_argument("--frame-col", default="Frame number",
                   help="Excel column name for the frame number.")
    p.add_argument("--z-col", default="Piezo z position (microns)",
                   help="Excel column name for the piezo z position (microns).")
    p.add_argument("--sheet-name", default="0",
                   help="Excel sheet name or 0-based index (default: 0).")
    p.add_argument("--zero-indexed-frames", action="store_true",
                   help="Treat Excel frame numbers as already 0-based "
                        "(default assumes 1-based).")

    # --- matching / feature options ---
    p.add_argument("--match-mode", default="ncc", choices=_BASE_METRICS,
                   help="LUT matching metric (default: ncc).")
    p.add_argument("--feature", default="raw", choices=_FEATURES,
                   help="Profile feature transform (default: raw). Anything "
                        "other than 'raw' enables feature-space matching.")
    p.add_argument("--deriv-wrt", default="index", choices=("index", "r"),
                   help="Derivative coordinate for d1/d2 features "
                        "(default: index).")

    # --- radial profile options ---
    p.add_argument("--r-mode", default="u", choices=("u", "e", "p", "c"),
                   help="Radii grid mode: u=uniform, e=exponential, "
                        "p=piecewise, c=custom (default: u).")
    p.add_argument("--dr", type=float, default=0.15,
                   help="Radial spacing for uniform/piecewise modes (default: 1.0).")
    p.add_argument("--r-max", type=float, default=None,
                   help="Maximum radius in pixels. If omitted, it is derived "
                        "automatically from ROI size and margin.")
    p.add_argument("--margin", type=float, default=5.0,
                   help="Safety margin in pixels for the radial profile "
                        "(default: 5.0).")
    p.add_argument("--n-angles", type=int, default=64,
                   help="Number of angular samples per radius (default: 64).")

    # --- refinement / offset / smoothing options ---
    p.add_argument("--window", type=int, default=5,
                   help="Quadratic z-refinement window, odd and >=3 (default: 5).")
    p.add_argument("--offset-mode", default="none",
                   choices=("none", "median", "mean"),
                   help="Scalar profile offset subtraction (default: none).")
    p.add_argument("--smooth-mode", default="none",
                   choices=("none", "ma", "gaussian"),
                   help="Pre-feature smoothing mode (default: none).")
    p.add_argument("--smooth-win", type=int, default=5,
                   help="Moving-average window for --smooth-mode ma (odd).")
    p.add_argument("--smooth-sigma", type=float, default=1.0,
                   help="Gaussian sigma (bins) for --smooth-mode gaussian.")

    return p


def _resolve_sheet_name(value):
    """Interpret --sheet-name as an int index when it is purely numeric."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return value


def _auto_r_max_from_video(track_video_path, margin):
    """Derive a geometry-based r_max from the first readable tracking frame.

    Matches the maximum the radial profiler enforces
    (``0.5*(ROI_SIDE-1) - margin``), so the default radii grid always fits.
    """
    import cv2
    cap = cv2.VideoCapture(track_video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {track_video_path!r}")
    try:
        ok, frame = cap.read()
    finally:
        cap.release()
    if not ok or frame is None:
        raise RuntimeError("Could not read a frame to determine ROI size.")
    img = frame[:, :, 0] if frame.ndim == 3 else frame
    H, W = img.shape[:2]
    if H != W:
        raise ValueError(f"Tracking ROI must be square; got {H}x{W}.")
    r_max = 0.5 * (H - 1) - float(margin)
    if r_max <= 0:
        raise ValueError("Derived r_max <= 0; reduce --margin or use a larger ROI.")
    return float(r_max)


def build_radii(args):
    """Build the radii grid from CLI args, deriving r_max from the video if needed."""
    if args.r_max is not None:
        r_max = float(args.r_max)
    else:
        r_max = _auto_r_max_from_video(args.track_video, args.margin)
    return r_gen(args.r_mode, r_max=r_max, dr=args.dr)


def _smooth_params(args):
    """Assemble smoothing parameters for the selected smoothing mode."""
    if args.smooth_mode == "ma":
        return {"win": int(args.smooth_win)}
    if args.smooth_mode == "gaussian":
        return {"sigma": float(args.smooth_sigma)}
    return None


def run(args):
    """Execute the full build-LUT + track + write-CSV pipeline.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed CLI arguments.

    Returns
    -------
    str
        The output CSV path that was written.
    """
    sheet_name = _resolve_sheet_name(args.sheet_name)
    one_indexed = not args.zero_indexed_frames
    r = build_radii(args)

    # 1) Build the axial LUT from the calibration video + Excel table.
    lut = build_lut_profiles(
        lut_video_path=args.lut_video,
        lut_excel_path=args.lut_table,
        piezo_step_nm=args.lut_step_nm,
        sheet_name=sheet_name,
        frame_col=args.frame_col,
        z_col=args.z_col,
        one_indexed_frames=one_indexed,
        r=r,
        margin=args.margin,
        n_angles=args.n_angles,
    )

    # Reuse the exact radii grid the LUT was built on.
    r = np.asarray(lut["r"], dtype=np.float32)

    # 2) Decide matching mode: feature-space only when a non-raw feature is set.
    use_feature = (args.feature != "raw")
    mode = "feature" if use_feature else args.match_mode
    offset_mode = None if args.offset_mode == "none" else args.offset_mode
    smooth_mode = None if args.smooth_mode == "none" else args.smooth_mode

    # 3) Track the bead through the video.
    z_refined, z_discrete, x_px, y_px, n_frames, _dt = track_z_video(
        args.track_video,
        lut["profiles"],
        lut["z_um"],
        r,
        mode=mode,
        match_mode=args.match_mode,
        window=args.window,
        feature=args.feature,
        offset_mode=offset_mode,
        smooth_mode=smooth_mode,
        smooth_params=_smooth_params(args),
        deriv_wrt=args.deriv_wrt,
        margin=args.margin,
        n_angles=args.n_angles,
    )

    # 4) Write the CSV: one row per frame, zero-indexed.
    write_csv(args.output, x_px, y_px, z_refined)
    return args.output


def write_csv(path, x_px, y_px, z_um):
    """Write the frame-by-frame trace to ``path``.

    Columns are exactly ``frame,x_px,y_px,z_um``; ``frame`` is zero-indexed and
    every element of the input arrays becomes one row. NaNs are written as empty
    cells.
    """
    n = len(z_um)

    def _fmt(v):
        return "" if (v is None or not np.isfinite(v)) else f"{float(v):.6f}"

    with open(path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["frame", "x_px", "y_px", "z_um"])
        for k in range(n):
            writer.writerow([k, _fmt(x_px[k]), _fmt(y_px[k]), _fmt(z_um[k])])


def main(argv=None):
    """Parse arguments and run the tracker. Returns the output CSV path."""
    parser = build_parser()
    args = parser.parse_args(argv)
    out = run(args)
    print(f"Wrote {out}")
    return out


if __name__ == "__main__":
    main()
