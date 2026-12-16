"""
Synthetic bead videos for demonstrations and software tests.

New in the maintained package (no legacy counterpart). The images come from a
deliberately simple ring model (see `radial_intensity`), not a physical
diffraction calculation, so results obtained on them say nothing about
experimental precision.
"""

import argparse
import csv
import os
import sys
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

__all__ = ["make_fixtures", "quantise", "radial_intensity", "render_bead", "write_avi"]

# Files written by make_fixtures (existing ones are replaced only with overwrite=True)
FIXTURE_FILES = (
    "lut_scan.avi",
    "lut_table.xlsx",
    "tracking.avi",
    "piezo_tracking.xlsx",
    "truth.csv",
)


# -----------------------------------------------------------------------------
# Image model
# -----------------------------------------------------------------------------


def radial_intensity(
    r: np.ndarray,
    z_um: float,
    *,
    background: float = 120.0,
    amplitude: float = 60.0,
    envelope_px: float = 22.0,
    wavelength_px: float = 6.0,
    wavelength_slope_px_per_um: float = 2.0,
    z_ref_um: float = 1.0,
) -> np.ndarray:
    """
    Compute the model intensity at radius `r` for a bead at height `z_um`.

    The model is a cosine ring pattern under a Gaussian envelope, whose period
    grows linearly with height:

        I(r; z) = B + A exp(-(r / w)^2) cos(2 pi r / lambda(z)),
        lambda(z) = lambda_0 + s (z - z_ref).

    Parameters
    ----------
    r : array-like
        Distance from the bead centre, in pixels.
    z_um : float
        Bead height z, in micrometres.
    background : float, default 120.0
        Background level B, in grey levels.
    amplitude : float, default 60.0
        Ring amplitude A, in grey levels.
    envelope_px : float, default 22.0
        Envelope radius w, in pixels.
    wavelength_px : float, default 6.0
        Ring period lambda_0 at the reference height, in pixels.
    wavelength_slope_px_per_um : float, default 2.0
        Slope s of the ring period, in pixels per micrometre of height.
    z_ref_um : float, default 1.0
        Reference height z_ref, in micrometres.

    Returns
    -------
    I_r : np.ndarray of float64
        Intensity in grey levels, with the shape of `r` (float64 for integer or
        float64 radii).
    """
    # Ring period at this height: lambda(z) = lambda_0 + s (z - z_ref)
    lam = wavelength_px + wavelength_slope_px_per_um * (z_um - z_ref_um)

    # Ring amplitude under the Gaussian envelope: A exp(-(r / w)^2)
    envelope = amplitude * np.exp(-((r / envelope_px) ** 2))

    # Rings: cos(2 pi r / lambda(z))
    rings = np.cos(2.0 * np.pi * r / lam)

    # I(r; z) = B + A exp(-(r / w)^2) cos(2 pi r / lambda(z))
    return background + envelope * rings


def render_bead(
    z_um: float,
    x0: float,
    y0: float,
    *,
    shape: tuple[int, int] = (100, 100),
    supersample: int = 4,
    **model: float,
) -> np.ndarray:
    """
    Render the noise-free, pixel-integrated image of a bead centred at (x0, y0).

    Sampling layout
    ---------------
    Each pixel is box-integrated: the model is averaged over a `supersample` x
    `supersample` grid of points spread evenly inside the pixel. Pixel
    [row, col] spans row - 0.5 .. row + 0.5 and col - 0.5 .. col + 0.5, so the
    centre of pixel [0, 0] is (x, y) = (0, 0), as in `track_bead_1dcc`.

    Parameters
    ----------
    z_um : float
        Bead height, in micrometres.
    x0, y0 : float
        Bead centre in pixels (x = column, y = row).
    shape : (int, int), default (100, 100)
        Image shape (H, W), in pixels.
    supersample : int, default 4
        Number of sample points per pixel along each axis.
    **model : float
        Ring-model parameters passed on to `radial_intensity`.

    Returns
    -------
    image : (H, W) np.ndarray of float64
        Intensity in grey levels (not rounded).
    """
    H, W = shape
    s = int(supersample)

    # Sample offsets from the pixel centre (s = 4 -> -0.375, -0.125, 0.125, 0.375)
    offs = (np.arange(s) + 0.5) / s - 0.5

    # Sample coordinates: yy is (H, 1, s, 1) and xx is (1, W, 1, s)
    yy = np.arange(H, dtype=float)[:, None, None, None] + offs[None, None, :, None]
    xx = np.arange(W, dtype=float)[None, :, None, None] + offs[None, None, None, :]

    # Distance of every sample from the bead centre
    r = np.hypot(xx - x0, yy - y0)  # (H, W, s, s)

    # Model intensity at each sample, averaged over the samples of each pixel
    samples = radial_intensity(r, z_um, **model)  # (H, W, s, s)
    image = samples.mean(axis=(2, 3))  # (H, W)

    return image


def quantise(image: np.ndarray, rng: np.random.Generator, noise_sigma: float) -> np.ndarray:
    """
    Add Gaussian noise to an image and round it to 8-bit grey levels.

    Parameters
    ----------
    image : (H, W) np.ndarray
        Noise-free intensities in grey levels, e.g. from `render_bead`.
    rng : np.random.Generator
        Generator of the noise (not used unless `noise_sigma` is positive).
    noise_sigma : float
        Standard deviation of the noise, in grey levels.

    Returns
    -------
    frame : (H, W) np.ndarray of uint8
        Noisy image rounded to the nearest integer (half to even) and clipped
        to 0 .. 255.
    """
    # Add Gaussian noise (only for a positive sigma; otherwise rng is left untouched)
    if noise_sigma > 0:
        noisy = image + rng.normal(0.0, noise_sigma, image.shape)
    else:
        noisy = image

    # Round to the nearest grey level (np.rint: half to even) and clip to the 8-bit range
    rounded = np.rint(noisy)
    clipped = np.clip(rounded, 0, 255)

    return clipped.astype(np.uint8)


# -----------------------------------------------------------------------------
# Video writing
# -----------------------------------------------------------------------------


def write_avi(path: str | os.PathLike, frames: Sequence[np.ndarray], fps: float = 40.0) -> None:
    """
    Write 8-bit greyscale frames to a lossless AVI and verify the round trip.

    The video is encoded with FFV1, or uncompressed (Y800) if OpenCV cannot
    write FFV1, then read back and compared with `frames` frame by frame.

    Parameters
    ----------
    path : path-like
        Output video file (.avi).
    frames : sequence of (H, W) np.ndarray of uint8
        Frames to write, all of the same shape.
    fps : float, default 40.0
        Frame rate stored in the file, in frames per second.

    Raises
    ------
    ValueError
        If `frames` is empty.
    RuntimeError
        If OpenCV can write neither codec, or a frame does not read back
        unchanged.
    """
    frames = list(frames)
    if not frames:
        raise ValueError("no frames to write")
    H, W = frames[0].shape

    # Open a writer with the first lossless codec available
    # (OpenCV takes the frame size as (width, height))
    for fourcc in ("FFV1", "Y800"):
        writer = cv2.VideoWriter(
            str(path), cv2.VideoWriter_fourcc(*fourcc), float(fps), (W, H), isColor=False
        )
        if writer.isOpened():
            break
        writer.release()
    else:
        # Loop ended without break: neither codec could be opened
        raise RuntimeError(f"OpenCV cannot write a lossless AVI ({path})")

    # Write frames
    try:
        for frame in frames:
            writer.write(frame)
    finally:
        writer.release()

    # Read the video back: every frame must be unchanged
    cap = cv2.VideoCapture(str(path))
    try:
        for i, frame in enumerate(frames):
            ok, back = cap.read()
            # A colour decode repeats the grey frame in each channel: compare channel 0
            if ok and back.ndim == 3:
                back = back[:, :, 0]
            if not ok or not np.array_equal(back, frame):
                raise RuntimeError(f"{path}: frame {i} did not survive a lossless round trip")
    finally:
        cap.release()


# -----------------------------------------------------------------------------
# Fixture data set and command line
# -----------------------------------------------------------------------------


def make_fixtures(
    outdir: str | os.PathLike, seed: int = 20260213, *, overwrite: bool = False
) -> Path:
    """
    Write the synthetic calibration and tracking data set to `outdir`.

    Pipeline
    --------
    1) Calibration scan: 41 heights 10 nm apart, from 1.000 to 1.400
       micrometres, 6 frames each. The bead centre is jittered uniformly by up
       to 0.2 px in x and y, and the logged heights carry 0.3 nm of Gaussian
       read-back noise. Written as lut_scan.avi and lut_table.xlsx (columns
       "Frame number", counted from 1, and "Piezo z position (microns)").
    2) Tracking sequence: 250 frames from a base height of 1.150 micrometres,
       with 5 nm steps up and down three times, then 10, 20 and 40 nm above
       the base, 25 frames per plateau. The centre drifts as a random walk
       (steps with a standard deviation of 0.05 px per frame in x and y).
       Written as tracking.avi.
    3) Ground truth and piezo log: truth.csv (true centre and height per
       frame, frames counted from 0) and piezo_tracking.xlsx (commanded height
       per frame, frames counted from 1).

    Frames are 100 x 100 px images from `render_bead` with Gaussian noise of
    2 grey levels (`quantise`), saved losslessly with `write_avi`.

    Parameters
    ----------
    outdir : path-like
        Output folder (created if needed).
    seed : int, default 20260213
        Seed of the noise and motion generator.
    overwrite : bool, default False
        Replace existing fixture files instead of refusing.

    Returns
    -------
    out : Path
        `outdir` as a Path.

    Raises
    ------
    FileExistsError
        If `outdir` already contains one of the files and `overwrite` is False.
    """
    # Output folder: never replace earlier fixtures unless asked to
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    existing = [name for name in FIXTURE_FILES if (out / name).exists()]
    if existing and not overwrite:
        raise FileExistsError(f"{out} already contains {existing}; choose an empty folder")

    # One generator for all noise and motion, so that the data depend only on the seed
    rng = np.random.default_rng(seed)

    # Image noise in grey levels, and mean bead centre (x, y) in pixels
    noise = 2.0
    centre = (49.6, 49.3)

    # --- 1) Calibration scan: 41 levels 10 nm apart, 6 frames per level ---
    step_um = 0.010
    levels = 1.000 + step_um * np.arange(41)
    lut_frames, lut_rows = [], []
    frame_number = 1  # the table counts frames from 1
    for z in levels:
        for _ in range(6):
            # Centre jitter of up to 0.2 px in x and y
            x0 = centre[0] + rng.uniform(-0.2, 0.2)
            y0 = centre[1] + rng.uniform(-0.2, 0.2)
            lut_frames.append(quantise(render_bead(z, x0, y0), rng, noise))

            # Logged height with 0.3 nm (0.0003 um) of read-back noise
            lut_rows.append((frame_number, float(z + rng.normal(0.0, 0.0003))))
            frame_number += 1

    # Scan video and its frame-to-height table
    write_avi(out / "lut_scan.avi", lut_frames)
    lut_table = pd.DataFrame(lut_rows, columns=["Frame number", "Piezo z position (microns)"])
    lut_table.to_excel(out / "lut_table.xlsx", index=False)

    # --- 2) Tracking sequence: 5 nm up/down x3, then 10, 20 and 40 nm above the base ---
    # Plateau heights in micrometres (seq[-1] is read before += extends the list,
    # so each pass adds base + 5 nm, then the base again)
    seq = [1.150]
    for _ in range(3):
        seq += [seq[-1] + 0.005, seq[-1]]
    seq += [seq[-1] + 0.010, seq[-1] + 0.020, seq[-1] + 0.040]
    per_plateau = 25
    track_frames, truth = [], []
    k = 0  # frame index, counted from 0 as in truth.csv
    xw, yw = centre  # walking centre (x, y) in pixels
    for z in seq:
        for _ in range(per_plateau):
            # Random walk of the centre
            xw += rng.normal(0.0, 0.05)
            yw += rng.normal(0.0, 0.05)
            track_frames.append(quantise(render_bead(z, xw, yw), rng, noise))
            truth.append((k, xw, yw, z))
            k += 1
    write_avi(out / "tracking.avi", track_frames)

    # --- 3) Ground truth (frames from 0) and piezo log (frames from 1) ---
    with open(out / "truth.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["frame", "x_true_px", "y_true_px", "z_true_um"])
        for row in truth:
            writer.writerow([row[0], f"{row[1]:.6f}", f"{row[2]:.6f}", f"{row[3]:.6f}"])
    piezo_log = pd.DataFrame({"frame": np.arange(1, k + 1), "z": [t[3] for t in truth]})
    piezo_log.to_excel(out / "piezo_tracking.xlsx", index=False)

    return out


def main(argv: Sequence[str] | None = None) -> int:
    """
    Write the synthetic data set from the command line.

    Usage: python -m magnetic_tweezer_tracking.synthetic OUTPUT_DIR [--seed SEED] [--overwrite]
    (see `make_fixtures` for the files written).

    Parameters
    ----------
    argv : sequence of str, optional
        Command-line arguments without the program name; `None` reads `sys.argv`.

    Returns
    -------
    status : int
        Exit status: 0 on success, 1 if the files could not be written (the
        error is printed to stderr). Invalid arguments make argparse exit with
        status 2.
    """
    # Command-line options
    parser = argparse.ArgumentParser(
        prog="python -m magnetic_tweezer_tracking.synthetic",
        description="Write a small SYNTHETIC calibration + tracking data set (simplified ring "
        "model, not experimental data) for demonstrations and tests.",
    )
    parser.add_argument("output_dir", help="folder to write the files to (created if needed)")
    parser.add_argument(
        "--seed", type=int, default=20260213, help="random seed (default: %(default)s)"
    )
    parser.add_argument("--overwrite", action="store_true", help="replace existing fixture files")
    args = parser.parse_args(argv)

    # Write the data set; a failure is reported as a message and exit status 1
    try:
        out = make_fixtures(args.output_dir, args.seed, overwrite=args.overwrite)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"synthetic data written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
