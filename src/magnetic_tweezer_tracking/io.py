"""
File input and output: ROI videos, calibration tables, traces and run records.

Video and table reading are derived from `_read_frames` and `_load_lut_excel` in
legacy_code/tracking_2/modular_lut_builder.py, with stricter checks; the safe
file writing and the provenance records are new in the maintained package.
"""

import csv
import hashlib
import json
import math
import os
import platform
import sys
import warnings
import zipfile
from collections.abc import Iterator, Mapping, Sequence
from importlib import metadata
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

__all__ = [
    "DEFAULT_FRAME_COLUMN",
    "DEFAULT_Z_COLUMN",
    "STANDARD_COLUMNS",
    "TrackingWarning",
    "check_output_path",
    "file_record",
    "iter_video_frames",
    "read_calibration_table",
    "software_versions",
    "video_frame_count",
    "write_json",
    "write_rows_csv",
]

# -----------------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------------

# Default frame-number column of a calibration table
# (also the default of the legacy _load_lut_excel)
DEFAULT_FRAME_COLUMN = "Frame number"

# Default piezo-height column of a calibration table, in micrometres
# (also the default of the legacy _load_lut_excel)
DEFAULT_Z_COLUMN = "Piezo z position (microns)"

# Columns of the trace CSV written by the reference implementation, in order
STANDARD_COLUMNS = ("frame", "x_px", "y_px", "z_um")


# -----------------------------------------------------------------------------
# Warnings and input checks
# -----------------------------------------------------------------------------


class TrackingWarning(UserWarning):
    """
    Warn about a data-quality or input-consistency issue that does not stop processing.

    Examples are colour channels that differ in a greyscale video, a video
    whose number of decoded frames differs from the count its container
    reports, and calibration frames that had to be left out of the LUT.
    """


def _require_file(path, what):
    """Return `path` as a Path, checking that the file exists."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"{what} not found: {p}")
    return p


# -----------------------------------------------------------------------------
# Video reading
# -----------------------------------------------------------------------------


def video_frame_count(path: str | os.PathLike) -> int | None:
    """
    Return the frame count reported by the video container (it may be inaccurate).

    Parameters
    ----------
    path : path-like
        Video file readable by OpenCV.

    Returns
    -------
    n_frames : int or None
        Frame count from the container, or `None` if OpenCV cannot open the
        video or the count is zero, negative or not finite.

    Raises
    ------
    FileNotFoundError
        If `path` is not a file.
    """
    p = _require_file(path, "video")

    # Open video and ask the container for its frame count
    cap = cv2.VideoCapture(str(p))
    try:
        if not cap.isOpened():
            return None
        n = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    finally:
        cap.release()

    # A zero, negative or non-finite count means the container does not know
    return int(n) if n and math.isfinite(n) and n > 0 else None


def _single_channel(frame, path, state):
    """Return a decoded frame as a 2D array, keeping the first channel of a colour frame."""
    # Already greyscale
    if frame.ndim == 2:
        return frame

    # Single channel stored as (H, W, 1)
    if frame.ndim == 3 and frame.shape[2] == 1:
        return frame[:, :, 0]

    # BGR or BGRA: take channel 0, as the legacy code did
    # (the channels are identical when OpenCV decodes a greyscale AVI)
    if frame.ndim == 3 and frame.shape[2] in (3, 4):
        first = frame[:, :, 0]

        # Warn once per video if the colour channels differ (alpha is not compared);
        # stacklevel=3 skips this helper and the generator, to the loop over the frames
        if not state.get("warned") and not (
            np.array_equal(first, frame[:, :, 1]) and np.array_equal(first, frame[:, :, 2])
        ):
            warnings.warn(
                f"{path.name}: colour channels differ; using the first decoded channel "
                "(blue in OpenCV's BGR order). Brightfield ROI videos are expected to be "
                "greyscale.",
                TrackingWarning,
                stacklevel=3,
            )
            state["warned"] = True
        return first

    raise ValueError(f"{path.name}: unsupported frame shape {frame.shape}")


def iter_video_frames(path: str | os.PathLike, stop: int | None = None) -> Iterator[np.ndarray]:
    """
    Decode a video frame by frame as 2D single-channel arrays.

    Frames are decoded with OpenCV (`cv2.VideoCapture`) and streamed one at a
    time, in file order. Only frames that actually decode are yielded: reading
    ends at the first frame that fails (normally the end of the file) and
    nothing is padded. `track_video` compares their number with
    `video_frame_count` and warns about a difference instead of padding the
    trace with empty rows.

    Parameters
    ----------
    path : path-like
        Video file readable by OpenCV (the project's ROI videos were AVI files
        exported from ImageJ).
    stop : int, optional
        Stop after this many frames.

    Yields
    ------
    frame : (H, W) np.ndarray
        Frame in the decoded dtype (normally uint8).

    Raises
    ------
    FileNotFoundError
        If `path` is not a file.
    ValueError
        If OpenCV cannot open the video, or a frame has an unsupported shape.

    Notes
    -----
    Three-channel frames whose channels are identical (the usual decoding of
    8-bit greyscale AVI files) are reduced to one channel. If the channels
    differ, the first channel is used, as in the reference implementation, and
    a `TrackingWarning` is issued once per video.

    The file is opened and checked when iteration starts, not when the
    generator is created.
    """
    p = _require_file(path, "video")

    # Open video
    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"OpenCV could not open the video {p} (check the file format and codec)")

    # _single_channel records the colour warning here, so that it is issued once per video
    state = {}
    count = 0
    try:
        # Read sequentially until a frame fails to decode, or until `stop` frames
        while stop is None or count < stop:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            yield _single_channel(frame, p, state)
            count += 1
    finally:
        # Also runs when the caller stops iterating early
        cap.release()


# -----------------------------------------------------------------------------
# Calibration table
# -----------------------------------------------------------------------------


def read_calibration_table(
    path: str | os.PathLike,
    *,
    frame_column: str = DEFAULT_FRAME_COLUMN,
    z_column: str = DEFAULT_Z_COLUMN,
    sheet: int | str = 0,
    one_indexed: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Read the frame-to-height table of a calibration (LUT) recording.

    The table has one row per calibration-video frame: a frame-number column
    (default "Frame number", counted from 1 unless stated otherwise) and a
    piezo-height column in micrometres (default "Piezo z position (microns)").
    Rows with a missing value are ignored.

    Parameters
    ----------
    path : path-like
        Excel workbook (.xlsx or .xlsm) or CSV file (.csv).
    frame_column : str, default "Frame number"
        Column header of the frame numbers.
    z_column : str, default "Piezo z position (microns)"
        Column header of the piezo heights, in micrometres.
    sheet : int or str, default 0
        Worksheet index or name (Excel only).
    one_indexed : bool, default True
        True if frame numbers count from 1 (the first video frame is frame 1).

    Returns
    -------
    frame_index : (n,) np.ndarray of int64
        Zero-based video frame indices, strictly increasing.
    z_um : (n,) np.ndarray of float64
        Piezo height of each frame in micrometres.

    Raises
    ------
    FileNotFoundError
        If `path` is not a file.
    PermissionError
        If the file cannot be opened (for example a workbook locked by Excel).
    ValueError
        For a file that cannot be read as a table, missing or identical
        columns, non-numeric or non-integer frame numbers, frame numbers below
        the first frame, duplicated frames or an empty table.
    """
    # --- 1) Check the file and the column choice ---
    p = _require_file(path, "calibration table")
    if frame_column == z_column:
        raise ValueError(f"the frame and height columns must differ (both are {frame_column!r})")
    suffix = p.suffix.lower()
    if suffix not in (".xlsx", ".xlsm", ".csv"):
        raise ValueError(f"unsupported calibration table type {p.suffix!r}; use .xlsx or .csv")

    # --- 2) Read the table ---
    kind = "a CSV file" if suffix == ".csv" else "an Excel workbook"
    try:
        if suffix == ".csv":
            df = pd.read_csv(p)
        else:
            df = pd.read_excel(p, sheet_name=sheet, engine="openpyxl")
    except PermissionError:
        # An OSError, but passed on unchanged rather than reported as an unreadable table
        raise
    except (ValueError, KeyError, IndexError, OSError, zipfile.BadZipFile) as exc:
        raise ValueError(
            f"{p.name}: could not be read as {kind} ({type(exc).__name__}: {exc})"
        ) from exc

    # --- 3) Keep the two columns, dropping rows with a missing value ---
    missing = [c for c in (frame_column, z_column) if c not in df.columns]
    if missing:
        raise ValueError(
            f"{p.name}: column(s) {missing} not found; available columns: "
            f"{[str(c) for c in df.columns]}. Select columns with the frame/z column options."
        )
    sub = df[[frame_column, z_column]].dropna()
    if sub.empty:
        raise ValueError(f"{p.name}: no rows with both a frame number and a height")

    # --- 4) Check the values: numeric, finite, whole frame numbers ---
    try:
        frames = sub[frame_column].to_numpy(dtype=np.float64)
        z_um = sub[z_column].to_numpy(dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{p.name}: frame numbers and heights must be numeric ({exc})") from exc
    if not (np.all(np.isfinite(frames)) and np.all(np.isfinite(z_um))):
        raise ValueError(f"{p.name}: frame numbers and heights must be finite")
    if np.any(frames != np.round(frames)):
        raise ValueError(f"{p.name}: frame numbers must be integers")

    # --- 5) Zero-based video frame indices ---
    frame_index = frames.astype(np.int64) - (1 if one_indexed else 0)
    if np.any(frame_index < 0):
        first = "1" if one_indexed else "0"
        raise ValueError(
            f"{p.name}: frame numbers below {first} found. If the table counts frames from 0, "
            "declare it as zero-indexed."
        )

    # --- 6) Sort by frame (stable) and refuse duplicated frames ---
    order = np.argsort(frame_index, kind="stable")
    frame_index, z_um = frame_index[order], z_um[order]
    if np.any(np.diff(frame_index) == 0):
        # After sorting, a duplicate equals its predecessor; list at most 10 of them
        dup = np.unique(frame_index[1:][np.diff(frame_index) == 0])
        raise ValueError(f"{p.name}: duplicated frame numbers (zero-based) {dup[:10].tolist()}")

    return frame_index, z_um


# -----------------------------------------------------------------------------
# Safe file writing
# -----------------------------------------------------------------------------


def check_output_path(
    path: str | os.PathLike, *, inputs: Sequence[str | os.PathLike] = (), overwrite: bool = False
) -> Path:
    """
    Check an output path before any work is done.

    Parameters
    ----------
    path : path-like
        File that will be written.
    inputs : sequence of path-like, default ()
        Input files of the run, which the output must never replace.
    overwrite : bool, default False
        Allow an existing file (other than an input) to be replaced.

    Returns
    -------
    out : Path
        `path` as a Path.

    Raises
    ------
    ValueError
        If the path is a directory or refers to one of the `inputs`.
    FileNotFoundError
        If the parent directory does not exist.
    FileExistsError
        If the file exists and `overwrite` is False.
    """
    out = Path(path)

    # The output must be a file, not a folder
    if out.is_dir():
        raise ValueError(f"output path is a directory: {out}")

    # The output folder must already exist
    parent = out.parent if str(out.parent) else Path(".")
    if not parent.is_dir():
        raise FileNotFoundError(f"output directory does not exist: {parent}")

    # Never write over an input: the same file (samefile also catches links and other
    # spellings of an existing path) or the same resolved path (also for missing files)
    for item in inputs:
        src = Path(item)
        if src.exists() and out.exists() and os.path.samefile(src, out):
            raise ValueError(f"refusing to overwrite the input file {src}")
        if out.resolve() == src.resolve():
            raise ValueError(f"refusing to overwrite the input file {src}")

    # Replace an earlier output only when asked to
    if out.exists() and not overwrite:
        raise FileExistsError(
            f"output file already exists: {out} (pass the overwrite option to replace it)"
        )

    return out


def _temporary_sibling(path):
    """Return a temporary file name next to `path` (same folder, so that the rename is atomic)."""
    return path.with_name(f".{path.name}.tmp-{os.getpid()}")


def write_rows_csv(
    path: str | os.PathLike,
    header: Sequence[str],
    rows: Sequence[Sequence[Any]] | Iterator[Sequence[Any]],
) -> None:
    """
    Write a CSV file atomically (a temporary file in the same folder, then a rename).

    Parameters
    ----------
    path : path-like
        Output CSV file (UTF-8).
    header : sequence of str
        Column names, written as the first row.
    rows : sequence or iterator of sequences
        Data rows, written as they are by `csv.writer`.
    """
    out = Path(path)
    tmp = _temporary_sibling(out)
    try:
        # Write header and rows to the temporary file
        with open(tmp, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(list(header))
            writer.writerows(rows)

        # Rename in one step, so that a failed run never leaves half a file
        os.replace(tmp, out)
    finally:
        # Remove the temporary file if anything above failed
        if tmp.exists():
            tmp.unlink()


def _jsonable(value):
    """Return `value` converted to JSON types (non-finite floats become `None`)."""
    # Containers: convert their contents (mapping keys become strings)
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]

    # NumPy arrays and scalars -> Python lists, ints and floats
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        v = float(value)
        # NaN and inf are not valid JSON: write null instead
        return v if math.isfinite(v) else None

    # Paths -> strings
    if isinstance(value, Path):
        return str(value)

    return value


def write_json(path: str | os.PathLike, data: Mapping[str, Any]) -> None:
    """
    Write `data` as indented JSON, atomically (non-finite floats become null).

    Parameters
    ----------
    path : path-like
        Output JSON file (UTF-8).
    data : mapping
        Record to write. NumPy arrays and scalars, tuples and paths are
        converted to JSON types first.
    """
    out = Path(path)
    tmp = _temporary_sibling(out)
    try:
        # Write to the temporary file (allow_nan=False: any NaN left would raise, not
        # produce invalid JSON)
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(_jsonable(data), fh, indent=2, allow_nan=False)
            fh.write("\n")

        # Rename in one step, as in write_rows_csv
        os.replace(tmp, out)
    finally:
        if tmp.exists():
            tmp.unlink()


# -----------------------------------------------------------------------------
# Provenance
# -----------------------------------------------------------------------------


def file_record(path: str | os.PathLike) -> dict[str, Any]:
    """
    Return the name, size and SHA-256 digest of a file.

    The directory is left out, to keep run records portable.

    Parameters
    ----------
    path : path-like
        File to describe.

    Returns
    -------
    record : dict
        "name" (str, file name only), "bytes" (int) and "sha256" (str,
        hexadecimal digest).
    """
    p = Path(path)

    # Hash in chunks of 1 << 20 bytes (1 MiB), so that a video is never read whole
    digest = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)

    return {"name": p.name, "bytes": p.stat().st_size, "sha256": digest.hexdigest()}


def software_versions() -> dict[str, str]:
    """
    Return the versions of the interpreter and of the numerical dependencies.

    Returns
    -------
    versions : dict of str to str
        "python" and "platform"; the version of each of the distributions
        magnetic-tweezer-tracking, numpy, opencv-python-headless,
        opencv-python, pandas and openpyxl that is installed (the others are
        left out); and "cv2", the version of the OpenCV module imported.
    """
    # Interpreter and operating system
    versions = {"python": sys.version.split()[0], "platform": platform.platform()}

    # Installed distributions (missing ones are skipped)
    for dist in (
        "magnetic-tweezer-tracking",
        "numpy",
        "opencv-python-headless",
        "opencv-python",
        "pandas",
        "openpyxl",
    ):
        try:
            versions[dist] = metadata.version(dist)
        except metadata.PackageNotFoundError:
            continue

    # OpenCV as imported (either opencv wheel provides cv2)
    versions["cv2"] = cv2.__version__

    return versions
