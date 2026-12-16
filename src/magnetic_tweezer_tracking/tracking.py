"""
Frame-by-frame bead tracking against a look-up table (LUT).

Derived from legacy_code/tracking_2/modular_track.py and
modular_tethered_track.py, through legacy_code/solution/tracking_ref/tracker.py:
the LUT side of the matching is prepared once before the frame loop, and a
frame that cannot be tracked keeps its row, with the flags described in
`track_frame`.
"""

import math
import os
import time
import warnings
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .calibration import LookupTable
from .io import (
    STANDARD_COLUMNS,
    TrackingWarning,
    check_output_path,
    iter_video_frames,
    video_frame_count,
    write_rows_csv,
)
from .lateral import track_bead_1dcc
from .matching import (
    MATCH_MODES,
    MAXIMISED_MODES,
    match_profile,
    normalise_lut_profiles,
    profile_problem,
    refine_quadratic_window,
)
from .profiles import (
    FEATURES,
    OFFSET_MODES,
    check_circle_geometry,
    make_circle_maps,
    radial_profile_bilinear,
    subtract_profile_offset,
    transform_profile,
)

__all__ = [
    "FLAG_NAMES",
    "MatchSettings",
    "TrackingResult",
    "describe_flags",
    "prepare_lut_profiles",
    "track_frame",
    "track_frames",
    "track_video",
]

# -----------------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------------

# Per-frame flags, one bit each: the flags value of a frame is the bitwise OR of
# the flags raised for it

# Bead not localised: x, y and z are NaN
LATERAL_FAILED = 1

# Profile cannot be matched in the chosen mode (e.g. constant or containing NaN): z is NaN
PROFILE_INVALID = 2

# Sampling circles extended beyond the ROI (mirrored edge pixels used): z is still reported
OUTSIDE_ROI = 4

# Best match at the first or last LUT entry: z is reported, limited to the calibrated range
LUT_EDGE = 8

# Quadratic refinement impossible: z is the discrete LUT height, not NaN
REFINE_FALLBACK = 16

# Fitted vertex outside the refinement window: z is clamped to the window, not NaN
REFINE_CLAMPED = 32

# Bit value -> flag name (the names used by `describe_flags` and in run records)
FLAG_NAMES = {
    LATERAL_FAILED: "lateral_failed",
    PROFILE_INVALID: "profile_invalid",
    OUTSIDE_ROI: "outside_roi",
    LUT_EDGE: "lut_edge",
    REFINE_FALLBACK: "refine_fallback",
    REFINE_CLAMPED: "refine_clamped",
}


# -----------------------------------------------------------------------------
# Matching settings and tracking results
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class MatchSettings:
    """
    Define how frame profiles are compared with the LUT (changing these settings
    does not require rebuilding the LUT).

    Attributes
    ----------
    mode : str, default "ncc"
        Matching mode, one of `MATCH_MODES` (see `match_profile`).
    feature : str, default "raw"
        Profile representation, one of `FEATURES` (see `transform_profile`).
    offset : str, default "none"
        Per-profile offset subtracted before the feature transform, one of
        `OFFSET_MODES` (see `subtract_profile_offset`). The dissertation's
        tethered-bead analysis subtracted the median; for NCC this has no effect.
    window : int, default 5
        Number of LUT entries in the quadratic refinement (odd, >= 3).
    """

    mode: str = "ncc"
    feature: str = "raw"
    offset: str = "none"
    window: int = 5

    def __post_init__(self) -> None:
        """Check the settings (run by the dataclass constructor)."""
        # Mode, feature and offset must be ones the matching code knows
        if self.mode not in MATCH_MODES:
            raise ValueError(f"match mode must be one of {MATCH_MODES}; got {self.mode!r}")
        if self.feature not in FEATURES:
            raise ValueError(f"feature must be one of {FEATURES}; got {self.feature!r}")
        if self.offset not in OFFSET_MODES:
            raise ValueError(f"offset must be one of {OFFSET_MODES}; got {self.offset!r}")

        # Refinement window: an odd integer number of LUT entries, at least 3
        # (bool is refused, although it is a subclass of int)
        if (
            isinstance(self.window, bool)
            or int(self.window) != self.window
            or self.window < 3
            or self.window % 2 == 0
        ):
            raise ValueError(f"window must be an odd integer >= 3; got {self.window!r}")

        # Chi-squared distances divide by the intensities, so they need
        # non-negative profiles: derivative features and offsets give signed values
        if self.mode in ("chi2_sym", "chi2_pearson") and (
            self.feature != "raw" or self.offset != "none"
        ):
            raise ValueError(
                "chi-squared matching requires non-negative intensities: use feature 'raw' "
                "with offset 'none' (derivative features and offset subtraction produce "
                "signed values)"
            )


@dataclass
class TrackingResult:
    """
    Store the per-frame output of a tracking run, one entry per frame.

    Attributes
    ----------
    frame : (n,) np.ndarray of int64
        Zero-based frame index in the video.
    x_px, y_px : (n,) np.ndarray of float64
        Lateral centre in ROI pixels (x = column, y = row); NaN if not localised.
    z_um : (n,) np.ndarray of float64
        Refined height in the calibration table's piezo coordinate, in
        micrometres; NaN if not available.
    z_discrete_um : (n,) np.ndarray of float64
        Height of the best-matching LUT entry, in micrometres; NaN if none.
    lut_index : (n,) np.ndarray of int64
        Best-matching LUT entry, -1 if none.
    flags : (n,) np.ndarray of uint8
        Bitwise OR of the flag values in `FLAG_NAMES` (see `describe_flags`).
    match : MatchSettings
        Matching settings used.
    timing_s : dict
        Wall-clock seconds of the frame loop: "decode" (video decoding),
        "compute" (localisation, profiles and matching) and "total". Empty by
        default.
    frames_reported : int, optional
        Frame count reported by the video container, when known.
    """

    frame: np.ndarray
    x_px: np.ndarray
    y_px: np.ndarray
    z_um: np.ndarray
    z_discrete_um: np.ndarray
    lut_index: np.ndarray
    flags: np.ndarray
    match: MatchSettings
    timing_s: dict[str, float] = field(default_factory=dict)
    frames_reported: int | None = None

    @property
    def n_frames(self) -> int:
        """Return the number of frames processed."""
        return int(self.frame.size)

    @property
    def n_valid(self) -> int:
        """Return the number of frames with a finite height."""
        return int(np.count_nonzero(np.isfinite(self.z_um)))

    def flag_counts(self) -> dict[str, int]:
        """Return the number of frames carrying each flag, keyed by flag name."""
        # A frame carries a flag when the flag's bit is set in its flags value
        counts = {}
        for bit, name in FLAG_NAMES.items():
            counts[name] = int(np.count_nonzero(self.flags & bit))
        return counts

    def summary(self) -> dict[str, Any]:
        """
        Return the counts, settings and timing of the run, for logging and run records.

        Returns
        -------
        summary : dict
            "n_frames", "n_valid_z" (frames with a finite height),
            "frames_reported_by_container", "flag_counts" (see `flag_counts`),
            "match_settings" (the fields of `match`), "timing_s" (a copy) and
            "frames_per_second_end_to_end" (`n_frames` divided by the total time
            of the frame loop, or None if that time is missing or not positive).
        """
        # Total time of the frame loop (NaN if it was not recorded)
        total = self.timing_s.get("total", float("nan"))

        return {
            "n_frames": self.n_frames,
            "n_valid_z": self.n_valid,
            "frames_reported_by_container": self.frames_reported,
            "flag_counts": self.flag_counts(),
            "match_settings": asdict(self.match),
            "timing_s": dict(self.timing_s),
            # Frames per second, end to end (None without a positive total time)
            "frames_per_second_end_to_end": (
                self.n_frames / total if total and total > 0 else None
            ),
        }

    def table(
        self,
        *,
        fps: float | None = None,
        pixel_size_nm: float | None = None,
        extended: bool = False,
    ) -> tuple[list[str], list[list[Any]]]:
        """
        Build the header and rows of the trace table written by `to_csv`.

        Parameters
        ----------
        fps : float, optional
            Frame rate in frames per second. If given, a "time_s" column is added
            (frame / fps, in seconds).
        pixel_size_nm : float, optional
            Pixel size in nanometres. If given, "x_nm" and "y_nm" columns are
            added (ROI position times the pixel size, not referenced to the first
            frame).
        extended : bool, default False
            If True, the "z_discrete_um", "lut_index" and "flags" columns are
            added.

        Returns
        -------
        header : list of str
            "frame", "x_px", "y_px", "z_um", then the optional columns in the
            order above.
        rows : list of list
            One row per frame. "frame", "lut_index" and "flags" are int (an empty
            string for a missing LUT index); every other value is text with six
            decimals (three for "x_nm" and "y_nm"), or an empty string if it is
            not finite.

        Raises
        ------
        ValueError
            If `fps` or `pixel_size_nm` is given but is not finite and positive.
        """
        # Scale factors must be finite and positive
        if fps is not None and not (math.isfinite(fps) and fps > 0):
            raise ValueError(f"fps must be positive; got {fps!r}")
        if pixel_size_nm is not None and not (math.isfinite(pixel_size_nm) and pixel_size_nm > 0):
            raise ValueError(f"pixel_size_nm must be positive; got {pixel_size_nm!r}")

        # Text with `digits` decimals; a missing (non-finite) value gives an empty cell
        def fmt(value, digits=6):
            return f"{value:.{digits}f}" if math.isfinite(value) else ""

        # Header: the standard columns, then the optional ones
        header = list(STANDARD_COLUMNS)
        if fps is not None:
            header.append("time_s")
        if pixel_size_nm is not None:
            header += ["x_nm", "y_nm"]
        if extended:
            header += ["z_discrete_um", "lut_index", "flags"]

        # One row per frame, in the order of the header
        rows = []
        for i in range(self.n_frames):
            x = float(self.x_px[i])
            y = float(self.y_px[i])

            # frame, x_px, y_px, z_um
            row = [int(self.frame[i]), fmt(x), fmt(y), fmt(float(self.z_um[i]))]

            # time_s = frame / fps
            if fps is not None:
                row.append(fmt(float(self.frame[i]) / fps))

            # x_nm, y_nm = ROI position * pixel size (three decimals)
            if pixel_size_nm is not None:
                row += [fmt(x * pixel_size_nm, 3), fmt(y * pixel_size_nm, 3)]

            # z_discrete_um, lut_index (empty if no match), flags
            if extended:
                idx = int(self.lut_index[i])
                row += [
                    fmt(float(self.z_discrete_um[i])),
                    idx if idx >= 0 else "",
                    int(self.flags[i]),
                ]

            rows.append(row)

        return header, rows

    def to_csv(
        self,
        path: str | os.PathLike,
        *,
        fps: float | None = None,
        pixel_size_nm: float | None = None,
        extended: bool = False,
        overwrite: bool = False,
    ) -> Path:
        """
        Write the trace as CSV.

        The default columns are exactly `frame,x_px,y_px,z_um` (zero-based frame,
        positions in ROI pixels, height in micrometres, six decimals, empty cells
        for missing values), as written by the reference implementation.
        Optional columns are appended after them: `time_s` = frame / fps;
        `x_nm, y_nm` (ROI position times the pixel size, not referenced to the
        first frame); and `z_discrete_um, lut_index, flags`.

        Parameters
        ----------
        path : str or os.PathLike
            Output CSV file.
        fps, pixel_size_nm, extended
            See `table`.
        overwrite : bool, default False
            Replace `path` if it already exists.

        Returns
        -------
        out : Path
            The file written.

        Raises
        ------
        FileExistsError
            If `path` exists and `overwrite` is False.
        FileNotFoundError
            If the folder of `path` does not exist.
        ValueError
            If `path` is a folder, or `fps` or `pixel_size_nm` is invalid.
        """
        # Check the output path before building the table
        out = check_output_path(path, overwrite=overwrite)

        # Header and text rows, written atomically (temporary file, then rename)
        header, rows = self.table(fps=fps, pixel_size_nm=pixel_size_nm, extended=extended)
        write_rows_csv(out, header, rows)

        return out


def describe_flags(value: int) -> list[str]:
    """
    Return the names of the flags set in an integer flag value.

    Parameters
    ----------
    value : int
        Flags value of a frame, the bitwise OR of the bits in `FLAG_NAMES` (for
        example an entry of `TrackingResult.flags`).

    Returns
    -------
    names : list of str
        Names of the flags set, in increasing bit order (empty if none is set):
        "lateral_failed" (1), "profile_invalid" (2), "outside_roi" (4),
        "lut_edge" (8), "refine_fallback" (16) and "refine_clamped" (32). Their
        meaning is given in the Notes of `track_frame`.
    """
    # Keep the name of every bit that is set in `value`
    return [name for bit, name in FLAG_NAMES.items() if int(value) & bit]


# -----------------------------------------------------------------------------
# Frame and video tracking
# -----------------------------------------------------------------------------


def prepare_lut_profiles(lut: LookupTable, match: MatchSettings) -> tuple[np.ndarray, np.ndarray]:
    """
    Precompute the LUT side of the matching, once per video.

    The LUT profiles get the same offset subtraction and feature transform as the
    frame profiles, then their normalised rows for the match mode are computed
    (and checked).

    Parameters
    ----------
    lut : LookupTable
        Look-up table to match against.
    match : MatchSettings
        Offset, feature and match mode to prepare the LUT for.

    Returns
    -------
    lut_profiles : (n_levels, n_r) np.ndarray of float64
        LUT profiles in the representation used for matching.
    lut_norm : (n_levels, n_r) np.ndarray of float64
        `normalise_lut_profiles(lut_profiles, match.mode)`.

    Raises
    ------
    ValueError
        If the LUT cannot be matched in this mode, or its radii or number of
        angles are invalid.
    """
    # Same offset + feature transform as the frame profiles
    lut_profiles = transform_profile(
        subtract_profile_offset(lut.profiles, match.offset), match.feature
    )  # (n_levels, n_r)

    # Normalised rows for the match mode (checks the LUT)
    lut_norm = normalise_lut_profiles(lut_profiles, match.mode)

    # The circle geometry is checked here too, before any frame is read
    check_circle_geometry(lut.radii_px, lut.n_angles)

    return lut_profiles, lut_norm


def track_frame(
    frame: np.ndarray,
    lut: LookupTable,
    lut_profiles: np.ndarray,
    lut_norm: np.ndarray,
    match: MatchSettings,
) -> tuple[float, float, float, float, int, int]:
    """
    Track one frame against a LUT prepared by `prepare_lut_profiles`.

    Pipeline
    --------
    1) Localise the bead laterally: centre of mass followed by 1D
       cross-correlation (`track_bead_1dcc`).
    2) Sample the radial profile about that centre on the LUT's radial grid.
    3) Subtract the per-profile offset and apply the feature transform, if any,
       identically to the LUT.
    4) Find the best-matching LUT entry.
    5) Refine the height with a quadratic fit over neighbouring LUT entries
       (`refine_quadratic_window`).

    Parameters
    ----------
    frame : (H, W) array-like
        ROI frame with the LUT's shape.
    lut : LookupTable
        Look-up table that `lut_profiles` and `lut_norm` were prepared from.
    lut_profiles, lut_norm : (n_levels, n_r) np.ndarray of float64
        From `prepare_lut_profiles(lut, match)`.
    match : MatchSettings
        The settings used to prepare `lut_profiles` and `lut_norm`.

    Returns
    -------
    x_px, y_px, z_um, z_discrete_um : float
        Bead position: lateral centre in ROI pixels, then the refined height and
        the height of the best LUT entry in micrometres (NaN where it was not
        measured).
    lut_index : int
        Best LUT entry, -1 if no match.
    flags : int
        Bitwise OR of the flags raised for this frame (see Notes and
        `describe_flags`).

    Raises
    ------
    ValueError
        If the frame does not have the LUT's ROI shape.

    Notes
    -----
    A frame that cannot be handled normally is flagged rather than dropped:
    - lateral_failed (1): the bead was not localised; x, y and z are NaN.
    - profile_invalid (2): the profile cannot be matched in the chosen mode (for
      example constant or containing NaN); z is NaN.
    - outside_roi (4): sampling circles extended beyond the ROI, so mirrored
      edge pixels contributed to the profile; z is still reported.
    - lut_edge (8): best match at the first or last LUT entry; the bead may be
      at or beyond the calibrated range, and z is reported but limited to that
      range, never extrapolated.
    - refine_fallback (16): quadratic refinement impossible; the discrete LUT
      height is reported.
    - refine_clamped (32): the fitted vertex lay outside the refinement window
      (`match.window` LUT entries, default 5) and was clamped to it.
    """
    img = np.asarray(frame, dtype=np.float64)

    # The frame must come from a ROI of the LUT's size
    lut.check_frame_shape(img.shape)

    # --- 1) Lateral position (CoM + 1DCC) ---
    x, y = track_bead_1dcc(img)

    # Guard: without a lateral position there is no profile to match
    if not (np.isfinite(x) and np.isfinite(y)):
        return np.nan, np.nan, np.nan, np.nan, -1, LATERAL_FAILED

    # --- 2) Radial profile about (x, y) ---
    map_x, map_y = make_circle_maps(x, y, lut.radii_px, lut.n_angles)
    profile, inside = radial_profile_bilinear(img, map_x, map_y)

    # Mirrored edge pixels were used if a circle left the ROI
    flags = 0 if inside else OUTSIDE_ROI

    # --- 3) Same offset + feature transform as the LUT ---
    frame_profile = transform_profile(subtract_profile_offset(profile, match.offset), match.feature)

    # --- 4) Match against the LUT ---
    # A profile the mode cannot score (e.g. constant for NCC) gives no height
    if profile_problem(frame_profile, lut_profiles.shape[1], match.mode) is not None:
        return x, y, np.nan, np.nan, -1, flags | PROFILE_INVALID
    i0, scores = match_profile(lut_profiles, frame_profile, match.mode, lut_norm=lut_norm)

    # Best entry at either end of the LUT: the bead may be outside the calibrated range
    if i0 in (0, lut_profiles.shape[0] - 1):
        flags |= LUT_EDGE

    # --- 5) Quadratic refinement of the best height ---
    # Similarity scores (NCC, cosine) are maximised, distances minimised
    z_refined, fit = refine_quadratic_window(
        scores, i0, lut.z_um, maximise=match.mode in MAXIMISED_MODES, window=match.window
    )

    # No usable fit: the discrete LUT height was returned
    if fit["fit_failed"] or fit["bad_curvature"]:
        flags |= REFINE_FALLBACK

    # Vertex outside the window: the height was clamped to it
    if fit["z_clamped"]:
        flags |= REFINE_CLAMPED

    return x, y, z_refined, float(lut.z_um[i0]), i0, flags


def track_frames(
    frames: Iterable[np.ndarray],
    lut: LookupTable,
    match: MatchSettings | None = None,
    *,
    frames_reported: int | None = None,
) -> TrackingResult:
    """
    Track an iterable of ROI frames, for example frames already loaded in memory.

    Parameters
    ----------
    frames : iterable of (H, W) array-like
        Frames in acquisition order; the first frame is frame 0.
    lut : LookupTable
        Look-up table of the same bead ROI (same frame shape).
    match : MatchSettings, optional
        Matching settings; `MatchSettings()` (raw profile + NCC) if not given.
    frames_reported : int, optional
        Expected frame count, stored in the result for reference.

    Returns
    -------
    result : TrackingResult
        One entry per frame, with the time spent decoding (producing the
        frames), computing and in total in `timing_s`.

    Raises
    ------
    ValueError
        If there are no frames, a frame does not have the LUT's shape, or the
        LUT cannot be matched with these settings.
    """
    # Default settings: raw profile + NCC
    match = match or MatchSettings()

    # --- 1) LUT side of the matching, computed (and checked) once ---
    lut_profiles, lut_norm = prepare_lut_profiles(lut, match)

    # --- 2) Track every frame, timing decoding and computing separately ---
    rows = []
    decode = 0.0
    compute = 0.0
    t_start = time.perf_counter()
    t_prev = t_start
    for frame in frames:
        # Time spent producing this frame (decoding), then tracking it
        t_read = time.perf_counter()
        rows.append(track_frame(frame, lut, lut_profiles, lut_norm, match))
        t_done = time.perf_counter()
        decode += t_read - t_prev
        compute += t_done - t_read
        t_prev = t_done
    total = time.perf_counter() - t_start

    # Checked after the loop: the number of frames of an iterator is only known here
    if not rows:
        raise ValueError("no frames to track")

    # --- 3) One array per output column ---
    # rows[i] = (x_px, y_px, z_um, z_discrete_um, lut_index, flags) of frame i
    x_px, y_px, z_um, z_discrete_um, lut_index, flags = zip(*rows, strict=True)

    return TrackingResult(
        frame=np.arange(len(rows), dtype=np.int64),
        x_px=np.array(x_px, dtype=np.float64),
        y_px=np.array(y_px, dtype=np.float64),
        z_um=np.array(z_um, dtype=np.float64),
        z_discrete_um=np.array(z_discrete_um, dtype=np.float64),
        lut_index=np.array(lut_index, dtype=np.int64),
        flags=np.array(flags, dtype=np.uint8),
        match=match,
        timing_s={"decode": decode, "compute": compute, "total": total},
        frames_reported=frames_reported,
    )


def track_video(
    video: str | os.PathLike[str], lut: LookupTable, match: MatchSettings | None = None
) -> TrackingResult:
    """
    Track every decodable frame of an ROI video.

    Parameters
    ----------
    video : str or os.PathLike
        Video of the same bead ROI as the LUT (same size).
    lut : LookupTable
        Look-up table of that bead ROI.
    match : MatchSettings, optional
        See `track_frames`.

    Returns
    -------
    result : TrackingResult
        One entry per decoded frame. If the frame count reported by the video
        container differs from the number of frames decoded, a `TrackingWarning`
        is issued; no rows are invented for missing frames.

    Raises
    ------
    FileNotFoundError
        If `video` is not an existing file.
    ValueError
        If OpenCV cannot open the video, or for the reasons given in
        `track_frames`.
    """
    # Frame count stored in the video container (None if unknown)
    reported = video_frame_count(video)

    # Frames are decoded one at a time, until the first that fails to decode
    result = track_frames(iter_video_frames(video), lut, match, frames_reported=reported)

    # The container count can be wrong or the file truncated: warn, keep the decoded rows
    if reported is not None and reported != result.n_frames:
        warnings.warn(
            f"the video container reports {reported} frames but {result.n_frames} were decoded; "
            "the output contains one row per decoded frame",
            TrackingWarning,
            stacklevel=2,
        )

    return result
