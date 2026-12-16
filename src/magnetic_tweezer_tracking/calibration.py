"""
Axial calibration: building, saving and loading the radial-profile look-up table.

Derived from legacy_code/tracking_2/modular_lut_builder.py (same plateau
grouping and averaging of per-frame radial profiles), computed in float64 and
with the frame exclusions described in `lut_from_frames`. LUT files (.npz) are
new in the maintained package.
"""

import json
import math
import os
import warnings
import zipfile
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .io import (
    DEFAULT_FRAME_COLUMN,
    DEFAULT_Z_COLUMN,
    TrackingWarning,
    check_output_path,
    file_record,
    iter_video_frames,
    read_calibration_table,
)
from .lateral import track_bead_1dcc
from .profiles import (
    ProfileSettings,
    check_circle_geometry,
    make_circle_maps,
    radial_profile_bilinear,
)

__all__ = [
    "LookupTable",
    "Plateau",
    "build_lut",
    "group_plateaus_by_step",
    "lut_from_frames",
]

# -----------------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------------

# Version of the LUT file layout, written by `LookupTable.save` and required by
# `LookupTable.load`
LUT_FORMAT_VERSION = 1

# Fewest heights a LUT may have (quadratic refinement fits three points)
MIN_LEVELS = 3


# -----------------------------------------------------------------------------
# Records
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class Plateau:
    """
    Store the bookkeeping of one LUT entry (one calibration plateau).

    Attributes
    ----------
    first_frame, last_frame : int
        Zero-based calibration-video frames spanned by the plateau.
    n_frames : int
        Table rows (frames) in the plateau.
    n_used : int
        Frames whose profiles were averaged.
    n_lateral_failed : int
        Frames excluded because the bead could not be localised.
    n_outside_roi : int
        Used frames whose sampling circles extended beyond the ROI.
    z_mean_um, z_std_um, z_range_um : float
        Mean, population standard deviation and range of the table heights of
        the used frames, in micrometres.
    """

    first_frame: int
    last_frame: int
    n_frames: int
    n_used: int
    n_lateral_failed: int
    n_outside_roi: int
    z_mean_um: float
    z_std_um: float
    z_range_um: float


@dataclass
class LookupTable:
    """
    Store the radial-profile look-up table (LUT) of one bead.

    A LUT is built from a calibration recording of the same bead ROI in which
    the piezo (objective) height is held on a series of plateaus, together with
    a table giving the piezo height of every frame (see `build_lut`). Each entry
    pairs the mean radial profile of one plateau with its mean height.

    Attributes
    ----------
    z_um : (n_levels,) np.ndarray of float64
        Calibration heights in micrometres, ascending (piezo coordinate of the
        calibration table).
    profiles : (n_levels, n_r) np.ndarray of float64
        Raw (untransformed) mean radial profiles, in image intensity units.
    radii_px : (n_r,) np.ndarray of float64
        Radii in pixels at which the profiles are sampled.
    n_angles : int
        Angular samples per circle.
    roi_shape : (int, int)
        ROI height and width in pixels; tracked videos must match.
    settings : ProfileSettings
        Settings used to build the LUT.
    step_nm : float, optional
        Nominal plateau step used for grouping, in nanometres (None if not
        applicable).
    min_plateau_frames : int, default 1
        Shortest plateau (table rows) accepted when the LUT was built.
    plateaus : tuple of Plateau, default ()
        One record per LUT entry, in the same order as `z_um` (empty if no
        records are kept).
    source : dict
        Provenance, for example the input file records and table options added
        by `build_lut`. Empty by default.

    Raises
    ------
    ValueError
        If there are fewer than `MIN_LEVELS` heights, the profiles do not have
        one row per height and one column per radius, heights or profiles are
        not finite, heights are not ascending, or plateau records are given but
        not one per entry.
    """

    z_um: np.ndarray
    profiles: np.ndarray
    radii_px: np.ndarray
    n_angles: int
    roi_shape: tuple[int, int]
    settings: ProfileSettings
    step_nm: float | None = None
    min_plateau_frames: int = 1
    plateaus: tuple[Plateau, ...] = ()
    source: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Convert the fields to their stored types, then check the table."""
        # Arrays as float64, ROI shape and number of angles as Python ints
        self.z_um = np.asarray(self.z_um, dtype=np.float64)
        self.profiles = np.asarray(self.profiles, dtype=np.float64)
        self.radii_px = np.asarray(self.radii_px, dtype=np.float64)
        self.roi_shape = (int(self.roi_shape[0]), int(self.roi_shape[1]))
        self.n_angles = int(self.n_angles)

        # At least MIN_LEVELS heights, in a 1D array
        n = self.z_um.size
        if self.z_um.ndim != 1 or n < MIN_LEVELS:
            raise ValueError(
                f"a LUT needs at least {MIN_LEVELS} heights for quadratic refinement; got {n}"
            )

        # One profile (row) per height, one sample (column) per radius
        if self.profiles.shape != (n, self.radii_px.size):
            raise ValueError(
                f"profiles have shape {self.profiles.shape}; expected ({n}, {self.radii_px.size})"
            )

        # No NaN or inf anywhere
        if not (np.all(np.isfinite(self.z_um)) and np.all(np.isfinite(self.profiles))):
            raise ValueError("LUT heights and profiles must be finite")

        # Heights ascending (equal neighbours are allowed)
        if np.any(np.diff(self.z_um) < 0):
            raise ValueError("LUT heights must be sorted in ascending order")

        # Plateau records are optional, but if present there is one per entry
        if self.plateaus and len(self.plateaus) != n:
            raise ValueError("one plateau record is required per LUT entry")

    @property
    def n_levels(self) -> int:
        """Return the number of calibration heights (LUT entries)."""
        return int(self.z_um.size)

    def check_frame_shape(self, shape: tuple[int, ...]) -> None:
        """
        Check that a frame has the ROI shape of the LUT.

        Parameters
        ----------
        shape : tuple of int
            Frame shape (H, W) in pixels.

        Raises
        ------
        ValueError
            If `shape` differs from `roi_shape`.
        """
        if tuple(int(v) for v in shape) != self.roi_shape:
            raise ValueError(
                f"frame shape {tuple(shape)} does not match the calibration ROI "
                f"{self.roi_shape}; the LUT must be built from the same bead ROI size"
            )

    def summary(self) -> dict[str, Any]:
        """
        Return the key properties of the LUT for logging and run records.

        Returns
        -------
        info : dict
            Number of heights, height range (micrometres), median spacing
            (nanometres), plateau step, minimum plateau length, radial and
            angular sampling, ROI shape, and the frame counts summed over the
            plateau records (None for a LUT without records).
        """
        # Spacing of consecutive heights, in nanometres
        steps = np.diff(self.z_um) * 1000.0

        info = {
            "n_levels": self.n_levels,
            "z_min_um": float(self.z_um[0]),
            "z_max_um": float(self.z_um[-1]),
            "median_spacing_nm": float(np.median(steps)) if steps.size else None,
            "step_nm": self.step_nm,
            "min_plateau_frames": self.min_plateau_frames,
            "n_radii": int(self.radii_px.size),
            "r_max_px": float(self.radii_px[-1]),
            "n_angles": self.n_angles,
            "roi_shape": list(self.roi_shape),
        }

        # Frames used, excluded (bead not localised) and sampled beyond the ROI
        if self.plateaus:
            info["frames_used"] = int(sum(p.n_used for p in self.plateaus))
            info["frames_lateral_failed"] = int(sum(p.n_lateral_failed for p in self.plateaus))
            info["frames_outside_roi"] = int(sum(p.n_outside_roi for p in self.plateaus))
        else:
            info["frames_used"] = None
            info["frames_lateral_failed"] = None
            info["frames_outside_roi"] = None

        return info

    def save(self, path: str | os.PathLike, *, overwrite: bool = False) -> None:
        """
        Write the LUT to a NumPy .npz file (no pickled objects).

        The file is written to a temporary name and renamed into place.

        Parameters
        ----------
        path : str or os.PathLike
            Output file, used as given (no suffix is added).
        overwrite : bool, default False
            Replace an existing file only when True.

        Raises
        ------
        FileExistsError
            If the output exists and overwrite is False.
        """
        out = check_output_path(path, overwrite=overwrite)
        _write_npz(self, out)

    @classmethod
    def load(cls, path: str | os.PathLike) -> "LookupTable":
        """
        Read a LUT written by `save`.

        Parameters
        ----------
        path : str or os.PathLike
            LUT file (.npz).

        Returns
        -------
        lut : LookupTable
            The stored table.

        Raises
        ------
        FileNotFoundError
            If the file does not exist.
        PermissionError
            If the file cannot be opened for reading.
        ValueError
            If the file is not a complete, readable LUT file of a supported
            format version (for example a truncated copy or another kind of
            .npz or .npy file).
        """
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"LUT file not found: {p}")

        # Any failure to read or check the contents means this is not a LUT
        # file; a permission problem is passed on as it is
        try:
            return _read_npz(cls, p)
        except PermissionError:
            raise
        except (
            KeyError,
            ValueError,
            TypeError,
            AttributeError,
            OSError,
            EOFError,
            zipfile.BadZipFile,
        ) as exc:
            raise ValueError(
                f"{p.name} is not a LUT file written by this package ({type(exc).__name__}: {exc})"
            ) from exc


# -----------------------------------------------------------------------------
# Plateau grouping
# -----------------------------------------------------------------------------


def group_plateaus_by_step(z_um: np.ndarray, step_nm: float) -> list[tuple[int, int]]:
    """
    Group consecutive table rows into plateaus of equal rounded height.

    Each row gets the step index round(z / step); consecutive rows that share a
    step index form one plateau, as in the reference implementation.

    Parameters
    ----------
    z_um : (n,) array-like
        Heights in micrometres, in frame order.
    step_nm : float
        Nominal plateau spacing in nanometres.

    Returns
    -------
    plateaus : list of (int, int)
        Inclusive row ranges (start, end) of the plateaus, in row order; empty
        if `z_um` is empty or not 1D.

    Raises
    ------
    ValueError
        If `step_nm` is not a positive finite number.
    """
    # The step must be positive and finite (math.isfinite raises TypeError for a
    # non-number)
    if not (math.isfinite(step_nm) and step_nm > 0):
        raise ValueError(f"the LUT step must be a positive number of nanometres; got {step_nm!r}")

    # Heights as a 1D float64 array (nothing to group otherwise)
    z = np.asarray(z_um, dtype=np.float64)
    if z.ndim != 1 or z.size == 0:
        return []

    # Step in micrometres, the unit of the heights
    step_um = float(step_nm) / 1000.0

    lvl = np.round(z / step_um).astype(np.int64)  # step index per frame

    # plateau split: lvl[i] != lvl[i - 1] (+1 because diff[i] compares rows i and i + 1)
    change = np.flatnonzero(np.diff(lvl) != 0) + 1
    starts = np.r_[0, change, z.size]  # first row of each plateau, then the row count

    # Inclusive (start, end) of each plateau (-1 because the next start is exclusive)
    plateaus = [(int(s), int(e - 1)) for s, e in zip(starts[:-1], starts[1:], strict=True)]  # noqa: RUF007

    return plateaus


# -----------------------------------------------------------------------------
# LUT construction
# -----------------------------------------------------------------------------


def _warn_about_plateaus(step_nm, z_levels, plateaus):
    """
    Warn about calibration structures that deserve inspection.

    Called by `lut_from_frames` with the sorted entry heights `z_levels`
    (micrometres) and their `Plateau` records; stacklevel=3 points the warnings
    at the caller of `lut_from_frames`.
    """
    # Step in micrometres, the unit of the heights
    step_um = float(step_nm) / 1000.0

    # A step index shared by several entries: the height was visited by more than
    # one run of frames (for example on an up-and-down scan)
    levels = [int(np.round(z_mean / step_um)) for z_mean in z_levels]
    repeated = sorted({lv for lv in levels if levels.count(lv) > 1})
    if repeated:
        shown = ", ".join(f"{lv * step_um:.4f}" for lv in repeated[:5])  # at most 5 heights
        warnings.warn(
            f"{len(repeated)} plateau height(s) occur in more than one run of frames "
            f"(e.g. {shown} um); each run is kept as a separate LUT entry. Check the scan "
            "and the LUT step.",
            TrackingWarning,
            stacklevel=3,
        )

    # Frames left out of the averages because the bead was not localised
    failed = sum(p.n_lateral_failed for p in plateaus)
    if failed:
        warnings.warn(
            f"{failed} calibration frame(s) excluded because the bead could not be localised",
            TrackingWarning,
            stacklevel=3,
        )

    # Frames whose sampling circles used mirrored edge pixels
    outside = sum(p.n_outside_roi for p in plateaus)
    if outside:
        warnings.warn(
            f"{outside} calibration frame(s) had sampling circles extending beyond the ROI "
            "(mirrored edge pixels were used); consider a larger margin or a centred ROI",
            TrackingWarning,
            stacklevel=3,
        )

    # Entries averaged from one frame only
    singles = sum(1 for p in plateaus if p.n_used == 1)
    if singles:
        warnings.warn(
            f"{singles} LUT entr(y/ies) rest on a single frame", TrackingWarning, stacklevel=3
        )


def lut_from_frames(
    frames: Iterable[tuple[int, np.ndarray]],
    frame_index: np.ndarray,
    z_um: np.ndarray,
    step_nm: float,
    settings: ProfileSettings | None = None,
    *,
    min_plateau_frames: int = 1,
    source: dict[str, Any] | None = None,
) -> LookupTable:
    """
    Build a LUT from calibration frames and their heights.

    Algorithm
    ---------
    As in the reference implementation:
    1) The table rows, in frame order, are grouped into plateaus: consecutive
       rows whose height rounds to the same multiple of the nominal step,
       round(z / step), form one plateau (`group_plateaus_by_step`).
    2) For every frame of a plateau the bead is localised (`track_bead_1dcc`)
       and the radial profile about that centre is computed.
    3) The LUT entry of a plateau is the mean of its frames' radial profiles;
       its height is the mean table height of those frames. Entries are sorted
       by height.

    Parameters
    ----------
    frames : iterable of (int, (H, W) array-like)
        (zero-based frame index, image) pairs in increasing frame order, for
        example `enumerate(iter_video_frames(path))`. Frames not listed in
        `frame_index` are skipped.
    frame_index : (n,) array-like of int
        Strictly increasing zero-based frame indices of the calibration table.
    z_um : (n,) array-like of float
        Piezo height of each listed frame, in micrometres.
    step_nm : float
        Nominal plateau step in nanometres (used for grouping only).
    settings : ProfileSettings, optional
        Radial sampling settings (default `ProfileSettings()`).
    min_plateau_frames : int, default 1
        Plateaus with fewer table rows are dropped (1 keeps all plateaus).
    source : dict, optional
        Provenance stored with the LUT.

    Returns
    -------
    lut : LookupTable
        One entry per usable plateau, sorted by height.

    Raises
    ------
    ValueError
        If the table and frames are inconsistent, fewer than three usable
        plateaus remain, or the ROI is unsuitable.

    Notes
    -----
    Frames whose bead cannot be localised are excluded from the average (and
    counted); frames whose sampling circles extend beyond the ROI are kept, as
    in the reference implementation, and counted. Plateaus shorter than
    `min_plateau_frames` table rows can be dropped, for example single frames
    recorded while the piezo moves between levels; the default of 1 keeps every
    plateau, as the reference implementation did. Each of these cases is
    reported with a `TrackingWarning`, as are heights that occur in more than
    one run of frames and entries that rest on a single frame.

    The dissertation (section 4.2.2.2) describes averaging the images of a
    plateau pixel by pixel before taking one profile; the code that produced
    the reported results averaged per-frame profiles, which is what is
    implemented here.
    """
    # --- 1) Check inputs ---
    # Default sampling settings
    settings = settings or ProfileSettings()

    # min_plateau_frames must be a positive integer (True is refused, although it equals 1)
    if (
        isinstance(min_plateau_frames, bool)
        or int(min_plateau_frames) != min_plateau_frames
        or min_plateau_frames < 1
    ):
        raise ValueError(
            f"min_plateau_frames must be a positive integer; got {min_plateau_frames!r}"
        )

    # The table: one frame index and one height per row
    idx = np.asarray(frame_index, dtype=np.int64)
    z = np.asarray(z_um, dtype=np.float64)
    if idx.ndim != 1 or idx.shape != z.shape or idx.size == 0:
        raise ValueError("frame_index and z_um must be non-empty 1D arrays of equal length")
    if np.any(np.diff(idx) <= 0):
        raise ValueError("frame_index must be strictly increasing")

    # --- 2) Group the table rows into plateaus ---
    plateau_ranges = group_plateaus_by_step(z, step_nm)

    # --- 3) Profile the listed frames ---
    # Table row of each listed frame, and the last frame that is needed
    row_of_frame = {int(f): i for i, f in enumerate(idx)}
    last_needed = int(idx[-1])

    # ROI shape, radial grid and profiles are set up at the first listed frame
    radii = None
    roi_shape = None
    profiles = None

    # Per table row: bead localised, all samples inside the ROI, frame read
    lateral_ok = np.zeros(idx.size, dtype=bool)
    inside = np.zeros(idx.size, dtype=bool)
    seen = np.zeros(idx.size, dtype=bool)

    # Frames the video yielded (reported if listed frames are missing)
    n_frames_read = 0

    for frame_no, image in frames:
        # Frames yielded so far (+1 because frame numbers are zero-based)
        n_frames_read = max(n_frames_read, int(frame_no) + 1)

        # Skip frames that are not in the table; stop once past the last one
        row = row_of_frame.get(int(frame_no))
        if row is None:
            if frame_no > last_needed:
                break
            continue

        # Intensities in float64
        img = np.asarray(image, dtype=np.float64)

        if radii is None:
            # The first listed frame fixes the ROI shape and the radial grid
            if img.ndim != 2:
                raise ValueError(f"calibration frames must be 2D; got shape {img.shape}")
            roi_shape = (int(img.shape[0]), int(img.shape[1]))
            radii = settings.radii(roi_shape)
            check_circle_geometry(radii, settings.n_angles)

            # One profile per table row, NaN until it is computed
            profiles = np.full((idx.size, radii.size), np.nan)  # (n, n_r)
        elif img.shape != roi_shape:
            # Every later frame must have the same shape
            raise ValueError(
                f"calibration frame {frame_no} has shape {img.shape}; expected {roi_shape}"
            )
        seen[row] = True

        # Lateral position (CoM + 1DCC); a frame without one gets no profile
        x, y = track_bead_1dcc(img)
        if np.isfinite(x) and np.isfinite(y):
            lateral_ok[row] = True

            # Radial profile about (x, y), and whether all samples lie inside the ROI
            map_x, map_y = make_circle_maps(x, y, radii, settings.n_angles)
            I_r, inside_roi = radial_profile_bilinear(img, map_x, map_y)
            profiles[row] = I_r
            inside[row] = inside_roi

        # Nothing more to read after the last listed frame
        if frame_no >= last_needed:
            break

    # Every listed frame must have been read
    if radii is None:
        raise ValueError("no calibration frames were read")
    if not np.all(seen):
        missing = idx[~seen]
        raise ValueError(
            f"the calibration table lists {missing.size} frame(s) that are not in the video "
            f"(first missing zero-based frame {int(missing[0])}; the video yielded "
            f"{n_frames_read} frame(s)). Check the table, its frame numbering and the video."
        )

    # --- 4) Average the profiles of each plateau ---
    # LUT entries in scan order (profile, height and record), and short plateaus dropped
    profs_out = []
    z_out = []
    plateau_info = []
    n_short = 0

    for start, end in plateau_ranges:
        rows = np.arange(start, end + 1)  # +1 because the plateau end is inclusive

        # Drop a plateau with too few table rows (one warning for all, below)
        if rows.size < min_plateau_frames:
            n_short += 1
            continue

        # Average only the frames in which the bead was localised
        used = rows[lateral_ok[rows]]
        n_failed = int(rows.size - used.size)
        if used.size == 0:
            warnings.warn(
                f"plateau at {z[start]:.4f} um (frames {int(idx[start])}-{int(idx[end])}) "
                "dropped: the bead could not be localised in any of its frames",
                TrackingWarning,
                stacklevel=2,
            )
            continue

        # LUT entry: mean height and mean profile of the used frames
        zz = z[used]
        z_out.append(float(zz.mean()))
        profs_out.append(profiles[used].mean(axis=0))

        # Its record: frames spanned, frame counts and spread of the heights
        plateau_info.append(
            Plateau(
                first_frame=int(idx[start]),
                last_frame=int(idx[end]),
                n_frames=int(rows.size),
                n_used=int(used.size),
                n_lateral_failed=n_failed,
                n_outside_roi=int(np.count_nonzero(~inside[used])),
                z_mean_um=float(zz.mean()),
                z_std_um=float(zz.std()),  # population standard deviation
                z_range_um=float(zz.max() - zz.min()),
            )
        )

    # One warning for all the short plateaus that were dropped
    if n_short:
        warnings.warn(
            f"{n_short} plateau(s) with fewer than {min_plateau_frames} frame(s) dropped",
            TrackingWarning,
            stacklevel=2,
        )

    # Quadratic refinement needs at least MIN_LEVELS entries
    if len(z_out) < MIN_LEVELS:
        raise ValueError(
            f"only {len(z_out)} usable calibration plateau(s); at least {MIN_LEVELS} are "
            "required. Check the LUT step (nm) against the table heights."
        )

    # --- 5) Sort and warn ---
    # Sort the entries by height (stable: equal heights keep their scan order)
    order = np.argsort(z_out, kind="stable")
    z_out = [z_out[i] for i in order]
    profs_out = [profs_out[i] for i in order]
    plateau_info = [plateau_info[i] for i in order]

    # Repeated heights, excluded frames, samples beyond the ROI, single-frame entries
    _warn_about_plateaus(step_nm, z_out, plateau_info)

    return LookupTable(
        z_um=np.array(z_out),
        profiles=np.vstack(profs_out),  # (n_levels, n_r)
        radii_px=radii,
        n_angles=settings.n_angles,
        roi_shape=roi_shape,
        settings=settings,
        step_nm=float(step_nm),
        min_plateau_frames=int(min_plateau_frames),
        plateaus=tuple(plateau_info),
        source=dict(source or {}),
    )


def build_lut(
    lut_video: str | os.PathLike,
    table: str | os.PathLike,
    step_nm: float,
    settings: ProfileSettings | None = None,
    *,
    frame_column: str = DEFAULT_FRAME_COLUMN,
    z_column: str = DEFAULT_Z_COLUMN,
    sheet: int | str = 0,
    one_indexed: bool = True,
    min_plateau_frames: int = 1,
) -> LookupTable:
    """
    Build a LUT from a calibration video and its frame-to-height table.

    The calibration video shows the same bead ROI as the tracked video while the
    piezo (objective) height is held on a series of plateaus; the table gives the
    piezo height of every frame. The frames are passed to `lut_from_frames`.

    Parameters
    ----------
    lut_video : str or os.PathLike
        Calibration (piezo scan) video of the bead ROI.
    table : str or os.PathLike
        Calibration table (.xlsx or .csv), see `read_calibration_table`.
    step_nm : float
        Nominal plateau step in nanometres (data-specific; e.g. 10 for the
        project's fixed-bead LUT, 50 for its tethered-bead LUTs).
    settings : ProfileSettings, optional
        Radial sampling settings (default `ProfileSettings()`).
    frame_column, z_column, sheet, one_indexed
        Table options, see `read_calibration_table`.
    min_plateau_frames : int, default 1
        Drop plateaus with fewer table rows (1 keeps all, as the reference
        implementation did).

    Returns
    -------
    lut : LookupTable
        The LUT, with the input file records and the table options in its
        `source`.

    Raises
    ------
    FileNotFoundError
        If the video or the table does not exist.
    ValueError
        If the table or the video cannot be read, or the LUT cannot be built
        (see `lut_from_frames`).
    """
    # --- 1) Frame-to-height table (zero-based frames, heights in micrometres) ---
    frame_index, z_um = read_calibration_table(
        table, frame_column=frame_column, z_column=z_column, sheet=sheet, one_indexed=one_indexed
    )

    # --- 2) Provenance: name, size and SHA-256 of each input, and the table options ---
    source = {
        "lut_video": file_record(lut_video),
        "table": file_record(table),
        "table_options": {
            "frame_column": frame_column,
            "z_column": z_column,
            "sheet": sheet,
            "one_indexed": one_indexed,
        },
    }

    # --- 3) Profiles and plateau averages ---
    # Decode the video only up to the last listed frame (+1 because stop is a count)
    frames = enumerate(iter_video_frames(lut_video, stop=int(frame_index[-1]) + 1))
    return lut_from_frames(
        frames,
        frame_index,
        z_um,
        step_nm,
        settings,
        min_plateau_frames=min_plateau_frames,
        source=source,
    )


# -----------------------------------------------------------------------------
# LUT files (.npz)
# -----------------------------------------------------------------------------


def _write_npz(lut, path):
    """Write `lut` to the .npz file `path` (see `LookupTable.save`)."""
    out = Path(path)

    # Scalars, settings and provenance, stored as one JSON string
    meta = {
        "format": "magnetic-tweezer-tracking LUT",
        "format_version": LUT_FORMAT_VERSION,
        "n_angles": lut.n_angles,
        "roi_shape": list(lut.roi_shape),
        "settings": asdict(lut.settings),
        "step_nm": lut.step_nm,
        "min_plateau_frames": lut.min_plateau_frames,
        "plateau_fields": list(Plateau.__dataclass_fields__),
        "source": lut.source,
    }

    # Plateau records as a float64 table: one row per entry, one column per field
    fields = list(Plateau.__dataclass_fields__)
    plateau_table = np.array(
        [[getattr(p, f) for f in fields] for p in lut.plateaus], dtype=np.float64
    ).reshape(len(lut.plateaus), len(fields))  # (n_levels, n_fields), or (0, n_fields)

    # Write to a temporary name in the same folder, then rename into place
    tmp = out.with_name(f".{out.name}.tmp-{os.getpid()}")
    try:
        with open(tmp, "wb") as fh:
            np.savez(
                fh,
                z_um=lut.z_um,
                profiles=lut.profiles,
                radii_px=lut.radii_px,
                plateaus=plateau_table,
                metadata=np.array(json.dumps(meta)),
            )
        os.replace(tmp, out)
    finally:
        # Never leave the temporary file behind
        if tmp.exists():
            tmp.unlink()


def _read_npz(cls, p):
    """Read the LUT file `p` as a `cls` instance (see `LookupTable.load`)."""
    # No pickled objects: a plain .npy file loads as an array, which then fails the
    # with statement (TypeError)
    with np.load(p, allow_pickle=False) as data:
        meta = json.loads(str(data["metadata"]))
        arrays = {k: np.array(data[k]) for k in ("z_um", "profiles", "radii_px", "plateaus")}

    # Only the current file layout is supported
    if meta.get("format_version") != LUT_FORMAT_VERSION:
        raise ValueError(f"unsupported LUT format version {meta.get('format_version')!r}")

    # Rebuild the plateau records: heights (z_*) as float, frames and counts as int
    fields = meta["plateau_fields"]
    plateaus = []
    for row in arrays["plateaus"]:
        values = dict(zip(fields, row.tolist(), strict=True))
        plateaus.append(
            Plateau(**{k: (float(v) if k.startswith("z_") else int(v)) for k, v in values.items()})
        )

    return cls(
        z_um=arrays["z_um"],
        profiles=arrays["profiles"],
        radii_px=arrays["radii_px"],
        n_angles=meta["n_angles"],
        roi_shape=tuple(meta["roi_shape"]),
        settings=ProfileSettings(**meta["settings"]),
        step_nm=meta.get("step_nm"),
        min_plateau_frames=int(meta.get("min_plateau_frames", 1)),
        plateaus=tuple(plateaus),
        source=meta.get("source", {}),
    )
