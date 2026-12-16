"""
Command-line interface: `magnetic-tweezer-track` and `python -m magnetic_tweezer_tracking`.

New in the maintained package: the author's research code had no command line.
It replaces the entry point in legacy_code/solution/tracking_ref/cli.py and keeps
the names of the options the two share; the `calibrate` step, LUT files, JSON
run records and the overwrite protection are new.
"""

import argparse
import sys
import time
import warnings
from collections.abc import Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

from . import __version__
from .calibration import LookupTable, build_lut
from .io import (
    DEFAULT_FRAME_COLUMN,
    DEFAULT_Z_COLUMN,
    check_output_path,
    file_record,
    software_versions,
    write_json,
)
from .matching import MATCH_MODES
from .profiles import FEATURES, OFFSET_MODES, ProfileSettings
from .tracking import MatchSettings, track_video

__all__ = ["build_parser", "main"]

# -----------------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------------

# Program name, in the usage lines and the error messages
PROG = "magnetic-tweezer-track"

# Default settings, read from the settings classes so that the command line and
# the Python API share one set of defaults
_PROFILE = ProfileSettings()
_MATCH = MatchSettings()

# Options (argparse dest names) that build the LUT on the fly, instead of --lut
_LUT_BUILD_OPTIONS = ("lut_video", "lut_table", "lut_step_nm")

# Options that shape a LUT built on the fly; a saved LUT already fixes them
_LUT_SHAPING_OPTIONS = (
    "frame_col",
    "z_col",
    "sheet_name",
    "zero_indexed_frames",
    "min_plateau_frames",
    "dr",
    "n_angles",
    "margin",
    "r_max",
)


# -----------------------------------------------------------------------------
# Argument parsing
# -----------------------------------------------------------------------------


class _UsageError(Exception):
    """Signal an invalid combination of command-line options (exit status 2)."""


def _positive_float(text):
    """Return `text` as a positive finite float (argparse type)."""
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {text!r}") from None

    # Refuse zero, negative values, inf and nan (nan fails every comparison)
    if not value > 0 or value == float("inf"):
        raise argparse.ArgumentTypeError(f"must be a positive finite number: {text!r}")

    return value


def _non_negative_float(text):
    """Return `text` as a non-negative finite float (argparse type)."""
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {text!r}") from None

    # Refuse negative values, inf and nan; zero is allowed
    if not value >= 0 or value == float("inf"):
        raise argparse.ArgumentTypeError(f"must be a non-negative finite number: {text!r}")

    return value


def _positive_int(text):
    """Return `text` as a positive integer (argparse type)."""
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not an integer: {text!r}") from None

    # Refuse zero and negative values (these options are counts)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be a positive integer: {text!r}")

    return value


def _add_lut_build_arguments(parser, *, required):
    """
    Add the calibration (LUT) input and radial profile options to `parser`.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        Parser of the `calibrate` or the `track` subcommand.
    required : bool
        True if the calibration video, table and step must be given
        (`calibrate`), False if they are an alternative to `--lut` (`track`).

    Notes
    -----
    All these options are `None` when not given, so that `_validate` can tell
    which of them were given together with `--lut`. The defaults shown in the
    help are filled in later, by `_table_options` and `_profile_settings`.
    """
    # ----- Calibration video, table and piezo step -----
    group = parser.add_argument_group(
        "calibration (LUT) input"
        + ("" if required else " - give these instead of --lut to build the LUT now")
    )
    group.add_argument(
        "--lut-video",
        required=required,
        metavar="PATH",
        help="calibration (piezo scan) video of the same bead ROI",
    )
    group.add_argument(
        "--lut-table",
        required=required,
        metavar="PATH",
        help="table (.xlsx or .csv) giving the piezo height of each calibration frame",
    )
    # --piezo-step-nm: alias kept from the reference command line
    group.add_argument(
        "--lut-step-nm",
        "--piezo-step-nm",
        dest="lut_step_nm",
        type=_positive_float,
        required=required,
        metavar="NM",
        help="nominal piezo step between calibration plateaus in nm (used to "
        "group frames into plateaus; data-specific, no default)",
    )

    # Table layout and plateau filtering
    group.add_argument(
        "--frame-col",
        metavar="NAME",
        help=f"frame-number column of the table (default: {DEFAULT_FRAME_COLUMN!r})",
    )
    group.add_argument(
        "--z-col",
        metavar="NAME",
        help=f"piezo height column in micrometres (default: {DEFAULT_Z_COLUMN!r})",
    )
    group.add_argument(
        "--sheet-name",
        metavar="NAME_OR_INDEX",
        help="worksheet name or zero-based index for Excel tables (default: 0)",
    )
    # default=None rather than False, so that the flag given with --lut is detected
    group.add_argument(
        "--zero-indexed-frames",
        action="store_true",
        default=None,
        help="the table numbers frames from 0 (default: from 1)",
    )
    group.add_argument(
        "--min-plateau-frames",
        type=_positive_int,
        metavar="N",
        help="drop calibration plateaus with fewer frames, e.g. single frames "
        "recorded while the piezo moves (default: 1, keep all)",
    )

    # ----- Radial profile sampling (defaults from ProfileSettings) -----
    prof = parser.add_argument_group("radial profile sampling (fixed when the LUT is built)")
    prof.add_argument(
        "--dr",
        type=_positive_float,
        metavar="PX",
        help=f"radial step in pixels (default: {_PROFILE.dr_px})",
    )
    prof.add_argument(
        "--n-angles",
        type=_positive_int,
        metavar="N",
        help=f"angles per circle (default: {_PROFILE.n_angles})",
    )
    prof.add_argument(
        "--margin",
        type=_non_negative_float,
        metavar="PX",
        help="clearance between the outer circle and the ROI edge for a centred "
        f"bead, in pixels (default: {_PROFILE.margin_px})",
    )
    prof.add_argument(
        "--r-max",
        type=_positive_float,
        metavar="PX",
        help="outer radius in pixels, to truncate the profile (default: the "
        "largest radius allowed by the ROI and margin)",
    )


def _add_output_arguments(parser, what):
    """Add the `--output` and `--overwrite` options to `parser`; `what` describes the output."""
    group = parser.add_argument_group("output")

    # --out-csv: alias kept from the reference command line
    group.add_argument(
        "--output",
        "--out-csv",
        dest="output",
        required=True,
        metavar="PATH",
        help=f"{what}; a JSON run record is written next to it",
    )
    group.add_argument(
        "--overwrite", action="store_true", help="replace existing output files (default: refuse)"
    )


def build_parser() -> argparse.ArgumentParser:
    """
    Build the argument parser of the `magnetic-tweezer-track` command.

    Subcommands
    -----------
    calibrate
        Build a LUT from a calibration video and table and save it (.npz).
    track
        Track a bead video against a saved LUT (`--lut`) or a LUT built on the
        fly from `--lut-video`, `--lut-table` and `--lut-step-nm`.

    Returns
    -------
    parser : argparse.ArgumentParser
        Parser of the command; the chosen subcommand is stored as `command`.
    """
    # Top-level parser: description, version and the two subcommands
    parser = argparse.ArgumentParser(
        prog=PROG,
        description="LUT-based 3D tracking of magnetic-tweezers beads in brightfield ROI videos.",
        epilog="Run '%(prog)s track -h' or '%(prog)s calibrate -h' for the options of each step.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="{track,calibrate}", required=True)

    # ----- track: bead video, then a saved LUT or the inputs to build one -----
    track = sub.add_parser(
        "track",
        help="track a bead video (x, y in ROI pixels; z in micrometres)",
        description="Track a bead ROI video: lateral centre by centre of mass + 1D "
        "cross-correlation, height by matching radial profiles to a LUT.",
    )
    track.add_argument(
        "--track-video", required=True, metavar="PATH", help="ROI video of the bead to track"
    )
    track.add_argument(
        "--lut",
        metavar="PATH",
        help="LUT file (.npz) written by 'calibrate'; alternatively give "
        "--lut-video, --lut-table and --lut-step-nm",
    )
    track.add_argument(
        "--save-lut",
        metavar="PATH",
        help="also save the LUT built from --lut-video/--lut-table (.npz)",
    )
    _add_lut_build_arguments(track, required=False)

    # ----- track: matching (defaults from MatchSettings) -----
    match = track.add_argument_group("matching")
    match.add_argument(
        "--match-mode",
        choices=MATCH_MODES,
        default=_MATCH.mode,
        help="profile similarity measure (default: %(default)s)",
    )
    match.add_argument(
        "--feature",
        choices=FEATURES,
        default=_MATCH.feature,
        help="profile representation: raw intensity or its first/second radial "
        "difference (default: %(default)s)",
    )
    match.add_argument(
        "--offset-mode",
        choices=OFFSET_MODES,
        default=_MATCH.offset,
        help="constant subtracted from every profile before matching "
        "(default: %(default)s; no effect on ncc)",
    )
    match.add_argument(
        "--window",
        type=_positive_int,
        default=_MATCH.window,
        metavar="N",
        help="LUT points in the quadratic refinement, odd >= 3 (default: %(default)s)",
    )

    # ----- track: trace CSV and its optional extra columns -----
    _add_output_arguments(track, "trace CSV to write (frame,x_px,y_px,z_um)")
    extra = track.add_argument_group("optional extra columns")
    extra.add_argument(
        "--fps", type=_positive_float, metavar="HZ", help="frame rate; adds time_s = frame / fps"
    )
    extra.add_argument(
        "--pixel-size-nm",
        type=_positive_float,
        metavar="NM",
        help="object-plane pixel size; adds x_nm and y_nm",
    )
    extra.add_argument(
        "--extended", action="store_true", help="add z_discrete_um, lut_index and diagnostic flags"
    )

    # ----- calibrate: calibration inputs and the LUT file -----
    calibrate = sub.add_parser(
        "calibrate",
        help="build and save a LUT from a calibration video",
        description="Build a radial-profile look-up table from a piezo calibration scan.",
    )
    _add_lut_build_arguments(calibrate, required=True)
    _add_output_arguments(calibrate, "LUT file to write (.npz)")

    return parser


def _validate(args):
    """
    Check the option combinations that argparse cannot check by itself.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed options.

    Raises
    ------
    _UsageError
        If `track` is given calibration or profile options (or `--save-lut`)
        together with `--lut`, or neither `--lut` nor all three LUT build
        options; if `MatchSettings` refuses the matching settings; or if two of
        the files to be written are the same.
    """
    if args.command == "track":
        if args.lut is not None:
            # A saved LUT already fixes the calibration and profile settings
            clash = [
                name
                for name in _LUT_BUILD_OPTIONS + _LUT_SHAPING_OPTIONS
                if getattr(args, name) is not None
            ]
            if clash or args.save_lut:
                # Name the options as typed, e.g. lut_step_nm -> --lut-step-nm
                names = clash + (["save_lut"] if args.save_lut else [])
                opts = ", ".join("--" + n.replace("_", "-") for n in names)
                raise _UsageError(
                    f"{opts} cannot be combined with --lut: a saved LUT already "
                    "fixes the calibration and profile settings"
                )
        else:
            # Building the LUT now needs the video, the table and the step
            missing = [name for name in _LUT_BUILD_OPTIONS if getattr(args, name) is None]
            if missing:
                opts = ", ".join("--" + n.replace("_", "-") for n in missing)
                raise _UsageError(
                    "give either --lut or all of --lut-video, --lut-table and --lut-step-nm "
                    f"(missing: {opts})"
                )

        # Matching settings refused by MatchSettings (an even or too small window,
        # chi-squared with a derivative feature or an offset) are usage errors too
        try:
            MatchSettings(
                mode=args.match_mode,
                feature=args.feature,
                offset=args.offset_mode,
                window=args.window,
            )
        except ValueError as exc:
            raise _UsageError(str(exc)) from None

    # Each output and each JSON record must be a different file
    written = _written_files(args)
    if len({w.resolve() for w in written}) != len(written):
        raise _UsageError(
            "the output files must all be different: " + ", ".join(str(w) for w in written)
        )


def _profile_settings(args):
    """Return the `ProfileSettings` given by `args` (defaults for the options not given)."""
    # r_max_px None: the largest radius allowed by the ROI and margin
    return ProfileSettings(
        dr_px=args.dr if args.dr is not None else _PROFILE.dr_px,
        n_angles=args.n_angles if args.n_angles is not None else _PROFILE.n_angles,
        margin_px=args.margin if args.margin is not None else _PROFILE.margin_px,
        r_max_px=args.r_max,
    )


def _table_options(args):
    """Return the calibration-table keyword arguments of `build_lut` given by `args`."""
    # Worksheet: a whole number is a zero-based index, anything else a name
    sheet = 0
    if args.sheet_name is not None:
        sheet = int(args.sheet_name) if args.sheet_name.lstrip("-").isdigit() else args.sheet_name

    # Options not given take the defaults of build_lut
    return {
        "frame_column": args.frame_col or DEFAULT_FRAME_COLUMN,
        "z_column": args.z_col or DEFAULT_Z_COLUMN,
        "sheet": sheet,
        "one_indexed": not args.zero_indexed_frames,
        "min_plateau_frames": args.min_plateau_frames or 1,
    }


# -----------------------------------------------------------------------------
# Outputs and run records
# -----------------------------------------------------------------------------


def _sidecar(path):
    """Return the path of the JSON run record written next to `path`."""
    return path.with_name(path.name + ".json")


def _outputs(args):
    """Return the output files requested in `args`: `--output`, then `--save-lut` if given."""
    outputs = [Path(args.output)]
    if args.command == "track" and args.save_lut:
        outputs.append(Path(args.save_lut))
    return outputs


def _written_files(args):
    """Return every file a successful run with `args` writes: each output, then its record."""
    return [f for out in _outputs(args) for f in (out, _sidecar(out))]


def _inputs(args):
    """Return the input files named in `args`, which are never overwritten."""
    # calibrate has neither --track-video nor --lut
    return [
        p
        for p in (
            getattr(args, "track_video", None),
            args.lut_video,
            args.lut_table,
            getattr(args, "lut", None),
        )
        if p
    ]


def _check_outputs(args):
    """Check every file that `args` asks to write before the run starts; return the outputs."""
    # Refuse a folder, a missing folder, an input, or an existing file without --overwrite
    for path in _written_files(args):
        check_output_path(path, inputs=_inputs(args), overwrite=args.overwrite)
    return _outputs(args)


def _record(args, settings):
    """Return the fields common to every run record, for `args` and the profile `settings`."""
    # "created" is the UTC time to the second, e.g. 2026-12-15T11:44:02+00:00
    return {
        "tool": "magnetic-tweezer-tracking",
        "version": __version__,
        "command": args.command,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "profile_settings": asdict(settings) if settings else None,
        "software": software_versions(),
    }


def _lut_record(args, lut, out, build_s):
    """
    Return the run record stored next to a LUT file (by `calibrate` and `track --save-lut`).

    Parameters
    ----------
    args : argparse.Namespace
        Parsed options.
    lut : LookupTable
        LUT that is saved.
    out : Path
        LUT file (only its name is recorded).
    build_s : float or None
        Time taken to build the LUT, in seconds (`None` if unknown).

    Returns
    -------
    record : dict
        Fields of `_record`, then the LUT inputs, summary and plateau table,
        the output name and the build time.
    """
    record = _record(args, lut.settings)
    record.update(
        {
            "inputs": lut.source,
            "lut": lut.summary(),
            "plateaus": [asdict(p) for p in lut.plateaus],
            "output": out.name,
            "timing_s": {"lut_build": build_s},
        }
    )
    return record


def _describe_lut(lut):
    """Return the one-line summary of `lut` printed by both subcommands."""
    s = lut.summary()
    return (
        f"LUT: {s['n_levels']} heights from {s['z_min_um']:.4f} to {s['z_max_um']:.4f} um "
        f"(median spacing {s['median_spacing_nm']:.2f} nm), {s['n_radii']} radii up to "
        f"{s['r_max_px']:.2f} px, {s['n_angles']} angles"
    )


def _finish_record(record, lines, caught):
    """Add the printed `lines` and the `caught` warnings to `record`, and return it."""
    record["messages"] = list(lines)

    # Each warning text once, in order of first appearance
    record["warnings"] = list(dict.fromkeys(str(w.message) for w in caught))

    return record


def _json_writer(record):
    """Return a function that writes `record` as JSON to the path it is given."""
    return lambda path: write_json(path, record)


def _wrote(out):
    """Return the summary line reporting `out` and its JSON record as written."""
    return f"Wrote {out} and {_sidecar(out).name}"


def _write_outputs(args, steps):
    """
    Write the output files in order, checking first that each one can be written.

    Each file is written atomically (temporary file, then rename). Existing files
    that would be replaced are opened for appending first: this fails, for
    example, for a file that another program holds open on Windows, and the run
    then stops with nothing written. If a write fails anyway, the error lists
    the files that were already written.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed options (for the input files and `--overwrite`).
    steps : sequence of (Path, callable) tuples
        Each file with the function that writes it, in writing order.

    Raises
    ------
    OSError, ValueError
        If `check_output_path` refuses a file (for example one created since
        the run started), if an existing file cannot be replaced (nothing is
        written), or if a write fails (the message lists the files already
        written).
    """
    # Check every file again before writing any: one may have appeared meanwhile
    for path, _ in steps:
        check_output_path(path, inputs=_inputs(args), overwrite=args.overwrite)

        # Opening for appending (nothing is written) fails for a read-only file
        # or one that another program holds open
        if path.exists():
            try:
                with open(path, "ab"):
                    pass
            except OSError as exc:
                raise OSError(
                    f"cannot replace {path} ({exc.strerror or exc}); close any program "
                    "that has it open, or make it writable. Nothing was written."
                ) from exc

    # Write the files in order, keeping a list of those already written
    written = []
    for path, write in steps:
        try:
            write(path)
        except OSError as exc:
            raise OSError(
                f"could not write {path} ({exc}); files already written by this run: "
                + (", ".join(written) or "none")
            ) from exc
        written.append(str(path))


# -----------------------------------------------------------------------------
# Calibrate
# -----------------------------------------------------------------------------


def _run_calibrate(args, caught):
    """
    Build a LUT from a calibration scan and save it with its run record.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed options of `calibrate`.
    caught : list of warnings.WarningMessage
        Warnings recorded by `main` during the run (copied into the record).

    Returns
    -------
    lines : list of str
        Summary printed to stdout.
    """
    # --- 1) Check the output files before any work ---
    (out,) = _check_outputs(args)

    # --- 2) Build the LUT (timed) ---
    settings = _profile_settings(args)
    t0 = time.perf_counter()
    lut = build_lut(
        args.lut_video, args.lut_table, args.lut_step_nm, settings, **_table_options(args)
    )
    build_s = time.perf_counter() - t0

    # --- 3) Complete the run record: summary and warnings ---
    lines = [_describe_lut(lut)]
    record = _finish_record(_lut_record(args, lut, out, build_s), lines, caught)

    # --- 4) Write the LUT file, then its record ---
    write_lut = partial(lut.save, overwrite=args.overwrite)
    _write_outputs(args, [(out, write_lut), (_sidecar(out), _json_writer(record))])

    return [*lines, _wrote(out)]


# -----------------------------------------------------------------------------
# Track
# -----------------------------------------------------------------------------


def _run_track(args, caught):
    """
    Track a bead video against a saved or newly built LUT and write the trace.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed options of `track`.
    caught : list of warnings.WarningMessage
        Warnings recorded by `main` during the run (copied into the records).

    Returns
    -------
    lines : list of str
        Summary printed to stdout.

    Raises
    ------
    RuntimeError
        If no frame could be tracked in z (nothing is written).
    """
    # --- 1) Check the output files before any work ---
    outputs = _check_outputs(args)
    out = outputs[0]

    # --- 2) Load the saved LUT, or build it from the calibration inputs (timed) ---
    build_s = None
    if args.lut is not None:
        lut = LookupTable.load(args.lut)
        lut_info = {"file": file_record(args.lut), "built_from": lut.source}
    else:
        t0 = time.perf_counter()
        lut = build_lut(
            args.lut_video,
            args.lut_table,
            args.lut_step_nm,
            _profile_settings(args),
            **_table_options(args),
        )
        build_s = time.perf_counter() - t0
        lut_info = {"built_from": lut.source, "build_time_s": build_s}

    # Warnings so far concern the calibration inputs (kept for the LUT's record)
    n_lut_warnings = len(caught)

    # --- 3) Track the video with the matching settings ---
    match = MatchSettings(
        mode=args.match_mode, feature=args.feature, offset=args.offset_mode, window=args.window
    )
    result = track_video(args.track_video, lut, match)

    # Without a single height there is nothing worth writing
    if result.n_valid == 0:
        raise RuntimeError(
            f"no frame of {Path(args.track_video).name} could be tracked in z "
            f"(flags: {result.flag_counts()}); nothing was written"
        )

    # --- 4) Summary: the LUT, then the frame counts and the flags that occurred ---
    counts = {k: v for k, v in result.flag_counts().items() if v}
    flags = ", ".join(f"{k} {v}" for k, v in counts.items()) or "none"
    lines = [
        _describe_lut(lut),
        f"Tracked {result.n_frames} frames ({result.n_valid} with z) in "
        f"{result.timing_s['total']:.2f} s; flagged frames: {flags}",
    ]

    # --- 5) Complete every record before the first file is written ---
    # The saved LUT (if requested) is written only now that tracking has succeeded,
    # and its record keeps only the summary line and warnings of the calibration
    steps = []
    if args.save_lut:
        lut_out = outputs[1]
        lut_info["saved_as"] = lut_out.name
        lut_record = _finish_record(
            _lut_record(args, lut, lut_out, build_s), lines[:1], caught[:n_lut_warnings]
        )
        write_lut = partial(lut.save, overwrite=args.overwrite)
        steps += [(lut_out, write_lut), (_sidecar(lut_out), _json_writer(lut_record))]

    # Record of the trace: inputs, LUT, settings, result and CSV columns
    record = _record(args, lut.settings)
    header, _ = result.table(fps=args.fps, pixel_size_nm=args.pixel_size_nm, extended=args.extended)
    record.update(
        {
            "inputs": {"track_video": file_record(args.track_video), "lut": lut_info},
            "lut": lut.summary(),
            "plateaus": [asdict(p) for p in lut.plateaus],
            "match_settings": asdict(match),
            "result": result.summary(),
            "output": {
                "file": out.name,
                "columns": header,
                "fps": args.fps,
                "pixel_size_nm": args.pixel_size_nm,
            },
        }
    )
    _finish_record(record, lines, caught)

    # --- 6) Write the saved LUT and its record, then the trace and its record ---
    def write_csv(path):
        """Write the trace CSV, with the requested extra columns, to `path`."""
        result.to_csv(
            path,
            fps=args.fps,
            pixel_size_nm=args.pixel_size_nm,
            extended=args.extended,
            overwrite=args.overwrite,
        )

    steps += [(out, write_csv), (_sidecar(out), _json_writer(record))]
    _write_outputs(args, steps)

    # Report the files in the order written (saved LUT first)
    return [*lines, *(_wrote(path) for path in reversed(outputs))]


# -----------------------------------------------------------------------------
# Entry point
# -----------------------------------------------------------------------------


def _print_warnings(caught):
    """Print each warning text in `caught` once, in order, to stderr."""
    seen = set()
    for w in caught:
        text = str(w.message)
        if text not in seen:
            seen.add(text)
            print(f"warning: {text}", file=sys.stderr)


def main(argv: Sequence[str] | None = None) -> int:
    """
    Run the `magnetic-tweezer-track` command line and return its exit status.

    Parameters
    ----------
    argv : sequence of str, optional
        Command-line arguments without the program name; `None` reads `sys.argv`.

    Returns
    -------
    status : int
        Exit status: 0 on success, 1 if the run failed, 2 for invalid
        command-line usage. Errors and warnings are printed to stderr, the
        summary to stdout.

    Notes
    -----
    Unknown or malformed options, and missing required ones, make argparse exit
    with status 2 (`SystemExit`); `--help` and `--version` exit with status 0.

    Outputs are written only after the computation has succeeded. Files that
    would be replaced are checked first, and if writing still fails part-way the
    error lists the files that were already written.
    """
    # Parse the options (argparse itself exits with status 2 on invalid ones)
    parser = build_parser()
    args = parser.parse_args(argv)

    # Contradictory options or clashing outputs: exit status 2, before any work
    try:
        _validate(args)
    except _UsageError as exc:
        print(f"{PROG} {args.command}: error: {exc}", file=sys.stderr)
        return 2

    # Run the subcommand, recording every warning (each text is printed once)
    caught = []
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            run = _run_calibrate if args.command == "calibrate" else _run_track
            lines = run(args, caught)
    except (OSError, RuntimeError, ValueError) as exc:
        # Failed run: the warnings, then the error; exit status 1
        _print_warnings(caught)
        print(f"error: {exc}", file=sys.stderr)
        return 1

    # Successful run: the warnings to stderr, then the summary to stdout
    _print_warnings(caught)
    for line in lines:
        print(line)

    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
