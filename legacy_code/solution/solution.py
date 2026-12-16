#!/usr/bin/env python3
"""
solution.py -- reference runner for the magnetic-tweezers bead-tracking task.

Responsibilities (in order):

  1. create ``/app/outputs/`` if needed,
  2. materialize the reusable tracker at ``/app/track_beads.py`` (together with
     its ``tracking_ref`` package, copied next to it so it is self-contained),
  3. run ``/app/track_beads.py`` on the visible fixed-bead data,
  4. write ``/app/outputs/fixed_bead_trace.csv``,
  5. exit non-zero if anything fails.

This file contains no tracking logic and no hard-coded answers: the real
implementation lives in ``tracking_ref`` and is invoked through the standalone
program's command-line interface, exactly as a downstream solver would invoke
it. Paths can be overridden with environment variables (see ``_env_paths``) so
the same runner works if the dataset lives elsewhere.
"""

import os
import shutil
import subprocess
import sys

# Directory that holds this reference solution (contains tracking_ref/ and the
# track_beads.py template).
HERE = os.path.dirname(os.path.abspath(__file__))

# Runtime locations inside the container.
APP_DIR = os.environ.get("APP_DIR", "/app")
DATA_DIR = os.environ.get("DATA_DIR", os.path.join(APP_DIR, "data"))
OUTPUTS_DIR = os.environ.get("OUTPUTS_DIR", os.path.join(APP_DIR, "outputs"))
TRACKER_PATH = os.path.join(APP_DIR, "track_beads.py")
OUTPUT_CSV = os.path.join(OUTPUTS_DIR, "fixed_bead_trace.csv")


def _env_paths():
    """Resolve the fixed-bead input paths, allowing environment overrides.

    Returns
    -------
    (track_video, lut_video, lut_table, lut_step_nm) : tuple
    """
    track_video = os.environ.get(
        "FIXED_TRACK_VIDEO", os.path.join(DATA_DIR, "fixed_bead.avi"))
    lut_video = os.environ.get(
        "FIXED_LUT_VIDEO", os.path.join(DATA_DIR, "fixed_bead_LUT.avi"))
    lut_table = os.environ.get(
        "FIXED_LUT_TABLE", os.path.join(DATA_DIR, "fixed_bead_LUT.xlsx"))
    lut_step_nm = os.environ.get("FIXED_LUT_STEP_NM", "10")
    return track_video, lut_video, lut_table, lut_step_nm


def materialize_tracker():
    """Write ``/app/track_beads.py`` and copy ``tracking_ref`` next to it.

    The standalone program is a thin wrapper that imports ``tracking_ref``; we
    copy the package alongside it so the tracker is fully self-contained at the
    runtime location and does not depend on this reference folder remaining on
    disk or on ``PYTHONPATH``.
    """
    os.makedirs(APP_DIR, exist_ok=True)

    # 1) Copy the package.
    src_pkg = os.path.join(HERE, "tracking_ref")
    dst_pkg = os.path.join(APP_DIR, "tracking_ref")
    if not os.path.isdir(src_pkg):
        raise FileNotFoundError(f"Missing tracking_ref package at {src_pkg!r}")
    if os.path.abspath(src_pkg) != os.path.abspath(dst_pkg):
        if os.path.isdir(dst_pkg):
            shutil.rmtree(dst_pkg)
        shutil.copytree(
            src_pkg, dst_pkg,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )

    # 2) Write the standalone program from the bundled template.
    template = os.path.join(HERE, "track_beads_template.py")
    if not os.path.isfile(template):
        raise FileNotFoundError(f"Missing tracker template at {template!r}")
    with open(template, "r") as fh:
        source = fh.read()
    with open(TRACKER_PATH, "w") as fh:
        fh.write(source)

    return TRACKER_PATH


def run_tracker_on_fixed_bead():
    """Run the materialized tracker on the visible fixed-bead dataset.

    Raises
    ------
    FileNotFoundError
        If any required input file is missing.
    subprocess.CalledProcessError
        If the tracker exits non-zero.
    """
    track_video, lut_video, lut_table, lut_step_nm = _env_paths()

    for label, path in (("track video", track_video),
                        ("LUT video", lut_video),
                        ("LUT table", lut_table)):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Missing {label}: {path!r}")

    os.makedirs(OUTPUTS_DIR, exist_ok=True)

    cmd = [
        sys.executable, TRACKER_PATH,
        "--track-video", track_video,
        "--lut-video", lut_video,
        "--lut-table", lut_table,
        "--lut-step-nm", str(lut_step_nm),
        "--output", OUTPUT_CSV,
    ]
    print("Running:", " ".join(cmd), flush=True)

    # check=True -> non-zero exit from the tracker propagates as an exception,
    # so this reference runner fails loudly rather than silently.
    subprocess.run(cmd, check=True)

    if not os.path.isfile(OUTPUT_CSV):
        raise RuntimeError(f"Tracker did not produce {OUTPUT_CSV!r}")
    return OUTPUT_CSV


def main():
    """Materialize the tracker and run it on the fixed-bead data."""
    materialize_tracker()
    out = run_tracker_on_fixed_bead()
    print(f"Wrote {out}")


if __name__ == "__main__":
    # Any exception becomes a non-zero exit code (step 5).
    main()
