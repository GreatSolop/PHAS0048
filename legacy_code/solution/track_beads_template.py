#!/usr/bin/env python3
"""
track_beads.py -- reusable magnetic-tweezers bead tracker (command-line tool).

This is a standalone program. It builds a per-bead axial LUT from a calibration
video plus an Excel piezo table, tracks a bead through a cropped-ROI video, and
writes a frame-by-frame CSV with columns::

    frame,x_px,y_px,z_um

``frame`` is zero-indexed and there is exactly one row per input video frame.

Usage
-----
    python track_beads.py \\
        --track-video /app/data/fixed_bead.avi \\
        --lut-video   /app/data/fixed_bead_LUT.avi \\
        --lut-table   /app/data/fixed_bead_LUT.xlsx \\
        --lut-step-nm 10 \\
        --output      /app/outputs/fixed_bead_trace.csv

Run ``python track_beads.py --help`` for the full set of customisation flags
(matching mode, feature, radial spacing, max radius, margin, angular samples,
refinement window, offset mode, smoothing).

The modular implementation lives in the ``tracking_ref`` package, which is
placed alongside this file by the reference runner. This wrapper just makes that
package importable regardless of the caller's working directory and hands off to
its CLI.
"""

import os
import sys

# Ensure the bundled tracking_ref package (placed next to this file) is
# importable no matter where the program is invoked from.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from tracking_ref.cli import main


if __name__ == "__main__":
    main()
