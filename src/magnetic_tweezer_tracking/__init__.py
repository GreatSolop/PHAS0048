"""
LUT-based 3D tracking of magnetic-tweezers beads in brightfield ROI videos.

Lateral position: centre of mass followed by 1D cross-correlation of the bead
image with its mirror image (`lateral`). Axial position: the bead's angularly
averaged radial intensity profile is matched to a look-up table of profiles
recorded at known piezo heights and refined by a quadratic fit (`profiles`,
`calibration`, `matching`, `tracking`).

Rewritten from legacy_code/solution/tracking_ref, a refactor of
legacy_code/tracking_2, in the coding style of tracking_2; README.md lists the
deliberate differences.

Typical use::

    from magnetic_tweezer_tracking import build_lut, track_video

    lut = build_lut("lut_scan.avi", "lut_table.xlsx", step_nm=10)
    result = track_video("bead.avi", lut)          # defaults: raw profile + NCC
    result.to_csv("bead_trace.csv")                # frame,x_px,y_px,z_um
"""

# Package version (pyproject.toml reads it from here)
__version__ = "0.1.0"

# Public API: LUT building, settings, tracking, results and warnings
from .calibration import LookupTable, build_lut, lut_from_frames
from .io import TrackingWarning
from .profiles import ProfileSettings
from .tracking import (
    MatchSettings,
    TrackingResult,
    prepare_lut_profiles,
    track_frame,
    track_frames,
    track_video,
)

__all__ = [
    "LookupTable",
    "MatchSettings",
    "ProfileSettings",
    "TrackingResult",
    "TrackingWarning",
    "__version__",
    "build_lut",
    "lut_from_frames",
    "prepare_lut_profiles",
    "track_frame",
    "track_frames",
    "track_video",
]
