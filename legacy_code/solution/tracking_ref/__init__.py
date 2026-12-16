"""
tracking_ref
============

Modular magnetic-tweezers bead tracker.

The package is split by responsibility:

- ``lateral``          : lateral bead centre finding (CoM + 1D cross-correlation)
- ``radial_profile``   : radial intensity profile generation from a square ROI
- ``lut``              : axial LUT construction from a calibration video + piezo table
- ``features``         : profile feature transforms (raw / d1 / d2 / highpass)
- ``matching``         : LUT matching metrics + quadratic sub-step z refinement
- ``tracker``          : end-to-end z tracking over a video
- ``metrics``          : fixed-bead evaluation metrics (scatter / bias / resolution)
- ``cli``              : command-line interface

Typical programmatic use::

    from tracking_ref import build_lut_profiles, track_z_video, r_gen

    r = r_gen("u", r_max=40.0, dr=1.0)
    lut = build_lut_profiles(lut_video, lut_excel, r=r, piezo_step_nm=20.0)
    z_refined, z_discrete, n_frames, x_px, y_px, dt = track_z_video(
        track_video, lut["profiles"], lut["z_um"], r,
    )
"""

from .lateral import track_bead_com, track_bead_1dcc
from .radial_profile import r_gen, radial_profile
from .lut import build_lut_profiles
from .features import transform_profile, apply_feature_1d, smooth_1d
from .matching import match_profile, match_and_refine, refine_quadratic_window
from .tracker import track_z_video
from .metrics import pooled_scatter, rms_bias, total_resolution, plateau_residuals

__all__ = [
    # lateral
    "track_bead_com",
    "track_bead_1dcc",
    # radial profile
    "r_gen",
    "radial_profile",
    # lut
    "build_lut_profiles",
    # features
    "transform_profile",
    "apply_feature_1d",
    "smooth_1d",
    # matching
    "match_profile",
    "match_and_refine",
    "refine_quadratic_window",
    # tracker
    "track_z_video",
    # metrics
    "pooled_scatter",
    "rms_bias",
    "total_resolution",
    "plateau_residuals",
]
