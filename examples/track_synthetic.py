"""Complete example on SYNTHETIC data: calibrate, track, write the trace, evaluate.

The images come from a simplified ring model (not a real bead), so the numbers
printed here only show that the software recovers known inputs.

Run from the repository root after installing the package:

    python examples/track_synthetic.py

Files are written to examples/output/ (ignored by git).
"""

from pathlib import Path

import numpy as np

from magnetic_tweezer_tracking import MatchSettings, ProfileSettings, build_lut, track_video
from magnetic_tweezer_tracking.metrics import evaluate_fixed_bead, piezo_on_frames, read_piezo_log
from magnetic_tweezer_tracking.synthetic import make_fixtures

out = Path(__file__).resolve().parent / "output"
data = make_fixtures(out / "synthetic_data", overwrite=True)

# 1. Calibration: one LUT entry per 10 nm plateau of the calibration scan.
lut = build_lut(
    data / "lut_scan.avi", data / "lut_table.xlsx", step_nm=10, settings=ProfileSettings()
)  # defaults: dr 0.15 px, 64 angles, margin 5 px
lut.save(out / "lut.npz", overwrite=True)
print(
    f"LUT: {lut.n_levels} heights, {lut.z_um[0]:.3f}-{lut.z_um[-1]:.3f} um, "
    f"{lut.radii_px.size} radii"
)

# 2. Tracking with the default matching (raw profile + NCC, five-point refinement).
result = track_video(data / "tracking.avi", lut, MatchSettings())
result.to_csv(out / "trace.csv", fps=40.0, extended=True, overwrite=True)
print(f"tracked {result.n_frames} frames, {result.n_valid} with z, flags: {result.flag_counts()}")

# 3. Comparison with the known truth (possible only for synthetic data).
truth = np.genfromtxt(data / "truth.csv", delimiter=",", names=True)
err_nm = (result.z_um - truth["z_true_um"]) * 1000
xy_err = np.hypot(result.x_px - truth["x_true_px"], result.y_px - truth["y_true_px"])
print(
    f"RMS height error {np.sqrt(np.mean(err_nm**2)):.2f} nm, "
    f"RMS lateral error {np.sqrt(np.mean(xy_err**2)):.3f} px"
)

# 4. Fixed-bead metrics against the piezo log, as in the dissertation (a shorter
#    guard and minimum plateau length suit the 25-frame synthetic plateaus).
frames, z_piezo = read_piezo_log(data / "piezo_tracking.xlsx")
metrics = evaluate_fixed_bead(
    result.z_um,
    piezo_on_frames(frames, z_piezo, result.n_frames),
    min_step_nm=5,
    guard=3,
    min_len=10,
)
print("fixed-bead metrics (nm):", {k: round(v, 3) for k, v in metrics.summary_nm().items()})
