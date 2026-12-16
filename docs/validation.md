# Validation of version 0.1.0

This page records the software checks from the original clean-up of version
0.1.0. **All of them use synthetic data or the archived code.** The
dissertation's experimental results could not be re-run because the recordings
are not in the repository, so none of the numbers below is a measurement of
experimental precision.

## Synthetic data set

The data set is written by `python -m magnetic_tweezer_tracking.synthetic DIR`
(seed 20260213).

- **Image model.** The ring pattern is
  `I(r, z) = 120 + 60 exp(-(r/22)^2) cos(2 pi r / lambda(z))`, with
  `lambda(z) = 6 + 2 (z - 1 um)` px. Pixels are box-integrated by 4 × 4
  supersampling. Gaussian noise with a standard deviation of 2 grey levels is
  added, and values are rounded to 8 bits. Frames are 100 × 100 px and saved as
  lossless FFV1 AVI.
- **Calibration scan.** 41 heights from 1.000 to 1.400 µm in 10 nm steps,
  6 frames each. The bead centre jitters by ±0.2 px, and the logged heights
  carry 0.3 nm of Gaussian read-back noise.
- **Tracking video.** 250 frames: the base height is 1.150 µm, the bead steps
  +5 nm and back three times, then sits at +10, +20 and +40 nm. Each plateau
  lasts 25 frames, and the centre drifts as a random walk (0.05 px per frame).

## Accuracy and agreement with the reference implementation

These results were produced with `python analysis/synthetic_validation.py` on
Windows 11, Python 3.11.5, NumPy 2.4.6, OpenCV 5.1.0, pandas 3.1.2 and openpyxl
3.1.5. The reference columns compare against `legacy_code/solution/tracking_ref`,
run unchanged on the same files with the same settings (LUT step 10 nm,
margin 5 px). Unless a row states otherwise, the radial step is 0.15 px.

| Configuration | RMS z error (nm) | Mean z error (nm) | RMS xy error (px) | Max abs dz vs reference (nm) | RMS dz vs reference (nm) | Max abs dxy vs reference (px) |
| --- | --- | --- | --- | --- | --- | --- |
| NCC, raw (default) | 0.478 | +0.009 | 0.0812 | 0.0010 | 0.00051 | 2.0e-06 |
| L1, raw | 0.727 | +0.005 | 0.0812 | 0.0010 | 0.00015 | 2.0e-06 |
| L2, raw | 0.477 | +0.010 | 0.0812 | 0.0010 | 0.00019 | 2.0e-06 |
| Cosine, raw | 0.477 | +0.012 | 0.0812 | 0.0160 | 0.00526 | 2.0e-06 |
| Symmetric chi-squared, raw | 0.473 | +0.016 | 0.0812 | 0.0010 | 0.00011 | 2.0e-06 |
| Pearson chi-squared, raw | 0.474 | +0.013 | 0.0812 | 0.0010 | 0.00015 | 2.0e-06 |
| NCC, first derivative | 2.745 | -0.053 | 0.0812 | 0.0010 | 0.00044 | 2.0e-06 |
| L2, first derivative | 2.754 | -0.008 | 0.0812 | 0.0010 | 0.00022 | 2.0e-06 |
| NCC, second derivative | 11.264 | +3.366 | 0.0812 | 0.0010 | 0.00033 | 2.0e-06 |
| NCC, raw, median offset | 0.478 | +0.009 | 0.0812 | 0.0010 | 0.00043 | 2.0e-06 |
| L2, raw, median offset | 0.475 | +0.010 | 0.0812 | 0.0010 | 0.00024 | 2.0e-06 |
| NCC, raw, dr = 0.25 px | 0.489 | +0.004 | 0.0812 | 0.0010 | 0.00045 | 2.0e-06 |

How to read the table:
- **Error columns.** These are errors against the known truth of the synthetic
  frames. On this simple model the raw-profile scores perform alike and the
  derivative features perform worse. That is a property of the model; it is not
  evidence about real beads.
- **Reference columns.** Differences of 0.001 nm and 2 × 10⁻⁶ px are at the
  level of the six-decimal CSV rounding and of the reference's single-precision
  arithmetic, so the two implementations agree to that precision.
- **Cosine.** Cosine matching differs by up to 0.016 nm because its scores lie
  within about 10⁻⁵ of 1 for these offset-dominated profiles, and the reference
  evaluates them in single precision, about 5 × 10⁻⁸ relative. This version
  computes in double precision.
- **Median offset.** NCC gives the same result with and without median
  subtraction, apart from rounding, because NCC already removes the mean.

## Dependence of the reference implementation on OpenCV

The reference implementation interpolates profiles with `cv2.remap` on
single-precision images. A direct check against exact bilinear interpolation
gave these differences:
- OpenCV 5.1, single precision: exact apart from rounding (2 × 10⁻⁵ grey
  levels).
- OpenCV 4.10 and 4.12: sample coordinates are rounded to 1/32 px, which gives
  errors of up to about 5 grey levels on random test images spanning the
  8-bit intensity range.

The reference was run under both OpenCV versions on the same files:

| Configuration | Max abs dz, OpenCV 5.1 vs 4.10 (nm) | RMS dz (nm) |
| --- | --- | --- |
| NCC, raw | 0.285 | 0.043 |
| L1, raw | 1.729 | 0.154 |
| L2, raw | 0.283 | 0.045 |
| NCC, first derivative | 6.399 | 0.464 |
| NCC, second derivative | 12.134 | 1.556 |

Lateral positions were identical under both versions. The archived dissertation
results were most probably produced with OpenCV 4.x (the version was not
recorded), so frame-level heights from this version can differ from them by
amounts of this order. That is well below the reported 1.8 nm precision for raw
NCC. This package does not use `cv2.remap` and gives the same profiles for identical decoded pixel arrays, independent of
OpenCV interpolation behaviour.

To reproduce this, run `analysis/synthetic_validation.py` in an environment
with OpenCV 4.10. A check with opencv-python-headless 4.10.0.84 and NumPy 2.2.6
gave:
- **Reference columns:** these figures, for example a maximum of 0.286 nm and an
  RMS of 0.043 nm for raw NCC.
- **Error columns:** the package's own errors against the truth, identical to
  the OpenCV 5.1 run in every digit. This confirms agreement between these two runs on the same decoded frames.

## Timing

These are timings of the default configuration on an Intel Core i5-1145G7
laptop CPU (Windows 11, Python 3.11.5, single process), each the median of five
repetitions. Runs 1-5 used NumPy 2.4.6 and OpenCV 5.1.0. Runs 5 and 6 are the
timing step of `analysis/synthetic_validation.py`, which measures the same
stages. Frame rates refer to the tracking loop, not to the entire CLI run.

| Run | Conditions | LUT build (246 frames, including decoding and table reading) | Decoding, per frame | Localisation, profile and matching, per frame | Tracking loop, 250 frames |
| --- | --- | --- | --- | --- | --- |
| 1 | Earlier version of the code | 0.36 s | 0.20 ms | 1.35 ms | 0.39 s (643 frames/s) |
| 2 | As run 1, with package installations running | 0.42 s | 0.20 ms | 1.43 ms | 0.41 s (617 frames/s) |
| 3 | Final tracking code, with other programs running | 0.66 s | 0.28 ms | 1.65 ms | 0.49 s (515 frames/s) |
| 4 | As run 3 | 0.84 s | 0.33 ms | 3.20 ms | 0.88 s (283 frames/s) |
| 5 | Final tracking code, validation script, with other work running | 1.04 s | 0.53 ms | 3.47 ms | 1.02 s (246 frames/s) |
| 6 | As run 5, with OpenCV 4.10.0 and NumPy 2.2.6 | 1.13 s | 0.38 ms | 4.25 ms | 1.16 s (215 frames/s) |

Runs 3-6 were made while other programs were running, and most of the spread
is probably due to that load. Timings also depend on hardware, ROI size, radial
step and number of LUT entries. They are reported for orientation only, and the
tests make no assertions about them.

## Test environments

The full test suite (`python -m pytest`, including the legacy regression) was
run before the subsequent LUT-saving and metrics API adjustments, in the environments below, with packages from PyPI in
fresh virtual environments. In the three Windows environments deprecation
warnings were treated as errors (`-W error::DeprecationWarning`), and the
import and the `magnetic-tweezer-track` command were also checked from outside
the checkout. None of these runs used experimental data.

| Environment | Python | NumPy | OpenCV | pandas | openpyxl | Install | Result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Windows 11 | 3.11.5 | 2.4.6 | 5.1.0 | 3.1.2 | 3.1.5 | regular (`pip install ".[dev]"`) | 155 passed |
| Windows 11 | 3.11.5 | 2.4.6 | 5.1.0 | 3.1.2 | 3.1.5 | editable (`pip install -e ".[dev]"`) | 155 passed |
| Windows 11, oldest supported versions | 3.11.5 | 1.26.4 | 4.8.1 | 2.1.4 | 3.1.2 | regular | 152 passed, 3 skipped |
| Linux (WSL 2) | 3.14.7 | 2.5.5 | 5.1.0 | 3.1.2 | 3.1.5 | source tree (`PYTHONPATH=src`) | 154 passed, 1 skipped |

About the skipped tests:
- **OpenCV 4.** The three tests skipped with OpenCV 4.8 depend on OpenCV 5's
  exact interpolation: the comparison with `cv2.remap`, and the legacy
  regression for the derivative features. The legacy regression for raw
  profiles still ran, with the looser tolerance described in
  `tests/test_legacy_regression.py`.
- **Console script.** The test of the installed `magnetic-tweezer-track`
  command is skipped when the package is not installed with the interpreter
  running the tests.

A source distribution built with setuptools 65.5 includes the test suite. Run
from the unpacked archive, where `legacy_code/` is absent, it gave 144 passed and
11 skipped (the ten legacy regression cases and the console script).

The GitHub Actions workflow (`.github/workflows/ci.yml`) has not yet run,
because nothing has been pushed.
