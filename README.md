# Magnetic Tweezer Tracking

Python software for tracking the three-dimensional position of beads in brightfield magnetic-tweezers experiments. The axial tracker estimates bead height by matching the full radial diffraction profile against a per-bead calibration lookup table (LUT), rather than measuring a single diffraction-ring diameter.

Developed for the PHAS0048 Physics BSc research project *Design of particle-tracking algorithms for magnetic tweezers single-molecule experiments* by Alessandro Lihao Maggiore, supervised by Dr Nicholas Bell.

## Installation

Python 3.11 or newer is required. Clone the repository and create a virtual environment:

```bash
git clone https://github.com/AlessandroMaggiore/Magnetic_Tweezer_Tracking.git
cd Magnetic_Tweezer_Tracking
python -m venv .venv
```

Activate the environment on Windows (PowerShell):

```powershell
.venv\Scripts\Activate.ps1
```

Or on Linux/macOS:

```bash
source .venv/bin/activate
```

Install the package:

```bash
python -m pip install -e .
```

NumPy, OpenCV (headless), pandas and openpyxl are installed automatically. The headless OpenCV build does not require a graphical interface.

## Usage

### Track a bead

Supply the tracking video, the calibration video of the same bead, and the calibration height table. The following command builds the LUT and tracks all frames:

```bash
magnetic-tweezer-track track --track-video bead.avi --lut-video bead_lut.avi --lut-table bead_lut.xlsx --lut-step-nm 10 --output bead_trace.csv
```

Use the actual calibration step for your experiment (10 nm is an example). The default is raw radial-profile matching using normalised cross-correlation (NCC).

### Save and reuse a LUT

To avoid rebuilding the same calibration for several recordings of a bead:

```bash
magnetic-tweezer-track calibrate --lut-video bead_lut.avi --lut-table bead_lut.xlsx --lut-step-nm 10 --output bead_lut.npz
magnetic-tweezer-track track --track-video bead.avi --lut bead_lut.npz --output bead_trace.csv
```

Alternatively, add `--save-lut bead_lut.npz` to the first tracking command to retain the LUT constructed during that run.

Use `magnetic-tweezer-track track --help` or `magnetic-tweezer-track calibrate --help` for all options. Both commands can also be run through `python -m magnetic_tweezer_tracking`.

## Input data

**ROI videos.** Each video must contain a single bead in a square region of interest (ROI). The experiments used 100 × 100 px ROIs manually cropped in ImageJ. Keep the bead and its diffraction pattern comfortably inside the ROI. Use the same ROI dimensions and imaging conditions for calibration and tracking. Prefer lossless or uncompressed AVI; other formats are accepted if OpenCV can decode them. Lossy compression can distort the radial intensity profiles.

**Calibration table.** Record a calibration scan while moving the piezo stage through known heights. The associated Excel (`.xlsx`) or CSV table contains the following columns by default:

| Header | Meaning |
| --- | --- |
| `Frame number` | Calibration frame number, starting at 1 |
| `Piezo z position (microns)` | Piezo height in µm |

Use `--zero-indexed-frames` if the frame numbering starts at 0. Other column names and worksheets can be selected with `--frame-col`, `--z-col` and `--sheet-name`.

The nominal calibration step (`--lut-step-nm`) groups consecutive calibration frames into plateaus by rounded height; each plateau contributes an averaged radial profile and mean height. Specify the step used in the recording, not the radial sampling interval. Rebuild the LUT when the bead, crop, optical conditions or radial sampling settings change. Experimental recordings are not distributed with this repository.

## Outputs

The trace CSV contains one row per decoded tracking frame:

| Column | Meaning |
| --- | --- |
| `frame` | Zero-based frame index |
| `x_px` | Lateral position in ROI pixels, increasing to the right |
| `y_px` | Lateral position in ROI pixels, increasing downwards |
| `z_um` | Refined axial position in the calibration piezo coordinate, in µm |

An empty position indicates an unsuccessful estimate. Heights are in the calibration coordinate, not necessarily bead–surface separation.

Optional output columns:

- `--fps HZ`: adds time in seconds using the experimental frame rate.
- `--pixel-size-nm NM`: adds lateral positions in nanometres. Use your microscope's measured pixel size.
- `--extended`: adds the best discrete LUT height, LUT index and frame flags.

Flags are bitwise values: 1 (lateral localisation failed), 2 (invalid profile), 4 (sampling outside the ROI), 8 (LUT edge), 16 (discrete-height fallback), and 32 (refinement clamped). Inspect flagged frames before analysing the trajectory; a finite height is not necessarily an unflagged result.

The CLI writes a JSON run record beside each output, containing settings, input file fingerprints, LUT/plateau information, timings and tracking warnings where applicable. Existing outputs are not replaced unless `--overwrite` is specified. CLI inputs are protected against overwrite.

## Method

1. **Lateral localisation:** estimate the bead centre by centre of mass on the decimated image, then refine x and y using cross-correlation of horizontal and vertical intensity profiles with their mirrored versions and a local quadratic fit.
2. **Radial profile:** sample intensities at equally spaced angles around the refined centre using bilinear interpolation. Average over angles to obtain a one-dimensional radial diffraction profile.
3. **Calibration:** apply the same radial sampling to each calibration frame and average the resulting profiles within each plateau of known piezo height.
4. **Axial matching:** compare the tracking profile with each LUT entry. NCC standardises each profile and selects the maximum similarity; alternative distance and similarity measures are available.
5. **Sub-step refinement:** fit a quadratic to the neighbouring scores as a function of calibration height. Use the vertex within the fitting window, or the discrete matching height if a valid fit is unavailable.

## Configuration

| Option | Default | Description |
| --- | --- | --- |
| `--match-mode` | `ncc` | NCC, L1 (`l1`), L2 (`l2`), `cosine`, `chi2_sym`, `chi2_pearson` |
| `--feature` | `raw` | Raw profile or first/second derivative (`d1`, `d2`) |
| `--offset-mode` | `none` | Optional `median` or `mean` profile subtraction |
| `--window` | 5 | Number of LUT entries in the quadratic fit |
| `--dr` | 0.15 px | Radial sampling interval |
| `--n-angles` | 64 | Angular samples per radius |
| `--margin` | 5 px | Margin from the ROI edge for a centred bead |
| `--r-max` | automatic | Maximum radius; uses the full extent allowed by the margin |
| `--min-plateau-frames` | 1 | Minimum calibration plateau length |

For example, to compare NCC with L2 matching on the same LUT:

```bash
magnetic-tweezer-track track --track-video bead.avi --lut bead_lut.npz --match-mode l2 --output bead_trace_l2.csv
```

Matching and feature settings can be changed without rebuilding the LUT. Rebuild it to change radial sampling. Chi-squared scores require non-negative raw intensities and cannot be combined with derivative features or offset subtraction.

### Python API

```python
from magnetic_tweezer_tracking import MatchSettings, ProfileSettings, build_lut, track_video

lut = build_lut(
    "bead_lut.avi", "bead_lut.xlsx", step_nm=10, settings=ProfileSettings()
)
lut.save("bead_lut.npz")

result = track_video("bead.avi", lut, MatchSettings())
result.to_csv("bead_trace.csv", extended=True)

x, y, z = result.x_px, result.y_px, result.z_um
```

Both `lut.save()` and `result.to_csv()` accept `overwrite=True` to replace existing files. For fixed-bead evaluation, `magnetic_tweezer_tracking.metrics` contains piezo-log interpolation, plateau segmentation, pooled sample standard deviation, RMS plateau bias and total resolution (scatter and RMS bias combined in quadrature).

## Experimental results

The following values are from the dissertation's fixed-bead benchmark using four runs, a matched 10 nm calibration LUT and radial spacing of 0.25 px (mean ± standard deviation across runs).

| Method | Pooled scatter (nm) | RMS bias (nm) | Total resolution (nm) |
| --- | ---: | ---: | ---: |
| Raw NCC | 1.65 ± 0.55 | 0.68 ± 0.14 | **1.79 ± 0.53** |
| Raw L1 | 1.67 ± 0.56 | 0.66 ± 0.14 | 1.81 ± 0.53 |
| Raw L2 | 1.69 ± 0.54 | 0.68 ± 0.12 | 1.83 ± 0.51 |
| Laboratory ring-diameter estimator | 2.35 ± 0.92 | 3.15 ± 2.47 | 4.05 ± 2.47 |

Raw NCC achieved the lowest mean total resolution, although the differences between raw-profile matching scores were small relative to the run-to-run variation. Subsequent radial-sampling studies supported the default spacing of 0.15 px. The full permitted radial extent was retained for tethered-bead tracking; the outer-radius study did not establish a universally optimal truncation.

The historical tethered-bead recordings showed an axial extension of approximately 1.2 µm and decreased lateral fluctuations at higher tension. These observations are physical consistency checks, not an independent force calibration.

These are historical experimental results, not a new measurement with the maintained package. The original recordings are not included. The historical throughput figures are not reliable because of a timing bug in the archived code. The maintained package measures the full frame loop (including decoding, excluding calibration and output writing). [Validation notes](docs/validation.md) describe software checks and [legacy documentation](legacy_code/README.md) records the experimental settings, source notebooks and differences between the archived code and dissertation text.

## Repository structure

```text
src/magnetic_tweezer_tracking/   Maintained tracking package and CLI
tests/                         Automated tests and numerical regression checks
examples/                      Development examples
analysis/                      Software validation
docs/                          Validation notes
legacy_code/                   Original research code, notebooks and figures
pyproject.toml                 Dependencies and package configuration
```

The maintained implementation follows `tracking_ref`, with the original `tracking_1`, `tracking_2` and `tracking_ref` preserved in [legacy_code/](legacy_code/README.md). Experimental smoothing, high-pass features, non-uniform radial grids and confidence measures (score gap and peak sharpness) remain available in the archived implementations.

## Testing

```bash
python -m pip install -e ".[dev]"
python -m pytest
python -m ruff check .
python -m ruff format --check .
```

The automated tests do not require experimental recordings. They verify numerical operations, known inputs, CLI behaviour and agreement with the archived reference implementation. They do not replace experimental validation.

## Limitations and citation

- Calibration must match the bead and imaging conditions. NCC compensates for uniform intensity offset and gain, not arbitrary optical changes.
- The tracker operates on pre-cropped ROIs; bead detection, automatic ROI recentring, reference-bead drift correction, background correction and force calibration are outside its scope.
- Measurements near the ROI boundary or outside the calibration range may be unreliable. The output heights are not corrected for focal shift.
- Experimental validation is limited to the original recordings; the maintained version has not been independently revalidated on those data.

See [CITATION.cff](CITATION.cff) for citation metadata. No software licence has been selected. The original laboratory algorithm document is retained; permission for redistribution should be confirmed before public release.

### References

1. J. P. Cnossen, D. Dulin and N. H. Dekker, *Review of Scientific Instruments* **85** (2014), [doi:10.1063/1.4898178](https://doi.org/10.1063/1.4898178).
2. M. T. J. van Loenhout et al., *Biophysical Journal* **102**, 2362–2371 (2012), [doi:10.1016/j.bpj.2012.03.073](https://doi.org/10.1016/j.bpj.2012.03.073).
