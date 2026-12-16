"""Reproduce the synthetic validation reported in docs/validation.md.

For each matching configuration this script tracks the SYNTHETIC data set with
the maintained package and reports the error against the known truth. If the
archived reference implementation is present (legacy_code/solution/tracking_ref),
it is run unchanged on the same data and compared frame by frame. Stage timings
of the default configuration are measured separately.

Usage (from the repository root, package installed):

    python analysis/synthetic_validation.py [WORK_DIR]

WORK_DIR defaults to a temporary folder. Results are printed as Markdown.
"""

from __future__ import annotations

import contextlib
import io
import platform
import statistics
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from magnetic_tweezer_tracking import MatchSettings, ProfileSettings, build_lut, track_video
from magnetic_tweezer_tracking.io import software_versions
from magnetic_tweezer_tracking.synthetic import make_fixtures

REPO = Path(__file__).resolve().parents[1]
CONFIGS = {  # name: (legacy CLI options, MatchSettings, dr)
    "ncc_raw": ([], MatchSettings(), 0.15),
    "l1_raw": (["--match-mode", "l1"], MatchSettings(mode="l1"), 0.15),
    "l2_raw": (["--match-mode", "l2"], MatchSettings(mode="l2"), 0.15),
    "cosine_raw": (["--match-mode", "cosine"], MatchSettings(mode="cosine"), 0.15),
    "chi2sym_raw": (["--match-mode", "chi2_sym"], MatchSettings(mode="chi2_sym"), 0.15),
    "chi2pearson_raw": (["--match-mode", "chi2_pearson"], MatchSettings(mode="chi2_pearson"), 0.15),
    "ncc_d1": (["--feature", "d1"], MatchSettings(feature="d1"), 0.15),
    "l2_d1": (
        ["--match-mode", "l2", "--feature", "d1"],
        MatchSettings(mode="l2", feature="d1"),
        0.15,
    ),
    "ncc_d2": (["--feature", "d2"], MatchSettings(feature="d2"), 0.15),
    "ncc_raw_median": (["--offset-mode", "median"], MatchSettings(offset="median"), 0.15),
    "l2_raw_median": (
        ["--match-mode", "l2", "--offset-mode", "median"],
        MatchSettings(mode="l2", offset="median"),
        0.15,
    ),
    "ncc_raw_dr025": (["--dr", "0.25"], MatchSettings(), 0.25),
}


def legacy_cli():
    path = REPO / "legacy_code" / "solution"
    if not (path / "tracking_ref" / "cli.py").is_file():
        return None
    sys.path.insert(0, str(path))
    sys.dont_write_bytecode = True
    from tracking_ref import cli

    return cli


def read(path):
    return np.genfromtxt(path, delimiter=",", names=True)


def main() -> None:
    work = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tempfile.mkdtemp(prefix="mtt_val_"))
    data = make_fixtures(work / "data", overwrite=True)
    truth = read(data / "truth.csv")
    ref = legacy_cli()
    luts = {}
    print(
        "| Configuration | RMS z error (nm) | Mean z error (nm) | RMS xy error (px) | "
        "max abs dz vs reference (nm) | RMS dz vs reference (nm) | "
        "max abs dxy vs reference (px) |"
    )
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for name, (legacy_args, match, dr) in CONFIGS.items():
        if dr not in luts:
            luts[dr] = build_lut(
                data / "lut_scan.avi",
                data / "lut_table.xlsx",
                step_nm=10,
                settings=ProfileSettings(dr_px=dr),
            )
        res = track_video(data / "tracking.avi", luts[dr], match)
        new_csv = res.to_csv(work / f"{name}.csv", overwrite=True)
        new = read(new_csv)
        err = (new["z_um"] - truth["z_true_um"]) * 1000
        xy = np.hypot(new["x_px"] - truth["x_true_px"], new["y_px"] - truth["y_true_px"])
        cells = [
            f"{np.sqrt(np.mean(err**2)):.3f}",
            f"{np.mean(err):+.3f}",
            f"{np.sqrt(np.mean(xy**2)):.4f}",
        ]
        if ref is not None:
            ref_csv = work / f"{name}_reference.csv"
            # Silence the reference's "Wrote <path>" lines so that stdout stays Markdown.
            with contextlib.redirect_stdout(io.StringIO()):
                ref.main(
                    [
                        "--track-video",
                        str(data / "tracking.avi"),
                        "--lut-video",
                        str(data / "lut_scan.avi"),
                        "--lut-table",
                        str(data / "lut_table.xlsx"),
                        "--lut-step-nm",
                        "10",
                        "--output",
                        str(ref_csv),
                        *legacy_args,
                    ]
                )
            old = read(ref_csv)
            dz = np.abs(new["z_um"] - old["z_um"]) * 1000
            dxy = max(
                np.max(np.abs(new["x_px"] - old["x_px"])), np.max(np.abs(new["y_px"] - old["y_px"]))
            )
            cells += [f"{np.max(dz):.4f}", f"{np.sqrt(np.mean(dz**2)):.5f}", f"{dxy:.1e}"]
        else:
            cells += ["n/a"] * 3
        print(f"| {name} | " + " | ".join(cells) + " |", flush=True)

    # Stage timings for the default configuration (median of five repetitions).
    runs = []
    for _ in range(5):
        t0 = time.perf_counter()
        lut = build_lut(data / "lut_scan.avi", data / "lut_table.xlsx", step_nm=10)
        t1 = time.perf_counter()
        res = track_video(data / "tracking.avi", lut)
        runs.append(
            (t1 - t0, res.timing_s["decode"], res.timing_s["compute"], res.timing_s["total"])
        )
    lut_s, dec, comp, total = (statistics.median(c) for c in zip(*runs, strict=True))
    n = res.n_frames
    print(
        f"\nTiming (median of 5): LUT build {lut_s:.2f} s; decode {1e3 * dec / n:.2f} ms/frame; "
        f"compute {1e3 * comp / n:.2f} ms/frame; tracking loop {total:.2f} s for {n} frames "
        f"({n / total:.0f} frames/s)"
    )
    print(f"Processor: {platform.processor() or 'unknown'}")
    print("Software:", software_versions())


if __name__ == "__main__":
    main()
