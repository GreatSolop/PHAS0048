"""Command-line interface behaviour (run in-process unless stated otherwise)."""

import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import sysconfig
import warnings
from dataclasses import asdict
from pathlib import Path

import pytest

from magnetic_tweezer_tracking import (
    LookupTable,
    MatchSettings,
    ProfileSettings,
    TrackingWarning,
    __version__,
    build_lut,
    track_video,
)
from magnetic_tweezer_tracking import cli as cli_module
from magnetic_tweezer_tracking.cli import build_parser, main
from magnetic_tweezer_tracking.tracking import TrackingResult


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def workdir(tmp_path_factory, synthetic_dir):
    """Copy of the synthetic inputs in a folder whose path contains spaces."""
    d = tmp_path_factory.mktemp("cli") / "folder with spaces"
    d.mkdir()
    for name in ("lut_scan.avi", "lut_table.xlsx", "tracking.avi"):
        shutil.copy(synthetic_dir / name, d / f"my {name}")
    return d


@pytest.fixture(scope="module")
def saved_lut(workdir):
    out = workdir / "my lut.npz"
    rc = main(
        [
            "calibrate",
            "--lut-video",
            str(workdir / "my lut_scan.avi"),
            "--lut-table",
            str(workdir / "my lut_table.xlsx"),
            "--lut-step-nm",
            "10",
            "--output",
            str(out),
        ]
    )
    assert rc == 0
    return out


def track_args(workdir, out, *extra, lut=None):
    base = ["track", "--track-video", str(workdir / "my tracking.avi"), "--output", str(out)]
    if lut is not None:
        return [*base, "--lut", str(lut), *extra]
    return [
        *base,
        "--lut-video",
        str(workdir / "my lut_scan.avi"),
        "--lut-table",
        str(workdir / "my lut_table.xlsx"),
        "--lut-step-nm",
        "10",
        *extra,
    ]


@pytest.mark.parametrize("argv", [["--help"], ["track", "--help"], ["calibrate", "--help"]])
def test_help_exits_successfully(argv, capsys):
    with pytest.raises(SystemExit) as exc:
        main(argv)
    assert exc.value.code == 0
    assert "usage:" in capsys.readouterr().out


def test_version(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0 and __version__ in capsys.readouterr().out


def test_parser_defaults_match_the_api(capsys):
    track = build_parser().parse_args(
        ["track", "--track-video", "v", "--lut", "l", "--output", "o"]
    )
    m = MatchSettings()
    assert (track.match_mode, track.feature, track.offset_mode, track.window) == (
        m.mode,
        m.feature,
        m.offset,
        m.window,
    )
    assert track.dr is None and track.margin is None  # filled from ProfileSettings()
    with pytest.raises(SystemExit):
        main(["track", "--help"])
    help_text = " ".join(capsys.readouterr().out.split())
    s = ProfileSettings()
    for value in (s.dr_px, s.n_angles, s.margin_px):
        assert f"(default: {value})" in help_text


def test_calibrate_then_track(workdir, saved_lut, capsys):
    out = workdir / "trace one.csv"
    assert main(track_args(workdir, out, lut=saved_lut)) == 0
    stdout = capsys.readouterr().out
    assert len(stdout.splitlines()) <= 4  # summary only, no per-frame output
    lines = out.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "frame,x_px,y_px,z_um" and len(lines) == 251
    record = json.loads((workdir / "trace one.csv.json").read_text(encoding="utf-8"))
    assert record["command"] == "track"
    assert record["match_settings"] == {
        "mode": "ncc",
        "feature": "raw",
        "offset": "none",
        "window": 5,
    }
    assert record["profile_settings"]["dr_px"] == 0.15
    assert record["inputs"]["track_video"]["name"] == "my tracking.avi"
    assert record["result"]["n_frames"] == 250


def test_cli_output_equals_api_output(workdir, saved_lut, tmp_path):
    """The CLI defaults are the Python API defaults (ProfileSettings, MatchSettings)."""
    out = workdir / "trace two.csv"
    assert main(track_args(workdir, out)) == 0
    lut = build_lut(workdir / "my lut_scan.avi", workdir / "my lut_table.xlsx", step_nm=10)
    api_path = track_video(workdir / "my tracking.avi", lut).to_csv(tmp_path / "api.csv")
    assert out.read_text() == api_path.read_text()
    record = json.loads((workdir / "trace two.csv.json").read_text(encoding="utf-8"))
    assert record["profile_settings"] == asdict(ProfileSettings())
    assert record["match_settings"] == asdict(MatchSettings())
    assert LookupTable.load(saved_lut).settings == ProfileSettings()


def test_existing_output_is_not_overwritten(workdir, saved_lut, capsys):
    out = workdir / "trace three.csv"
    assert main(track_args(workdir, out, lut=saved_lut)) == 0
    before = sha(out)
    assert main(track_args(workdir, out, "--match-mode", "l1", lut=saved_lut)) == 1
    assert "already exists" in capsys.readouterr().err
    assert sha(out) == before
    assert main(track_args(workdir, out, "--match-mode", "l1", "--overwrite", lut=saved_lut)) == 0
    assert sha(out) != before


def test_input_files_are_never_overwritten(workdir, saved_lut):
    video = workdir / "my tracking.avi"
    before = sha(video)
    rc = main(
        [
            "track",
            "--track-video",
            str(video),
            "--lut",
            str(saved_lut),
            "--output",
            str(video),
            "--overwrite",
        ]
    )
    assert rc == 1 and sha(video) == before


@pytest.mark.parametrize(
    "extra",
    [
        ["--dr", "0.25"],  # profile settings are fixed by a saved LUT
        ["--lut-step-nm", "10"],
        ["--match-mode", "chi2_sym", "--feature", "d1"],
        ["--match-mode", "chi2_pearson", "--offset-mode", "median"],
        ["--window", "4"],
    ],
)
def test_incompatible_options_exit_with_status_2(workdir, saved_lut, extra, capsys):
    assert main(track_args(workdir, workdir / "never.csv", *extra, lut=saved_lut)) == 2
    assert "error" in capsys.readouterr().err
    assert not (workdir / "never.csv").exists()


@pytest.mark.parametrize(
    "argv",
    [
        ["track", "--track-video", "v.avi", "--output", "o.csv", "--bogus"],
        ["track", "--track-video", "v.avi", "--output", "o.csv", "--dr", "-1"],
        ["track", "--track-video", "v.avi", "--output", "o.csv", "--match-mode", "ssd"],
        [],
    ],
)
def test_invalid_usage_is_rejected(argv):
    with pytest.raises(SystemExit) as exc:
        main(argv)
    assert exc.value.code == 2


def test_missing_lut_inputs_are_reported(workdir):
    rc = main(
        [
            "track",
            "--track-video",
            str(workdir / "my tracking.avi"),
            "--lut-video",
            str(workdir / "my lut_scan.avi"),
            "--output",
            str(workdir / "never.csv"),
        ]
    )
    assert rc == 2


def test_the_calibration_step_is_required(workdir, tmp_path, capsys):
    """--lut-step-nm has no default: a wrong step groups the plateaus wrongly."""
    build = [
        "--lut-video",
        str(workdir / "my lut_scan.avi"),
        "--lut-table",
        str(workdir / "my lut_table.xlsx"),
    ]
    track = ["track", "--track-video", str(workdir / "my tracking.avi"), *build]
    assert main([*track, "--output", str(tmp_path / "out.csv")]) == 2
    assert "--lut-step-nm" in capsys.readouterr().err
    with pytest.raises(SystemExit) as exc:
        main(["calibrate", *build, "--output", str(tmp_path / "lut.npz")])
    assert exc.value.code == 2
    assert "--lut-step-nm" in capsys.readouterr().err
    assert not any(tmp_path.iterdir())


def test_failures_exit_nonzero_and_write_nothing(workdir, saved_lut, tmp_path):
    out = tmp_path / "out.csv"
    assert (
        main(
            [
                "track",
                "--track-video",
                str(tmp_path / "missing.avi"),
                "--lut",
                str(saved_lut),
                "--output",
                str(out),
            ]
        )
        == 1
    )
    fake = tmp_path / "fake.avi"
    fake.write_text("not a video")
    assert (
        main(["track", "--track-video", str(fake), "--lut", str(saved_lut), "--output", str(out)])
        == 1
    )
    assert main(track_args(workdir, tmp_path / "no such dir" / "out.csv", lut=saved_lut)) == 1
    assert not out.exists() and not (tmp_path / "out.csv.json").exists()


def test_track_can_save_the_lut_it_builds(workdir, tmp_path):
    out, saved = tmp_path / "trace.csv", tmp_path / "lut.npz"
    assert main(track_args(workdir, out, "--save-lut", str(saved))) == 0
    record = json.loads((tmp_path / "trace.csv.json").read_text(encoding="utf-8"))
    assert record["inputs"]["lut"]["saved_as"] == "lut.npz"
    assert len(record["plateaus"]) == 41 and record["plateaus"][0]["n_used"] == 6
    assert LookupTable.load(saved).n_levels == 41
    lut_record = json.loads((tmp_path / "lut.npz.json").read_text(encoding="utf-8"))
    assert lut_record["output"] == "lut.npz" and len(lut_record["plateaus"]) == 41


@pytest.mark.parametrize("command", ["calibrate", "track"])
def test_cli_lut_overwrite(workdir, tmp_path, command):
    saved = tmp_path / "lut.npz"
    if command == "calibrate":
        args = [
            "calibrate",
            "--lut-video",
            str(workdir / "my lut_scan.avi"),
            "--lut-table",
            str(workdir / "my lut_table.xlsx"),
            "--lut-step-nm",
            "10",
            "--output",
            str(saved),
        ]
    else:
        args = track_args(workdir, tmp_path / "trace.csv", "--save-lut", str(saved))
    saved.write_bytes(b"existing calibration")
    assert main(args) == 1
    assert saved.read_bytes() == b"existing calibration"
    assert main([*args, "--overwrite"]) == 0
    assert LookupTable.load(saved).n_levels == 41


def test_failed_run_leaves_no_saved_lut(workdir, tmp_path):
    fake = tmp_path / "fake.avi"
    fake.write_text("not a video")
    saved = tmp_path / "lut.npz"
    rc = main(
        [
            "track",
            "--track-video",
            str(fake),
            "--lut-video",
            str(workdir / "my lut_scan.avi"),
            "--lut-table",
            str(workdir / "my lut_table.xlsx"),
            "--lut-step-nm",
            "10",
            "--save-lut",
            str(saved),
            "--output",
            str(tmp_path / "out.csv"),
        ]
    )
    assert rc == 1
    assert not saved.exists() and not (tmp_path / "out.csv").exists()


def test_saved_lut_record_keeps_only_calibration_warnings(workdir, tmp_path, monkeypatch):
    """Warnings about the tracking video belong in the trace record, not the LUT's."""

    def track_with_warning(*args, **kwargs):
        warnings.warn("tracking-only warning", TrackingWarning, stacklevel=2)
        return track_video(*args, **kwargs)

    monkeypatch.setattr(cli_module, "track_video", track_with_warning)
    out, saved = tmp_path / "trace.csv", tmp_path / "lut.npz"
    assert main(track_args(workdir, out, "--save-lut", str(saved))) == 0
    lut_record = json.loads((tmp_path / "lut.npz.json").read_text(encoding="utf-8"))
    trace_record = json.loads((tmp_path / "trace.csv.json").read_text(encoding="utf-8"))
    assert "tracking-only warning" not in lut_record["warnings"]
    assert "tracking-only warning" in trace_record["warnings"]


def test_a_failed_write_reports_the_files_already_written(workdir, tmp_path, monkeypatch, capsys):
    def refuse(self, path, **kwargs):
        raise PermissionError(13, "Permission denied", str(path))

    monkeypatch.setattr(TrackingResult, "to_csv", refuse)
    out, saved = tmp_path / "trace.csv", tmp_path / "lut.npz"
    assert main(track_args(workdir, out, "--save-lut", str(saved))) == 1
    err = capsys.readouterr().err
    assert "files already written by this run" in err and "lut.npz.json" in err
    assert not out.exists() and not (tmp_path / "trace.csv.json").exists()


@pytest.mark.skipif(
    hasattr(os, "geteuid") and os.geteuid() == 0, reason="file permissions do not apply to root"
)
def test_an_output_that_cannot_be_replaced_stops_the_run_first(
    workdir, saved_lut, tmp_path, capsys
):
    out = tmp_path / "trace.csv"
    out.write_text("previous run\n", encoding="utf-8")
    out.chmod(stat.S_IREAD)
    try:
        rc = main(track_args(workdir, out, "--overwrite", lut=saved_lut))
    finally:
        out.chmod(stat.S_IREAD | stat.S_IWRITE)
    assert rc == 1
    assert "cannot replace" in capsys.readouterr().err
    assert out.read_text(encoding="utf-8") == "previous run\n"
    assert not (tmp_path / "trace.csv.json").exists()


def test_output_files_must_be_distinct(workdir, tmp_path, capsys):
    out = tmp_path / "trace.csv"
    for clash in (out, tmp_path / "trace.csv.json"):  # the JSON records' paths are taken too
        assert main(track_args(workdir, out, "--save-lut", str(clash))) == 2
        assert "must all be different" in capsys.readouterr().err
    assert not any(tmp_path.iterdir())


def test_unreadable_lut_file_is_a_clean_error(workdir, saved_lut, tmp_path, capsys):
    data = saved_lut.read_bytes()
    broken = tmp_path / "broken.npz"
    broken.write_bytes(data[: len(data) // 2])  # e.g. an interrupted copy
    rc = main(
        [
            "track",
            "--track-video",
            str(workdir / "my tracking.avi"),
            "--lut",
            str(broken),
            "--output",
            str(tmp_path / "out.csv"),
        ]
    )
    assert rc == 1 and "not a LUT file" in capsys.readouterr().err


def test_extra_columns_through_the_cli(workdir, saved_lut):
    out = workdir / "trace extended.csv"
    assert (
        main(
            track_args(
                workdir, out, "--fps", "40", "--pixel-size-nm", "142", "--extended", lut=saved_lut
            )
        )
        == 0
    )
    header = out.read_text(encoding="utf-8").splitlines()[0]
    assert header == "frame,x_px,y_px,z_um,time_s,x_nm,y_nm,z_discrete_um,lut_index,flags"


def test_module_entry_point_in_a_subprocess(workdir, saved_lut):
    run = subprocess.run(
        [sys.executable, "-m", "magnetic_tweezer_tracking", "--help"],
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
    )
    assert run.returncode == 0 and "track" in run.stdout
    run = subprocess.run(
        [sys.executable, "-m", "magnetic_tweezer_tracking", "track"],
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
    )
    assert run.returncode == 2


def test_installed_console_script():
    """The command installed with this interpreter, not another copy found on PATH."""
    scripts = Path(sysconfig.get_path("scripts"))
    names = ("magnetic-tweezer-track.exe", "magnetic-tweezer-track")
    exe = next((scripts / n for n in names if (scripts / n).is_file()), None)
    if exe is None:
        pytest.skip("console script not installed with this interpreter")
    run = subprocess.run(
        [str(exe), "--version"], capture_output=True, text=True, stdin=subprocess.DEVNULL
    )
    assert run.returncode == 0 and __version__ in run.stdout
