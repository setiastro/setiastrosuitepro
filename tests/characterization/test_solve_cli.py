# tests/characterization/test_solve_cli.py
"""
`solve`: the command line around the solver. The solver itself is replaced by
a stub that returns a fixed WCS, so these pin everything SASpro does before and
after it: option validation, the settings handed to the solver, the files
written and the exit codes. No catalogues, ASTAP or network needed.
"""
from __future__ import annotations

import json

import pytest
from astropy.io import fits

from setiastro.saspro import plate_solve_cli


def _solved_header() -> fits.Header:
    h = fits.Header()
    for k, v in {"WCSAXES": 2, "CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN", "CRPIX1": 64.5,
                 "CRPIX2": 48.5, "CRVAL1": 150.0, "CRVAL2": 2.0, "CD1_1": -2.7778e-4,
                 "CD1_2": 0.0, "CD2_1": 0.0, "CD2_2": 2.7778e-4, "RADESYS": "ICRS",
                 "EQUINOX": 2000.0, "SOLVRMS": 0.42, "SOLVNSTR": 150, "SOLVSRC": "gaia"}.items():
        h[k] = v
    return h


@pytest.fixture
def solver(monkeypatch):
    seen = {"calls": 0}

    def fake(parent, settings, image, seed_header, *a, **k):
        seen["calls"] += 1
        seen["settings"] = {key: settings.value(key) for key in (
            "plate_solver/preference", "plate_solver/blind_quads", "plate_solver/force_blind",
            "plate_solver/pointing_only", "astap/seed_mode", "astap/manual_ra", "astap/manual_dec",
            "astap/manual_scale_arcsec", "astap/seed_radius_mode", "astap/seed_radius_value")}
        seen["shape"] = tuple(image.shape)
        if seen.get("fail"):
            return False, "no stars found"
        return True, _solved_header()

    monkeypatch.setattr("setiastro.saspro.plate_solver._solve_numpy_with_fallback", fake)
    return seen


def run(*argv):
    return plate_solve_cli.main(["--stretch-backend", "numpy", *map(str, argv)])


def _json_from(stdout: str):
    return json.loads(stdout[stdout.index("{"):])


def test_json_summary(golden, solver, sample_fits, tmp_path, capsys):
    assert run("-i", sample_fits, "-o", tmp_path / "s.fits", "--json") == 0
    rec = _json_from(capsys.readouterr().out)
    rec.pop("input"), rec.pop("output")
    golden.check("json_summary", rec)


def test_json_stdout_has_no_loader_chatter(solver, sample_fits, tmp_path, capsys):
    """The image loader's 'Loading ...' lines go to stderr, not into the --json output."""
    assert run("-i", sample_fits, "-o", tmp_path / "s.fits", "--json") == 0
    cap = capsys.readouterr()
    assert "Loading" not in cap.out
    assert "Loading" in cap.err


def test_json_stdout_without_output_file_is_pure_json(solver, sample_fits, capsys):
    """With nothing saved there is nothing else to print: stdout is exactly one JSON document."""
    assert run("-i", sample_fits, "--ini-only", "--ini-path", sample_fits.with_suffix(".ini"), "--json") == 0
    json.loads(capsys.readouterr().out)


def test_json_stdout_with_output_file_is_pure_json(solver, sample_fits, tmp_path, capsys):
    assert run("-i", sample_fits, "-o", tmp_path / "s.fits", "--json") == 0
    json.loads(capsys.readouterr().out)


def test_output_carries_the_solution(solver, sample_fits, tmp_path):
    out = tmp_path / "s.fits"
    assert run("-i", sample_fits, "-o", out, "--quiet") == 0
    h = fits.getheader(out)
    assert h["CRVAL1"] == pytest.approx(150.0) and h["CTYPE1"] == "RA---TAN"
    assert "FILE_PATH" not in h


def test_wcs_only_writes_just_the_sidecar(solver, sample_fits, tmp_path):
    side = tmp_path / "frame.wcs"
    before = sample_fits.read_bytes()
    assert run("-i", sample_fits, "--wcs-only", "--wcs-path", side, "--quiet") == 0
    assert side.exists() and fits.getheader(side)["CRVAL2"] == pytest.approx(2.0)
    assert sample_fits.read_bytes() == before


def test_ini_for_success_and_failure(solver, sample_fits, tmp_path):
    ini = tmp_path / "r.ini"
    assert run("-i", sample_fits, "--ini-only", "--ini-path", ini, "--quiet") == 0
    assert "PLTSOLVD=T" in ini.read_text()
    solver["fail"] = True
    bad = tmp_path / "bad.ini"
    assert run("-i", sample_fits, "--ini-only", "--ini-path", bad, "--quiet") == 1
    text = bad.read_text()
    assert "PLTSOLVD=F" in text and "no stars found" in text


def test_in_place_rewrites_the_input(solver, sample_fits, tmp_path):
    work = tmp_path / "w.fits"
    work.write_bytes(sample_fits.read_bytes())
    assert run("-i", work, "--in-place", "--quiet") == 0
    assert fits.getheader(work)["CRVAL1"] == pytest.approx(150.0)


def test_batch(solver, sample_fits, tmp_path, capsys):
    src, dst = tmp_path / "in", tmp_path / "out"
    src.mkdir()
    for n in ("a", "b"):
        (src / f"{n}.fits").write_bytes(sample_fits.read_bytes())
    (src / "notes.txt").write_text("not an image")
    assert run("-i", src, "-o", dst, "--batch", "--quiet") == 0
    assert sorted(p.name for p in dst.iterdir()) == ["a_plate_solved.fits", "b_plate_solved.fits"]
    assert solver["calls"] == 2


def test_flags_become_solver_settings(golden, solver, sample_fits, tmp_path):
    assert run("-i", sample_fits, "-o", tmp_path / "s.fits", "--quiet", "--solver", "astap", "--no-blind",
               "--force-blind", "--pointing", "--ra", "10.685", "--dec", "41.269",
               "--scale", "1.5", "--radius", "3") == 0
    s = solver["settings"]
    # RA is given in degrees but stored in hours: the dialog's parser guesses
    # hours vs degrees, and degrees below 24 used to be multiplied by 15 again.
    assert float(s["astap/manual_ra"]) == pytest.approx(10.685 / 15.0)
    golden.check("settings_from_flags", {k: str(v) for k, v in s.items()})


def test_default_settings(golden, solver, sample_fits, tmp_path):
    assert run("-i", sample_fits, "-o", tmp_path / "s.fits", "--quiet") == 0
    golden.check("settings_default", {k: str(v) for k, v in solver["settings"].items()})


@pytest.mark.parametrize("argv", [
    ["-i", "x", "--ra", "1"],
    ["-i", "x"],
    ["-i", "x", "-o", "y", "--in-place"],
    ["-i", "x", "--wcs-only", "-o", "y"],
    ["--solver", "bogus", "-i", "x", "-o", "y"],
    [],
])
def test_usage_errors_exit_2(solver, argv):
    with pytest.raises(SystemExit) as e:
        run(*argv)
    assert e.value.code == 2
    assert solver["calls"] == 0


def test_missing_input_and_directory_without_batch(solver, tmp_path, capsys):
    assert run("-i", tmp_path / "nope.fits", "-o", tmp_path / "o.fits") == 2
    assert run("-i", tmp_path, "-o", tmp_path / "o.fits") == 2
    assert solver["calls"] == 0


def test_failed_solve_exits_1_and_writes_nothing(solver, sample_fits, tmp_path):
    solver["fail"] = True
    out = tmp_path / "s.fits"
    assert run("-i", sample_fits, "-o", out, "--quiet") == 1
    assert not out.exists()
