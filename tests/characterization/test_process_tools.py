# tests/characterization/test_process_tools.py
"""
Every `process` tool, through the public command line, on one fixed frame.
The output image is fingerprinted and compared with the stored value.
"""
from __future__ import annotations

import json

import numpy as np
import pytest
from astropy.io import fits

import _support
from _cases import CASES, all_cases
from setiastro.saspro import cli, process_cli

IDS = [f"{t}:{n}" for t, n, _ in all_cases()]


def test_cases_cover_every_tool():
    assert set(CASES) == set(process_cli.TOOLS)


def run_cli(tool, preset, src, dst, *extra):
    argv = ["process", tool, "-i", str(src), "-o", str(dst), "-q", "--seed", "0",
            "--preset", json.dumps(preset), *extra]
    return cli.main(argv)


@pytest.mark.parametrize("tool,name,preset", all_cases(), ids=IDS)
def test_tool_output(golden, sample_fits, tmp_path, tool, name, preset):
    out = tmp_path / "out.fits"
    assert run_cli(tool, preset, sample_fits, out) == 0
    img = fits.getdata(out)
    assert img.dtype.kind == "f" and np.isfinite(img).all()
    golden.check(f"{tool}:{name}", _support.fingerprint(img))


@pytest.mark.parametrize("tool,name,preset", [c for c in all_cases() if c[0] in
                                              ("stat_stretch", "abe", "white_balance", "background_neutral")],
                         ids=lambda v: v if isinstance(v, str) else None)
def test_same_seed_repeats_exactly(sample_fits, tmp_path, tool, name, preset):
    a, b = tmp_path / "a.fits", tmp_path / "b.fits"
    run_cli(tool, preset, sample_fits, a)
    run_cli(tool, preset, sample_fits, b)
    assert np.array_equal(fits.getdata(a), fits.getdata(b))


def test_mask_tools_save_their_mask(golden, sample_fits, tmp_path):
    for tool in [t for t, v in process_cli.TOOLS.items() if v.mask]:
        out, mask = tmp_path / f"{tool}.fits", tmp_path / f"{tool}_mask.fits"
        assert run_cli(tool, {}, sample_fits, out, "--save-mask", str(mask)) == 0
        golden.check(f"mask:{tool}", _support.fingerprint(fits.getdata(mask)))


def test_pipeline_matches_single_steps(sample_fits, tmp_path):
    one, two, both = tmp_path / "1.fits", tmp_path / "2.fits", tmp_path / "3.fits"
    run_cli("pedestal", {}, sample_fits, one)
    run_cli("stat_stretch", {}, one, two)
    steps = json.dumps([{"command_id": "pedestal"}, {"command_id": "stat_stretch"}])
    rc = cli.main(["process", "pipeline", "-i", str(sample_fits), "-o", str(both), "-q",
                   "--steps", steps])
    assert rc == 0
    assert np.allclose(fits.getdata(two), fits.getdata(both), atol=1e-5)


def test_errors_and_exit_codes(sample_fits, tmp_path, capsys):
    out = tmp_path / "o.fits"
    assert cli.main(["process", "nonexistent", "-i", str(sample_fits), "-o", str(out)]) == 2
    assert cli.main(["process", "levels", "-i", str(tmp_path / "missing.fits"), "-o", str(out), "-q"]) != 0
    assert cli.main(["process", "levels", "-i", str(sample_fits), "-o", str(out), "-q",
                     "--preset", "[1]"]) == 2
    assert not out.exists()
    capsys.readouterr()


def test_refuses_to_overwrite(sample_fits, tmp_path):
    out = tmp_path / "o.fits"
    assert run_cli("levels", {"black": 0.01}, sample_fits, out) == 0
    first = out.read_bytes()
    assert run_cli("levels", {"black": 0.2}, sample_fits, out) != 0
    assert out.read_bytes() == first
    assert run_cli("levels", {"black": 0.2}, sample_fits, out, "--overwrite") == 0
    assert out.read_bytes() != first
