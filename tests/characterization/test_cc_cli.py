# tests/characterization/test_cc_cli.py
"""
`cc`: how each subcommand's options become the preset handed to the engine.
The engine itself (torch models) is replaced by a recorder, so this runs
anywhere and pins the translation the refactor will move.
"""
from __future__ import annotations

import subprocess
import sys

import pytest

from setiastro.saspro import cli

COMMANDS = {
    "sharpen": [],
    "sharpen-tuned": ["--sharpening-mode", "Stellar Only", "--stellar-amount", "0.8",
                      "--nonstellar-amount", "0.2", "--no-auto-psf", "--nonstellar-psf", "4.5",
                      "--sharpen-channels-separately", "--stellar-correct-mode", "correct_sharpen"],
    "correct": [],
    "denoise": [],
    "denoise-tuned": ["--denoise-luma", "0.9", "--denoise-color", "0.1", "--denoise-mode", "luminance",
                      "--separate-channels"],
    "both": [],
    "superres": ["--scale", "3"],
    "satellite": [],
    "darkstar": [],
}


@pytest.fixture
def captured(monkeypatch):
    got = {}

    def fake(inp, out, preset, progress_cb=None, **kw):
        got.update(inp=inp, out=out, preset=preset, progress=progress_cb is not None)
    monkeypatch.setattr("setiastro.saspro.cosmicclarity_headless.run_cosmicclarity_on_file", fake)
    return got


@pytest.mark.parametrize("case", sorted(COMMANDS))
def test_preset_for_command(golden, captured, case):
    cmd = case.split("-")[0]
    assert cli.main(["cc", cmd, "-i", "in.fits", "-o", "out.fits", *COMMANDS[case]]) == 0
    assert captured["inp"].endswith("in.fits") and captured["out"].endswith("out.fits")
    assert captured["progress"] is True
    golden.check(case, captured["preset"])


def test_engine_error_exits_2(monkeypatch, capsys):
    def boom(*a, **k):
        raise RuntimeError("model files missing")
    monkeypatch.setattr("setiastro.saspro.cosmicclarity_headless.run_cosmicclarity_on_file", boom)
    assert cli.main(["cc", "denoise", "-i", "a", "-o", "b"]) == 2
    assert "model files missing" in capsys.readouterr().err


def test_bad_option_is_a_usage_error():
    with pytest.raises(SystemExit) as e:
        cli.main(["cc", "sharpen", "-i", "a", "-o", "b", "--sharpening-mode", "bogus"])
    assert e.value.code == 2


def test_help_does_not_import_the_engine():
    """Printing help must not pay for torch (cli._run_cc says so on purpose)."""
    code = ("import sys; from setiastro.saspro import cli; "
            "\ntry: cli.main(['cc','sharpen','--help'])\nexcept SystemExit: pass\n"
            "assert 'torch' not in sys.modules and "
            "'setiastro.saspro.cosmicclarity_headless' not in sys.modules")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-400:]
