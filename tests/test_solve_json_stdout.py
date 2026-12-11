# tests/test_solve_json_stdout.py
"""`solve --json`: stdout must be exactly one JSON document (chatter -> stderr)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from astropy.io import fits

SRC = str(Path(__file__).resolve().parents[1] / "src")


def test_solve_json_stdout_is_pure_json(tmp_path):
    d = tmp_path
    img = d / "in.fits"
    fits.PrimaryHDU(np.random.default_rng(0).random((48, 64)).astype("float32")).writeto(img)
    env = dict(os.environ, PYTHONPATH=SRC, QT_QPA_PLATFORM="offscreen",
               HOME=str(d), XDG_CONFIG_HOME=str(d), XDG_DATA_HOME=str(d), XDG_CACHE_HOME=str(d))
    # No catalogues / ASTAP / network configured: the solve fails offline, which
    # is fine; the contract under test is the shape of stdout.
    r = subprocess.run([sys.executable, "-m", "setiastro.saspro", "solve",
                        "-i", str(img), "-o", str(d / "out.fits"), "--json"],
                       capture_output=True, text=True, timeout=240, env=env)
    rec = json.loads(r.stdout)          # raises if anything but JSON is on stdout
    assert rec["input"] == str(img)
    # The loader chatter moved to stderr rather than vanishing; the exact wording
    # is the loader's business, so only assert that something arrived there.
    assert r.stderr.strip()


def _fake_impl(*a, **k):
    # Mimics the bare print() calls of the .ini / sidecar writers.
    print("[solve] .ini re-anchored to the image centre")
    return {"input": "x", "ok": False, "error": "e"}


def test_solve_one_diverts_all_prints_to_stderr_under_json(monkeypatch, capsys, tmp_path):
    from setiastro.saspro import plate_solve_cli as cli
    monkeypatch.setattr(cli, "_solve_one_impl", _fake_impl)
    rec = cli._solve_one(tmp_path / "x.fits", None, None, None,
                         SimpleNamespace(json=True))
    out = capsys.readouterr()
    assert rec["ok"] is False
    assert out.out == ""
    assert "re-anchored" in out.err


def test_solve_one_leaves_stdout_alone_without_json(monkeypatch, capsys, tmp_path):
    from setiastro.saspro import plate_solve_cli as cli
    monkeypatch.setattr(cli, "_solve_one_impl", _fake_impl)
    cli._solve_one(tmp_path / "x.fits", None, None, None,
                   SimpleNamespace(json=False))
    out = capsys.readouterr()
    assert "re-anchored" in out.out
    assert out.err == ""
