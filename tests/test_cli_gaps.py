# tests/test_cli_gaps.py
"""CLI gaps: subcommands declared in __main__ must never fall through to the GUI."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

SRC = str(Path(__file__).resolve().parents[1] / "src")


def _run(home, *args, timeout=60):
    home = str(home)
    env = dict(os.environ, PYTHONPATH=SRC, QT_QPA_PLATFORM="offscreen",
               HOME=home, XDG_CONFIG_HOME=home, XDG_DATA_HOME=home, XDG_CACHE_HOME=home)
    return subprocess.run([sys.executable, "-m", "setiastro.saspro", *args],
                          capture_output=True, text=True, timeout=timeout, env=env)


def test_benchmark_does_not_launch_gui(tmp_path):
    # A GUI launch would block until the timeout (TimeoutExpired fails the test).
    r = _run(tmp_path, "benchmark")
    assert r.returncode == 2
    assert "benchmark" in r.stderr and "not available" in r.stderr
    assert len(r.stderr.strip().splitlines()) == 1
    assert r.stdout == ""
