# tests/characterization/conftest.py
"""
Characterization harness for the SASpro tool surface.

These tests pin what the program does TODAY (the `process` tools, the `cc`
and `solve` commands, and the CLI dispatch in cli.py) so the same files can be
run again after the tool-layer refactor. A refactor that keeps them green has
not changed behaviour; one that turns them red says exactly which tool moved.

Refresh the stored values only on purpose:

    pytest tests/characterization --update-golden
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

# The sandbox is set up in pytest_configure, which runs before the test modules
# (and so Qt and SASpro) are imported, and undone in pytest_unconfigure. The solve
# command copies the user's real QSettings, so every per-user location points at a
# scratch folder: a test run must never read or write the real configuration.
_SRC = str(Path(__file__).resolve().parents[2] / "src")
_ENV_NAMES = ("XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_CACHE_HOME", "HOME",
              "QT_QPA_PLATFORM", "SASPRO_INSTANCE")
_state: dict = {}


def pytest_configure(config):
    if _state:
        return
    sandbox = Path(tempfile.mkdtemp(prefix="saspro-char-"))
    for name in ("config", "data", "cache"):
        (sandbox / name).mkdir()
    _state["sandbox"] = sandbox
    _state["env"] = {k: os.environ.get(k) for k in _ENV_NAMES}
    _state["path"] = list(sys.path)
    os.environ["XDG_CONFIG_HOME"] = str(sandbox / "config")
    os.environ["XDG_DATA_HOME"] = str(sandbox / "data")
    os.environ["XDG_CACHE_HOME"] = str(sandbox / "cache")
    os.environ["HOME"] = str(sandbox)
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    os.environ.pop("SASPRO_INSTANCE", None)
    sys.path.insert(0, _SRC)


def pytest_unconfigure(config):
    if not _state:
        return
    for k, v in _state["env"].items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    sys.path[:] = _state["path"]
    shutil.rmtree(_state["sandbox"], ignore_errors=True)
    _state.clear()


import pytest

import _support

GOLDEN_DIR = Path(__file__).parent / "golden"


def pytest_addoption(parser):
    parser.addoption(
        "--update-golden", action="store_true", default=False,
        help="Rewrite tests/characterization/golden/*.json from the current code.",
    )


class Golden:
    """One JSON file of expected values, keyed by case id."""

    def __init__(self, name: str, update: bool):
        self.path = GOLDEN_DIR / f"{name}.json"
        self.update = update
        self.data: dict = {}
        self.dirty = False
        if self.path.exists():
            self.data = json.loads(self.path.read_text())

    def check(self, key: str, actual):
        actual = json.loads(json.dumps(actual, default=_support.json_default))
        if self.update:
            self.data[key] = actual
            self.dirty = True
            return
        if key not in self.data:
            pytest.fail(
                f"no stored value for {key!r} in {self.path.name}. If this case is "
                f"new, record it with: pytest tests/characterization --update-golden")
        _support.assert_matches(actual, self.data[key], where=key)

    def save(self):
        if self.update and self.dirty:
            GOLDEN_DIR.mkdir(exist_ok=True)
            self.path.write_text(json.dumps(self.data, indent=1, sort_keys=True) + "\n")


@pytest.fixture(scope="module")
def golden(request):
    name = request.module.__name__.rsplit(".", 1)[-1].removeprefix("test_")
    g = Golden(name, request.config.getoption("--update-golden"))
    yield g
    g.save()


@pytest.fixture(scope="session")
def sample_fits(tmp_path_factory) -> Path:
    """The one deterministic RGB frame every image test starts from."""
    from astropy.io import fits
    path = tmp_path_factory.mktemp("frames") / "sample.fits"
    fits.PrimaryHDU(_support.synthetic_rgb()).writeto(path)
    return path


@pytest.fixture(scope="session")
def sample_array():
    return _support.synthetic_rgb()

