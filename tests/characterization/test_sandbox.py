# tests/characterization/test_sandbox.py
"""The conftest sandbox is live during the run (it is removed and undone at the end)."""
from __future__ import annotations

import os
from pathlib import Path


def test_per_user_locations_point_at_the_scratch_sandbox():
    home = Path(os.environ["HOME"])
    assert home.name.startswith("saspro-char-") and home.is_dir()
    for name in ("XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_CACHE_HOME"):
        assert Path(os.environ[name]).parent == home
    assert os.environ["QT_QPA_PLATFORM"] == "offscreen"
