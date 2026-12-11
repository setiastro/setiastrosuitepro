# tests/tool_layer/test_abe_manual_points.py
"""ABE with manual sample points (`process abe --points`, preset key `manual_points`)
crashed with NameError after the engine moved out of abe.py. Poly and RBF are covered."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from setiastro.saspro import tool_cores  # noqa: E402,F401
from setiastro.saspro.ops.tool_registry import TOOLS, ToolContext  # noqa: E402


def _img():
    rng = np.random.default_rng(3)
    h, w = 120, 160
    grad = (0.03 * np.linspace(0, 1, w, dtype=np.float32))[None, :, None]
    return np.clip(0.05 + grad + 0.003 * rng.standard_normal((h, w, 3)), 0, 1).astype(np.float32)


@pytest.mark.parametrize("rbf", [False, True])
def test_abe_with_manual_points_runs(rbf):
    pts = [[20, 20], [140, 25], [30, 100], [130, 105], [80, 60]]
    spec = TOOLS["abe"]
    out = spec.core(_img(), {"manual_points": pts, "rbf": rbf}, ToolContext())
    assert out.shape == _img().shape and np.isfinite(out).all()


def test_scale_points_helper_is_shared():
    from setiastro.saspro import abe, abe_engine
    assert abe._scale_points_to_small is abe_engine._scale_points_to_small
    got = abe_engine._scale_points_to_small(np.array([[100, 50]]), (100, 200), (50, 100))
    assert got.tolist() == [[50, 25]]
