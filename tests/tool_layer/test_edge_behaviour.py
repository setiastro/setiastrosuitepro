# tests/tool_layer/test_edge_behaviour.py
"""
Behaviour that CHANGED at the edges when tools moved onto the tool layer. These are
decisions, written down: if one of them is reverted on purpose, change the test with it.
The first two are shared by every tool; each tool's commit adds the tests of its own edge cases.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from setiastro.saspro import tool_cores  # noqa: E402,F401
from setiastro.saspro.ops.tool_registry import TOOLS, ToolContext, ToolFailed  # noqa: E402


def _img():
    rng = np.random.default_rng(1)
    return (0.02 + 0.02 * rng.random((40, 48, 3))).astype(np.float32)


def test_stat_stretch_values_snap_to_the_dialog_grid():
    spec = TOOLS["stat_stretch"]
    a = spec.core(_img(), {"target_median": 0.30049, "blackpoint_sigma": 5.004}, ToolContext())
    b = spec.core(_img(), {"target_median": 0.300, "blackpoint_sigma": 5.00}, ToolContext())
    assert np.array_equal(a, b)


def test_source_float_scales_integer_documents():
    """Headless paths read documents through source_float: integer images become [0,1]."""
    from setiastro.saspro.ops.apply_result import source_float
    out = source_float((np.arange(12, dtype=np.uint16).reshape(3, 4) * 5000))
    assert out.dtype == np.float32 and 0.0 <= out.min() and out.max() <= 1.0
    big = np.full((2, 2), 10.0, np.float32)
    assert source_float(big).max() == pytest.approx(1.0)       # maximum above 5 is divided out
    mid = np.full((2, 2), 3.0, np.float32)
    assert source_float(mid).max() == pytest.approx(3.0)       # between 1 and 5 is left alone


def test_active_mask_reader_rules():
    """Layer opacity is applied, integer masks scale by dtype max, 3-channel masks use luma."""
    from types import SimpleNamespace
    from setiastro.saspro.ops.apply_result import active_mask_array
    layer = SimpleNamespace(data=np.full((4, 4), 255, np.uint8), opacity=0.5)
    doc = SimpleNamespace(image=np.zeros((4, 4, 3)), active_mask_id="m", masks={"m": layer})
    assert np.allclose(active_mask_array(doc), 0.5)
    rgb = SimpleNamespace(data=np.ones((4, 4, 3), np.float32), opacity=1.0)
    doc.masks["m"] = rgb
    assert np.allclose(active_mask_array(doc), 1.0, atol=1e-4)
    doc.active_mask_id = None
    assert active_mask_array(doc) is None


def test_star_stretch_values_snap_to_the_dialog_grid():
    """A shortcut value off the dialog's 0.01 grid gives the result of the snapped value."""
    spec = TOOLS["star_stretch"]
    a = spec.core(_img(), {"stretch_factor": 2.004}, ToolContext())
    b = spec.core(_img(), {"stretch_factor": 2.00}, ToolContext())
    assert np.array_equal(a, b)


def test_mono_documents_stay_mono_when_a_core_returns_three_channels():
    from setiastro.saspro.ops.apply_result import apply_result

    class Doc:
        image = np.zeros((4, 4), np.float32)
        got = None

        def apply_edit(self, arr, metadata=None, step_name=None):
            Doc.got = arr

    apply_result(Doc(), np.ones((4, 4, 3), np.float32), spec=TOOLS["levels"], params={})
    assert Doc.got.ndim == 2


def test_curves_unknown_shape_fails_instead_of_linear():
    """Was: a hand-edited preset with an unknown shape silently used a linear curve."""
    with pytest.raises(ToolFailed):
        TOOLS["curves"].core(_img(), {"shape": "no_such_shape"}, ToolContext())
