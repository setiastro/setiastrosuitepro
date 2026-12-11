# tests/tool_layer/test_curves_replay.py
"""Curves replay (apply_curves_ops) computes with the curves core and commits via apply_result."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.interpolate import PchipInterpolator

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from setiastro.saspro import curve_editor_pro as cep  # noqa: E402
from setiastro.saspro.ops.tool_registry import ToolContext  # noqa: E402
from setiastro.saspro.tool_cores.curves import core  # noqa: E402

MODES = {"K": [(0.0, 0.0), (0.3, 0.45), (0.7, 0.8), (1.0, 1.0)],
         "R": [(0.0, 0.0), (0.5, 0.4), (1.0, 1.0)]}


class _Doc:
    def __init__(self, img, mask=None):
        self.image = img
        self.calls = []
        self.masks = {}
        self.active_mask_id = None
        if mask is not None:
            self.masks = {"m1": SimpleNamespace(data=mask, opacity=1.0, name="half")}
            self.active_mask_id = "m1"

    def apply_edit(self, arr, metadata=None, step_name=None):
        self.calls.append((arr, metadata, step_name))
        self.image = arr


def _old_pipeline(img01, modes, size=65536):
    def lut(ptsN):
        pts = cep._points_norm_to_scene(ptsN)
        xs = np.array([p[0] for p in pts], dtype=np.float64)
        ys = 360.0 - np.array([p[1] for p in pts], dtype=np.float64)
        if np.any(np.diff(xs) <= 0):
            xs += np.linspace(0, 1e-3, len(xs))
        out = PchipInterpolator(xs, ys, extrapolate=True)(np.linspace(0.0, 360.0, size))
        return np.clip(out / 360.0, 0.0, 1.0).astype(np.float32)
    return cep.CurvesDialogPro._apply_all_curves_once(None, img01, {k: lut(v) for k, v in modes.items()})


def _img():
    rng = np.random.default_rng(3)
    return rng.random((24, 32, 3), dtype=np.float32) * 0.9 + 0.02


@pytest.mark.parametrize("masked", [False, True])
def test_replay_matches_core_and_old_pipeline(masked):
    img = _img()
    mask = None
    if masked:
        mask = np.zeros(img.shape[:2], np.float32)
        mask[:, 16:] = 1.0
    doc = _Doc(img.copy(), mask)
    op = {"tool": "curves", "modes": MODES, "lut_size": 65536}
    if masked:
        op["mask"] = {"id": "m1"}
    assert cep.apply_curves_ops(doc, op) is True

    assert len(doc.calls) == 1
    out, meta, step = doc.calls[0]
    assert step == "Curves (Replay)"
    assert meta["step_name"] == "Curves (Replay)"
    assert meta["curves"] == {"modes": ["K", "R"], "lut_size": 65536}
    assert meta["masked"] is masked
    assert meta["mask_id"] == ("m1" if masked else None)

    ref = core(img, {"kind": "curves_multi", "modes": MODES}, ToolContext(is_mono=False))
    old = _old_pipeline(img, MODES)
    if masked:
        m = mask[..., None]
        ref = m * ref + (1 - m) * img
        old = m * old + (1 - m) * img
        assert np.allclose(out[:, :16], img[:, :16], atol=1e-6)
    assert np.allclose(out, ref, atol=1e-5)
    assert np.allclose(out, old, atol=1e-4)
