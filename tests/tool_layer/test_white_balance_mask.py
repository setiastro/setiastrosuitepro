# tests/tool_layer/test_white_balance_mask.py
"""White Balance blends through the mask exactly as it always did (see _legacy_mask_cases)."""
from __future__ import annotations

import numpy as np
import pytest

import _legacy_mask_cases as lm
from test_dialog_apply_colour_group import (  # noqa: F401  (fixtures + harness)
    Rig, _click, _dispose, _headless, _rgb, _wb_dialog, app, boxes, _no_modal_boxes)

PRESET = {"mode": "manual", "r_gain": 1.2, "g_gain": 1.0, "b_gain": 0.9}
CASES = ["opacity", "uint8"]      # a mask of another size never worked in this tool


def _image():
    img = _rgb(h=lm.H, w=lm.W, seed=7)
    return np.clip(img * np.array([1.3, 1.0, 0.8], np.float32), 0, 1).astype(np.float32)


@pytest.mark.parametrize("case", CASES)
def test_headless_and_command_line_path(app, boxes, case):
    img = _image()
    plain = np.array(_headless("white_balance", PRESET, img).doc.image, copy=True)
    rig = Rig(img)
    lm.set_mask(rig.doc, case)
    from setiastro.saspro import whitebalance
    whitebalance.apply_white_balance_to_doc(rig.doc, PRESET)
    np.testing.assert_array_equal(rig.doc.image, lm.old_blend(img, plain, case))
    from setiastro.saspro import process_cli
    rig2 = Rig(img)
    lm.set_mask(rig2.doc, case)
    t = process_cli.TOOLS["white_balance"]
    ctx = process_cli._RunContext(rig2.doc, quiet=True)
    t.run(rig2.doc, process_cli.build_preset(t, PRESET, {p.key: None for p in t.params}), ctx)
    np.testing.assert_array_equal(rig2.doc.image, lm.old_blend(img, plain, case))


@pytest.mark.parametrize("case", CASES)
def test_dialog_apply(app, boxes, case):
    from setiastro.saspro import whitebalance as new
    img = _image()
    ref = Rig(img)
    d0 = _wb_dialog(new, ref, PRESET)
    _click(d0, "Apply")
    plain = np.array(ref.doc.image, copy=True)
    rig = Rig(img)
    lm.set_mask(rig.doc, case)
    dlg = _wb_dialog(new, rig, PRESET)
    _click(dlg, "Apply")
    app.processEvents()
    np.testing.assert_array_equal(rig.doc.image, lm.old_blend(img, plain, case))
    _dispose(app, dlg)
    _dispose(app, d0)
