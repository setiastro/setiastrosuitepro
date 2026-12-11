# tests/tool_layer/test_background_neutral_mask.py
"""Background Neutralization blends through the mask exactly as it always did (see _legacy_mask_cases)."""
from __future__ import annotations

import numpy as np
import pytest

import _legacy_mask_cases as lm
from test_dialog_apply_colour_group import (  # noqa: F401  (fixtures + harness)
    Rig, _bn_dialog, _bn_image, _click, _dispose, _headless, app, boxes, _no_modal_boxes)

RECT = [0.25, 0.25, 0.25, 0.25]
PRESET = {"mode": "rect", "rect_norm": RECT}
CASES = ["opacity", "uint8"]      # a mask of another size never worked in this tool


def _image():
    img = _bn_image()
    assert img.shape[:2] == (lm.H, lm.W)
    return img


@pytest.mark.parametrize("case", CASES)
def test_headless_and_command_line_path(app, boxes, case):
    img = _image()
    plain = np.array(_headless("background_neutral", PRESET, img).doc.image, copy=True)
    rig = Rig(img)
    lm.set_mask(rig.doc, case)
    from setiastro.saspro import backgroundneutral
    backgroundneutral.apply_background_neutral_to_doc(rig.doc, PRESET)
    np.testing.assert_array_equal(rig.doc.image, lm.old_blend(img, plain, case))
    # the run function the command line and shortcuts call
    from setiastro.saspro import process_cli
    rig2 = Rig(img)
    lm.set_mask(rig2.doc, case)
    t = process_cli.TOOLS["background_neutral"]
    ctx = process_cli._RunContext(rig2.doc, quiet=True)
    t.run(rig2.doc, process_cli.build_preset(t, PRESET, {p.key: None for p in t.params}), ctx)
    np.testing.assert_array_equal(rig2.doc.image, lm.old_blend(img, plain, case))


@pytest.mark.parametrize("case", CASES)
def test_dialog_apply(app, boxes, case):
    from setiastro.saspro import backgroundneutral as new
    img = _image()
    ref = Rig(img)
    d0 = _bn_dialog(new, ref, RECT)
    _click(d0, "Apply Neutralization")
    plain = np.array(ref.doc.image, copy=True)
    rig = Rig(img)
    lm.set_mask(rig.doc, case)
    dlg = _bn_dialog(new, rig, RECT)
    _click(dlg, "Apply Neutralization")
    app.processEvents()
    np.testing.assert_array_equal(rig.doc.image, lm.old_blend(img, plain, case))
    _dispose(app, dlg)
    _dispose(app, d0)
