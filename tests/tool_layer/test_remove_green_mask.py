# tests/tool_layer/test_remove_green_mask.py
"""Remove Green blends through the mask exactly as it always did (see _legacy_mask_cases)."""
from __future__ import annotations

import numpy as np
import pytest

import _legacy_mask_cases as lm
from test_dialog_apply_colour_group import (  # noqa: F401  (fixtures + harness)
    RG_PRESETS, Rig, _click, _dispose, _headless, _rg_dialog, _rgb, _star_green, app, boxes, _no_modal_boxes)

PRESET = RG_PRESETS[0]
CASES = ["opacity", "uint8", "half_size"]


def _image():
    img = _star_green(_rgb(h=lm.H, w=lm.W))
    assert img.shape[:2] == (lm.H, lm.W)
    return img


def _plain(img):
    return np.array(_headless("remove_green", PRESET, img).doc.image, copy=True)


@pytest.mark.parametrize("case", CASES)
def test_headless_and_command_line_path(app, boxes, case):
    img = _image()
    plain = _plain(img)
    assert not np.allclose(plain, img, atol=1e-3)
    from setiastro.saspro import remove_green
    rig = Rig(img)
    lm.set_mask(rig.doc, case)
    remove_green.remove_green_headless(rig.doc, amount=PRESET["amount"], mode=PRESET["mode"],
                                       preserve_lightness=PRESET["preserve_lightness"],
                                       channel=PRESET["channel"])
    np.testing.assert_array_equal(rig.doc.image, lm.old_blend(img, plain, case, resize=True))
    # the run function the command line and shortcuts call
    from setiastro.saspro import process_cli
    rig2 = Rig(img)
    lm.set_mask(rig2.doc, case)
    t = process_cli.TOOLS["remove_green"]
    ctx = process_cli._RunContext(rig2.doc, quiet=True)
    t.run(rig2.doc, process_cli.build_preset(t, PRESET, {p.key: None for p in t.params}), ctx)
    np.testing.assert_array_equal(rig2.doc.image, lm.old_blend(img, plain, case, resize=True))


@pytest.mark.parametrize("case", CASES)
def test_dialog_apply(app, boxes, case):
    from setiastro.saspro import remove_green as new
    img = _image()
    plain = _plain(img)
    rig = Rig(img)
    lm.set_mask(rig.doc, case)
    dlg = _rg_dialog(new, rig, PRESET)
    _click(dlg, "Apply")
    app.processEvents()
    np.testing.assert_array_equal(rig.doc.image, lm.old_blend(img, plain, case, resize=True))
    _dispose(app, dlg)
