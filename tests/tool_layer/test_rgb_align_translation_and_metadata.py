# tests/tool_layer/test_rgb_align_translation_and_metadata.py
"""
RGB Align keeps two things the original tool had:
  * the shortcut path's status-bar progress text is translated in the RGBAlignWorker context;
  * its undo entry carries only the step name (no command_id/preset replay marker), whatever
    the path (dialog, shortcut, planet centroid).
"""
from __future__ import annotations

import numpy as np
import pytest

from test_dialog_apply_colour_group import (  # noqa: F401  (fixtures + harness)
    Rig, _align_run, _dispose, _replay, _rgb, app, boxes, _no_modal_boxes)


class _Fake:
    """A translator for the RGBAlignWorker context only."""
    @staticmethod
    def install():
        from PyQt6.QtCore import QCoreApplication, QTranslator

        class T(QTranslator):
            def translate(self, context, source, disambiguation=None, n=-1):
                if context == "RGBAlignWorker":
                    return "XX " + source
                return ""

        t = T()
        QCoreApplication.installTranslator(t)
        return t


def test_shortcut_progress_text_is_translated(app, boxes):
    from PyQt6.QtCore import QCoreApplication
    from setiastro.saspro import rgbalign
    img = _rgb(h=128, w=160, seed=5)
    seen = []
    t = _Fake.install()
    try:
        rgbalign._align_rgb_off_gui(img, model="affine", sep_sigma=3.0, status=seen.append)
    finally:
        QCoreApplication.removeTranslator(t)
    assert seen, "no progress text reached the callback"
    assert all(m.startswith("XX ") for m in seen), seen
    # the arguments are filled in after the translation
    assert any("Red transform = " in m and "{0}" not in m for m in seen), seen


def test_untranslated_progress_text_is_unchanged(app, boxes):
    from setiastro.saspro import rgbalign
    seen = []
    rgbalign._align_rgb_off_gui(_rgb(h=128, w=160, seed=5), model="affine", sep_sigma=3.0, status=seen.append)
    assert "Preparing channels…" in seen and "Aligning Red → Green…" in seen and seen[-1] == "Done."


@pytest.mark.parametrize("model", ["affine", "edge"])
def test_headless_edit_has_no_replay_marker(app, boxes, model):
    from setiastro.saspro import rgbalign
    img = _rgb(h=128, w=160, seed=5)
    rig = Rig(img)
    rgbalign.run_rgb_align_headless(rig.main, rig.doc, {"model": model})
    assert rig.steps == 1 and rig.doc.last_undo_name() == "RGB Align"
    assert _replay(rig) == {}
    assert rig.doc.metadata.get("step_name") == "RGB Align"


def test_dialog_edit_has_no_replay_marker(app, boxes):
    from setiastro.saspro import rgbalign
    img = _rgb(h=128, w=160, seed=5)
    rig = Rig(img)
    dlg = _align_run(app, rgbalign, rig, "affine", False)
    assert rig.steps == 1 and rig.doc.last_undo_name() == "RGB Align"
    assert _replay(rig) == {}
    _dispose(app, dlg)


def test_planet_centroid_edit_has_no_replay_marker(app, boxes):
    from setiastro.saspro import rgbalign
    img = np.zeros((96, 128, 3), np.float32)
    yy, xx = np.mgrid[0:96, 0:128].astype(np.float32)
    for c, (cx, cy) in enumerate([(60, 46), (64, 48), (67, 50)]):
        img[..., c] = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * 8.0 ** 2))
    rig = Rig(img)
    rgbalign.run_rgb_align_headless(rig.main, rig.doc, {"model": "planet-centroid"})
    assert rig.steps == 1 and rig.doc.last_undo_name() == "RGB Align"
    assert _replay(rig) == {}
