# tests/tool_layer/test_dialog_apply_stretch_group.py
"""
Drive the REAL dialogs (offscreen) of stat_stretch, star_stretch, levels,
pedestal, curves and satchroma through their own Apply, and compare with the
shared core path (`run_core_on_document`, what shortcuts and the command line
run). Per dialog and preset:

  * exactly one new undo step, named as the headless path (golden
    apply_contract.json) names it;
  * the dialog does not raise and closes (levels stays open and resets itself);
  * the document pixels equal the headless result (atol 1e-5), also with an
    active mask (left half affected, right half protected);
  * the window bookkeeping the old dialog did (console line, replay record).

Curves is the exception: the dialog keeps its own cached pipeline (`_apply_all_curves_once`
with 65536-entry LUTs) for Apply, live preview, histogram and the full-resolution worker, and
only the headless / shortcut / command-line / replay paths use the shared core. The curves tests
pin the dialog against that pipeline (computed in the test), not against the core.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pytest
import _watchdog  # noqa: E402

_watchdog.start()

# A test run must never touch the real per-user Qt settings (dialogs save geometry).
if "saspro-char-" not in os.environ.get("HOME", ""):
    _sb = Path(tempfile.mkdtemp(prefix="saspro-dlg-"))
    for _n in ("config", "data", "cache"):
        (_sb / _n).mkdir()
    os.environ["XDG_CONFIG_HOME"] = str(_sb / "config")
    os.environ["XDG_DATA_HOME"] = str(_sb / "data")
    os.environ["XDG_CACHE_HOME"] = str(_sb / "cache")
    os.environ["HOME"] = str(_sb)
os.environ["QT_QPA_PLATFORM"] = "offscreen"
os.environ.pop("SASPRO_INSTANCE", None)

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "src"))
sys.path.insert(0, str(_ROOT / "tests" / "characterization"))

import _support  # noqa: E402

GOLDEN = json.loads((_ROOT / "tests/characterization/golden/apply_contract.json").read_text())

# The curves dialog's own pipeline vs the core on simple presets (measured on the synthetic frame:
# 2.6e-05 for one S-curve on K, 9.6e-05 for K + R + B + Saturation). Combined Lab modes differ by
# up to 0.17 and are pinned against the dialog pipeline below.
CURVES_BOUND_SIMPLE = 1e-4
CURVES_BOUND_MULTI = 5e-4
DLG_ATOL = 1e-4   # dialog vs the test-built LUT pipeline (the editor builds the active curve itself: 1.4e-5)


# ── scaffolding ─────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def env():
    from setiastro.saspro import process_cli
    app = process_cli._ensure_app()
    return app, process_cli._RunContext.doc_manager()


def _frame() -> np.ndarray:
    """The synthetic frame, channels last (what a loaded document holds)."""
    return np.ascontiguousarray(np.moveaxis(_support.synthetic_rgb(), 0, -1)).astype(np.float32)


def _new_doc(dm, label, mask=False, mono=False):
    from setiastro.saspro.masks_core import MaskLayer
    doc = dm.open_array(_frame()[..., 1].copy() if mono else _frame(), {}, label)
    doc._meta_log = log = []
    _orig = doc.apply_edit

    def _spy(arr, metadata=None, step_name=None, **kw):
        log.append(dict(metadata or {}))
        return _orig(arr, metadata=metadata, step_name=step_name, **kw)
    doc.apply_edit = _spy
    if mask:
        h, w = doc.image.shape[:2]
        m = np.zeros((h, w), np.float32)
        m[:, : w // 2] = 1.0
        doc.masks["m1"] = MaskLayer(id="m1", name="half", data=m)
        doc.active_mask_id = "m1"
    return doc


class _FakeView:
    def __init__(self):
        self.autostretch_enabled = True
        self.stopped = False

    def set_autostretch(self, on):
        self.autostretch_enabled = bool(on)
        self.stopped = not on


class _FakeSub:
    def __init__(self, view):
        self._v = view

    def widget(self):
        return self._v


class _FakeMdi:
    def __init__(self, view):
        self._sub = _FakeSub(view)

    def activeSubWindow(self):
        return self._sub

    def subWindowList(self):
        return [self._sub]


_STUBS = []


@pytest.fixture(autouse=True)
def _drop_stubs():
    yield
    from PyQt6 import sip
    while _STUBS:
        w = _STUBS.pop()
        if not sip.isdeleted(w):
            sip.delete(w)


def _make_stub(dm):
    """A main-window stand-in: doc managers, console, replay record, an mdi with one stretched view."""
    from PyQt6.QtWidgets import QWidget

    class _Main(QWidget):
        def __init__(self):
            super().__init__()
            self.doc_manager = dm
            self.docman = dm
            self.logs = []
            self.remembered = []
            self.view = _FakeView()
            self.mdi = _FakeMdi(self.view)

        def _log(self, msg):
            self.logs.append(str(msg))

        def remember_last_headless_command(self, command_id, preset=None, description=""):
            self.remembered.append((command_id, dict(preset or {})))

        def _remember_last_headless_command(self, command_id, preset=None, description=""):
            self.remember_last_headless_command(command_id, preset, description)

    w = _Main()
    _STUBS.append(w)
    return w


def _wait(cond, timeout=30.0):
    from PyQt6.QtTest import QTest
    from PyQt6.QtWidgets import QApplication
    t0 = time.time()
    while time.time() - t0 < timeout:
        QApplication.processEvents()
        if cond():
            return True
        QTest.qWait(20)
    QApplication.processEvents()
    return cond()


def _headless(dm, tool, preset, label, mask, dialog_masks=False):
    """
    What the shared core path gives for `preset` on the same frame.

    stat_stretch's spec blends the active mask itself. star_stretch, pedestal,
    levels and curves have never blended it on the shortcut / command-line path
    (honors_mask=False: only their dialogs do), so for those the expected masked
    result is the unmasked headless result blended with the mask here
    (`dialog_masks=True`).
    """
    from setiastro.saspro.ops.apply_result import run_core_on_document
    from setiastro.saspro.ops.tool_registry import TOOLS, ToolContext
    doc = _new_doc(dm, f"hl-{label}", mask and not dialog_masks)
    np.random.seed(0)
    run_core_on_document(TOOLS[tool], doc, dict(preset), ToolContext())
    if mask and dialog_masks:
        w = doc.image.shape[1]
        src = _frame()
        out = np.array(doc.image, copy=True)
        out[:, w // 2:] = src[:, w // 2:]
        doc.image = out
    return doc


def _gone(dlg):
    from PyQt6 import sip
    return sip.isdeleted(dlg)


# ── stat_stretch ────────────────────────────────────────────────────────────

STAT_TUNED = {"target_median": 0.3, "linked": True, "hdr_compress": True}


@pytest.mark.parametrize("mask", [False, True], ids=["nomask", "mask"])
def test_stat_stretch_dialog_apply(env, mask):
    from setiastro.saspro.stat_stretch import StatisticalStretchDialog
    _, dm = env
    main = _make_stub(dm)
    doc = _new_doc(dm, f"dlg-stat-{mask}", mask)
    depth0 = len(doc.get_undo_stack())
    dlg = StatisticalStretchDialog(main, doc)
    dlg.seed_from_preset(STAT_TUNED)
    dlg.btn_apply.click()
    assert _wait(lambda: len(doc.get_undo_stack()) > depth0), "Apply never finished"
    assert _wait(lambda: _gone(dlg)), "dialog did not close"
    assert len(doc.get_undo_stack()) == depth0 + 1

    ref = _headless(dm, "stat_stretch", STAT_TUNED, f"stat-{mask}", mask)
    assert doc.last_undo_name() == ref.last_undo_name()
    if not mask:
        assert doc.last_undo_name() == GOLDEN["stat_stretch:tuned"]["last_undo_name"]
    else:
        assert "masked" in doc.last_undo_name()
    assert np.allclose(doc.image, ref.image, atol=1e-5)
    if mask:   # right half protected
        w = doc.image.shape[1]
        assert np.allclose(doc.image[:, w // 2:], _frame()[:, w // 2:], atol=1e-6)
    assert doc.metadata.get("step_name") == ref.metadata.get("step_name")
    # bookkeeping: stretched view switched off, console line, replay record
    assert main.view.stopped
    assert any(l.startswith("Applied Statistical Stretch") for l in main.logs)
    assert [c for c, _ in main.remembered] == ["stat_stretch"]
    assert len(doc._meta_log) == 1
    assert {"step_name", "command_id", "preset"} <= set(doc._meta_log[0])
# ── star_stretch ────────────────────────────────────────────────────────────

STAR_TUNED = {"stretch_factor": 2.0, "color_boost": 1.3, "scnr_green": True}


@pytest.mark.parametrize("mask", [False, True], ids=["nomask", "mask"])
def test_star_stretch_dialog_apply(env, mask):
    from setiastro.saspro.star_stretch import StarStretchDialog
    _, dm = env
    main = _make_stub(dm)
    doc = _new_doc(dm, f"dlg-star-{mask}", mask)
    depth0 = len(doc.get_undo_stack())
    main.view.document = doc
    dlg = StarStretchDialog(main, doc)
    dlg.seed_from_preset(STAR_TUNED)
    dlg.btn_apply.click()
    assert _wait(lambda: len(doc.get_undo_stack()) > depth0), "Apply never finished"
    assert _wait(lambda: _gone(dlg)), "dialog did not close"
    assert len(doc.get_undo_stack()) == depth0 + 1

    ref = _headless(dm, "star_stretch", STAR_TUNED, f"star-{mask}", mask, dialog_masks=True)
    assert doc.last_undo_name() == ref.last_undo_name() == GOLDEN["star_stretch:tuned"]["last_undo_name"]
    assert np.allclose(doc.image, ref.image, atol=1e-5)
    if mask:
        w = doc.image.shape[1]
        assert np.allclose(doc.image[:, w // 2:], _frame()[:, w // 2:], atol=1e-6)
    assert main.view.stopped                       # display stretch switched off
    assert "Star Stretch: applied to document." in main.logs
    assert [c for c, _ in main.remembered] == ["star_stretch"]
    meta = doc._meta_log[0]      # what the old dialog recorded
    assert {"step_name", "command_id", "preset", "star_stretch", "masked", "mask_id", "mask_name",
            "mask_blend"} <= set(meta)
    assert meta["masked"] is mask and meta["star_stretch"]["stretch_factor"] == 2.0
# ── pedestal ────────────────────────────────────────────────────────────────

PED_TUNED = {"mode": "percentile", "percentile": 1.0, "per_channel": False}


@pytest.mark.parametrize("mask", [False, True], ids=["nomask", "mask"])
def test_pedestal_dialog_apply(env, mask):
    from setiastro.saspro.pedestal import RemovePedestalDialog
    _, dm = env
    main = _make_stub(dm)
    doc = _new_doc(dm, f"dlg-ped-{mask}", mask)
    depth0 = len(doc.get_undo_stack())
    dlg = RemovePedestalDialog(main, doc)
    dlg.seed_from_preset(PED_TUNED)
    dlg.btn_apply.click()
    assert _wait(lambda: len(doc.get_undo_stack()) > depth0), "Apply never finished"
    assert _wait(lambda: _gone(dlg)), "dialog did not close"
    assert len(doc.get_undo_stack()) == depth0 + 1

    ref = _headless(dm, "pedestal", PED_TUNED, f"ped-{mask}", mask, dialog_masks=True)
    assert doc.last_undo_name() == ref.last_undo_name() == GOLDEN["pedestal:tuned"]["last_undo_name"]
    assert np.allclose(doc.image, ref.image, atol=1e-5)
    if mask:
        w = doc.image.shape[1]
        assert np.allclose(doc.image[:, w // 2:], _frame()[:, w // 2:], atol=1e-6)
    assert "Pedestal Removal: applied to document." in main.logs
    assert [c for c, _ in main.remembered] == ["pedestal"]
    meta = doc._meta_log[0]
    assert {"step_name", "command_id", "preset", "bit_depth", "is_mono", "pedestal", "masked", "mask_id",
            "mask_name", "mask_blend"} <= set(meta)
    assert meta["masked"] is mask and meta["pedestal"]["mode"] == "percentile" and meta["pedestal"]["subtracted"]
# ── levels ──────────────────────────────────────────────────────────────────

LEVELS_TUNED = {"black": 0.01, "mid": 0.3, "white": 0.9}


@pytest.mark.parametrize("mask", [False, True], ids=["nomask", "mask"])
def test_levels_dialog_apply(env, mask):
    from setiastro.saspro.histogram_transform_pro import HistogramTransformDialogPro
    _, dm = env
    main = _make_stub(dm)
    main._handle_command_drop = lambda *a, **k: None      # what the dialog looks for to record "replay last"
    main._last_headless_command = None
    doc = _new_doc(dm, f"dlg-levels-{mask}", mask)
    depth0 = len(doc.get_undo_stack())
    dlg = HistogramTransformDialogPro(main, doc)
    dlg.seed_from_preset(LEVELS_TUNED)
    dlg.btn_apply.click()
    assert _wait(lambda: len(doc.get_undo_stack()) > depth0), "Apply never finished"
    assert len(doc.get_undo_stack()) == depth0 + 1

    ref = _headless(dm, "levels", LEVELS_TUNED, f"levels-{mask}", mask, dialog_masks=True)
    assert doc.last_undo_name() == ref.last_undo_name() == GOLDEN["levels:tuned"]["last_undo_name"]
    assert np.allclose(doc.image, ref.image, atol=1e-5)
    if mask:
        w = doc.image.shape[1]
        assert np.allclose(doc.image[:, w // 2:], _frame()[:, w // 2:], atol=1e-6)
    # the dialog stays open for the next adjustment, handles back to identity
    assert not _gone(dlg)
    assert dlg.sp_black.value() == 0.0 and dlg.sp_white.value() == 1.0
    assert main._last_headless_command["command_id"] == "levels"
    assert main._last_headless_command["preset"]["black"] == pytest.approx(0.01)
    assert {"step_name", "command_id", "preset"} <= set(doc._meta_log[0])
    dlg.close()
# ── satchroma ───────────────────────────────────────────────────────────────

SAT_TUNED = {"strength": 1.8}


@pytest.mark.parametrize("mask", [False, True], ids=["nomask", "mask"])
def test_satchroma_dialog_apply(env, mask):
    from setiastro.saspro.satchroma_tool import SatChromaTool
    from setiastro.saspro.tool_cores.satchroma import apply_to_document
    _, dm = env
    main = _make_stub(dm)
    main._last_headless_command = None            # satchroma records replay on the FIRST top-level window with this
    from PyQt6.QtWidgets import QApplication      # (stubs of other tests can still be alive: hide them from it)
    for w in QApplication.instance().topLevelWidgets():
        if w is not main and hasattr(w, "_last_headless_command"):
            w._last_headless_command = None
            delattr(w, "_last_headless_command")
    doc = _new_doc(dm, f"dlg-sat-{mask}", mask)
    depth0 = len(doc.get_undo_stack())
    dlg = SatChromaTool(dm, doc, parent=main)
    dlg.spin_strength.setValue(SAT_TUNED["strength"])
    dlg.chk_mask.setChecked(True)
    dlg.btn_apply.click()
    assert _wait(lambda: len(doc.get_undo_stack()) > depth0), "Apply never finished"
    assert len(doc.get_undo_stack()) == depth0 + 1
    assert not _gone(dlg)

    ref = _new_doc(dm, f"hl-sat-{mask}", mask)
    apply_to_document(ref, dlg.get_preset())
    # The dialog has always named its step by the combo text ("Saturation"), the
    # headless path by the full label ("Saturation (HSV)"); both prefix "SatChroma — Saturation".
    assert doc.last_undo_name() == "SatChroma — Saturation"
    assert ref.last_undo_name() == GOLDEN["satchroma:tuned"]["last_undo_name"]
    assert ref.last_undo_name().startswith(doc.last_undo_name())
    assert np.allclose(doc.image, ref.image, atol=1e-5)
    if mask:
        w = doc.image.shape[1]
        assert np.allclose(doc.image[:, w // 2:], _frame()[:, w // 2:], atol=1e-6)
    assert main._last_headless_command["command_id"] == "satchroma"
    meta = doc._meta_log[0]
    assert {"step_name", "command_id", "preset", "mode", "strength", "points", "masked", "mask_id"} <= set(meta), \
        sorted(meta)
    assert meta["masked"] is mask and meta["strength"] == pytest.approx(1.8)
    dlg.close()
# ── curves ──────────────────────────────────────────────────────────────────

CURVES_SIMPLE = {"kind": "curves_multi", "version": 2, "active": "K",
                 "modes": {"K": [(0.0, 0.0), (0.25, 0.15), (0.75, 0.85), (1.0, 1.0)]}}
CURVES_MULTI = {"kind": "curves_multi", "version": 2, "active": "R",
                "modes": {"K": [(0.0, 0.0), (0.2, 0.3), (1.0, 1.0)],
                          "R": [(0.0, 0.0), (0.5, 0.6), (1.0, 1.0)],
                          "B": [(0.0, 0.0), (0.4, 0.3), (1.0, 1.0)],
                          "Saturation": [(0.0, 0.0), (0.5, 0.65), (1.0, 1.0)]}}


def _run_curves_dialog(dm, preset, label, mask, mono=False):
    from setiastro.saspro.curve_editor_pro import CurvesDialogPro
    main = _make_stub(dm)
    doc = _new_doc(dm, f"dlg-curves-{label}", mask, mono=mono)
    depth0 = len(doc.get_undo_stack())
    dlg = CurvesDialogPro(main, doc)
    assert _wait(lambda: getattr(dlg, "_full_img", None) is not None, 10), "dialog never loaded the image"
    dlg._apply_preset_dict(preset)
    dlg._flush_active_into_store()
    dlg.preview_unmasked = dlg._apply_all_curves_once(dlg._full_img, dlg._build_all_active_luts())
    dlg.btn_apply.click()
    assert _wait(lambda: len(doc.get_undo_stack()) > depth0), "Apply never finished"
    assert len(doc.get_undo_stack()) == depth0 + 1
    return main, doc, dlg


def _dev_pipeline(img01, preset):
    """The dialog's pipeline as it has always been: one 65536-entry PCHIP LUT per non-identity
    curve, then `_apply_all_curves_once`. Built here from the preset, independent of the dialog's
    own state and of the shared core."""
    from scipy.interpolate import PchipInterpolator
    from setiastro.saspro import curve_editor_pro as cep

    def lut(ptsN):
        pts = cep._points_norm_to_scene(ptsN)
        xs = np.array([p[0] for p in pts], dtype=np.float64)
        ys = 360.0 - np.array([p[1] for p in pts], dtype=np.float64)
        if np.any(np.diff(xs) <= 0):
            xs += np.linspace(0, 1e-3, len(xs))
        out = PchipInterpolator(xs, ys, extrapolate=True)(np.linspace(0.0, 360.0, 65536))
        return np.clip(out / 360.0, 0.0, 1.0).astype(np.float32)

    luts = {k: lut(v) for k, v in preset["modes"].items() if v != [(0.0, 0.0), (1.0, 1.0)]}
    return cep.CurvesDialogPro._apply_all_curves_once(None, img01, luts)


@pytest.mark.parametrize("name,preset,bound", [("simple", CURVES_SIMPLE, CURVES_BOUND_SIMPLE),
                                               ("multi", CURVES_MULTI, CURVES_BOUND_MULTI)])
@pytest.mark.parametrize("mask", [False, True], ids=["nomask", "mask"])
def test_curves_dialog_apply(env, name, preset, bound, mask):
    """
    Apply commits the dialog's own pipeline result (the same as `_apply_all_curves_once`), which
    stays within a documented bound of the shared core's (headless) result on these presets:
    one S-curve on K 2.6e-05; K+R+B+Saturation 9.6e-05.
    """
    _, dm = env
    main, doc, dlg = _run_curves_dialog(dm, preset, f"{name}-{mask}", mask)
    ref = _headless(dm, "curves", preset, f"curves-{name}-{mask}", mask, dialog_masks=True)
    own = _dev_pipeline(_frame(), preset)
    if mask:
        w = own.shape[1]
        own[:, w // 2:] = _frame()[:, w // 2:]
    assert np.abs(doc.image - own).max() <= DLG_ATOL
    diff = float(np.abs(doc.image - ref.image).max())
    print(f"curves {name} mask={mask}: max abs diff vs core {diff:.3e}")
    assert diff <= bound
    assert doc.last_undo_name() == ref.last_undo_name() == GOLDEN["curves:tuned"]["last_undo_name"]
    if mask:
        w = doc.image.shape[1]
        assert np.allclose(doc.image[:, w // 2:], _frame()[:, w // 2:], atol=1e-6)
    meta = doc._meta_log[0]
    assert {"step_name", "curves", "masked", "mask_id", "mask_name", "mask_blend"} <= set(meta)
    assert meta["masked"] is mask and meta["step_name"] == "Curves"
    assert [c for c, _ in main.remembered] and {c for c, _ in main.remembered} == {"curves"}
    dlg.close()


def _S(a, b):
    return [(0.0, 0.0), (0.3, a), (0.7, b), (1.0, 1.0)]


# Combined Lab-type modes: the dialog does ONE Lab round trip, the core one per mode with clipping
# in between, so the two differ (up to 0.17 on a*+b*). The dialog must keep the single round trip.
LAB_PRESETS = {
    "L_chroma": {"kind": "curves_multi", "version": 2, "active": "L*",
                 "modes": {"L*": _S(0.4, 0.8), "Chroma": _S(0.2, 0.9)}},
    "a_b": {"kind": "curves_multi", "version": 2, "active": "a*",
            "modes": {"a*": _S(0.2, 0.9), "b*": _S(0.45, 0.6)}},
    "K_R_L_sat": {"kind": "curves_multi", "version": 2, "active": "K",
                  "modes": {"K": _S(0.35, 0.75), "R": _S(0.25, 0.8), "L*": _S(0.1, 0.97),
                            "Saturation": [(0.0, 0.0), (0.3, 0.8), (1.0, 1.0)]}},
}
MONO_PRESET = {"kind": "curves_multi", "version": 2, "active": "K",
               "modes": {"K": _S(0.35, 0.75), "R": _S(0.25, 0.8), "L*": _S(0.4, 0.85)}}


def _core_result(img01, preset):
    from setiastro.saspro.ops.tool_registry import TOOLS, ToolContext
    out = TOOLS["curves"].core(img01, dict(preset), ToolContext(is_mono=img01.ndim == 2))
    return img01 if out is None else np.asarray(out, dtype=np.float32)


def _preview_of(dm, preset, label, mono=False):
    from setiastro.saspro.curve_editor_pro import CurvesDialogPro
    main = _make_stub(dm)
    doc = _new_doc(dm, f"dlg-curves-prev-{label}", False, mono=mono)
    dlg = CurvesDialogPro(main, doc)
    try:
        assert _wait(lambda: getattr(dlg, "_full_img", None) is not None, 10)
        dlg._apply_preset_dict(preset)
        dlg._flush_active_into_store()
        dlg._quick_preview()
        return np.array(dlg._preview_proc, copy=True), np.array(dlg._preview_img, copy=True)
    finally:
        dlg.close()


@pytest.mark.parametrize("name", list(LAB_PRESETS))
def test_curves_dialog_apply_and_preview_keep_the_dialog_pipeline_on_rgb(env, name):
    preset = LAB_PRESETS[name]
    _, dm = env
    _, doc, dlg = _run_curves_dialog(dm, preset, f"lab-{name}", False)
    try:
        own = _dev_pipeline(_frame(), preset)
        assert np.abs(doc.image - own).max() <= DLG_ATOL
        # the core is measurably different here (this is why the dialog does not use it)
        assert np.abs(own - _core_result(_frame(), preset)).max() > 2 * DLG_ATOL
    finally:
        dlg.close()
    proc, src = _preview_of(dm, preset, name)
    assert np.abs(proc - _dev_pipeline(src, preset)).max() <= DLG_ATOL


def test_curves_dialog_apply_and_preview_keep_the_dialog_pipeline_on_mono(env):
    _, dm = env
    mono = _frame()[..., 1].copy()
    _, doc, dlg = _run_curves_dialog(dm, MONO_PRESET, "mono", False, mono=True)
    try:
        assert doc.image.ndim == 2
        assert np.abs(doc.image - _dev_pipeline(mono, MONO_PRESET)).max() <= DLG_ATOL
    finally:
        dlg.close()
    proc, src = _preview_of(dm, MONO_PRESET, "mono", mono=True)
    assert np.abs(proc - _dev_pipeline(src, MONO_PRESET)).max() <= DLG_ATOL


@pytest.mark.parametrize("name", list(LAB_PRESETS))
def test_curves_full_resolution_worker_never_touches_the_editor_off_the_gui_thread(env, name):
    """The worker computes from LUTs built on the GUI thread; the editor's points (Qt objects)
    are never read from the worker thread. The cached result is the dialog pipeline's, and Apply
    commits it."""
    import threading
    from setiastro.saspro.curve_editor_pro import CurvesDialogPro
    preset = LAB_PRESETS[name]
    _, dm = env
    main = _make_stub(dm)
    doc = _new_doc(dm, f"dlg-curves-bg-{name}", False)
    dlg = CurvesDialogPro(main, doc)
    try:
        assert _wait(lambda: getattr(dlg, "_full_img", None) is not None, 10)
        seen = []
        ed = dlg.editor
        base = type(ed)

        def _spy_prop(attr):
            def get(self):
                seen.append(threading.get_ident())
                return getattr(base, attr).fget(self)
            return property(get)

        ed.__class__ = type("_SpyEditor", (base,), {"end_points": _spy_prop("end_points"),
                                                     "control_points": _spy_prop("control_points")})
        dlg._apply_preset_dict(preset)
        dlg._flush_active_into_store()
        seen.clear()
        dlg._full_bg_enabled = True
        dlg._schedule_full_bg()
        assert seen, "the spy never fired (the GUI thread reads the editor when scheduling)"
        assert _wait(lambda: dlg._full_cache is not None, 30), "worker never produced a result"
        assert set(seen) == {threading.get_ident()}, "the editor was read from a non-GUI thread"
        cache = np.array(dlg._full_cache, copy=True)
        assert np.abs(cache - _dev_pipeline(dlg._full_img, preset)).max() <= DLG_ATOL
        depth0 = len(doc.get_undo_stack())
        dlg.btn_apply.click()
        assert _wait(lambda: len(doc.get_undo_stack()) > depth0)
        assert np.abs(doc.image - cache).max() <= 1e-6
    finally:
        dlg.close()


@pytest.mark.parametrize("name", list(LAB_PRESETS))
def test_curves_headless_core_result_is_unchanged(env, name):
    """The headless / CLI path keeps using the shared core: its result for the same preset is the
    core's, not the dialog pipeline's."""
    _, dm = env
    preset = LAB_PRESETS[name]
    ref = _headless(dm, "curves", preset, f"core-{name}", False)
    assert np.abs(ref.image - _core_result(_frame(), preset)).max() <= 1e-6
    assert np.abs(ref.image - _dev_pipeline(_frame(), preset)).max() > 2 * DLG_ATOL


SAT_PRESETS = [{"strength": 1.8},
               {"mode": 1, "strength": 1.3, "points": [[0, 1], [0.5, 2], [1, 1]], "use_mask": False},
               {"mode": 0, "points": [(0.0, 1.0), (0.3, 0.2), (1.0, 1.0)]}]


@pytest.mark.parametrize("mask", [False, True], ids=["nomask", "mask"])
@pytest.mark.parametrize("preset", SAT_PRESETS, ids=["strength", "chroma-points-nomask", "points"])
def test_satchroma_headless_records_what_dev_recorded(env, preset, mask):
    """apply_satchroma_via_preset: dev's edit metadata keys, the preset exactly as given in the
    metadata and in the replay record (no normalising), the step name and undo name."""
    from setiastro.saspro.satchroma_preset import apply_satchroma_via_preset
    from setiastro.saspro.tool_cores.satchroma import _DEFAULT_POINTS
    _, dm = env
    main = _make_stub(dm)
    main._last_headless_command = None
    doc = _new_doc(dm, f"hl-sat-meta-{mask}", mask)
    import copy
    given = copy.deepcopy(preset)
    assert apply_satchroma_via_preset(main, doc, preset) is True
    meta = doc._meta_log[0]
    # expected, computed the way origin/dev's apply_satchroma_headless built it
    mode = int(given.get("mode", 0))
    pts = [(float(x), float(y)) for x, y in given.get("points", _DEFAULT_POINTS)]
    use_mask = bool(given.get("use_mask", True))
    mid = "m1" if (mask and use_mask) else None
    names = {0: "Saturation (HSV)", 1: "Chroma (Lab)"}
    assert meta["mode"] == mode and meta["strength"] == float(given.get("strength", 1.0))
    assert meta["points"] == pts
    assert meta["masked"] is bool(mid) and meta["mask_id"] == mid
    assert meta["preset"] == given and meta["command_id"] == "satchroma"
    assert meta["step_name"] == f"SatChroma — {names[mode]}" == doc.last_undo_name()
    assert main._last_headless_command == {"command_id": "satchroma", "preset": given}
    assert main.remembered == []        # the window records replay itself, as before


def test_satchroma_dialog_apply_on_mono_with_mask_reports_an_error_box(env, monkeypatch):
    """Mono has no colour to adjust: dev showed a critical box (an OpenCV error); the masked case
    must show a clear one too, not a broadcast error, and must not edit the document."""
    from PyQt6.QtWidgets import QMessageBox
    from setiastro.saspro.masks_core import MaskLayer
    from setiastro.saspro.satchroma_tool import SatChromaTool
    _, dm = env
    boxes = []
    monkeypatch.setattr(QMessageBox, "critical", staticmethod(lambda *a, **k: boxes.append(a[2] if len(a) > 2 else "")))
    mono = np.ascontiguousarray(_frame()[..., 0])
    doc = dm.open_array(mono, {}, "dlg-sat-mono")
    h, w = mono.shape
    m = np.zeros((h, w), np.float32)
    m[:, : w // 2] = 1.0
    doc.masks["m1"] = MaskLayer(id="m1", name="half", data=m)
    doc.active_mask_id = "m1"
    depth0 = len(doc.get_undo_stack())
    main = _make_stub(dm)
    dlg = SatChromaTool(dm, doc, parent=main)
    dlg.chk_mask.setChecked(True)
    dlg.btn_apply.click()
    assert _wait(lambda: bool(boxes)), "no error box"
    assert "broadcast" not in boxes[0] and "colour" in boxes[0]
    assert len(doc.get_undo_stack()) == depth0
    dlg.close()
