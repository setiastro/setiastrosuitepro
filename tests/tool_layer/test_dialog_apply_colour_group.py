# tests/tool_layer/test_dialog_apply_colour_group.py
"""
Drive the REAL dialogs of the colour group (ABE, Background Neutralization, White
Balance, Remove Green, RGB Align, CLAHE) offscreen and compare each Apply with

  * the pre-migration dialog (commit 18f78bd1, loaded from `git show` under another
    module name, same inputs), where the dialog and the headless path were never the
    same computation, and
  * the shared core / headless path of the same preset, where they were.

Every Apply must: not raise, push exactly ONE undo step on the target document with the
name the tool always gave it, leave extra documents only where asked for, and undo cleanly.
"""
from __future__ import annotations

import os
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import _watchdog  # noqa: E402

_watchdog.start()

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tests" / "characterization"))

import _support  # noqa: E402

OLD_COMMIT = "18f78bd1"
ATOL = 1e-5


# ---------------------------------------------------------------- harness
@pytest.fixture(scope="module")
def app(tmp_path_factory):
    from PyQt6.QtCore import QSettings
    from PyQt6.QtWidgets import QApplication
    from setiastro.saspro import process_cli
    cfg = tmp_path_factory.mktemp("qsettings")          # never touch the user's real settings
    for fmt in (QSettings.Format.NativeFormat, QSettings.Format.IniFormat):
        QSettings.setPath(fmt, QSettings.Scope.UserScope, str(cfg))
    return process_cli._ensure_app() or QApplication.instance()


@pytest.fixture(autouse=True)
def _no_modal_boxes(monkeypatch, app):
    """A modal box would hang the run: record it and fail the test instead."""
    from PyQt6.QtWidgets import QMessageBox
    boxes = []

    def _rec(kind):
        def f(*a, **k):
            boxes.append((kind, [x for x in a if isinstance(x, str)]))
            return QMessageBox.StandardButton.Ok
        return staticmethod(f)

    for k in ("warning", "critical", "information", "question"):
        monkeypatch.setattr(QMessageBox, k, _rec(k))
    import setiastro.saspro.widgets.action_prompt as ap
    monkeypatch.setattr(ap, "offer_open_image", lambda *a, **k: boxes.append(("offer_open_image", [])))
    monkeypatch.setattr(ap, "ask_action", lambda *a, **k: boxes.append(("ask_action", [])))
    yield boxes
    assert not boxes, f"the dialog raised a message box: {boxes}"


@pytest.fixture
def boxes(_no_modal_boxes):
    return _no_modal_boxes


def _wait(app, cond, timeout=60.0, step=15):
    from PyQt6.QtTest import QTest
    waited = 0
    while not cond() and waited < timeout * 1000:
        QTest.qWait(step)
        waited += step
    assert cond(), "timed out waiting for the dialog"


def _rgb(h=96, w=128, seed=1234, gradient=0.0) -> np.ndarray:
    img = np.moveaxis(_support.synthetic_rgb(h, w, seed), 0, -1).copy()    # channels last
    if gradient:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        g = gradient * (xx / w + 0.5 * yy / h)
        img = np.clip(img + g[..., None] * np.array([1.0, 0.8, 0.6], np.float32), 0, 1)
    return img.astype(np.float32)


class Main:
    """The stub parent: what process_cli._make_main_stub gives, plus a record of what was logged."""
    @staticmethod
    def make(dm, doc):
        from PyQt6.QtWidgets import QWidget

        class _Main(QWidget):
            def __init__(self):
                super().__init__()
                self.doc_manager = dm
                self.docman = dm
                self.logs = []
                self.remembered = []
                self.added = []
                self._last_headless_command = None      # the dialogs record Replay Last here

                dm.documentAdded.connect(self.added.append)

            def replay_last_action_on_base(self, *a, **k):
                pass

            def _log(self, msg):
                self.logs.append(str(msg))

            def _active_doc(self):
                return doc

            def active_document(self):
                return doc

            def currentDocument(self):
                return doc

            def remember_last_headless_command(self, command_id=None, preset=None, description=None, **kw):
                self.remembered.append((command_id, dict(preset or {})))

            _remember_last_headless_command = remember_last_headless_command

        return _Main()


class Rig:
    """A DocManager, a document holding `image`, a stub main window."""

    def __init__(self, image, masked=False, label="doc"):
        from setiastro.saspro.doc_manager import DocManager
        self.dm = DocManager()
        self.image = image.copy()
        self.doc = self.dm.open_array(image.copy(), {}, label)
        if masked:
            from setiastro.saspro.masks_core import MaskLayer
            h, w = image.shape[:2]
            m = np.zeros((h, w), np.float32)
            m[:, : w // 2] = 1.0
            self.doc.masks["m1"] = MaskLayer(id="m1", name="half", data=m)
            self.doc.active_mask_id = "m1"
        self.main = Main.make(self.dm, self.doc)
        self.depth0 = len(self.doc.get_undo_stack())

    @property
    def steps(self):
        return len(self.doc.get_undo_stack()) - self.depth0

    @property
    def extra(self):
        return [d for d in self.main.added if d is not self.doc]


def _replay(rig):
    """The replay marker the last edit left in the undo entry (History Explorer reads it):
    the command_id and preset the edit's metadata carried (they are stripped from live metadata)."""
    return rig.doc.get_undo_stack()[-1][1].get("_replay") or {}


def _check_one_step(rig, name):
    assert rig.steps == 1, f"{rig.steps} undo steps"
    assert rig.doc.last_undo_name() == name
    after = np.array(rig.doc.image, copy=True)
    assert np.isfinite(after).all()
    assert rig.doc.undo()
    assert np.array_equal(rig.doc.image, rig.image), "undo did not restore the image"
    assert rig.doc.redo()
    assert np.array_equal(rig.doc.image, after)


_OLD_CACHE: dict = {}


def old_module(name):
    """The pre-migration module `name`, executed under setiastro.saspro._old_<name>."""
    if name in _OLD_CACHE:
        return _OLD_CACHE[name]
    try:
        src = subprocess.check_output(
            ["git", "show", f"{OLD_COMMIT}:src/setiastro/saspro/{name}.py"], cwd=REPO,
            stderr=subprocess.DEVNULL).decode("utf-8")
    except Exception as e:      # no git / no history: the old-behaviour comparison cannot run
        pytest.skip(f"pre-migration source unavailable: {e}")
    modname = f"setiastro.saspro._old_{name}"
    mod = types.ModuleType(modname)
    mod.__package__ = "setiastro.saspro"
    import tempfile
    path = Path(tempfile.mkdtemp(prefix="saspro-old-")) / f"_old_{name}.py"   # a real file: numba caches by path
    path.write_text(src, encoding="utf-8")
    mod.__file__ = str(path)
    sys.modules[modname] = mod
    exec(compile(src, str(path), "exec"), mod.__dict__)
    _OLD_CACHE[name] = mod
    return mod


def _headless(tool, preset, image, masked=False, seed0=True):
    """The shared path (what a shortcut / the command line runs) on a fresh document."""
    from setiastro.saspro import process_cli
    rig = Rig(image, masked=masked, label=f"headless-{tool}")
    t = process_cli.TOOLS[tool]
    ctx = process_cli._RunContext(rig.doc, quiet=True)
    ctx.doc_manager()          # make sure the class-level manager exists
    if seed0:
        np.random.seed(0)
    t.run(rig.doc, process_cli.build_preset(t, preset, {p.key: None for p in t.params}), ctx)
    return rig


def _click(dlg, text="Apply"):
    from PyQt6.QtWidgets import QPushButton
    for b in dlg.findChildren(QPushButton):
        if b.text().replace("&", "").startswith(text) and b.isEnabled():
            b.click()
            return
    raise AssertionError(f"no enabled button {text!r}")


def _dispose(app, dlg):
    try:
        dlg.close()
    except Exception:
        pass
    app.processEvents()


# ------------------------------------------------------------ Remove Green
RG_PRESETS = [
    {"amount": 1.0, "mode": "avg", "preserve_lightness": True, "channel": "G"},
    {"amount": 0.5, "mode": "max", "preserve_lightness": False, "channel": "G"},
    {"amount": 0.8, "mode": "min", "preserve_lightness": True, "channel": "M"},
    {"amount": 0.6, "mode": "avg", "preserve_lightness": True, "channel": "R"},
]


def _star_green(img):          # a green cast so SCNR has something to do
    out = img.copy()
    out[..., 1] = np.clip(out[..., 1] * 1.25 + 0.01, 0, 1)
    return out


def _rg_dialog(mod, rig, preset):
    dlg = mod.RemoveGreenDialog(rig.main, rig.doc)
    dlg.seed_from_preset(preset)
    return dlg


@pytest.mark.parametrize("masked", [False, True], ids=["nomask", "mask"])
@pytest.mark.parametrize("preset", RG_PRESETS, ids=lambda p: f"{p['channel']}-{p['mode']}")
def test_remove_green_dialog(app, boxes, preset, masked):
    from setiastro.saspro import remove_green as new
    img = _star_green(_rgb())
    rig = Rig(img, masked=masked)
    dlg = _rg_dialog(new, rig, preset)
    assert dlg.get_preset() == preset
    _click(dlg, "Apply")
    app.processEvents()
    label = f"SCNR (Remove {dict(R='Red', G='Green', B='Blue', C='Cyan', M='Magenta', Y='Yellow')[preset['channel']]})"
    out = np.array(rig.doc.image, copy=True)
    meta = dict(rig.doc.metadata)
    rp = _replay(rig)
    _check_one_step(rig, label)
    assert meta.get("step_name") == label
    assert rp["command_id"] == "remove_green" and rp["preset"] == preset
    assert any("SCNR (channel=" in m for m in rig.main.logs)
    assert (rig.main._last_headless_command or {}).get("command_id") == "remove_green"
    assert not rig.extra
    # the old dialog and the shared path
    ref = Rig(img, masked=masked)
    odlg = _rg_dialog(old_module("remove_green"), ref, preset)
    _click(odlg, "Apply")
    assert ref.doc.last_undo_name() == label and ref.steps == 1
    np.testing.assert_allclose(out, ref.doc.image, atol=ATOL, rtol=0)
    head = _headless("remove_green", preset, img, masked=masked)
    np.testing.assert_allclose(out, head.doc.image, atol=ATOL, rtol=0)
    if masked:
        w = img.shape[1] // 2
        np.testing.assert_allclose(out[:, w:], img[:, w:], atol=ATOL)
        assert not np.allclose(out[:, :w], img[:, :w], atol=1e-4)
    _dispose(app, dlg)
    _dispose(app, odlg)


# ----------------------------------------------------------- White Balance
WB_PRESETS = [
    {"mode": "manual", "r_gain": 1.2, "g_gain": 1.0, "b_gain": 0.9},
    {"mode": "auto"},
    {"mode": "star", "threshold": 50.0, "auto_sigma": True},
    {"mode": "star", "threshold": 30.0, "auto_sigma": False, "use_color_matrix": True,
     "matrix_strength": 0.5},
]


def _wb_image():
    img = _rgb(h=192, w=256, seed=7)
    return np.clip(img * np.array([1.3, 1.0, 0.8], np.float32), 0, 1).astype(np.float32)


def _wb_dialog(mod, rig, preset):
    dlg = mod.WhiteBalanceDialog(rig.main, rig.doc)
    dlg.seed_from_preset(preset)
    return dlg


@pytest.mark.parametrize("masked", [False, True], ids=["nomask", "mask"])
@pytest.mark.parametrize("preset", WB_PRESETS, ids=lambda p: p["mode"] + ("-cm" if p.get("use_color_matrix") else ""))
def test_white_balance_dialog(app, boxes, preset, masked):
    from setiastro.saspro import whitebalance as new
    img = _wb_image()
    rig = Rig(img, masked=masked)
    np.random.seed(0)
    dlg = _wb_dialog(new, rig, preset)
    _click(dlg, "Apply")
    app.processEvents()
    out = np.array(rig.doc.image, copy=True)
    meta = dict(rig.doc.metadata)
    rp = _replay(rig)
    _check_one_step(rig, "White Balance")
    assert meta.get("step_name") == "White Balance"
    assert rp["command_id"] == "white_balance" and rp["preset"]["mode"] == preset["mode"]
    assert not rig.extra
    assert (rig.main._last_headless_command or {}).get("command_id") == "white_balance"

    ref = Rig(img, masked=masked)
    np.random.seed(0)
    odlg = _wb_dialog(old_module("whitebalance"), ref, preset)
    _click(odlg, "Apply")
    app.processEvents()
    assert ref.steps == 1 and ref.doc.last_undo_name() == "White Balance"
    np.testing.assert_allclose(out, ref.doc.image, atol=ATOL, rtol=0)
    head = _headless("white_balance", preset, img, masked=masked)
    assert head.doc.last_undo_name() == "White Balance"
    np.testing.assert_allclose(out, head.doc.image, atol=ATOL, rtol=0)
    if masked:
        w = img.shape[1] // 2
        np.testing.assert_allclose(out[:, w:], img[:, w:], atol=ATOL)
    assert not np.allclose(out, img, atol=1e-4)
    for d in getattr(dlg, "_result_dialogs", []):
        d.close()
    _dispose(app, dlg)
    _dispose(app, odlg)


def test_white_balance_dialog_mono_is_refused(app):
    """A mono image: warning box, no edit (the box is the expected outcome here)."""
    from PyQt6.QtWidgets import QMessageBox
    from setiastro.saspro import whitebalance as new
    rig = Rig(_rgb()[..., 0])
    dlg = _wb_dialog(new, rig, {"mode": "auto"})
    seen = []
    old = QMessageBox.warning
    QMessageBox.warning = staticmethod(lambda *a, **k: seen.append(a))
    try:
        _click(dlg, "Apply")
    finally:
        QMessageBox.warning = old
    assert seen and rig.steps == 0
    _dispose(app, dlg)


# ------------------------------------------------- Background Neutralization
BN_RECTS = [[0.25, 0.25, 0.25, 0.25], [0.0, 0.5, 0.5, 0.25]]


def _bn_image():
    img = _rgb(seed=3)
    return np.clip(img * np.array([1.0, 0.8, 1.3], np.float32) + 0.02, 0, 1).astype(np.float32)


def _bn_dialog(mod, rig, rect_norm):
    dlg = mod.BackgroundNeutralizationDialog(rig.main, rig.doc)
    dlg.seed_from_preset({"mode": "rect", "rect_norm": rect_norm})
    return dlg


@pytest.mark.parametrize("masked", [False, True], ids=["nomask", "mask"])
@pytest.mark.parametrize("rect", BN_RECTS, ids=["a", "b"])
def test_background_neutral_dialog(app, boxes, rect, masked):
    from setiastro.saspro import backgroundneutral as new
    img = _bn_image()
    rig = Rig(img, masked=masked)
    dlg = _bn_dialog(new, rig, rect)
    assert dlg.get_preset() == {"mode": "rect", "rect_norm": rect}
    _click(dlg, "Apply Neutralization")
    app.processEvents()
    out = np.array(rig.doc.image, copy=True)
    meta = dict(rig.doc.metadata)
    rp = _replay(rig)
    _check_one_step(rig, "Background Neutralization")
    assert meta.get("step_name") == "Background Neutralization"
    assert rp["command_id"] == "background_neutral"
    assert rp["preset"]["rect_norm"] == rect and rp["preset"]["mode"] == "rect"
    assert (rig.main._last_headless_command or {}).get("command_id") == "background_neutral"
    assert not rig.extra

    ref = Rig(img, masked=masked)
    odlg = _bn_dialog(old_module("backgroundneutral"), ref, rect)
    _click(odlg, "Apply Neutralization")
    app.processEvents()
    assert ref.steps == 1
    np.testing.assert_allclose(out, ref.doc.image, atol=ATOL, rtol=0)
    # what the old edit recorded about the box is still recorded
    assert "rect" in ref.doc.metadata
    assert tuple(meta.get("rect", ())) == tuple(ref.doc.metadata["rect"]), \
        "the dialog's edit metadata lost the sample box ('rect')"
    head = _headless("background_neutral", {"mode": "rect", "rect_norm": rect}, img, masked=masked)
    np.testing.assert_allclose(out, head.doc.image, atol=ATOL, rtol=0)
    if masked:
        w = img.shape[1] // 2
        np.testing.assert_allclose(out[:, w:], img[:, w:], atol=ATOL)
    _dispose(app, dlg)
    _dispose(app, odlg)


# ------------------------------------------------------------------- CLAHE
CLAHE_PRESETS = [
    {"clip_limit": 3.0, "tile_px": 24, "blend": 1.0, "precision": 16},
    {"clip_limit": 2.0, "tile_px": 32, "blend": 0.6, "precision": 8},
]


def _clahe_dialog(mod, rig, preset):
    dlg = mod.CLAHEDialogPro(rig.main, rig.doc)
    dlg.seed_from_preset(preset)
    return dlg


@pytest.mark.parametrize("masked", [False, True], ids=["nomask", "mask"])
@pytest.mark.parametrize("preset", CLAHE_PRESETS, ids=lambda p: f"p{p['precision']}")
def test_clahe_dialog(app, boxes, preset, masked):
    from setiastro.saspro import clahe as new
    img = _rgb(seed=11)
    rig = Rig(img, masked=masked)
    dlg = _clahe_dialog(new, rig, preset)
    got = dlg.get_preset()
    assert got["clip_limit"] == preset["clip_limit"] and got["tile_px"] == preset["tile_px"]
    assert abs(got["blend"] - preset["blend"]) < 1e-9 and got["precision"] == preset["precision"]
    _click(dlg, "Apply")
    app.processEvents()
    out = np.array(rig.doc.image, copy=True)
    meta = dict(rig.doc.metadata)
    rp = _replay(rig)
    _check_one_step(rig, "CLAHE")
    assert meta.get("step_name") == "CLAHE"
    assert rp["command_id"] == "clahe" and set(rp["preset"]) == {"clip_limit", "tile_px", "blend", "precision"}
    assert not rig.extra

    ref = Rig(img, masked=masked)
    odlg = _clahe_dialog(old_module("clahe"), ref, preset)
    _click(odlg, "Apply")
    app.processEvents()
    assert ref.steps == 1 and ref.doc.last_undo_name() == "CLAHE"
    assert _replay(ref)["preset"] == rp["preset"]
    np.testing.assert_allclose(out, ref.doc.image, atol=ATOL, rtol=0)
    head = _headless("clahe", preset, img, masked=masked)
    np.testing.assert_allclose(out, head.doc.image, atol=ATOL, rtol=0)
    if masked:
        w = img.shape[1] // 2
        np.testing.assert_allclose(out[:, w:], img[:, w:], atol=ATOL)
    _dispose(app, dlg)
    _dispose(app, odlg)


# ---------------------------------------------------------------- RGB Align
def _align_run(app, mod, rig, model_text, new_doc):
    dlg = mod.RGBAlignDialog(rig.main, rig.doc)
    dlg.chk_new_doc.setChecked(new_doc)
    idx = next(i for i in range(dlg.model_combo.count())
               if model_text in dlg.model_combo.itemText(i).lower())
    dlg.model_combo.setCurrentIndex(idx)
    dlg.btn_run.click()
    _wait(app, lambda: (not dlg._busy()) and dlg.progress_label.text() in ("Done.", "Failed.", "Apply failed."))
    return dlg


@pytest.mark.parametrize("model_text,model", [("affine", "affine"), ("edge", "edge")])
@pytest.mark.parametrize("new_doc", [False, True], ids=["in-place", "new-doc"])
def test_rgb_align_dialog(app, boxes, model_text, model, new_doc):
    from setiastro.saspro import rgbalign as new
    img = _rgb(h=128, w=160, seed=5)
    rig = Rig(img)
    dlg = _align_run(app, new, rig, model_text, new_doc)
    assert dlg.progress_label.text() == "Done."
    head = _headless("rgb_align", {"model": model}, img)
    assert head.doc.last_undo_name() == "RGB Align"
    expected = head.doc.image
    if new_doc:
        assert rig.steps == 0 and np.array_equal(rig.doc.image, img), "the original must be kept"
        assert len(rig.extra) == 1
        doc2 = rig.extra[0]
        assert doc2.metadata.get("display_name") == "RGB Aligned"
        np.testing.assert_allclose(doc2.image, expected, atol=ATOL, rtol=0)
    else:
        assert not rig.extra
        assert rig.doc.metadata.get("step_name") == "RGB Align"
        np.testing.assert_allclose(rig.doc.image, expected, atol=ATOL, rtol=0)
        _check_one_step(rig, "RGB Align")
    # the old dialog did the same
    ref = Rig(img)
    odlg = _align_run(app, old_module("rgbalign"), ref, model_text, new_doc)
    if new_doc:
        assert ref.steps == 0 and len(ref.extra) == 1
        np.testing.assert_allclose(ref.extra[0].image, expected, atol=ATOL, rtol=0)
    else:
        assert ref.steps == 1 and ref.doc.last_undo_name() == "RGB Align"
        np.testing.assert_allclose(ref.doc.image, expected, atol=ATOL, rtol=0)
    assert any("[RGB Align]" in m for m in rig.main.logs)
    _dispose(app, dlg)
    _dispose(app, odlg)


# --------------------------------------------------------------------- ABE
def _block_spread(img):
    """How far the large-scale background is from flat: std of 8x8 block medians of the luma."""
    lum = img.mean(axis=2)
    h, w = lum.shape
    bh, bw = h // 8, w // 8
    blocks = [np.median(lum[i * bh:(i + 1) * bh, j * bw:(j + 1) * bw]) for i in range(8) for j in range(8)]
    return float(np.std(blocks))


ABE_CASES = {
    "default": dict(),
    "divide-norbf": dict(divide=True, rbf=False, degree=1),
    "exclusion": dict(polygons=[[(10, 10), (80, 10), (80, 60), (10, 60)]]),
    "overlap-exclusion": dict(polygons=[[(10, 10), (60, 10), (60, 50)], [(30, 20), (90, 20), (90, 70), (30, 70)]]),
    "bg-doc": dict(bg_doc=True),
    "ms-structure": dict(ms=dict(darkstar=False), structure=True, bg_doc=True),
    "ms-luma-grow": dict(ms=dict(darkstar=False, luma=True, grow=12, protect_k=2.0), polygons=[[(140, 50), (230, 50), (230, 140), (140, 140)]], structure=True),
    "ms-noprotect": dict(ms=dict(darkstar=False, disable_protect=True)),
}


def _abe_dialog(mod, rig, c):
    from PyQt6.QtCore import QPointF
    dlg = mod.ABEDialog(rig.main, rig.doc)
    dlg.sp_degree.setValue(c.get("degree", 2))
    dlg.sp_samples.setValue(60)
    dlg.sp_down.setValue(4)
    dlg.chk_use_rbf.setChecked(c.get("rbf", True))
    (dlg.radio_divide if c.get("divide") else dlg.radio_subtract).setChecked(True)
    dlg.chk_make_bg_doc.setChecked(bool(c.get("bg_doc")))
    for poly in c.get("polygons", []):
        dlg._polygons.append([QPointF(float(x), float(y)) for x, y in poly])
    ms = c.get("ms")
    dlg.chk_ms_enable.setChecked(ms is not None)     # a saved setting from an earlier dialog must not leak in
    dlg.sp_patch.setValue(15)
    dlg.sp_seed.setValue(42)
    dlg.sp_rbf.setValue(100)
    if ms is not None:
        dlg.chk_ms_darkstar.setChecked(ms.get("darkstar", False))
        dlg.chk_ms_disable_protect.setChecked(bool(ms.get("disable_protect")))
        (dlg.radio_ms_luma if ms.get("luma") else dlg.radio_ms_rgb).setChecked(True)
        if "grow" in ms:
            dlg.sp_ms_grow.setValue(ms["grow"])
        if "protect_k" in ms:
            dlg.sp_ms_protect.setValue(ms["protect_k"])
    dlg.chk_make_structure_doc.setChecked(bool(c.get("structure")))
    return dlg


def _abe_apply(app, mod, rig, c):
    dlg = _abe_dialog(mod, rig, c)
    # let the open-time preview settle first: Apply may queue behind it, which is real use
    dlg._do_apply()
    _wait(app, lambda: rig.steps >= 1 and dlg._job_thr is None and dlg._pending_apply is None)
    return dlg


@pytest.mark.parametrize("name", list(ABE_CASES))
def test_abe_dialog(app, boxes, name):
    from setiastro.saspro import abe as new
    c = ABE_CASES[name]
    img = _rgb(h=192, w=256, gradient=0.12)
    rig = Rig(img)
    dlg = _abe_apply(app, new, rig, c)
    app.processEvents()
    out = np.array(rig.doc.image, copy=True)
    meta = dict(rig.doc.metadata)
    _check_one_step(rig, "ABE (deg={}, samples=60, ds=4, patch=15, rbf={}, s=1.000)".format(
        c.get("degree", 2), "off" if c.get("rbf") is False else "on"))
    assert out.shape == img.shape and np.isfinite(out).all()
    assert meta.get("step_name") == "ABE" and "abe" in meta and "command_id" not in meta
    assert meta["abe"]["degree"] == c.get("degree", 2) and meta["abe"]["rbf"] == (c.get("rbf") is not False)
    assert meta["masked"] is False and meta["mask_blend"] == "m*out + (1-m)*src"
    if "multiscale" in meta["abe"] or c.get("ms"):
        assert meta["abe"]["multiscale"]["enabled"] is True
    assert any(cmd == "abe" for cmd, _ in rig.main.remembered)
    # extra documents only when asked for
    titles = sorted(d.display_name() if hasattr(d, "display_name") else "" for d in rig.extra)
    want = []
    if c.get("bg_doc"):
        want.append("_ABE_BG")
    if c.get("structure") and c.get("ms"):
        want.append("_ABE_Structure")
    assert len(rig.extra) == len(want), (titles, want)
    for suf in want:
        assert any(d.metadata.get("source", "").startswith("ABE") for d in rig.extra)
    if c.get("bg_doc"):
        bgd = next(d for d in rig.extra if d.metadata.get("source") == "ABE background")
        assert bgd.image.shape[:2] == img.shape[:2] and np.isfinite(bgd.image).all()
    # the pre-migration dialog is the reference for the pixels and the extra documents
    ref = Rig(img)
    odlg = _abe_apply(app, old_module("abe"), ref, c)
    app.processEvents()
    assert ref.steps == 1 and ref.doc.last_undo_name() == rig.doc.last_undo_name()
    np.testing.assert_allclose(out, ref.doc.image, atol=ATOL, rtol=0)
    assert len(ref.extra) == len(rig.extra)
    for a, b in zip(sorted(rig.extra, key=lambda d: d.metadata.get("source", "")),
                    sorted(ref.extra, key=lambda d: d.metadata.get("source", ""))):
        assert a.metadata.get("source") == b.metadata.get("source")
        np.testing.assert_allclose(a.image, b.image, atol=ATOL, rtol=0)
    # invariants: the gradient is flattened
    if not c.get("ms"):
        assert _block_spread(out) < 0.5 * _block_spread(img)
    _dispose(app, dlg)
    _dispose(app, odlg)


def test_abe_dialog_matches_headless_when_dialog_has_no_extras(app, boxes):
    """No exclusion polygon, no multiscale: the dialog and the shared core are one computation."""
    from setiastro.saspro import abe as new
    img = _rgb(h=192, w=256, gradient=0.12)
    rig = Rig(img)
    dlg = _abe_apply(app, new, rig, dict(degree=1, rbf=False))
    app.processEvents()
    head = _headless("abe", {"degree": 1, "samples": 60, "downsample": 4, "rbf": False, "rbf_smooth": 1.0}, img)
    np.testing.assert_allclose(rig.doc.image, head.doc.image, atol=ATOL, rtol=0)
    assert head.doc.last_undo_name() == rig.doc.last_undo_name()
    _dispose(app, dlg)


def test_abe_dialog_exclusion_changes_the_result(app, boxes):
    """An exclusion polygon must reach the fit (the old dialog's behaviour)."""
    from setiastro.saspro import abe as new
    img = _rgb(h=192, w=256, gradient=0.12)
    a, b = Rig(img), Rig(img)
    da = _abe_apply(app, new, a, {})
    db = _abe_apply(app, new, b, dict(polygons=[[(0, 0), (255, 0), (255, 90), (0, 90)]]))
    assert not np.allclose(a.doc.image, b.doc.image, atol=1e-6)
    _dispose(app, da)
    _dispose(app, db)


def test_abe_dialog_with_active_mask(app, boxes):
    from setiastro.saspro import abe as new
    img = _rgb(h=192, w=256, gradient=0.12)
    rig = Rig(img, masked=True)
    dlg = _abe_apply(app, new, rig, dict(degree=1))
    app.processEvents()
    assert rig.steps == 1
    assert rig.doc.metadata["masked"] is True and rig.doc.metadata["mask_id"] == "m1"
    w = img.shape[1] // 2
    np.testing.assert_allclose(rig.doc.image[:, w:], img[:, w:], atol=ATOL)
    assert not np.allclose(rig.doc.image[:, :w], img[:, :w], atol=1e-4)
    ref = Rig(img, masked=True)
    odlg = _abe_apply(app, old_module("abe"), ref, dict(degree=1))
    np.testing.assert_allclose(rig.doc.image, ref.doc.image, atol=ATOL, rtol=0)
    _dispose(app, dlg)
    _dispose(app, odlg)
