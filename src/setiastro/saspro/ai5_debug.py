# src/setiastro/saspro/ai5_debug.py
# SetiAstro Suite Pro  ·  Franklin Marek  ·  www.setiastro.com
"""
--ai5debug: a hidden mode for trying AI5 Cosmic Clarity checkpoints while they
are still training (Frank, 2026-12-07).

    python setiastrosuitepro.py --ai5debug
    python -m setiastro.saspro --ai5debug

Without the flag nothing here does anything: no menu, no settings, and the
dialog module (ai5_debug_dialog.py) is never imported. With it, an "AI5 Debug"
menu (just before Help) opens one dialog per model. It is not in --help, the
command palette, the toolbar or the translations.

The launch is always its own instance (single_instance.parse_instance_flags),
so a SASpro that is already open cannot swallow the flag.

This module stays stdlib-only at import: __main__.entry() checks the flag
before the single-instance probe, which must not load Qt.
"""
import os

FLAGS = ("--ai5debug", "--ai5-debug")
_ENV = "SASPRO_AI5DEBUG"


def wants(argv) -> bool:
    """--ai5debug is on the command line."""
    return any(str(a).strip().lower() in FLAGS for a in (argv or []))


def enable() -> None:
    os.environ[_ENV] = "1"


def enabled() -> bool:
    return os.environ.get(_ENV, "") == "1"


def add_menu(mw, menubar):
    """The AI5 Debug menu (called by the menu builder only when enabled())."""
    m = menubar.addMenu("AI5 &Debug")
    m.addAction("AI5 Sharpen...", lambda: open_dialog(mw, "sharpen"))
    m.addAction("AI5 Dark Star...", lambda: open_dialog(mw, "darkstar"))
    m.addAction("AI5 Denoise...", lambda: open_dialog(mw, "denoise"))
    m.addAction("AI5 Dust and Donut Remover...", lambda: open_dialog(mw, "dust"))
    m.addAction("AI5 Super Resolution...", lambda: open_dialog(mw, "superres"))
    m.addAction("AI5 Planetary Sharpening...", lambda: open_dialog(mw, "planetary"))
    # The satellite model has no dialog of its own: it runs inside the tools (Cosmic Clarity > Satellite,
    # Blink, the Stacking Suite), so this entry only says which training checkpoint they run as "AI5".
    _sat_restore()
    m.addSeparator()
    act = m.addAction(_sat_label())
    act.triggered.connect(lambda *_: choose_satellite_checkpoint(mw, act))
    return m


_SAT_ENV = "SASPRO_AI5_SAT_CKPT"        # read by cosmicclarity_engines.ai5_satellite.dev_checkpoint
_SAT_KEY = "ai5debug/satellite_ckpt"


def _sat_restore() -> None:
    """The satellite checkpoint of an earlier debug session, when its file is still there."""
    if os.environ.get(_SAT_ENV):
        return
    try:
        from PyQt6.QtCore import QSettings
        p = str(QSettings().value(_SAT_KEY, "") or "")
        if p and os.path.isfile(p):
            os.environ[_SAT_ENV] = p
    except Exception:
        pass


def _sat_label() -> str:
    p = os.environ.get(_SAT_ENV, "")
    if not p:
        return "AI5 Satellite checkpoint..."
    return "AI5 Satellite checkpoint: %s/%s..." % (os.path.basename(os.path.dirname(p)), os.path.basename(p))


def choose_satellite_checkpoint(mw, action=None) -> None:
    """Pick the finder checkpoint the satellite tools run as "AI5" (they all go through satellite_engine).
    Cancelling the file window while one is set offers to stop using it."""
    from PyQt6.QtCore import QSettings
    from PyQt6.QtWidgets import QFileDialog, QMessageBox
    cur = os.environ.get(_SAT_ENV, "")
    path, _ = QFileDialog.getOpenFileName(mw, "AI5 satellite checkpoint", os.path.dirname(cur) if cur else "",
                                          "Checkpoints (*.pt *.pth);;All files (*)")
    if path:
        os.environ[_SAT_ENV] = path
        QSettings().setValue(_SAT_KEY, path)
        stem = os.path.splitext(path)[0]
        twins = all(os.path.isfile(stem + s) for s in ("_front.onnx", "_body.onnx"))
        QMessageBox.information(
            mw, "AI5 Debug",
            "The satellite tools now run this checkpoint when the AI Model is AI5:\n\n" + path
            + "\n\nCosmic Clarity > Satellite shows the AI Model row. Blink and the Stacking Suite follow "
              "that choice."
            + ("\n\nIts two ONNX twins are beside it: a computer without an NVIDIA card runs those." if twins else ""))
    elif cur:
        if QMessageBox.question(mw, "AI5 Debug", "Stop using this satellite checkpoint?\n\n" + cur) \
                == QMessageBox.StandardButton.Yes:
            os.environ.pop(_SAT_ENV, None)
            QSettings().remove(_SAT_KEY)
    if action is not None:
        action.setText(_sat_label())


def open_dialog(mw, kind: str) -> None:
    from PyQt6.QtCore import Qt
    from setiastro.saspro.ai5_debug_dialog import AI5DebugDialog

    live = mw.__dict__.setdefault("_ai5_debug_dialogs", {})
    dlg = live.get(kind)
    if dlg is not None:
        try:
            dlg.show()
            dlg.raise_()
            dlg.activateWindow()
            return
        except RuntimeError:            # its C++ side is gone
            live.pop(kind, None)
    dlg = AI5DebugDialog(mw, kind)
    dlg.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
    live[kind] = dlg
    dlg.destroyed.connect(lambda *_: live.pop(kind, None))
    dlg.show()
    dlg.raise_()
    dlg.activateWindow()
