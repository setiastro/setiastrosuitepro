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
    return m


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
