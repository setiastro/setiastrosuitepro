#saspro/widgets/window_buttons.py
# SetiAstro Suite Pro  ·  Franklin Marek  ·  www.setiastro.com
"""
Minimize and maximize buttons on SASpro's dialogs, app-wide.

On Windows and Linux a QDialog gets only a close button, so a tool window
(Crop, Curves, Statistical Stretch, ...) can't be maximized on a small screen
or minimized out of the way. install() puts one event filter on the
application: when a dialog is shown it gains

  * minimize and maximize when it is modeless (most tool windows);
  * maximize only when it is modal. A minimized modal dialog would leave
    SASpro locked with nothing on screen to unlock it.

Qt itself keeps maximize off a fixed-size window. Left alone:

  * Qt's stock dialogs (message boxes; file, input, progress, colour and
    font pickers);
  * frameless windows (splashes), tool windows and popups, and any window
    that picks its own buttons with CustomizeWindowHint;
  * a dialog class that sets ``min_max_buttons = False`` (ActionPrompt,
    which is a message box).

The native window already exists when the dialog is shown, and
setWindowFlags() would hide and re-create it, so the flags go straight to
the widget and its native window, before it reaches the screen.
"""
from __future__ import annotations

from PyQt6.QtCore import QEvent, QObject, Qt
from PyQt6.QtWidgets import (
    QApplication, QColorDialog, QDialog, QErrorMessage, QFileDialog,
    QFontDialog, QInputDialog, QMessageBox, QProgressDialog,
)

_W = Qt.WindowType
_STOCK = (QMessageBox, QFileDialog, QInputDialog, QProgressDialog,
          QColorDialog, QFontDialog, QErrorMessage)
_filter = None


def add_buttons(dlg: QDialog) -> None:
    """Add minimize/maximize to a dialog that is being shown (see module doc)."""
    if (not dlg.isWindow() or isinstance(dlg, _STOCK)
            or getattr(dlg, "min_max_buttons", True) is False):
        return
    flags = dlg.windowFlags()
    if flags & (_W.FramelessWindowHint | _W.CustomizeWindowHint):
        return
    if (flags & _W.WindowType_Mask) not in (_W.Dialog, _W.Window):
        return
    want = _W.WindowMaximizeButtonHint
    if not dlg.isModal():
        want |= _W.WindowMinimizeButtonHint
    if (flags & want) == want:
        return
    flags |= want
    dlg.overrideWindowFlags(flags)
    handle = dlg.windowHandle()
    if handle is not None:
        handle.setFlags(flags)


class _WindowButtons(QObject):
    def eventFilter(self, obj, ev):
        try:
            if ev.type() == QEvent.Type.Show and isinstance(obj, QDialog):
                add_buttons(obj)
        except Exception:
            pass
        return False


def install() -> None:
    """Install the filter once (idempotent)."""
    global _filter
    app = QApplication.instance()
    if app is None or _filter is not None:
        return
    _filter = _WindowButtons(app)
    app.installEventFilter(_filter)
