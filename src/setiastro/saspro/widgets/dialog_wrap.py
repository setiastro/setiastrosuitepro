#saspro/widgets/dialog_wrap.py
# SetiAstro Suite Pro  ·  Franklin Marek  ·  www.setiastro.com
"""
Wrap long prompts in input dialogs app-wide.

QInputDialog (getItem / getText / getInt / getDouble) shows its label on one
line, so a prompt that explains the choice properly stretches the dialog
across the screen ("Select Star Removal Tool"). install() puts one event
filter on the application: when an input dialog is shown, a label with a
line wider than _MAX_PX is word-wrapped at _MAX_PX and the dialog is resized
around it, keeping its centre. Short prompts are left alone.
"""
from __future__ import annotations

from PyQt6.QtCore import QEvent, QObject
from PyQt6.QtWidgets import QApplication, QInputDialog, QLabel

_MAX_PX = 560
_filter = None


def _wrap(dlg: QInputDialog) -> None:
    changed = False
    for lab in dlg.findChildren(QLabel):
        if lab.wordWrap():
            continue
        fm = lab.fontMetrics()
        widest = max((fm.horizontalAdvance(ln) for ln in (lab.text() or "").split("\n")), default=0)
        if widest > _MAX_PX:
            lab.setWordWrap(True)
            lab.setFixedWidth(_MAX_PX)
            changed = True
    if not changed:
        return
    dlg.setMinimumWidth(0)
    lay = dlg.layout()
    if lay is not None:
        lay.activate()
    dlg.adjustSize()
    # centre on the parent window as QDialog does (its own placement was made
    # for the unwrapped width), kept on screen
    par = dlg.parentWidget()
    if par is not None and par.window().isVisible():
        centre = par.window().frameGeometry().center()
    else:
        centre = dlg.frameGeometry().center()
    g = dlg.frameGeometry()
    g.moveCenter(centre)
    scr = dlg.screen() or QApplication.primaryScreen()
    if scr is not None:
        ag = scr.availableGeometry()
        g.moveLeft(max(ag.left(), min(g.left(), ag.right() - g.width())))
        g.moveTop(max(ag.top(), min(g.top(), ag.bottom() - g.height())))
    dlg.move(g.topLeft())


class _InputDialogWrap(QObject):
    def eventFilter(self, obj, ev):
        try:
            if ev.type() == QEvent.Type.Show and isinstance(obj, QInputDialog) \
                    and not obj.property("saspro_prompt_wrapped"):
                obj.setProperty("saspro_prompt_wrapped", True)
                _wrap(obj)
        except Exception:
            pass
        return False


def install() -> None:
    """Install the filter once (idempotent)."""
    global _filter
    app = QApplication.instance()
    if app is None or _filter is not None:
        return
    _filter = _InputDialogWrap(app)
    app.installEventFilter(_filter)
