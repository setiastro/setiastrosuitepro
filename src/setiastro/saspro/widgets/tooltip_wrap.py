#saspro/widgets/tooltip_wrap.py
# SetiAstro Suite Pro  ·  Franklin Marek  ·  www.setiastro.com
"""
Wrap long tooltips app-wide.

Qt shows a plain-text tooltip on one line however long it is, so a tooltip
that explains a control properly runs across the screen. Rich text wraps.
install() puts one event filter on the application that shows any wide
plain-text tooltip (a widget's, a menu action's, a tab's or an item's in a
list, tree or table) as escaped rich text in a 340 px column instead.
Tooltips that fit on one line and tooltips that are already rich text are
left to Qt.

Tooltips are still written as plain text everywhere; nothing else changes.
"""
from __future__ import annotations

import html

from PyQt6.QtCore import QEvent, QObject, QRect, Qt
from PyQt6.QtGui import QFontMetrics
from PyQt6.QtWidgets import (
    QAbstractItemView, QApplication, QMenu, QTabBar, QToolTip, QWidget,
)

# A tooltip with a line wider than _WRAP_PX is wrapped to a _COLUMN_PX column
# (logical pixels). A table width is the one width Qt's tooltip label obeys;
# left to itself it wraps rich text to about 200 px.
_WRAP_PX = 400
_COLUMN_PX = 340

_filter: "_TooltipWrapFilter | None" = None


def _needs_wrap(tip: str) -> bool:
    if not tip or Qt.mightBeRichText(tip):
        return False
    fm = QFontMetrics(QToolTip.font())
    return max(fm.horizontalAdvance(s) for s in (tip.splitlines() or [""])) > _WRAP_PX


def _as_rich(tip: str) -> str:
    body = html.escape(tip).replace("\n", "<br>")
    return "<table width='%d'><tr><td>%s</td></tr></table>" % (_COLUMN_PX, body)


def _tip_at(obj: QObject, pos) -> str:
    """The tooltip Qt would show for `obj` at `pos` (widget coordinates)."""
    if isinstance(obj, QMenu):
        act = obj.actionAt(pos)
        if act is None:
            return ""
        tip = act.toolTip()
        # QMenu only shows a tooltip that differs from the item's own text
        return tip if tip and tip != act.text().replace("&", "") else ""
    if isinstance(obj, QTabBar):
        i = obj.tabAt(pos)
        return obj.tabToolTip(i) if i >= 0 else ""
    parent = obj.parent() if isinstance(obj, QWidget) else None
    if isinstance(parent, QAbstractItemView) and obj is parent.viewport():
        idx = parent.indexAt(pos)
        if idx.isValid():
            val = idx.data(Qt.ItemDataRole.ToolTipRole)
            return val if isinstance(val, str) else ""
        return ""
    return obj.toolTip() if isinstance(obj, QWidget) else ""


class _TooltipWrapFilter(QObject):
    def eventFilter(self, obj: QObject, ev: QEvent) -> bool:
        if ev.type() != QEvent.Type.ToolTip or not isinstance(obj, QWidget):
            return False
        try:
            tip = _tip_at(obj, ev.pos())
            if not _needs_wrap(tip):
                return False
            QToolTip.showText(ev.globalPos(), _as_rich(tip), obj, QRect(), obj.toolTipDuration())
            return True
        except Exception:
            return False


def install(app: QApplication | None = None) -> None:
    """Install the filter once on the application."""
    global _filter
    app = app or QApplication.instance()
    if app is None or _filter is not None:
        return
    _filter = _TooltipWrapFilter(app)
    app.installEventFilter(_filter)
