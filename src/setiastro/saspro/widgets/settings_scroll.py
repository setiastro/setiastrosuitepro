# src/setiastro/saspro/widgets/settings_scroll.py
"""A tool's settings column that scrolls only when the window is too short.

Copied from Survey Gradient's _SettingsScroll (survey_gradient.py) so other
tools can share it. A plain QScrollArea caps its size hint at about 24 text
lines, so a column scrolls even in a window with room to spare, and it
measures wrapping labels at the wrong width.

It also follows its contents: when rows are shown or hidden (a tool switching
modes), it measures again once the contents have been laid out and tells the
layout it sits in, so the column grows or shrinks with them.
"""
from __future__ import annotations

from PyQt6.QtCore import QEvent, QSize, Qt, QTimer
from PyQt6.QtWidgets import QFrame, QScrollArea, QSizePolicy


class SettingsScroll(QScrollArea):
    """The settings column: as tall as its contents when the window has the
    room, scrolling when it has not. No horizontal scroll bar: the column is
    as wide as its contents."""

    _MIN_H = 200

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        self.viewport().setAutoFillBackground(False)
        self._measured = None
        # one pass of the event loop later: nested layouts (group boxes inside
        # the contents) settle one posted event after another
        self._remeasure = QTimer(self)
        self._remeasure.setSingleShot(True)
        self._remeasure.setInterval(0)
        self._remeasure.timeout.connect(self._contents_changed)

    def setWidget(self, w):
        w.setAutoFillBackground(False)
        super().setWidget(w)
        w.installEventFilter(self)

    def eventFilter(self, o, e):
        if o is self.widget() and e.type() == QEvent.Type.LayoutRequest:
            self._remeasure.start()
        return super().eventFilter(o, e)

    def _contents_changed(self):
        w = self.widget()
        if w is None:
            return
        size = (w.sizeHint().width(), self.content_height())
        if size != self._measured:
            self._measured = size
            self.updateGeometry()

    def content_height(self, width: int | None = None) -> int:
        """Height the contents need at `width` (default: the current one).
        Wrapping labels make the height depend on the width; the plain size
        hint measures them at some other width and leaves a gap."""
        w = self.widget()
        if w is None:
            return 0
        if width is None or width <= 0:
            width = self.width() - 2 * self.frameWidth() if self.isVisible() else 0
            if width <= 0:
                width = w.sizeHint().width()
        # Measured as if the scroll bar were showing. One shown for a moment
        # while the contents change narrows them, wrapping labels grow taller
        # at that width, and Qt keeps the bar while the contents are taller
        # than the column - so it would never go away again. The line this
        # can add lands in the stretch below the last setting.
        if self.verticalScrollBarPolicy() != Qt.ScrollBarPolicy.ScrollBarAlwaysOff:
            width -= self.verticalScrollBar().sizeHint().width()
        width = max(int(width), w.minimumSizeHint().width())
        if w.hasHeightForWidth():
            h = w.heightForWidth(int(width))
            if h >= 0:
                return h
        return w.sizeHint().height()

    def hasHeightForWidth(self):
        w = self.widget()
        return w is not None and w.hasHeightForWidth()

    def heightForWidth(self, width):
        return self.content_height(width) if self.widget() is not None else -1

    def sizeHint(self):
        # No room kept for the scroll bar: it only shows when the window is
        # too short.
        w = self.widget()
        if w is None:
            return super().sizeHint()
        return QSize(w.sizeHint().width(), self.content_height())

    def minimumSizeHint(self):
        w = self.widget()
        if w is None:
            return super().minimumSizeHint()
        return QSize(w.minimumSizeHint().width(), min(self.content_height(), self._MIN_H))
