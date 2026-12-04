# src/setiastro/saspro/widgets/flow_layout.py
# SetiAstro Suite Pro  ·  Franklin Marek  ·  www.setiastro.com
"""
A row of widgets that wraps onto more rows when it runs out of width, so a
row of buttons fits a narrow window and a long translation instead of
widening its parent (and pushing a page into a horizontal scrollbar).

    row = FlowLayout(h_spacing=6, v_spacing=6)
    for b in (add_folder_btn, add_files_btn, add_master_btn):
        row.addWidget(b)
    card_layout.addLayout(row)

The minimum width is the widest single widget; the height follows the width
(heightForWidth), so the parent grows a row taller when the buttons wrap.
Hidden widgets take no space.
"""
from __future__ import annotations

from PyQt6.QtCore import QPoint, QRect, QSize, Qt
from PyQt6.QtWidgets import QLayout


class FlowLayout(QLayout):
    def __init__(self, parent=None, *, h_spacing: int = 6, v_spacing: int = 6):
        super().__init__(parent)
        self.setContentsMargins(0, 0, 0, 0)
        self._h = int(h_spacing)
        self._v = int(v_spacing)
        self._items = []

    # -- QLayout plumbing ---------------------------------------------------
    def addItem(self, item):
        self._items.append(item)

    def count(self):
        return len(self._items)

    def itemAt(self, idx):
        return self._items[idx] if 0 <= idx < len(self._items) else None

    def takeAt(self, idx):
        return self._items.pop(idx) if 0 <= idx < len(self._items) else None

    def expandingDirections(self):
        return Qt.Orientation(0)

    def hasHeightForWidth(self):
        return True

    def heightForWidth(self, width: int) -> int:
        return self._arrange(QRect(0, 0, width, 0), apply=False)

    def setGeometry(self, rect: QRect):
        super().setGeometry(rect)
        self._arrange(rect, apply=True)

    def _shown(self):
        return [it for it in self._items if it.widget() is None or not it.widget().isHidden()]

    def sizeHint(self):
        # one row: what the widgets would like when there is room
        items = self._shown()
        w = sum(it.sizeHint().width() for it in items) + self._h * max(0, len(items) - 1)
        h = max((it.sizeHint().height() for it in items), default=0)
        m = self.contentsMargins()
        return QSize(w + m.left() + m.right(), h + m.top() + m.bottom())

    def minimumSize(self):
        # the widest single widget: anything narrower wraps
        size = QSize()
        for it in self._shown():
            size = size.expandedTo(it.minimumSize()).expandedTo(QSize(it.sizeHint().width(), 0))
        m = self.contentsMargins()
        return size + QSize(m.left() + m.right(), m.top() + m.bottom())

    def _arrange(self, rect: QRect, apply: bool) -> int:
        m = self.contentsMargins()
        eff = rect.adjusted(m.left(), m.top(), -m.right(), -m.bottom())
        x, y, line_h = eff.x(), eff.y(), 0
        for it in self._shown():
            hint = it.sizeHint()
            if x > eff.x() and x + hint.width() > eff.right() + 1:
                x = eff.x()
                y += line_h + self._v
                line_h = 0
            if apply:
                it.setGeometry(QRect(QPoint(x, y), hint))
            x += hint.width() + self._h
            line_h = max(line_h, hint.height())
        return y + line_h - rect.y() + m.bottom()
