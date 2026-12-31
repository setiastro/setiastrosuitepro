# src/setiastro/saspro/widgets/wrap_checkbox.py
"""A check box whose text goes on to further lines when it does not fit.

QCheckBox never wraps: in a narrow settings column a long label is cut off, which
hits the translations first (many are half as long again as the English). This one
takes the height its text needs at the width it gets. text() stays as it was given.
"""
from __future__ import annotations

from PyQt6.QtCore import QRect, QSize
from PyQt6.QtGui import QTextLayout, QTextOption
from PyQt6.QtWidgets import QCheckBox, QSizePolicy, QStyle, QStyleOptionButton


class WrapCheckBox(QCheckBox):
    def __init__(self, text: str = "", parent=None):
        super().__init__(text, parent)
        self._one_line = False
        policy = QSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        policy.setHeightForWidth(True)
        self.setSizePolicy(policy)
        self._wrapped = (None, "")

    def sizeHint(self) -> QSize:
        """The size on one line."""
        self._one_line = True       # sizeHint() asks initStyleOption() for the text
        try:
            return super().sizeHint()
        finally:
            self._one_line = False

    def _text_room(self, width: int) -> int:
        """How much of `width` the style leaves for the text."""
        option = QStyleOptionButton()
        super().initStyleOption(option)
        option.rect = QRect(0, 0, int(width), 100)
        return self.style().subElementRect(QStyle.SubElement.SE_CheckBoxContents, option, self).width()

    def wrapped_text(self, width: int) -> str:
        """The text with line breaks for a check box `width` pixels wide."""
        text, room = self.text(), max(1, self._text_room(width))
        key = (text, room, self.font().key())
        if self._wrapped[0] != key:
            lines = []
            for part in text.split("\n"):
                layout = QTextLayout(part, self.font())
                option = QTextOption()
                option.setWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
                layout.setTextOption(option)
                layout.beginLayout()
                while (line := layout.createLine()).isValid():
                    line.setLineWidth(room)
                    a = line.textStart()
                    lines.append(part[a:a + line.textLength()].rstrip())
                layout.endLayout()
                if not part:
                    lines.append("")
            self._wrapped = (key, "\n".join(lines))
        return self._wrapped[1]

    def initStyleOption(self, option):
        super().initStyleOption(option)
        if not self._one_line:
            option.text = self.wrapped_text(self.width())

    def hasHeightForWidth(self) -> bool:
        return True

    def heightForWidth(self, width: int) -> int:
        more = self.wrapped_text(width).count("\n") - self.text().count("\n")
        return self.sizeHint().height() + more * self.fontMetrics().lineSpacing()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        # said out loud: nested layouts (a group box in a form row) drop height-for-width
        self.setMinimumHeight(self.heightForWidth(self.width()))

    def minimumSizeHint(self) -> QSize:
        fm = self.fontMetrics()
        longest = max((fm.horizontalAdvance(w) for w in self.text().split()), default=0)
        return QSize(200 - self._text_room(200) + min(longest, 140), self.sizeHint().height())
