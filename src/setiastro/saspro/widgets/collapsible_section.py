# src/setiastro/saspro/widgets/collapsible_section.py
# SetiAstro Suite Pro  ·  Franklin Marek  ·  www.setiastro.com
"""
A section that folds down to one line: an arrow, its title and a summary of
what is set inside it ("Off", "On · 2× · drop 0.65"), so a closed section
still says whether anything in it is switched on.

    sec = CollapsibleSection(self.tr("Drizzle"))
    sec.body_layout().addLayout(drizzle_row)
    sec.set_summary(self.tr("On · 2×"), active=True)
    sec.toggled.connect(lambda open_: settings.setValue("…/drizzle_open", open_))

`active` shows the summary in the normal text colour, bold, instead of the
soft one: use it for a mode that changes the result (drizzle on, MFDeconv on),
so it stands out in a column of closed sections. Colours come from
theme_colors and follow a theme switch.
"""
from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import QFrame, QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget

from setiastro.saspro.widgets.theme_colors import CONTROL_RADIUS, keep_themed, theme_colors


class _Header(QFrame):
    clicked = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("SectionHeader")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def mouseReleaseEvent(self, ev):
        if ev.button() == Qt.MouseButton.LeftButton and self.rect().contains(ev.position().toPoint()):
            self.clicked.emit()
            ev.accept()
            return
        super().mouseReleaseEvent(ev)

    def keyPressEvent(self, ev):
        if ev.key() in (Qt.Key.Key_Space, Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.clicked.emit()
            ev.accept()
            return
        super().keyPressEvent(ev)


class CollapsibleSection(QWidget):
    toggled = pyqtSignal(bool)

    def __init__(self, title: str, parent=None, *, expanded: bool = False):
        super().__init__(parent)
        self._expanded = bool(expanded)
        self._active = False
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        self.header = _Header(self)
        hl = QHBoxLayout(self.header)
        hl.setContentsMargins(8, 4, 8, 4)
        hl.setSpacing(8)
        self._arrow = QLabel(self.header)
        self._arrow.setFixedWidth(12)
        self._title = QLabel(title, self.header)
        f = self._title.font()
        f.setBold(True)
        self._title.setFont(f)
        self._summary = QLabel("", self.header)
        self._summary.setTextFormat(Qt.TextFormat.PlainText)
        self._summary.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        hl.addWidget(self._arrow)
        hl.addWidget(self._title)
        hl.addSpacing(10)
        hl.addWidget(self._summary, 1)
        outer.addWidget(self.header)
        keep_themed(self.header, self._header_sheet)
        keep_themed(self._summary, self._summary_sheet)

        self.body = QWidget(self)
        self._body_layout = QVBoxLayout(self.body)
        self._body_layout.setContentsMargins(22, 6, 6, 8)
        self._body_layout.setSpacing(6)
        outer.addWidget(self.body)

        self.header.clicked.connect(self.toggle)
        self._apply()

    # ── public ──────────────────────────────────────────────────────────
    def body_layout(self) -> QVBoxLayout:
        return self._body_layout

    def title(self) -> str:
        return self._title.text()

    def summary(self) -> str:
        return self._summary.text()

    def set_summary(self, text: str, active: bool = False):
        self._summary.setText(text or "")
        self._summary.setToolTip(text or "")
        if bool(active) != self._active:
            self._active = bool(active)
            self._summary.setStyleSheet(self._summary_sheet())
            f = self._summary.font()
            f.setBold(self._active)
            self._summary.setFont(f)

    def is_expanded(self) -> bool:
        return self._expanded

    def set_expanded(self, on: bool):
        on = bool(on)
        if on == self._expanded:
            return
        self._expanded = on
        self._apply()
        self.toggled.emit(on)

    def toggle(self):
        self.set_expanded(not self._expanded)

    # ── internals ───────────────────────────────────────────────────────
    def _apply(self):
        self.body.setVisible(self._expanded)
        self._arrow.setText("▾" if self._expanded else "▸")

    def _header_sheet(self) -> str:
        c = theme_colors()
        return ("QFrame#SectionHeader { background: %s; border: 1px solid %s; border-radius: %dpx; }"
                "QFrame#SectionHeader:hover { background: %s; }"
                "QFrame#SectionHeader:focus { border: 1px solid %s; }"
                % (c.raised.name(), c.line.name(), CONTROL_RADIUS, c.hover.name(), c.accent.name()))

    def _summary_sheet(self) -> str:
        c = theme_colors()
        return "color: %s;" % (c.text.name() if self._active else c.soft.name())
