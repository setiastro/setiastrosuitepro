# src/setiastro/saspro/widgets/interactive_strip.py
# SetiAstro Suite Pro  ·  Franklin Marek  ·  www.setiastro.com
"""
A band for the steps that stop and show you something before a run goes on:
Interactive flat strength, the sub review plot, the cosmetic-correction tuner.
It sits above a tab's run button, outside any folded section, in the accent
colour, so the parts of a run you can watch and steer are seen first.

    strip = InteractiveStrip(self.tr("👁 Interactive"))
    strip.add_widget(self.interactive_flat_strength_cb)
    strip.add_widget(self.tune_cosmetic_btn)
    layout.addWidget(strip)

Colours come from theme_colors and follow a theme switch.
"""
from __future__ import annotations

from PyQt6.QtWidgets import QFrame, QHBoxLayout, QLabel, QSizePolicy

from setiastro.saspro.widgets.theme_colors import CARD_RADIUS, keep_themed, mix, theme_colors


class InteractiveStrip(QFrame):
    def __init__(self, title: str, parent=None, *, tooltip: str = ""):
        super().__init__(parent)
        self.setObjectName("InteractiveStrip")
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self._row = QHBoxLayout(self)
        self._row.setContentsMargins(10, 5, 10, 5)
        self._row.setSpacing(14)
        self.title_label = QLabel(title, self)
        f = self.title_label.font()
        f.setBold(True)
        self.title_label.setFont(f)
        if tooltip:
            self.title_label.setToolTip(tooltip)
        self._row.addWidget(self.title_label)
        self._row.addStretch(1)
        keep_themed(self, self._sheet)

    def add_widget(self, w, stretch: int = 0):
        """Add `w` after the ones already there (before the trailing stretch)."""
        self._row.insertWidget(self._row.count() - 1, w, stretch)
        return w

    def _sheet(self) -> str:
        c = theme_colors()
        return ("QFrame#InteractiveStrip { background: %s; border: 1px solid %s;"
                " border-left: 3px solid %s; border-radius: %dpx; }"
                % (mix(c.window, c.accent, 0.10).name(), mix(c.window, c.accent, 0.45).name(),
                   c.accent.name(), CARD_RADIUS))
