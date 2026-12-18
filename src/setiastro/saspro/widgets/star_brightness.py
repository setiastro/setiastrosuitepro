# src/setiastro/saspro/widgets/star_brightness.py
"""
Star brightness: the one control of the Star Screen blend, the same widget in
Layers, Image Combine and Add Stars. It is the midtones slider mirrored
(layers.star_screen uses midtones 1 - value): 0.5 changes nothing, right
brightens the stars as moving midtones left does, left dims them.
"""
from __future__ import annotations

from PyQt6.QtCore import QCoreApplication, Qt, pyqtSignal
from PyQt6.QtWidgets import QDoubleSpinBox, QHBoxLayout, QSlider, QWidget

_STEPS = 1000           # slider ticks over 0..1, the spin box's three decimals


def star_brightness_label() -> str:
    """'Star brightness', translated once for every window that shows the slider."""
    return QCoreApplication.translate("StarBrightnessSlider", "Star brightness")


def star_brightness_tip() -> str:
    return QCoreApplication.translate(
        "StarBrightnessSlider",
        "How bright the stars go back in. 0.5 puts them back as they are; right brightens "
        "them, left dims them. It works like the midtones slider reversed: moving this right "
        "is moving midtones left. Black stays black and white stays white, so the background "
        "is not lifted and clipped star cores stay white, which lowering the opacity can't do.")


class StarBrightnessSlider(QWidget):
    """A slider and a 0.000-1.000 box kept in step; valueChanged(float) on every change."""
    valueChanged = pyqtSignal(float)

    def __init__(self, parent=None, value: float = 0.5):
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, _STEPS)
        self.spin = QDoubleSpinBox()
        self.spin.setRange(0.0, 1.0)
        self.spin.setDecimals(3)
        self.spin.setSingleStep(0.01)
        v = min(1.0, max(0.0, float(value)))
        self.slider.setValue(int(round(v * _STEPS)))
        self.spin.setValue(v)
        lay.addWidget(self.slider, 1)
        lay.addWidget(self.spin)
        tip = star_brightness_tip()
        for w in (self, self.slider, self.spin):
            w.setToolTip(tip)
        self.slider.valueChanged.connect(self._from_slider)
        self.spin.valueChanged.connect(self._from_spin)

    def value(self) -> float:
        return float(self.spin.value())

    def setValue(self, v: float) -> None:
        self.spin.setValue(min(1.0, max(0.0, float(v))))

    def _from_slider(self, i: int) -> None:
        v = i / _STEPS
        if abs(self.spin.value() - v) > 0.0005:
            self.spin.blockSignals(True)
            self.spin.setValue(v)
            self.spin.blockSignals(False)
        self.valueChanged.emit(self.value())

    def _from_spin(self, v: float) -> None:
        i = int(round(float(v) * _STEPS))
        if self.slider.value() != i:
            self.slider.blockSignals(True)
            self.slider.setValue(i)
            self.slider.blockSignals(False)
        self.valueChanged.emit(float(v))
