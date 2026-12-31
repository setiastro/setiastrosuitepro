# src/setiastro/saspro/stat_stretch_ui.py
# SetiAstro Suite Pro  ·  Franklin Marek  ·  www.setiastro.com
"""
Widgets for the Statistical Stretch window.

    SettingsCard      a titled group of settings
    number_box        a spin box that stays in step with a slider
    PresetButtons     the user's named presets: one button each, click to use it
    StretchCurvePlot  the curve a match used, with the reference's levels as dots
    MatchReport       "Match to Reference Image": that plot and one line on how close it came
    MatchDetails      its window with every number: the plot larger, a table of brightness
                      levels and, in words, how the images were measured and matched

They draw and store; the window (stat_stretch.StatisticalStretchDialog) owns the
settings and the stretch.
"""
from __future__ import annotations

import html
import json
import math

import numpy as np
from PyQt6.QtCore import QPointF, QRectF, QSettings, QSize, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import (QDialog, QDoubleSpinBox, QFrame, QHBoxLayout, QInputDialog, QLabel, QLineEdit, QMenu,
                             QMessageBox, QPushButton, QSizePolicy, QSlider, QTabBar, QToolButton,
                             QVBoxLayout, QWidget)

from setiastro.saspro.widgets.flow_layout import FlowLayout
from setiastro.saspro.widgets.theme_colors import (CARD_RADIUS, CONTROL_RADIUS, PALETTE_EVENTS,
                                                   keep_themed, soft_text, theme_colors)

# lines on the plot's background, light theme and dark theme
CHANNEL_COLORS = {"R": ("#d03b3b", "#ee6a6a"), "G": ("#278544", "#52c26f"), "B": ("#2f6fd6", "#6ba0f7")}


def channel_color(name: str, c) -> QColor:
    """A channel's colour on the current theme; a mono image has the theme's own."""
    return QColor(CHANNEL_COLORS[name][bool(c.dark)]) if name in CHANNEL_COLORS else QColor(c.accent)


# ─────────────────────────────────────────────────────────────────────────────
# Settings
# ─────────────────────────────────────────────────────────────────────────────
class SettingsCard(QFrame):
    """A titled group of settings on a rounded panel. Painted, not styled: a style
    sheet here would pin the colours of every control inside it."""

    def __init__(self, title: str, parent=None):
        super().__init__(parent)
        self.body = QVBoxLayout(self)
        self.body.setContentsMargins(12, 9, 12, 11)
        self.body.setSpacing(7)
        self.title = QLabel(title, self)
        f = self.title.font()
        f.setBold(True)
        self.title.setFont(f)
        self.body.addWidget(self.title)

    def paintEvent(self, _ev):
        c = theme_colors()
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        path = QPainterPath()
        path.addRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), CARD_RADIUS, CARD_RADIUS)
        p.fillPath(path, c.raised)
        p.setPen(QPen(c.line, 1.0))
        p.drawPath(path)
        p.end()


def number_box(slider: QSlider, *, factor: float = 100.0, decimals: int = 2, step: float = 0.05) -> QDoubleSpinBox:
    """A spin box for `slider` (value = slider / factor). Moving either moves the other;
    the slider stays the one that announces changes."""
    box = QDoubleSpinBox()
    box.setDecimals(decimals)
    box.setRange(slider.minimum() / factor, slider.maximum() / factor)
    box.setSingleStep(step)
    box.setFixedWidth(72)
    box.setToolTip(slider.toolTip())

    def follow(_v=None):
        v = slider.value() / factor
        # only when it differs: rewriting the text while it is typed moves the cursor
        if abs(box.value() - v) > 0.5 / factor:
            box.blockSignals(True)
            box.setValue(v)
            box.blockSignals(False)

    follow()
    slider.valueChanged.connect(follow)
    box.valueChanged.connect(lambda v: slider.setValue(int(round(v * factor))))
    box.follow = follow         # for a slider that was moved with its signals blocked
    return box


# ─────────────────────────────────────────────────────────────────────────────
# Named presets
# ─────────────────────────────────────────────────────────────────────────────
class PresetButtons(QWidget):
    """
    The user's presets as a row of buttons. A click uses one; its arrow opens replace,
    rename and delete; "Save…" adds the current settings under a name. The preset the
    settings are equal to is marked, so it is plain which one is in use.

        key       the QSettings key the list is kept under (JSON)
        current   returns the settings as a dict
        describe  returns one line of text for a dict (the tooltip)
        older     returns [(name, dict)] to start from when nothing was saved yet
    """
    chosen = pyqtSignal(dict)

    MAX_NAME = 40

    def __init__(self, key: str, current, describe, parent=None, older=None):
        super().__init__(parent)
        self._key, self._current, self._describe = key, current, describe
        self._chips: list[QToolButton] = []
        self._flow = FlowLayout(self, h_spacing=6, v_spacing=6)
        self._flow.setContentsMargins(0, 0, 0, 0)
        self._hint = soft_text(QLabel(self.tr("Save settings you like and they stay here as a button.")))
        self.btn_save = QToolButton(self)
        self.btn_save.setObjectName("PresetSave")
        self.btn_save.setText(self.tr("+ Save…"))
        self.btn_save.setToolTip(self.tr("Saves the current settings as a preset with a name of your choice."))
        self.btn_save.clicked.connect(self.save_current)
        keep_themed(self, self._sheet)
        self._presets = self._load(older)
        self._rebuild()

    # the row must not make its column as wide as all buttons side by side
    def sizeHint(self):
        w = 300
        return QSize(w, self._flow.heightForWidth(w))

    def hasHeightForWidth(self):
        return True

    def heightForWidth(self, w):
        return self._flow.heightForWidth(w)

    @staticmethod
    def _sheet() -> str:
        c = theme_colors()
        return (
            "QToolButton#PresetChip, QToolButton#PresetSave {{ background: {bg}; border: 1px solid {line};"
            " border-radius: {r}px; padding: 4px 10px; }}"
            "QToolButton#PresetChip {{ padding-right: 24px; }}"
            "QToolButton#PresetSave {{ border-style: dashed; }}"
            "QToolButton#PresetChip:hover, QToolButton#PresetSave:hover {{ background: {hover}; }}"
            "QToolButton#PresetChip:checked {{ background: {sel}; border: 1px solid {accent}; }}"
            "QToolButton#PresetChip::menu-button {{ border: none; width: 20px; }}"
        ).format(bg=c.window.name(), line=c.border.name(), hover=c.hover.name(), sel=c.selected.name(),
                 accent=c.accent.name(), r=CONTROL_RADIUS)

    # ── the list ────────────────────────────────────────────────────────
    def _load(self, older) -> list:
        raw = QSettings().value(self._key, None)
        if raw is None:
            got = [(str(n), dict(p)) for n, p in (older() if older else [])]
            if got:
                self._presets = got
                self._store()
            return got
        try:
            return [(str(e["name"]), dict(e["settings"])) for e in json.loads(raw)]
        except Exception:
            return []

    def _store(self):
        QSettings().setValue(self._key, json.dumps([dict(name=n, settings=p) for n, p in self._presets]))

    def names(self) -> list:
        return [n for n, _p in self._presets]

    def _rebuild(self):
        while self._flow.count():
            self._flow.takeAt(0)
        for b in self._chips:
            b.hide()
            b.deleteLater()
        self._chips = []
        for i, (name, p) in enumerate(self._presets):
            b = QToolButton(self)
            b.setObjectName("PresetChip")
            b.setText(b.fontMetrics().elidedText(name, Qt.TextElideMode.ElideRight, 170).replace("&", "&&"))
            b.setToolTip(html.escape(name) + "<br>" + html.escape(self._describe(p)))
            b.setAccessibleName(name)
            b.setCheckable(True)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)
            m = QMenu(b)
            m.addAction(self.tr("Replace with the current settings"), lambda i=i: self._replace(i))
            m.addAction(self.tr("Rename…"), lambda i=i: self._rename(i))
            m.addSeparator()
            m.addAction(self.tr("Delete…"), lambda i=i: self._delete(i))
            b.setMenu(m)
            b.clicked.connect(lambda _on, i=i: self._use(i))
            self._chips.append(b)
            self._flow.addWidget(b)
            b.show()
        self._flow.addWidget(self.btn_save)
        self._hint.setVisible(not self._presets)
        self.mark()
        self.updateGeometry()
        # a row that keeps its height gets no resize, so the buttons would keep their old places
        self._flow.invalidate()
        self._flow.activate()

    def hint_label(self) -> QLabel:
        """The line shown while there is no preset yet (the window places it)."""
        return self._hint

    def mark(self):
        """Mark the preset the current settings are equal to."""
        now = self._current()
        for b, (_n, p) in zip(self._chips, self._presets):
            b.setChecked(all(self._same(p.get(k, v), v) for k, v in now.items()))

    @staticmethod
    def _same(a, b) -> bool:
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            return abs(float(a) - float(b)) < 1e-6
        return a == b

    # ── what the buttons do ─────────────────────────────────────────────
    def _use(self, i: int):
        self.chosen.emit(dict(self._presets[i][1]))
        self.mark()

    def _ask_name(self, title: str, text: str) -> str:
        name, ok = QInputDialog.getText(self, title, self.tr("Name:"), QLineEdit.EchoMode.Normal, text)
        return " ".join(name.split())[:self.MAX_NAME] if ok else ""

    def _find(self, name: str) -> int:
        return next((i for i, n in enumerate(self.names()) if n.casefold() == name.casefold()), -1)

    def save_current(self):
        n = len(self._presets) + 1
        while self._find(self.tr("Preset {0}").format(n)) >= 0:
            n += 1
        name = self._ask_name(self.tr("Save preset"), self.tr("Preset {0}").format(n))
        if not name:
            return
        i = self._find(name)
        if i >= 0:
            if QMessageBox.question(
                    self, self.tr("Save preset"),
                    self.tr("There is already a preset called '{0}'. Replace it?").format(self._presets[i][0]),
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
                return
            self._replace(i)
            return
        self._presets.append((name, self._current()))
        self._store()
        self._rebuild()

    def _replace(self, i: int):
        self._presets[i] = (self._presets[i][0], self._current())
        self._store()
        self._rebuild()

    def _rename(self, i: int):
        old, p = self._presets[i]
        name = self._ask_name(self.tr("Rename preset"), old)
        if not name or name == old:
            return
        if self._find(name) not in (-1, i):
            QMessageBox.information(self, self.tr("Rename preset"),
                                    self.tr("There is already a preset called '{0}'.").format(name))
            return
        self._presets[i] = (name, p)
        self._store()
        self._rebuild()

    def _delete(self, i: int):
        if QMessageBox.question(
                self, self.tr("Delete preset"),
                self.tr("Delete the preset '{0}'?").format(self._presets[i][0]),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
            return
        del self._presets[i]
        self._store()
        self._rebuild()


def primary_button(text: str, parent=None) -> QPushButton:
    """The button to press when everything is set: the theme's selection colour."""
    def sheet():
        c = theme_colors()
        return ("QPushButton {{ background: {a}; color: {t}; font-weight: bold; border: none;"
                " border-radius: {r}px; padding: 8px 26px; }}"
                "QPushButton:hover {{ background: {h}; }}"
                "QPushButton:disabled {{ background: {d}; color: {m}; }}").format(
                    a=c.accent.name(), t=c.on_accent.name(), h=c.accent_hover.name(), d=c.hover.name(),
                    m=c.muted.name(), r=CONTROL_RADIUS)
    return keep_themed(QPushButton(text, parent), sheet)


# ─────────────────────────────────────────────────────────────────────────────
# The match, shown
# ─────────────────────────────────────────────────────────────────────────────
class StretchCurvePlot(QWidget):
    """
    The curve(s) a match used, from the image's own brightness (before) to the brightness
    after, with one circle per measured level: where the reference has that level. A thin
    line joins each circle to the curve, so what is left between the two images can be seen.

    The horizontal axis is the brightness above the black point on a log scale. On a plain
    scale all of the sky and most of a nebula would sit in the first few pixels.

    A legend names line and circles. The levels are named beside their circles for one
    channel: the only one, or the one chosen with `set_channel` (the others step back).
    """

    # which levels get a name first when there is not room for all
    _NAMED = (50.0, 99.0, 99.9, 95.0, 0.1)

    def __init__(self, parent=None, height: int = 226):
        super().__init__(parent)
        self._sets: list = []       # [(name, b, k, levels before, levels of the reference, sky before, sky ref.)]
        self._q: list = []
        self._channel = None
        self._hover = None
        self._height = height
        self.setMinimumHeight(height)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setMouseTracking(True)

    def sizeHint(self):
        return QSize(320, self._height)

    def set_match(self, m: dict | None):
        self._sets = [] if not m else [
            (n, float(b), float(k), [float(v) for v in before], [float(v) for v in ref], float(x), float(y))
            for n, b, k, before, ref, x, y in zip(
                m["planes"], m["black_point"], m["strength"], m["image_values"], m["reference_values"],
                m["linear_sky"], m["reference_sky"])]
        self._q = [float(q) for q in m["percentiles"]] if m else []
        self._hover = None
        if self._sets:
            self._s = max(0.4 * min(max(x - b, 1e-7) for _n, b, _k, _v, _r, x, _y in self._sets), 1e-7)
            far = 1e-6
            for _n, b, k, before, _r, _x, _y in self._sets:
                far = max(far, 1.4 * (before[-1] - b), 19.0 * (1.0 - b) / (k + 19.0))     # up to 0.95 at least
            self._far = min(far, 1.0 - min(s[1] for s in self._sets))
        self.update()

    def set_channel(self, i: int | None):
        """Name the levels of channel `i` and let the others step back; None = all alike."""
        self._channel = i
        self.update()

    # ── coordinates ─────────────────────────────────────────────────────
    _LEAD = 0.06        # the part left of the black point

    def _u(self, d: float) -> float:
        """0..1 across the plot for a brightness `d` above the black point."""
        if d <= 0:
            return self._LEAD
        return self._LEAD + (1 - self._LEAD) * math.log1p(d / self._s) / math.log1p(self._far / self._s)

    def _d(self, u: float) -> float:
        t = (u - self._LEAD) / (1 - self._LEAD)
        return 0.0 if t <= 0 else self._s * math.expm1(t * math.log1p(self._far / self._s))

    @staticmethod
    def _y(d: float, b: float, k: float) -> float:
        if d <= 0:
            return 0.0
        return k * d / (k * d + max(1.0 - b - d, 1e-9))

    def _box(self) -> QRectF:
        fm = QFontMetrics(self._font())
        h = fm.height()
        return QRectF(self.rect()).adjusted(h + fm.horizontalAdvance("0.75") + 10, 1.4 * h + 8, -10, -2 * h - 12)

    def _font(self) -> QFont:
        f = QFont(self.font())
        f.setPointSizeF(max(6.5, self.font().pointSizeF() * 0.9))
        return f

    def how_to_read(self) -> QLabel:
        """The line that goes under the plot."""
        lb = soft_text(QLabel(self.tr(
            "Each circle is a brightness level of the reference. On the line, this image matches it there. "
            "Above the line, the reference is brighter; below, it is darker.")))
        lb.setWordWrap(True)
        return lb

    def level_text(self, q: float) -> str:
        """A level inside a sentence."""
        return self.tr("the median") if q == 50 else f"{q:g}%"

    def _level_name(self, q: float) -> str:
        return {50.0: self.tr("median"), 0.1: self.tr("darkest"), 99.9: self.tr("brightest")}.get(q, f"{q:g}%")

    # ── painting ────────────────────────────────────────────────────────
    def paintEvent(self, _ev):
        c = theme_colors()
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = self._box()
        p.fillRect(r, c.window)
        p.setFont(self._font())
        fm = p.fontMetrics()
        self._paint_legend(p, c, fm, r)
        for v in (0.0, 0.25, 0.5, 0.75, 1.0):
            y = r.bottom() - v * r.height()
            p.setPen(QPen(c.line, 1.0))
            p.drawLine(QPointF(r.left(), y), QPointF(r.right(), y))
            p.setPen(c.soft)
            p.drawText(QRectF(0, y - fm.height() / 2, r.left() - 6, fm.height()),
                       Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, f"{v:g}")
        p.save()
        p.translate(0, r.center().y())
        p.rotate(-90)
        p.drawText(QRectF(-r.height() / 2, 0, r.height(), fm.height()), Qt.AlignmentFlag.AlignCenter,
                   fm.elidedText(self.tr("After the stretch"), Qt.TextElideMode.ElideRight, int(r.height())))
        p.restore()
        if not self._sets:
            p.end()
            return
        x_of = lambda d: r.left() + self._u(d) * r.width()              # noqa: E731
        y_of = lambda v: r.bottom() - min(max(v, 0.0), 1.0) * r.height()    # noqa: E731

        # the black point and the decades above it
        last = -1e9
        ticks = [(0.0, self.tr("black"))] + [(10.0 ** e, f"{10.0 ** e:g}") for e in range(-7, 1)]
        for d, label in ticks:
            if d > self._far or (d and d < 1.5 * self._s):
                continue
            x, w = x_of(d), fm.horizontalAdvance(label)
            left = max(x - w / 2, r.left() - 4)
            if left < last + 8:
                continue
            last = left + w
            p.setPen(QPen(c.line, 1.0, Qt.PenStyle.DashLine if d == 0 else Qt.PenStyle.SolidLine))
            p.drawLine(QPointF(x, r.top()), QPointF(x, r.bottom()))
            p.setPen(c.soft)
            p.drawText(QRectF(left - 2, r.bottom() + 3, w + 4, fm.height()), Qt.AlignmentFlag.AlignCenter, label)
        p.setPen(c.soft)
        p.drawText(QRectF(r.left(), r.bottom() + fm.height() + 6, r.width(), fm.height()),
                   Qt.AlignmentFlag.AlignCenter, fm.elidedText(
                       self.tr("Before the stretch, above the black point"), Qt.TextElideMode.ElideRight,
                       int(r.width())))

        p.save()
        p.setClipRect(r.adjusted(-6, -6, 6, 6))
        one = 0 if len(self._sets) == 1 else self._channel
        order = [i for i in range(len(self._sets)) if i != one] + ([one] if one is not None else [])
        for i in order:                                                 # the chosen channel on top
            n, b, k, before, ref, _sx, _sy = self._sets[i]
            p.setOpacity(1.0 if one is None or i == one else 0.3)
            col = channel_color(n, c)
            path = QPainterPath(QPointF(r.left(), y_of(0)))
            path.lineTo(QPointF(x_of(0), y_of(0)))
            for s in range(1, 161):
                d = self._d(self._LEAD + (1 - self._LEAD) * s / 160)
                path.lineTo(QPointF(x_of(d), y_of(self._y(d, b, k))))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(col, 1.0, Qt.PenStyle.DotLine))
            for x, y in zip(before, ref):                               # what is left to the reference
                p.drawLine(QPointF(x_of(x - b), y_of(y)), QPointF(x_of(x - b), y_of(self._y(x - b, b, k))))
            p.setPen(QPen(col, 2.0))
            p.drawPath(path)
            p.setPen(QPen(col, 1.6))
            p.setBrush(c.window)
            for x, y in zip(before, ref):
                p.drawEllipse(QPointF(x_of(x - b), y_of(y)), 3.6, 3.6)
        p.setOpacity(1.0)
        if one is not None:
            self._paint_names(p, r, c, fm, self._sets[one], x_of, y_of)
        if self._hover is not None:
            self._paint_hover(p, r, c, fm, x_of, y_of)
        p.restore()
        p.end()

    def _paint_legend(self, p, c, fm, r):
        """line = the stretch, circle = the reference; for colour the letters of the lines"""
        y, x = 2 + fm.height() / 2, r.left()
        one = len(self._sets) < 2
        ink = c.accent if one else c.text

        def word(text):
            nonlocal x
            p.setPen(c.text)
            p.drawText(QPointF(x, y - fm.height() / 2 + fm.ascent()), text)
            x += fm.horizontalAdvance(text) + 14

        p.setPen(QPen(ink, 2.0))
        p.drawLine(QPointF(x, y), QPointF(x + 18, y))
        x += 23
        word(self.tr("this stretch"))
        p.setPen(QPen(ink, 1.6))
        p.setBrush(c.window)
        p.drawEllipse(QPointF(x + 4, y), 3.6, 3.6)
        x += 12
        word(self.tr("the reference"))
        if not one:
            for n, *_ in self._sets:
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(channel_color(n, c))
                p.drawRoundedRect(QRectF(x, y - 4, 8, 8), 2, 2)
                x += 12
                word(n)

    def _paint_names(self, p, r, c, fm, one, x_of, y_of):
        """Names beside the circles, as many as fit without touching anything."""
        _n, b, k, before, ref, sky_x, sky_y = one
        marks = [QPointF(x_of(x - b), y_of(y)) for x, y in zip(before, ref)]
        taken = [QRectF(m.x() - 5, m.y() - 5, 10, 10) for m in marks]
        wanted = [(self.tr("sky"), QPointF(x_of(sky_x - b), y_of(sky_y)))]
        wanted += [(self._level_name(q), marks[self._q.index(q)]) for q in self._NAMED if q in self._q]
        p.setPen(c.text)
        for text, at in wanted:
            w, h = fm.horizontalAdvance(text) + 2, fm.height() - 2
            for x, y in ((at.x() - w - 7, at.y() - h / 2), (at.x() - w - 6, at.y() - h - 1),
                         (at.x() - w / 2, at.y() - h - 6), (at.x() + 7, at.y() + 3), (at.x() + 7, at.y() - h / 2)):
                box = QRectF(x, y, w, h)
                if not r.contains(box) or any(box.intersects(o) for o in taken):
                    continue
                xs = [box.left() + box.width() * f for f in (0, 0.25, 0.5, 0.75, 1)]     # clear of the curve too
                if any(box.top() - 2 < y_of(self._y(self._d((v - r.left()) / r.width()), b, k)) < box.bottom() + 2
                       for v in xs):
                    continue
                p.drawText(box, Qt.AlignmentFlag.AlignCenter, text)
                taken.append(box)
                break

    def _paint_hover(self, p, r, c, fm, x_of, y_of):
        d = self._d(self._hover)
        x = r.left() + self._hover * r.width()
        p.setPen(QPen(c.soft, 1.0, Qt.PenStyle.DotLine))
        p.drawLine(QPointF(x, r.top()), QPointF(x, r.bottom()))
        rows = []
        for n, b, k, *_ in self._sets:
            v = self._y(d, b, k)
            col = channel_color(n, c)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(col)
            p.drawEllipse(QPointF(x, y_of(v)), 3.0, 3.0)
            rows.append(((n + "  ") if n in CHANNEL_COLORS else "") + f"{b + d:.5f} → {v:.3f}")
        w = max(fm.horizontalAdvance(t) for t in rows) + 12
        h = fm.height() * len(rows) + 6
        left = x + 8 if x + 8 + w < r.right() else x - 8 - w
        box = QRectF(left, r.top() + 4, w, h)
        p.setPen(QPen(c.border, 1.0))
        p.setBrush(c.raised)
        p.drawRoundedRect(box, 3, 3)
        p.setPen(c.text)
        for i, t in enumerate(rows):
            p.drawText(QRectF(box.left() + 6, box.top() + 3 + i * fm.height(), w, fm.height()),
                       Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, t)

    def mouseMoveEvent(self, e):
        r = self._box()
        inside = bool(self._sets) and r.contains(e.position())
        self._hover = (e.position().x() - r.left()) / r.width() if inside else None
        self.update()

    def leaveEvent(self, e):
        self._hover = None
        self.update()
        super().leaveEvent(e)


class MatchReport(QWidget):
    """What "Match to Reference Image" did, for one finished preview: how close it came and
    the curve. The numbers behind it open in a window of their own (MatchDetails), so the
    settings column stays short enough for a 1080p screen."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._m = None
        self._waiting = ""
        self.details: MatchDetails | None = None
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        self.card = SettingsCard(self.tr("How it was matched"), self)
        self.lbl_fit = QLabel("")
        self.lbl_fit.setWordWrap(True)
        self.card.body.addWidget(self.lbl_fit)
        self.plot = StretchCurvePlot()
        self.card.body.addWidget(self.plot)
        self.lbl_how = self.plot.how_to_read()
        self.card.body.addWidget(self.lbl_how)
        self.btn_details = QPushButton(self.tr("Show all numbers…"))
        self.btn_details.setToolTip(self.tr("Opens a window with every level, where the sky was measured, how the "
                                            "black point was chosen, and the formula."))
        self.btn_details.setAutoDefault(False)
        self.btn_details.clicked.connect(self.open_details)
        self.card.body.addWidget(self.btn_details, 0, Qt.AlignmentFlag.AlignLeft)
        v.addWidget(self.card)
        self.set_waiting("")

    def set_waiting(self, text: str):
        """No finished match to show: say why, or that it is on its way."""
        self._m, self._waiting = None, text
        self._show()

    def set_match(self, m: dict):
        """`m` = the numbers imageops.stretch_match reports for the "statistics" mode."""
        self._m = m
        self.plot.set_match(m)
        self._show()

    def _show(self):
        m = self._m
        for w in (self.plot, self.lbl_how, self.btn_details):
            w.setVisible(m is not None)
        if m is None:
            self.lbl_fit.setText(self._waiting)
        else:
            mean, worst, q = match_distance(m)
            self.lbl_fit.setText(self.tr("On average {0:.3f} away from the reference, at most {1:.3f} (at {2}), on a "
                                         "scale from 0 (black) to 1 (white).").format(
                                             mean, worst, self.plot.level_text(q)))
        if self.details is not None:
            self.details.show_match(m, self._waiting)

    def open_details(self):
        """The window with the numbers. It stays open beside the tool and follows each preview."""
        if self.details is None:
            self.details = MatchDetails(self.window())
        self.details.show_match(self._m, self._waiting)
        self.details.show()
        self.details.raise_()
        self.details.activateWindow()

    def close_details(self):
        if self.details is not None:
            self.details.close()


def match_distance(m: dict) -> tuple[float, float, float]:
    """(mean, largest, level of the largest) distance between result and reference, over all
    levels but the two ends, which are a handful of blocks each."""
    ref = np.asarray(m["reference_values"], dtype=float)[:, 1:-1]
    got = np.asarray(m["result_values"], dtype=float)[:, 1:-1]
    off = np.abs(got - ref)
    return float(off.mean()), float(off.max()), m["percentiles"][1:-1][int(np.argmax(off.max(axis=0)))]


class MatchDetails(QDialog):
    """Everything about one match: the plot, the table of levels and the explanation."""

    def __init__(self, parent=None):
        super().__init__(parent)
        from setiastro.saspro.widgets.settings_scroll import SettingsScroll
        self._m = None
        self.setWindowTitle(self.tr("How it was matched"))
        self.setSizeGripEnabled(True)

        self.lbl_fit = QLabel("")
        self.lbl_fit.setWordWrap(True)
        self.plot = StretchCurvePlot(height=290)
        self.lbl_how = self.plot.how_to_read()
        self.tabs = QTabBar()
        self.tabs.setDrawBase(False)
        self.tabs.setExpanding(False)
        for n in "RGB":
            self.tabs.addTab(n)
        self.tabs.currentChanged.connect(lambda _i: self._render())
        self.table = self._rich()
        self.text = self._rich()

        left = QVBoxLayout()
        left.addWidget(self.plot)
        left.addWidget(self.lbl_how)
        left.addStretch(1)
        right = QVBoxLayout()
        right.addWidget(self.tabs)
        right.addWidget(self.table)
        right.addStretch(1)
        top = QHBoxLayout()
        top.setSpacing(18)
        top.addLayout(left, 1)
        top.addLayout(right, 1)
        inside = QWidget()
        v = QVBoxLayout(inside)
        v.setContentsMargins(4, 2, 8, 4)
        v.setSpacing(8)
        v.addWidget(self.lbl_fit)
        v.addLayout(top)
        v.addWidget(self.text)
        v.addStretch(1)
        scroll = SettingsScroll()
        scroll.setWidget(inside)
        QVBoxLayout(self).addWidget(scroll)
        scr = (parent or self).screen()
        room = scr.availableGeometry().size() if scr is not None else QSize(1366, 728)
        self.resize(QSize(900, 690).boundedTo(QSize(int(room.width() * 0.95), int(room.height() * 0.88))))

    @staticmethod
    def _rich() -> QLabel:
        lb = QLabel("")
        lb.setTextFormat(Qt.TextFormat.RichText)
        lb.setWordWrap(True)
        lb.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        lb.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        return lb

    def show_match(self, m: dict | None, waiting: str = ""):
        self._m, self._waiting = m, waiting
        if m is not None:
            self.plot.set_match(m)
        self._render()

    def changeEvent(self, ev):
        if ev.type() in PALETTE_EVENTS:
            self._render()
        super().changeEvent(ev)

    def _render(self):
        m = self._m
        for w in (self.plot, self.lbl_how, self.table, self.text):
            w.setVisible(m is not None)
        colour = m is not None and len(m["planes"]) == 3
        self.tabs.setVisible(colour)
        if m is None:
            self.lbl_fit.setText(getattr(self, "_waiting", ""))
            return
        i = self.tabs.currentIndex() if colour else 0
        self.plot.set_channel(i)
        self.lbl_fit.setText(self._fit_line(m))
        self.table.setText(self._table(m, i))
        self.text.setText(self._words(m, i))

    # ── text ────────────────────────────────────────────────────────────
    def _fit_line(self, m: dict) -> str:
        mean, worst, q = match_distance(m)
        text = self.tr("From black (0) to white (1), the levels are {0:.3f} away from the reference on "
                       "average, and {1:.3f} at most (at {2}).").format(mean, worst, self.plot.level_text(q))
        if worst > 0.05:
            text += " " + self.tr("One smooth curve cannot give an image more contrast than its own light has, "
                                  "so a faint image does not reach all levels of a strong one.")
        return text

    def _table(self, m: dict, i: int) -> str:
        c = theme_colors()
        soft, line = c.soft.name(), c.line.name()
        heads = (self.tr("Level"), self.tr("Before"), self.tr("Reference"), self.tr("Result"), self.tr("Difference"))
        out = ['<table width="100%" cellspacing="0" cellpadding="3"><tr>']
        for n, h in enumerate(heads):
            out.append(f'<th align="{"left" if n == 0 else "right"}" style="color:{soft}; font-weight:normal;">'
                       f"{html.escape(h)}</th>")
        out.append("</tr>")
        names = {0.1: self.tr("Darkest 0.1%"), 50.0: self.tr("Median"), 99.9: self.tr("Brightest 0.1%")}
        digits = 6 if max(m["image_values"][i]) < 0.01 else 4
        for q, b, r, g in zip(m["percentiles"], m["image_values"][i], m["reference_values"][i], m["result_values"][i]):
            off = round(g - r, 3)
            cells = (f"{b:.{digits}f}", f"{r:.3f}", f"<b>{g:.3f}</b>", f"{off:+.3f}" if off else "0.000")
            td = f'style="border-top:1px solid {line};"'
            out.append(f"<tr><td {td}>{html.escape(names.get(q, f'{q:g}%'))}</td>"
                       + "".join(f'<td align="right" {td}>{v}</td>' for v in cells) + "</tr>")
        out.append("</table>")
        return "".join(out)

    def _words(self, m: dict, i: int) -> str:
        c = theme_colors()
        x, y, w, h = m["sky_box"]
        share, ref_share = 100.0 * m["black_share"], 100.0 * m["reference_black_share"]
        black = self.tr("Black point {0:.6f}: {1:.2f}% of this image turns black, and {2:.2f}% of the "
                        "reference is black.").format(m["black_point"][i], share, ref_share)
        if m["black_copied"] >= 1:
            black += " " + self.tr("The reference was cut hard at black, so the same share was cut here.")
        elif m["black_copied"] > 0:
            black += " " + self.tr("The reference was cut a little at black, and part of that was copied.")
        elif share < 0.5:
            black += " " + self.tr("It stays below the noise of the sky, so the sky is not cut.")
        parts = [
            (self.tr("Measured"),
             self.tr("Both images were read at nine levels. The 5% level, for example, is the brightness that "
                     "5% of the image stays below. Small blocks were compared instead of single pixels, so "
                     "stars and noise hardly count.") + " "
             + (self.tr("The images have the same size, so the same places were compared.") if m["same_size"] else
                self.tr("The images differ in size, so each was measured on its own."))),
            (self.tr("Sky"),
             (self.tr("Taken from a patch of {0} × {1} pixels at ({2}, {3}) that is dark in both images.")
              if m["same_place"] else
              self.tr("Taken from a patch of {0} × {1} pixels at ({2}, {3}), and from the reference's own darkest "
                      "patch.")).format(w, h, x, y) + " "
             + self.tr("It came out at {0:.3f}; the reference has {1:.3f}. The sky counts four times as much as a "
                       "level.").format(m["result_sky"][i], m["reference_sky"][i])),
            (self.tr("Black point"), black),
            (self.tr("Strength"),
             self.tr("{0:,.0f}×. That is how much the faintest light just above the black point was "
                     "brightened.").format(m["strength"][i] / max(1.0 - m["black_point"][i], 1e-6))),
            (self.tr("Formula"),
             "y = k·(x − b) / (k·(x − b) + 1 − x)<br>"
             f"b = {m['black_point'][i]:.6f}, k = {m['strength'][i]:,.1f}"),
        ]
        rows = "".join(
            f'<p style="margin:7px 0 0 0;"><span style="color:{c.soft.name()};">{html.escape(t)}</span><br>'
            f"{body if t == self.tr('Formula') else html.escape(body)}</p>" for t, body in parts)
        return rows
