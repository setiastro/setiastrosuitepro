# src/setiastro/saspro/planet_canvas.py
# Copyright (c) Franklin Marek / SetiAstro (www.setiastro.com). GPLv3.
"""The picture area of the Planetary Ephemeris and Maps window: an image (or a
scene with an image in it) that zooms and pans, with drawings on top, a ruler,
and an outline of the planet that can be moved, turned and resized."""
from __future__ import annotations

import math

import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QFontMetricsF, QImage, QPainter, QPen, QPolygonF
from PyQt6.QtWidgets import QSizePolicy, QWidget

from setiastro.saspro.planet_geometry import DiskFrame

LIMB = QColor(255, 209, 102)
GRID = QColor(140, 190, 255, 150)
MARK = QColor(95, 225, 160)
SHADOW = QColor(255, 120, 110)


def display_rgb8(image, hi: float = 99.9) -> np.ndarray:
    """8-bit RGB for the screen: black stays black, one factor for all channels."""
    a = np.asarray(image)
    if a.ndim == 3 and a.shape[2] == 1:
        a = a[..., 0]
    a = np.nan_to_num(a.astype(np.float32, copy=False))
    v = a[a > 0]
    top = float(np.percentile(v[:: max(1, v.size // 400000)], hi)) if v.size else 1.0
    u = np.clip(a * (255.0 / max(top, 1e-9)), 0, 255).astype(np.uint8)
    if u.ndim == 2:
        u = np.repeat(u[..., None], 3, axis=2)
    return np.ascontiguousarray(u[..., :3])


def to_qimage(u8: np.ndarray) -> QImage:
    u8 = np.ascontiguousarray(u8)
    h, w = u8.shape[:2]
    return QImage(u8.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()


class Mapper:
    """Scene coordinates (image pixels, pixel centres at whole numbers) to the screen."""

    def __init__(self, s, ox, oy):
        self.s, self.ox, self.oy = s, ox, oy

    def __call__(self, x, y):
        return self.ox + (np.asarray(x) + 0.5) * self.s, self.oy + (np.asarray(y) + 0.5) * self.s

    def point(self, x, y) -> QPointF:
        return QPointF(self.ox + (float(x) + 0.5) * self.s, self.oy + (float(y) + 0.5) * self.s)

    def line(self, p: QPainter, x, y):
        """Draw a curve, broken where it is nan."""
        X, Y = self(x, y)
        ok = np.isfinite(X) & np.isfinite(Y)
        if not ok.any():
            return
        cut = np.nonzero(np.diff(ok.astype(np.int8)))[0] + 1
        for seg in np.split(np.arange(len(ok)), cut):
            if len(seg) > 1 and ok[seg[0]]:
                p.drawPolyline(QPolygonF([QPointF(float(X[i]), float(Y[i])) for i in seg]))


def label(p: QPainter, pos: QPointF, text: str, color: QColor, size: int = 11, align="center"):
    """Text that stays readable over any picture."""
    f = QFont(p.font())
    f.setPixelSize(size)
    f.setBold(True)
    p.setFont(f)
    fm = QFontMetricsF(f)
    w = fm.horizontalAdvance(text)
    x = pos.x() - (w / 2 if align == "center" else 0.0 if align == "left" else w)
    y = pos.y() + fm.ascent() / 2 - 1
    p.setPen(QColor(0, 0, 0, 190))
    for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1), (1, 1), (-1, -1)):
        p.drawText(QPointF(x + dx, y + dy), text)
    p.setPen(color)
    p.drawText(QPointF(x, y), text)


def paint_grid(p: QPainter, m: Mapper, lines, names, frame: DiskFrame, alpha: int = 120):
    """The curves and names of planet_images.grid."""
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.setPen(QPen(QColor(150, 200, 255, alpha), 1.0))
    for x, y in lines:
        m.line(p, x, y)
    if frame.r * m.s < 90:                # too small for numbers
        return
    ink = QColor(205, 226, 255)
    for x, y, t, kind in names:
        q = m.point(x, y)
        if kind == "lon":
            label(p, QPointF(q.x(), q.y() + 9), t, ink, 10)
        else:                             # beside the disk, away from its middle
            dx, dy = x - frame.cx, y - frame.cy
            n = max(1e-6, math.hypot(dx, dy))
            label(p, QPointF(q.x() + 7 * dx / n, q.y() + 9 * dy / n), t, ink, 10,
                  "right" if dx < -0.3 * n else "left" if dx > 0.3 * n else "center")


def paint_outline(p: QPainter, m: Mapper, o: dict, *, rings=True, handles: DiskFrame | None = None):
    """The curves of planet_images.outline."""
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.setPen(QPen(GRID, 1.0))
    for nm in ("equator", "meridian"):
        for x, y in o[nm]:
            m.line(p, x, y)
    if rings:
        p.setPen(QPen(QColor(LIMB.red(), LIMB.green(), LIMB.blue(), 170), 1.0))
        for x, y in o.get("rings", ()):
            m.line(p, x, y)
    if "terminator" in o:
        p.setPen(QPen(QColor(255, 150, 90, 200), 1.0, Qt.PenStyle.DashLine))
        for x, y in o["terminator"]:
            m.line(p, x, y)
    p.setPen(QPen(LIMB, 1.4))
    for x, y in o["limb"]:
        m.line(p, x, y)
    for nm, (_x, _y, _vis, lx, ly) in o["poles"].items():
        label(p, m.point(lx, ly), nm, LIMB, 13)
    if handles is not None:
        p.setPen(QPen(QColor(0, 0, 0, 200), 1.0))
        p.setBrush(LIMB)
        for x, y in handle_points(handles):
            p.drawEllipse(m.point(x, y), 5.0, 5.0)
        p.setBrush(Qt.BrushStyle.NoBrush)


def handle_points(f: DiskFrame) -> tuple:
    """(turn handle beyond the north pole, size handle on the east limb)"""
    t = math.radians(f.north)
    n, e = (math.sin(t), -math.cos(t)), (math.cos(t), math.sin(t))
    return ((f.cx + 1.32 * f.r * n[0], f.cy + 1.32 * f.r * n[1]), (f.cx + f.r * e[0], f.cy + f.r * e[1]))


class PlanetCanvas(QWidget):
    """Wheel zooms about the cursor, drag pans, double-click fits."""
    hovered = pyqtSignal(float, float)        # scene x, y
    left_area = pyqtSignal()
    clicked = pyqtSignal(float, float)
    ruler_changed = pyqtSignal()
    adjusted = pyqtSignal(object, bool)       # DiskFrame, finished
    zoomed = pyqtSignal(float)
    panned = pyqtSignal()
    turned = pyqtSignal(float, float)         # a drag on a globe: screen pixels right and down since the last one

    MAX_SCALE = 24.0
    GRAB = 9.0

    def __init__(self, empty_text="", parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setMinimumSize(260, 220)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setFocusPolicy(Qt.FocusPolicy.WheelFocus)
        self.empty_text = empty_text
        self.painter = None                   # f(QPainter, Mapper): drawn over the picture
        self.frame = None                     # DiskFrame that can be adjusted by hand
        self.can_measure = False              # Shift+drag draws a ruler
        self.click_cursor = False
        self.turnable = False                 # the picture is a globe: a left drag turns it
        self.ruler = None                     # (x0, y0, x1, y1)
        self.ruler_text = ""
        self.margin = (0.0, 0.0)              # screen pixels kept free at the sides and at top and bottom
        self._img = None
        self._rect = QRectF()
        self._iw = self._ih = 0.0
        self._zoom = 1.0
        self._cx = self._cy = 0.0
        self._press = None
        self._act = None

    # ---- content ----
    def set_picture(self, qimg, *, scene=None, rect=None, keep_view=False):
        """scene: (w, h) of a scene larger than the picture, with the picture
        in rect (x, y, w, h)."""
        old = (self._iw, self._ih)
        self._img = qimg
        if qimg is None:
            self._iw = self._ih = 0.0
        else:
            self._iw, self._ih = scene if scene else (float(qimg.width()), float(qimg.height()))
            self._rect = QRectF(*rect) if rect else QRectF(0, 0, self._iw, self._ih)
        if not keep_view or old != (self._iw, self._ih):
            self.ruler = None
            self.fit()
        self.update()

    def has_picture(self):
        return self._img is not None

    # ---- geometry ----
    def _fit_scale(self):
        if self._iw <= 0:
            return 1.0
        mx, my = self.margin
        return min(max(40.0, self.width() - 2 * mx) / self._iw, max(40.0, self.height() - 2 * my) / self._ih)

    def scale(self) -> float:
        return self._fit_scale() * self._zoom if self._img is not None else 0.0

    def mapper(self) -> Mapper:
        s = self.scale()
        return Mapper(s, self.width() / 2.0 - self._cx * s, self.height() / 2.0 - self._cy * s)

    def fit(self):
        self._zoom = 1.0
        self._cx, self._cy = self._iw / 2.0, self._ih / 2.0
        self.update()
        self.zoomed.emit(self.scale())

    def set_scale(self, s_new, about=None):
        if self._img is None:
            return
        f = self._fit_scale()
        s0 = self.scale()
        s1 = min(max(float(s_new), f), max(f, self.MAX_SCALE))
        if about is not None:
            px = self.width() / 2.0 + (about[0] - self._cx) * s0
            py = self.height() / 2.0 + (about[1] - self._cy) * s0
            self._cx = about[0] - (px - self.width() / 2.0) / s1
            self._cy = about[1] - (py - self.height() / 2.0) / s1
        self._zoom = s1 / f
        self._clamp()
        self.update()
        self.zoomed.emit(self.scale())

    def look_at(self, x, y, span):
        """Centre (x, y) with `span` scene units across the shorter side."""
        self._cx, self._cy = float(x), float(y)
        self.set_scale(min(self.width(), self.height()) / max(1.0, float(span)))

    def _clamp(self):
        if self._zoom <= 1.0 + 1e-9:
            self._zoom = 1.0
            self._cx, self._cy = self._iw / 2.0, self._ih / 2.0
        self._cx = min(max(self._cx, 0.0), self._iw)
        self._cy = min(max(self._cy, 0.0), self._ih)

    def _raw(self, pos):
        """Screen -> scene units counted from the picture's corner."""
        s = self.scale()
        return ((pos.x() - self.width() / 2.0) / s + self._cx, (pos.y() - self.height() / 2.0) / s + self._cy)

    def to_scene(self, pos):
        x, y = self._raw(pos)
        return x - 0.5, y - 0.5

    # ---- painting ----
    def paintEvent(self, _ev):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(0, 0, 0))
        if self._img is None:
            p.setPen(QColor(150, 150, 150))
            p.drawText(self.rect().adjusted(24, 24, -24, -24),
                       Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self.empty_text)
            return
        m = self.mapper()
        r = QRectF(m.ox + self._rect.x() * m.s, m.oy + self._rect.y() * m.s, self._rect.width() * m.s,
                   self._rect.height() * m.s)
        vis = r.intersected(QRectF(self.rect()))
        if not vis.isEmpty():
            k = self._img.width() / r.width()
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, 1.0 / k < 4.0)
            p.drawImage(vis, self._img, QRectF((vis.x() - r.x()) * k, (vis.y() - r.y()) * k, vis.width() * k,
                                               vis.height() * k))
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        if self.painter is not None:
            self.painter(p, m)
        if self.ruler is not None:
            x0, y0, x1, y1 = self.ruler
            a, b = m.point(x0, y0), m.point(x1, y1)
            for c, w in ((QColor(0, 0, 0, 180), 3.0), (MARK, 1.4)):
                p.setPen(QPen(c, w))
                p.drawLine(a, b)
                for q in (a, b):
                    p.drawEllipse(q, 3.0, 3.0)
            if self.ruler_text:
                label(p, QPointF((a.x() + b.x()) / 2, max(a.y(), b.y()) + 14), self.ruler_text, MARK, 12)

    # ---- mouse ----
    def _hit(self, pos):
        """What a press would take hold of: "turn", "size", "move" or None."""
        if self.frame is None or self._img is None:
            return None
        m = self.mapper()
        for nm, (x, y) in zip(("turn", "size"), handle_points(self.frame)):
            q = m.point(x, y)
            if math.hypot(q.x() - pos.x(), q.y() - pos.y()) <= self.GRAB:
                return nm
        x, y = self.to_scene(pos)
        return "move" if math.hypot(x - self.frame.cx, y - self.frame.cy) < 0.93 * self.frame.r else None

    def mousePressEvent(self, e):
        if self._img is None or e.button() not in (Qt.MouseButton.LeftButton, Qt.MouseButton.MiddleButton):
            return super().mousePressEvent(e)
        pos = e.position()
        self._press = pos
        sx, sy = self.to_scene(pos)
        left = e.button() == Qt.MouseButton.LeftButton
        if left and self.can_measure and e.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            self._act = ("ruler", sx, sy)
            return
        hit = self._hit(pos) if left else None
        if hit is not None:
            self._act = (hit, sx, sy, self.frame.copy())
        elif left and self.turnable:
            self._act = ("globe", pos)
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
        else:
            self._act = ("pan", self._cx, self._cy)

    def mouseMoveEvent(self, e):
        if self._img is None:
            return
        pos = e.position()
        x, y = self.to_scene(pos)
        self.hovered.emit(x, y)
        if self._act is None:
            h = self._hit(pos)
            self.setCursor({"turn": Qt.CursorShape.PointingHandCursor, "size": Qt.CursorShape.SizeHorCursor,
                            "move": Qt.CursorShape.SizeAllCursor}.get(
                h, Qt.CursorShape.CrossCursor if self.click_cursor else Qt.CursorShape.OpenHandCursor if self.turnable
                else Qt.CursorShape.ArrowCursor))
            return
        k = self._act[0]
        if k == "pan":
            s = self.scale()
            self._cx = self._act[1] - (pos.x() - self._press.x()) / s
            self._cy = self._act[2] - (pos.y() - self._press.y()) / s
            self._clamp()
            self.update()
            self.panned.emit()
        elif k == "globe":
            self.turned.emit(pos.x() - self._act[1].x(), pos.y() - self._act[1].y())
            self._act = ("globe", pos)
        elif k == "ruler":
            self.ruler = (self._act[1], self._act[2], x, y)
            self.ruler_changed.emit()
            self.update()
        else:
            f0 = self._act[3]
            if k == "move":
                f = f0.copy(cx=f0.cx + x - self._act[1], cy=f0.cy + y - self._act[2])
            elif k == "size":
                f = f0.copy(r=max(4.0, math.hypot(x - f0.cx, y - f0.cy)))
            else:
                f = f0.copy(north=math.degrees(math.atan2(x - f0.cx, -(y - f0.cy))))
            self.frame = f
            self.adjusted.emit(f, False)
            self.update()

    def mouseReleaseEvent(self, e):
        act, self._act = self._act, None
        if act is None:
            return
        moved = self._press is not None and (e.position() - self._press).manhattanLength() > 4
        if act[0] == "ruler":
            if not moved:
                self.ruler = None
                self.ruler_changed.emit()
                self.update()
        elif act[0] == "globe":
            self.setCursor(Qt.CursorShape.OpenHandCursor)
        elif act[0] != "pan":
            if moved:
                self.adjusted.emit(self.frame, True)
            else:
                self.frame = act[3]
        if not moved and act[0] != "ruler" and e.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(*self.to_scene(e.position()))

    def mouseDoubleClickEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton and self._img is not None:
            self.fit()

    def leaveEvent(self, e):
        self.left_area.emit()
        super().leaveEvent(e)

    def wheelEvent(self, e):
        d = e.angleDelta().y()
        if self._img is None or d == 0:
            return e.ignore()
        self.set_scale(self.scale() * 1.2 ** (d / 120.0), about=self._raw(e.position()))
        e.accept()

    def resizeEvent(self, e):
        self._clamp()
        super().resizeEvent(e)
        self.zoomed.emit(self.scale())
