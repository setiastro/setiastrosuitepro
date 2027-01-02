# src/setiastro/saspro/freqsep_preview.py
# SetiAstro Suite Pro  ·  Franklin Marek  ·  www.setiastro.com
"""The picture in the Frequency Separation window: zoom, pan, brushes and the detail | tone divider.

The pictures are made elsewhere (freqsep_work.Workbench) and arrive when they are ready. Until
then the last sharp one is shown where it still fits, and the reduced whole image elsewhere, so
panning, zooming and sliders never wait.
"""
from __future__ import annotations

import math

import cv2
import numpy as np
from PyQt6.QtCore import QPoint, QPointF, QRect, QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QPainter, QPen
from PyQt6.QtWidgets import QWidget

from setiastro.saspro.widgets.viewport_preview import ViewportPreview

_GRAB = 7                   # how near the divider has to be clicked, in screen pixels


class _Overlay(QWidget):
    """What lies over the picture: the divider with its two names, and the brush's outline."""

    def __init__(self, owner: "LayerPreview"):
        super().__init__(owner.viewport())
        self._owner = owner
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)

    def paintEvent(self, _ev):
        o = self._owner
        if not o.has_image():
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        if o.view == "split":
            x = o.split_x()
            for pen in (QPen(QColor(0, 0, 0, 150), 4), QPen(QColor(255, 255, 255, 235), 1.6)):
                p.setPen(pen)
                p.drawLine(QPointF(x, 0), QPointF(x, self.height()))
            mid = self.height() / 2
            p.setBrush(QColor(255, 255, 255, 235))
            p.setPen(QPen(QColor(0, 0, 0, 150), 1))
            p.drawEllipse(QPointF(x, mid), 9, 9)
            p.setPen(QPen(QColor(40, 40, 40), 1.6))
            for s in (-1, 1):
                p.drawLine(QPointF(x + 2.5 * s, mid - 3.5), QPointF(x + 5.5 * s, mid))
                p.drawLine(QPointF(x + 5.5 * s, mid), QPointF(x + 2.5 * s, mid + 3.5))
            for text, right in ((o.names[0], x - 14), (o.names[1], None)):
                w = p.fontMetrics().horizontalAdvance(text) + 18
                box = QRectF(right - w if right is not None else x + 14, 10, w, p.fontMetrics().height() + 8)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(0, 0, 0, 165))
                p.drawRoundedRect(box, 6, 6)
                p.setPen(QColor(255, 255, 255))
                p.drawText(box, Qt.AlignmentFlag.AlignCenter, text)
        if o.brush_at is not None and o.brush_radius > 0:
            r = max(1.5, o.brush_radius * o.zoom)
            p.setBrush(Qt.BrushStyle.NoBrush)
            for pen in (QPen(QColor(0, 0, 0, 170), 3), QPen(QColor(255, 255, 255, 235), 1.3)):
                p.setPen(pen)
                p.drawEllipse(QPointF(o.brush_at), r, r)
        p.end()


class LayerPreview(ViewportPreview):
    wanted = pyqtSignal()               # another piece of the image is on screen: see `need`
    pressed = pyqtSignal(float, float)  # a brush stroke, in image pixels
    dragged = pyqtSignal(float, float)
    released = pyqtSignal()
    resized_brush = pyqtSignal(float)   # factor, from the [ and ] keys
    sided = pyqtSignal(str)             # divided view: the layer the brush is over now

    def __init__(self, parent=None):
        super().__init__(self._piece, parent)
        self.view = "result"            # result, detail, tone or split (detail | tone)
        self.original = False           # show the unedited image instead
        self.names = ("Detail", "Tone")
        self.brush_radius = 0.0         # image pixels; 0 = no brush, the mouse moves the picture
        self.brush_at: QPoint | None = None
        self.need = None                # (rect, step) of what is on screen
        self._frame = self._whole = None
        self._split = 0.5               # the divider, as a share of the preview's width
        self._drag_split = self._painting = False
        self._kept = (None, None)       # the finished picture of what is on screen
        self._serial = 0
        self._wake = QTimer(self)
        self._wake.setSingleShot(True)
        self._wake.setInterval(0)
        self._wake.timeout.connect(self.wanted)
        self._over = _Overlay(self)
        for w in (self, self.viewport(), self._canvas):
            w.setMouseTracking(True)

    # ---- what to show --------------------------------------------------------------
    def set_frame(self, frame, whole: bool):
        if whole:
            self._whole = frame
        else:
            self._frame = frame
        self.changed()

    def forget(self):
        self._frame = self._whole = self.need = None
        self.changed()

    def changed(self):
        self._serial += 1
        self._canvas.update()
        self._over.update()

    def set_view(self, view: str):
        self.view = view
        self.changed()

    def set_original(self, on: bool):
        self.original = bool(on)
        self.changed()

    def set_brush(self, radius: float):
        self.brush_radius = float(radius)
        if radius <= 0:
            self.brush_at = None
        self._shape_cursor()
        self._over.update()

    def split_x(self) -> float:
        return round(self._split * self.viewport().width())

    def layer_at(self, pos) -> str:
        """The layer under a place of the divided view."""
        return "detail" if pos.x() < self.split_x() else "tone"

    # ---- the picture ------------------------------------------------------------------
    def _rasterize_widget_rect(self, wx, wy, ww, wh):
        """Always all that is on screen, made once: a repaint for the brush's outline takes it
        as it is, and no seam shows between pieces that were reduced separately."""
        vp = QRect(self._canvas.mapFrom(self.viewport(), QPoint(0, 0)), self.viewport().size())
        r = vp.intersected(self._canvas.rect())
        if r.isEmpty():
            return None
        key = (self._serial, self._zoom, r.getRect(), self._split, self.view, self.original)
        if self._kept[0] != key:
            self._kept = (key, super()._rasterize_widget_rect(*r.getRect()))
        return self._kept[1]

    def _piece(self, x0, y0, x1, y1, step):
        rect = (y0, y1, x0, x1)
        if self.need != (rect, step):
            self.need = (rect, step)
            self._wake.start()
        if self.original:
            return self._picture("source", rect, step)
        if self.view != "split":
            return self._picture(self.view, rect, step)
        left, right = self._picture("detail", rect, step), self._picture("tone", rect, step)
        if left is None or right is None:
            return None
        on = self._canvas.mapFrom(self.viewport(), QPoint(int(self.split_x()), 0)).x() / self._zoom
        cut = int(min(max(round((on - x0) / step), 0), left.shape[1]))
        out = right.copy()
        out[:, :cut] = left[:, :cut]
        return out

    def _picture(self, name, rect, step):
        y0, y1, x0, x1 = rect
        h, w = -(-y1 // step) - y0 // step, -(-x1 // step) - x0 // step
        f = self._frame
        if f is not None and (f.step != step or name not in f.pics):
            f = None
        if f is not None:
            dy, dx = (y0 - f.rect[0]) // step, (x0 - f.rect[2]) // step
            a = f.pics[name]
            if dy >= 0 and dx >= 0 and dy + h <= a.shape[0] and dx + w <= a.shape[1]:
                return a[dy:dy + h, dx:dx + w]
        c = self._whole
        if c is None or name not in c.pics:
            return None
        s = step / c.step                   # a place of this picture -> one of the reduced image
        m = np.array([[s, 0, (x0 + 0.5 * step) / c.step - 0.5], [0, s, (y0 + 0.5 * step) / c.step - 0.5]], np.float32)
        out = cv2.warpAffine(c.pics[name], m, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                             borderMode=cv2.BORDER_REPLICATE)
        if f is not None:                   # what is still on screen of the last sharp picture
            ay, ax = max(0, dy), max(0, dx)
            part = a[ay:max(ay, dy + h), ax:max(ax, dx + w)]
            if part.size:
                out[ay - dy:ay - dy + part.shape[0], ax - dx:ax - dx + part.shape[1]] = part
        return out

    # ---- the mouse ----------------------------------------------------------------------
    def _image_pos(self, pos) -> tuple[float, float]:
        on = self._canvas.mapFrom(self.viewport(), pos)
        return on.x() / self._zoom, on.y() / self._zoom

    def _near_split(self, pos) -> bool:
        return self.view == "split" and not self.original and abs(pos.x() - self.split_x()) <= _GRAB

    def _shape_cursor(self, pos=None):
        shape = (Qt.CursorShape.SplitHCursor if pos is not None and self._near_split(pos)
                 else Qt.CursorShape.CrossCursor if self.brush_radius > 0 else Qt.CursorShape.OpenHandCursor)
        self.viewport().setCursor(shape)

    def mousePressEvent(self, ev):
        pos = ev.position().toPoint()
        if ev.button() == Qt.MouseButton.LeftButton and self.has_image():
            if self._near_split(pos):
                self._drag_split = True
                ev.accept()
                return
            if self.brush_radius > 0 and not self.original:
                self._painting = True
                self.pressed.emit(*self._image_pos(pos))
                ev.accept()
                return
        elif ev.button() in (Qt.MouseButton.MiddleButton, Qt.MouseButton.RightButton) and self.has_image():
            self._pan_from = pos            # the picture can be moved while a brush is chosen
            self.viewport().setCursor(Qt.CursorShape.ClosedHandCursor)
            ev.accept()
            return
        super().mousePressEvent(ev)

    def mouseMoveEvent(self, ev):
        pos = ev.position().toPoint()
        if self.brush_radius > 0:
            self.brush_at = None if self._drag_split else pos
            if self.view == "split" and not self._painting:
                self.sided.emit(self.layer_at(pos))
            self._over.update()
        if self._drag_split:
            self._split = min(max(pos.x() / max(1, self.viewport().width()), 0.02), 0.98)
            self.changed()
        elif self._painting:
            self.dragged.emit(*self._image_pos(pos))
        elif self._pan_from is not None:
            super().mouseMoveEvent(ev)
        else:
            self._shape_cursor(pos)
        ev.accept()

    def mouseReleaseEvent(self, ev):
        if self._painting and ev.button() == Qt.MouseButton.LeftButton:
            self._painting = False
            self.released.emit()
        elif self._drag_split and ev.button() == Qt.MouseButton.LeftButton:
            self._drag_split = False
        elif self._pan_from is not None and ev.button() in (Qt.MouseButton.MiddleButton, Qt.MouseButton.RightButton):
            self._pan_from = None
        else:
            super().mouseReleaseEvent(ev)
        self._shape_cursor(ev.position().toPoint())
        ev.accept()

    def contextMenuEvent(self, ev):
        ev.accept()                         # the right button moves the picture

    def leaveEvent(self, ev):
        self.brush_at = None
        self._over.update()
        super().leaveEvent(ev)

    def wheelEvent(self, ev):
        super().wheelEvent(ev)
        self._over.update()

    def keyPressEvent(self, ev):
        if self.brush_radius > 0 and ev.text() in ("[", "]"):
            self.resized_brush.emit(1.15 if ev.text() == "]" else 1 / 1.15)
            ev.accept()
            return
        super().keyPressEvent(ev)

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self._over.setGeometry(self.viewport().rect())
        self._over.raise_()
        self._serial += 1

    def coarse_step(self) -> int:
        """How far the whole image is reduced for the picture behind the sharp one."""
        w, h = self._size
        return max(1, int(math.ceil(math.sqrt(max(1, w * h) / 450_000))))
