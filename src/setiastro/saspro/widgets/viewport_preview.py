# src/setiastro/saspro/widgets/viewport_preview.py
# SetiAstro Suite Pro  ·  Franklin Marek  ·  www.setiastro.com
"""A zoomable, pannable image preview that draws only the part on screen.

The usual preview is a QLabel holding the whole image scaled to the zoom: at
20x a 26 MP frame would be a 37,000 x 25,000 px pixmap. Here the tool hands over
the pixels of one region at a time, so painting costs about the same at every
zoom, and a tool whose maths is per pixel can work out just that region live.

    view = ViewportPreview(self.pixels)          # pixels(x0, y0, x1, y1, step)
    view.set_image_size(w, h)                    # a new size is fitted
    view.refresh()                               # the pixels changed
    view.zoom_bar_under(self)                    # the usual zoom buttons

pixels() returns an (h, w, 3) uint8 array of the image's rows y0:y1 and columns
x0:x1, or None for nothing yet. `step` is how many image pixels share a screen
pixel: an array taken with [::step, ::step] is enough, a full one is fine too.
"""
from __future__ import annotations

import math

import cv2
import numpy as np
from PyQt6.QtCore import QEvent, QPoint, Qt
from PyQt6.QtGui import QImage
from PyQt6.QtWidgets import QLabel, QScrollArea

from setiastro.saspro.imageops.viewport_canvas import ViewportImageCanvas
from setiastro.saspro.widgets.preview_zoom import PreviewZoomBar, zoom_step

_MIN_ZOOM, _MAX_ZOOM = 0.05, 20.0


class ViewportPreview(QScrollArea):
    def __init__(self, pixels, parent=None):
        super().__init__(parent)
        self._pixels = pixels
        self._size = (0, 0)             # the image, (w, h)
        self._zoom = 1.0                # screen pixels per image pixel
        self._pan_from: QPoint | None = None
        self._buf = None                # the array the last QImage was made from
        self._canvas = ViewportImageCanvas(self)
        self.setWidgetResizable(True)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setWidget(self._canvas)
        self._canvas.installEventFilter(self)
        # Repaint all of it on a scroll: a strip drawn on its own is averaged
        # from another starting pixel and would not quite match its neighbour.
        for bar in (self.horizontalScrollBar(), self.verticalScrollBar()):
            bar.valueChanged.connect(lambda _v: self._canvas.update())
        self._hint = QLabel(self.viewport())
        self._hint.setWordWrap(True)
        self._hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._hint.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._hint.hide()

    # ---- the image -------------------------------------------------------
    def set_image_size(self, w: int, h: int) -> None:
        """The image is now w x h. The same size keeps the zoom and position."""
        size = (max(0, int(w)), max(0, int(h)))
        if size == self._size:
            self._canvas.update()
            return
        self._size = size
        if not self.has_image():
            self._canvas.clear()
            return
        self.fit()

    def clear_image(self) -> None:
        self.set_image_size(0, 0)
        self._buf = None

    def has_image(self) -> bool:
        return min(self._size) > 0

    def refresh(self) -> None:
        self._canvas.update()

    def set_hint(self, text: str) -> None:
        """A text in the middle of the preview, "" for none."""
        self._hint.setText(text)
        self._hint.setVisible(bool(text))
        self._place_hint()

    def _place_hint(self):
        vp = self.viewport().size()
        self._hint.setGeometry(20, 0, max(1, vp.width() - 40), vp.height())

    # ---- zoom --------------------------------------------------------------
    @property
    def zoom(self) -> float:
        return self._zoom

    def _apply_zoom(self):
        self._canvas.request_full_size(round(self._size[0] * self._zoom), round(self._size[1] * self._zoom))

    def zoom_by(self, factor: float, anchor: QPoint | None = None) -> None:
        """Zoom, keeping the image point under `anchor` (viewport; default: its middle) in place."""
        if not self.has_image():
            return
        vp = self.viewport()
        at = anchor if anchor is not None else QPoint(vp.width() // 2, vp.height() // 2)
        on = self._canvas.mapFrom(vp, at)
        fx, fy = on.x() / max(1, self._canvas.width()), on.y() / max(1, self._canvas.height())
        self._zoom = zoom_step(self._zoom, factor, _MIN_ZOOM, _MAX_ZOOM)
        self._apply_zoom()
        # the scroll bars learn the new size from a layout request: now, not after the next paint
        self.updateGeometry()
        w, h = self._canvas.full_size()
        for bar, full, page, f, a in ((self.horizontalScrollBar(), w, vp.width(), fx, at.x()),
                                      (self.verticalScrollBar(), h, vp.height(), fy, at.y())):
            bar.setRange(0, max(0, full - page))
            bar.setPageStep(page)
            bar.setValue(round(f * full - a))

    def actual(self) -> None:
        self.zoom_by(1.0 / max(self._zoom, 1e-9))

    def fit(self) -> None:
        if not self.has_image():
            return
        vp = self.maximumViewportSize()         # without the scroll bars of the old zoom
        self._zoom = max(1e-6, min(vp.width() / self._size[0], vp.height() / self._size[1]))
        self._apply_zoom()

    def zoom_bar_under(self, host, *, actual=None, scale=None, reduced=None) -> PreviewZoomBar:
        """The shared zoom buttons, right under this preview."""
        return PreviewZoomBar.under(
            host, self.viewport(), area=self,
            zoom_out=lambda: self.zoom_by(0.8), zoom_in=lambda: self.zoom_by(1.25),
            actual=actual or self.actual, fit=self.fit,
            scale=scale or (lambda: self._zoom), reduced=reduced)

    # ---- painting ------------------------------------------------------------
    def _rasterize_widget_rect(self, wx, wy, ww, wh):
        """ViewportImageCanvas asks for the pixels of a piece of itself."""
        if not self.has_image():
            return None
        z, (w, h) = self._zoom, self._size
        step = max(1, int(1.0 / z + 1e-6))
        x0, y0 = max(0, int(wx / z)), max(0, int(wy / z))
        x0, y0 = x0 - x0 % step, y0 - y0 % step     # the same pixels are taken while panning
        x1, y1 = min(w, math.ceil((wx + ww) / z)), min(h, math.ceil((wy + wh) / z))
        if x1 <= x0 or y1 <= y0:
            return None
        a = self._pixels(x0, y0, x1, y1, step)
        if a is None:
            return None
        ox, oy = round(x0 * z), round(y0 * z)
        tw, th = max(1, round(x1 * z) - ox), max(1, round(y1 * z) - oy)
        if a.shape[:2] != (th, tw):
            # smaller: averaged; larger: the real pixels, as in the image windows
            how = cv2.INTER_AREA if z < 1.0 else cv2.INTER_NEAREST
            a = cv2.resize(a, (tw, th), interpolation=how)
        self._buf = a = np.ascontiguousarray(a)
        return QImage(a.data, tw, th, tw * 3, QImage.Format.Format_RGB888), ox, oy

    # ---- mouse -----------------------------------------------------------------
    def eventFilter(self, obj, ev):
        # Touchpad scrolling reaches the widget under the cursor as wheel ticks made by
        # preview_gestures, and Qt never passes a made-up wheel event on to the parent.
        if ev.type() == QEvent.Type.Wheel and obj is self.__dict__.get("_canvas"):
            self.wheelEvent(ev)
            return True
        return super().eventFilter(obj, ev)

    def wheelEvent(self, ev):
        """The wheel zooms at the cursor (PreviewZoomBar has already sorted out touchpad scrolling)."""
        dy = ev.angleDelta().y()
        if dy and self.has_image():
            step = 1.25 if ev.modifiers() & Qt.KeyboardModifier.ControlModifier else 1.15
            self.zoom_by(step if dy > 0 else 1.0 / step,
                         self.viewport().mapFromGlobal(ev.globalPosition().toPoint()))
        ev.accept()

    def mousePressEvent(self, ev):
        if ev.button() == Qt.MouseButton.LeftButton and self.has_image():
            self._pan_from = ev.position().toPoint()
            self.viewport().setCursor(Qt.CursorShape.ClosedHandCursor)
            ev.accept()
        else:
            super().mousePressEvent(ev)

    def mouseMoveEvent(self, ev):
        if self._pan_from is None:
            super().mouseMoveEvent(ev)
            return
        now = ev.position().toPoint()
        d, self._pan_from = now - self._pan_from, now
        self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - d.x())
        self.verticalScrollBar().setValue(self.verticalScrollBar().value() - d.y())
        ev.accept()

    def mouseReleaseEvent(self, ev):
        if ev.button() == Qt.MouseButton.LeftButton and self._pan_from is not None:
            self._pan_from = None
            self.viewport().unsetCursor()
            ev.accept()
        else:
            super().mouseReleaseEvent(ev)

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self._place_hint()
