# src/setiastro/saspro/lunar_solver_dialog.py
# Copyright (c) Franklin Marek / SetiAstro (www.setiastro.com). GPLv3.
"""Lunar Solver window: solve the active lunar image, label its features,
show lunar coordinates under the cursor, and store the solution on the image."""
from __future__ import annotations

import copy
import datetime as _dt
import math
import traceback
import weakref

import numpy as np
from PyQt6.QtCore import (
    QCoreApplication, QDate, QDateTime, QPointF, QUrl, QRectF, QSettings, Qt, QThread, QTime, QTimeZone, QTimer,
    pyqtSignal,
)
from PyQt6.QtGui import (
    QBrush, QColor, QDesktopServices, QFont, QFontMetricsF, QGuiApplication, QImage, QLinearGradient, QPainter,
    QPainterPath, QPen, QTransform,
)
from PyQt6.QtWidgets import (
    QCheckBox, QComboBox, QDateTimeEdit, QDialog, QDoubleSpinBox, QFormLayout, QGroupBox, QHBoxLayout, QLabel,
    QMenu, QProgressBar, QPushButton, QSizePolicy, QSlider, QSpinBox, QTextBrowser, QVBoxLayout, QWidget,
)

from setiastro.saspro import lunar_elevation as LE
from setiastro.saspro import lunar_solver as LS
from setiastro.saspro.help_support import make_help_button
from setiastro.saspro.widgets.factory_reset import make_reset_button, restore_controls, snapshot_controls
from setiastro.saspro.widgets.theme_colors import keep_themed, restyle, soft_text, theme_colors

# feature classes the label options switch on
_CRATER_TYPES = ("AA",)
_AREA_TYPES = ("ME", "OC", "SI", "LC", "PA", "MO", "VA", "RU", "PR", "PL")
_LINEAR_TYPES = ("RI", "DO", "CA")          # rilles, ridges, crater chains: size = length
_LETTERED_TYPES = ("SF",)
_AREA_SET = frozenset(_AREA_TYPES + _LINEAR_TYPES)
_PREVIEW_MIN_PX = 9.0                        # smallest crater the preview labels, on screen


def _tr(text):
    return QCoreApplication.translate("LunarSolver", text)


def _utc_zone() -> QTimeZone:
    try:
        return QTimeZone.utc()                    # Qt 6.5+
    except AttributeError:
        return QTimeZone(b"UTC")


def _display_rgb8(image) -> np.ndarray:
    """The image as 8-bit RGB for display and annotation (common percentile
    stretch over all channels, so colour balance is kept)."""
    a = np.asarray(image)
    if a.ndim == 3 and a.shape[2] == 1:
        a = a[..., 0]
    a = np.nan_to_num(a.astype(np.float32, copy=False))
    lo, hi = np.percentile(a, 0.05), np.percentile(a, 99.95)
    u8 = np.clip((a - lo) / max(hi - lo, 1e-9) * 255.0, 0, 255).astype(np.uint8)
    if u8.ndim == 2:
        u8 = np.repeat(u8[..., None], 3, axis=2)
    return np.ascontiguousarray(u8[..., :3])


def _same_pixels(a, b) -> bool:
    """The same image buffer: identity, or (an ROI preview builds a new slice of
    its parent on every read) the same memory, shape and strides."""
    if a is b:
        return True
    if not (isinstance(a, np.ndarray) and isinstance(b, np.ndarray)):
        return False
    return (a.shape == b.shape and a.strides == b.strides
            and a.__array_interface__["data"][0] == b.__array_interface__["data"][0])


def _qimage_rgb(u8: np.ndarray) -> QImage:
    h, w, _ = u8.shape
    return QImage(u8.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()


class _SolveWorker(QThread):
    progressed = pyqtSignal(float, str)
    done = pyqtSignal(object, str)          # LunarSolution or None, error ("" = cancelled)

    def __init__(self, image, when, site, scale=None):
        super().__init__(None)              # parent None: Qt lifetime rule
        self._image = image
        self._when = when
        self._site = site
        self._scale = scale
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def run(self):
        try:
            sol = LS.solve_moon(self._image, self._when, self._site,
                                progress=lambda f, m: self.progressed.emit(f, m),
                                cancel=lambda: self._cancel, scale_arcsec=self._scale)
            self.done.emit(sol, "")
        except LS.LunarSolveCancelled:
            self.done.emit(None, "")
        except LS.LunarSolveError as ex:
            self.done.emit(None, str(ex))
        except Exception as ex:             # worker owns its errors: log, report in the dialog
            traceback.print_exc()
            self.done.emit(None, _tr("Unexpected error: {0}").format(ex))
        finally:
            self._image = None


class _MapsWorker(QThread):
    """Downloads the detailed maps of the near side (same signals as _SolveWorker)."""
    progressed = pyqtSignal(float, str)
    done = pyqtSignal(object, str)          # None, error ("" = finished or cancelled)

    def __init__(self):
        super().__init__(None)              # parent None: Qt lifetime rule
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def run(self):
        try:
            LS.download_detailed_maps(progress=lambda f, m: self.progressed.emit(f, m),
                                      cancel=lambda: self._cancel)
            self.done.emit(None, "")
        except LS.LunarSolveCancelled:
            self.done.emit(None, "")
        except LS.LunarSolveError as ex:
            self.done.emit(None, str(ex))
        except Exception as ex:             # worker owns its errors: log, report in the dialog
            traceback.print_exc()
            self.done.emit(None, _tr("Unexpected error: {0}").format(ex))


class _OverlayView(QWidget):
    """The image with feature outlines and names drawn as vectors on top.
    Wheel zooms about the cursor, drag pans, double-click fits; right-click
    asks the dialog for a context menu. Reports the image pixel under the mouse.
    Rulers: every drag in measure mode (or Shift+drag) adds one; drag an end to
    adjust it or its line to move it. The dialog supplies their labels and the
    right-click menu deletes them. The current ruler (last touched or under the
    mouse) is drawn brightest and is the one the readout describes."""
    hovered = pyqtSignal(float, float)      # image x, y (or -1, -1 when outside)
    context = pyqtSignal(float, float, object)   # image x, y, global QPoint
    zoomed = pyqtSignal(float)              # device px per image px
    rulers_changed = pyqtSignal()           # one added, moved or deleted, or another became current

    MAX_SCALE = 16.0
    GRAB_PX = 8.0                           # how close (screen px) grabs a ruler end
    LINE_PX = 5.0                           # ... or its line

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setMinimumSize(360, 300)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setFocusPolicy(Qt.FocusPolicy.WheelFocus)
        self._img = None                    # screen-size preview
        self._full = None                   # full resolution, for zooming in
        self._iw = self._ih = 0
        self._items = []
        self._rims = True                   # draw the crater circles
        self._zoom = 1.0                    # times the fit scale
        self._cx = self._cy = 0.0           # image point at the widget centre
        self._drag = None
        self.measure_mode = False
        self._rulers = []                   # [x0, y0, x1, y1] image px each
        self._ruler_labels = []
        self._current = None                # index of the current ruler
        # ("new", press pos, image point) / ("end", i, 0 or 1) / ("move", i, image point, coords)
        self._ruler_drag = None
        self._ctx_ruler = None              # the ruler under the last right-click
        self._elev = None                   # _ElevationDraw: height colours, contours, legend
        self._maria = None                  # _MariaDraw: the maria tinted blue
        self._maria_fill = self._maria_border = True
        self._profile = None                # the current ruler's height profile panel (see _paint_profile)

    def set_image(self, qimg: QImage | None, full_w: int = 0, full_h: int = 0, full: QImage | None = None):
        self._img = qimg
        self._full = full
        self._iw, self._ih = int(full_w), int(full_h)
        self._elev = None                   # heights belong to the old pixels too
        self._maria = None                  # ... and so does the placement
        self._profile = None
        self.clear_rulers()                 # a new or edited image: old pixels mean nothing
        self.fit()

    def set_elevation(self, draw):
        """The elevation overlay to draw (an _ElevationDraw), or None."""
        self._elev = draw
        self.update()

    def set_maria(self, draw, fill=True, border=True):
        """The maria overlay to draw (a _MariaDraw), or None: its tint, its
        borders or both."""
        if (draw, fill, border) != (self._maria, self._maria_fill, self._maria_border):
            self._maria, self._maria_fill, self._maria_border = draw, bool(fill), bool(border)
            self.update()

    def set_profile(self, spec):
        """The current ruler's height-profile panel (a _paint_profile spec), or None."""
        self._profile = spec
        self.update()

    # ---- ruler ----
    def set_measure_mode(self, on):
        self.measure_mode = bool(on)
        if on:
            self.setCursor(Qt.CursorShape.CrossCursor)
        else:
            self.unsetCursor()

    def has_image(self):
        return self._img is not None

    def rulers(self):
        return [tuple(r) for r in self._rulers]

    def current_ruler(self):
        return self._current

    def context_ruler(self):
        return self._ctx_ruler

    def set_ruler_labels(self, labels):
        self._ruler_labels = [str(t or "") for t in labels]
        self.update()

    def _set_current(self, i):
        if i != self._current:
            self._current = i
            self.update()
            self.rulers_changed.emit()

    def delete_ruler(self, i):
        if i is None or not 0 <= i < len(self._rulers):
            return
        del self._rulers[i]
        del self._ruler_labels[i:i + 1]
        cur = self._current
        if cur == i:
            cur = len(self._rulers) - 1 if self._rulers else None   # the newest one left
        elif cur is not None and cur > i:
            cur -= 1
        self._current = cur
        self._ruler_drag = None
        self.update()
        self.rulers_changed.emit()

    def clear_rulers(self):
        self._ruler_drag = self._ctx_ruler = None
        if self._rulers:
            self._rulers, self._ruler_labels, self._current = [], [], None
            self.update()
            self.rulers_changed.emit()

    def _ruler_hit(self, pos):
        """(index, part) of the ruler under a screen point: part 0 / 1 for an
        end, "line" for the rest of it. Ends beat lines, then the nearest wins,
        then the ruler drawn last (on top)."""
        g = self._geom()
        if g is None or not self._rulers:
            return None
        s, ox, oy = g
        px, py = pos.x(), pos.y()
        best = None
        for i, (x0, y0, x1, y1) in enumerate(self._rulers):
            ax, ay, bx, by = ox + x0 * s, oy + y0 * s, ox + x1 * s, oy + y1 * s
            for k, (qx, qy) in ((0, (ax, ay)), (1, (bx, by))):
                d = math.hypot(px - qx, py - qy)
                if d <= self.GRAB_PX and (best is None or (0, d) <= best[0]):
                    best = ((0, d), i, k)
            dx, dy = bx - ax, by - ay
            L2 = dx * dx + dy * dy
            t = 0.0 if L2 <= 0 else min(max(((px - ax) * dx + (py - ay) * dy) / L2, 0.0), 1.0)
            d = math.hypot(px - (ax + t * dx), py - (ay + t * dy))
            if d <= self.LINE_PX and (best is None or (1, d) <= best[0]):
                best = ((1, d), i, "line")
        return None if best is None else (best[1], best[2])

    def _image_point_clamped(self, pos):
        x, y = self._to_image(pos)
        return min(max(x, 0.0), float(self._iw)), min(max(y, 0.0), float(self._ih))

    def _idle_cursor(self, pos=None):
        hit = self._ruler_hit(pos) if pos is not None else None
        if hit is not None:
            self.setCursor(Qt.CursorShape.OpenHandCursor if hit[1] == "line" else Qt.CursorShape.SizeAllCursor)
        elif self.measure_mode:
            self.setCursor(Qt.CursorShape.CrossCursor)
        else:
            self.unsetCursor()
        return hit

    def set_items(self, items, rims=True):
        self._items = items or []
        self._rims = bool(rims)
        self.update()

    # ---- geometry ----
    def _fit_scale(self):
        return min(self.width() / self._iw, self.height() / self._ih)

    def _geom(self):
        if self._img is None or self._iw <= 0:
            return None
        s = self._fit_scale() * self._zoom
        return s, self.width() / 2.0 - self._cx * s, self.height() / 2.0 - self._cy * s

    def scale(self) -> float:
        g = self._geom()
        return g[0] if g else 0.0

    def fit(self):
        self._zoom = 1.0
        self._cx, self._cy = self._iw / 2.0, self._ih / 2.0
        self.update()
        self.zoomed.emit(self.scale())

    def set_scale(self, s_dev, about=None):
        """Zoom to s_dev device px per image px, keeping image point `about`
        (or the view centre) where it is on screen."""
        if self._img is None or self._iw <= 0:
            return
        fit = self._fit_scale()
        s_old = fit * self._zoom
        s_new = min(max(s_dev, fit), max(fit, self.MAX_SCALE))
        if about is not None:
            ax, ay = about
            px = self.width() / 2.0 + (ax - self._cx) * s_old
            py = self.height() / 2.0 + (ay - self._cy) * s_old
            self._cx = ax - (px - self.width() / 2.0) / s_new
            self._cy = ay - (py - self.height() / 2.0) / s_new
        self._zoom = s_new / fit
        self._clamp()
        self.update()
        self.zoomed.emit(self.scale())

    def zoom_to(self, x, y, radius_px):
        """Centre image point (x, y) and fit a circle of radius_px around it."""
        if self._img is None:
            return
        r = max(8.0, float(radius_px))
        s = min(self.width(), self.height()) / (2.6 * r)
        self._cx, self._cy = float(x), float(y)
        self.set_scale(s)

    def _clamp(self):
        if self._zoom <= 1.0 + 1e-9:
            self._zoom = 1.0
            self._cx, self._cy = self._iw / 2.0, self._ih / 2.0
            return
        self._cx = min(max(self._cx, 0.0), float(self._iw))
        self._cy = min(max(self._cy, 0.0), float(self._ih))

    def _to_image(self, pos):
        g = self._geom()
        if g is None:
            return None
        s, ox, oy = g
        return (pos.x() - ox) / s, (pos.y() - oy) / s

    # ---- painting ----
    def paintEvent(self, ev):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(16, 16, 16))
        g = self._geom()
        if g is None:
            p.setPen(QColor(150, 150, 150))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, _tr("Open a lunar image"))
            return
        s, ox, oy = g
        img_rect = QRectF(ox, oy, self._iw * s, self._ih * s)
        vis = img_rect.intersected(QRectF(self.rect()))
        if vis.isEmpty():
            return
        # the screen-size preview while it has enough pixels, the full image beyond that
        src_img = self._img
        if self._full is not None and s > self._img.width() / float(self._iw) * 1.05:
            src_img = self._full
        k = src_img.width() / float(self._iw)
        src = QRectF((vis.left() - ox) / s * k, (vis.top() - oy) / s * k, vis.width() / s * k, vis.height() / s * k)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, s < 2.0)
        p.drawImage(vis, src_img, src)
        p.setClipRect(vis)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        el = self._elev
        if el is not None:
            el.paint_under(p, s, ox, oy, bounds=vis)
        if self._maria is not None:
            self._maria.paint(p, s, ox, oy, bounds=vis, fill=self._maria_fill, border=self._maria_border)
        taken = []
        _paint_items(p, self._items, s, ox, oy, font_px=11, min_disp_px=_PREVIEW_MIN_PX, bounds=vis, taken=taken,
                     rims=self._rims)
        if el is not None:
            el.paint_labels(p, s, ox, oy, k=1.0, bounds=vis, taken=taken)
        if self._rulers:
            p.setClipping(False)            # a label may stand past the image edge
            labels = self._ruler_labels + [""] * (len(self._rulers) - len(self._ruler_labels))
            order = [i for i in range(len(self._rulers)) if i != self._current]
            if self._current is not None and self._current < len(self._rulers):
                order.append(self._current)         # the current ruler on top
            prof = self._profile
            for i in order:
                ends = prof.get("ends") if prof is not None and i == self._current else None
                _paint_ruler(p, s, ox, oy, self._rulers[i], labels[i], i == self._current, ends=ends)
        leg = None
        if el is not None:
            p.setClipping(False)
            leg = el.paint_legend(p, QRectF(self.rect()), k=1.0)
        if self._profile is not None and self._rulers:
            p.setClipping(False)
            _paint_profile(p, _profile_rect(QRectF(self.rect()), leg), self._profile)

    # ---- mouse ----
    def wheelEvent(self, ev):
        pt = self._to_image(ev.position())
        if pt is None:
            return
        steps = ev.angleDelta().y() / 120.0
        if steps == 0:
            return
        self.set_scale(self.scale() * (1.25 ** steps), about=pt)
        ev.accept()

    def mousePressEvent(self, ev):
        if ev.button() == Qt.MouseButton.LeftButton and self._geom() is not None:
            shift = bool(ev.modifiers() & Qt.KeyboardModifier.ShiftModifier)
            # Shift always starts a new ruler (one may start on another's end)
            hit = None if shift else self._ruler_hit(ev.position())
            if hit is not None:
                i, part = hit
                self._set_current(i)
                if part == "line":                      # move the whole ruler
                    self._ruler_drag = ("move", i, self._to_image(ev.position()), list(self._rulers[i]))
                    self.setCursor(Qt.CursorShape.ClosedHandCursor)
                else:
                    self._ruler_drag = ("end", i, part)
                ev.accept()
                return
            if self.measure_mode or shift:
                # a ruler once the mouse moves; a click alone does nothing
                self._ruler_drag = ("new", ev.position(), self._image_point_clamped(ev.position()))
                ev.accept()
                return
        if (ev.button() in (Qt.MouseButton.LeftButton, Qt.MouseButton.MiddleButton)
                and self._zoom > 1.0):
            self._drag = (ev.position(), self._cx, self._cy)
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
        super().mousePressEvent(ev)

    def mouseReleaseEvent(self, ev):
        if ev.button() == Qt.MouseButton.LeftButton and self._ruler_drag is not None:
            self._ruler_drag = None
            self._idle_cursor(ev.position())
            ev.accept()
            return
        if (ev.button() in (Qt.MouseButton.LeftButton, Qt.MouseButton.MiddleButton)
                and self._drag is not None):
            self._drag = None
            self._idle_cursor(ev.position())
        super().mouseReleaseEvent(ev)

    def mouseDoubleClickEvent(self, ev):
        if ev.button() == Qt.MouseButton.LeftButton:
            self.fit()

    def mouseMoveEvent(self, ev):
        g = self._geom()
        if g is None:
            return
        rd = self._ruler_drag
        if rd is not None:
            if rd[0] == "new":
                _, pos0, (x0, y0) = rd
                if abs(ev.position().x() - pos0.x()) + abs(ev.position().y() - pos0.y()) >= 3:
                    x, y = self._image_point_clamped(ev.position())
                    self._rulers.append([x0, y0, x, y])
                    self._ruler_labels.append("")
                    self._current = len(self._rulers) - 1
                    self._ruler_drag = ("end", self._current, 1)
                    self.update()
                    self.rulers_changed.emit()
            elif rd[0] == "end":
                _, i, k = rd
                x, y = self._image_point_clamped(ev.position())
                self._rulers[i][2 * k], self._rulers[i][2 * k + 1] = x, y
                self.update()
                self.rulers_changed.emit()
            else:                                       # move, kept inside the image
                _, i, (px0, py0), o = rd
                x, y = self._to_image(ev.position())
                dx = min(max(x - px0, -min(o[0], o[2])), self._iw - max(o[0], o[2]))
                dy = min(max(y - py0, -min(o[1], o[3])), self._ih - max(o[1], o[3]))
                self._rulers[i] = [o[0] + dx, o[1] + dy, o[2] + dx, o[3] + dy]
                self.update()
                self.rulers_changed.emit()
        elif self._drag is None:
            hit = self._idle_cursor(ev.position())      # shows what a press would grab
            if hit is not None:
                self._set_current(hit[0])               # the readout follows the mouse
        if self._drag is not None:
            p0, cx0, cy0 = self._drag
            s = g[0]
            self._cx = cx0 - (ev.position().x() - p0.x()) / s
            self._cy = cy0 - (ev.position().y() - p0.y()) / s
            self._clamp()
            self.update()
        x, y = self._to_image(ev.position())
        if 0 <= x < self._iw and 0 <= y < self._ih:
            self.hovered.emit(x, y)
        else:
            self.hovered.emit(-1.0, -1.0)

    def contextMenuEvent(self, ev):
        hit = self._ruler_hit(QPointF(ev.pos()))
        self._ctx_ruler = hit[0] if hit is not None else None
        if self._ctx_ruler is not None:
            self._set_current(self._ctx_ruler)
        pt = self._to_image(QPointF(ev.pos()))
        if pt is not None and 0 <= pt[0] < self._iw and 0 <= pt[1] < self._ih:
            self.context.emit(pt[0], pt[1], ev.globalPos())

    def leaveEvent(self, ev):
        self.hovered.emit(-1.0, -1.0)
        super().leaveEvent(ev)

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self.zoomed.emit(self.scale())


def _html_escape(t) -> str:
    return str(t).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _surface_km(lat1, lon1, lat2, lon2) -> float:
    """Great-circle distance on the 1737.4 km sphere (haversine: exact for short spans)."""
    p1, p2 = math.radians(float(lat1)), math.radians(float(lat2))
    dp, dl = p2 - p1, math.radians(float(lon2) - float(lon1))
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * LS.R_MOON * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


def _maps_height_km(lat, lon):
    """LOLA height at a point when the reference maps are loaded, else None."""
    maps = getattr(LS, "_MAPS", None)
    if maps is None:
        return None
    try:
        return float(LS._sample_h(maps, [lat], [lon])[0])
    except Exception:
        return None


def _paint_items(p: QPainter, items, s, ox, oy, font_px, min_disp_px=0.0, bounds=None, taken=None, rims=True):
    """Shared by the preview and the annotated export. s/ox/oy map image px to
    the paint device. Items are drawn largest first; a label that would
    overlap one already drawn is skipped with its outline, so the big
    features stay readable. Craters smaller than min_disp_px on the device
    are left out. taken (a list) collects the boxes drawn, for contour
    labels to keep clear of. rims=False leaves out the crater circles and
    keeps their names where they were."""
    rim = QPen(QColor(255, 196, 40, 230), max(1.0, font_px / 9.0))
    area_pen = QColor(120, 220, 255)
    name_pen = QColor(110, 255, 140)
    font = QFont()
    font.setPixelSize(int(font_px))
    p.setFont(font)
    fm = p.fontMetrics()
    halo = QPen(QColor(0, 0, 0, 200), max(2.0, font_px / 4.0))
    if taken is None:
        taken = []
    site_pen = QColor(255, 110, 220)
    for it in [d for d in items if d.get("site")]:
        u, v = it["anchor"]
        x, y = ox + u * s, oy + v * s
        m = max(3.0, font_px * 0.32)
        txt = it["name"]
        tw = fm.horizontalAdvance(txt)
        tx, ty = x + m + 3, y + fm.ascent() / 2.0 - 1
        box = QRectF(tx - 2, ty - fm.ascent() - 1, tw + 4, fm.height() + 2)
        if any(box.intersects(b) for b in taken):
            continue
        taken.append(box)
        taken.append(QRectF(x - m - 1, y - m - 1, 2 * m + 2, 2 * m + 2))
        mark = QPainterPath()
        mark.addEllipse(QPointF(x, y), m, m)
        mark.moveTo(x - 1.8 * m, y)
        mark.lineTo(x - 0.5 * m, y)
        mark.moveTo(x + 0.5 * m, y)
        mark.lineTo(x + 1.8 * m, y)
        mark.moveTo(x, y - 1.8 * m)
        mark.lineTo(x, y - 0.5 * m)
        mark.moveTo(x, y + 0.5 * m)
        mark.lineTo(x, y + 1.8 * m)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.strokePath(mark, halo)
        p.strokePath(mark, QPen(site_pen, max(1.2, font_px / 10.0)))
        path = QPainterPath()
        path.addText(QPointF(tx, ty), font, txt)
        p.strokePath(path, halo)
        p.fillPath(path, QBrush(site_pen))
    for it in sorted((d for d in items if not d.get("site")), key=lambda d: -d["r"]):
        if not it["area"] and 2.0 * it["r"] * s < min_disp_px:
            continue
        u, v = it["anchor"]
        x, y = ox + u * s, oy + v * s
        txt = it["name"]
        tw = fm.horizontalAdvance(txt)
        if it["area"]:
            if bounds is not None and not bounds.contains(QPointF(x, y)):
                continue                    # its centre is out of view (zoomed in): no label
            x -= tw / 2.0
            if bounds is not None:          # slide the name so it stays inside the view
                x = min(max(x, bounds.left() + 2), bounds.right() - tw - 2)
            col = area_pen
        else:
            r = it["r"] * s
            x += 0.72 * r + 2
            y -= 0.72 * r + 2
            col = name_pen
        box = QRectF(x - 2, y - fm.ascent() - 1, tw + 4, fm.height() + 2)
        if any(box.intersects(b) for b in taken):
            continue
        taken.append(box)
        poly = it.get("poly")
        if rims and poly is not None:
            p.setPen(rim)
            p.setBrush(Qt.BrushStyle.NoBrush)
            path = QPainterPath()
            first = True
            for (u, v), vis in zip(poly, it["vis"]):
                pt = QPointF(ox + u * s, oy + v * s)
                if not vis:
                    first = True
                    continue
                if first:
                    path.moveTo(pt)
                    first = False
                else:
                    path.lineTo(pt)
            if it["vis"].all():
                path.closeSubpath()
            p.drawPath(path)
        path = QPainterPath()
        path.addText(QPointF(x, y), font, txt)
        p.strokePath(path, halo)
        p.fillPath(path, QBrush(col))


def _paint_ruler(p: QPainter, s, ox, oy, ruler, label, current, k=1.0, bounds=None, ends=None):
    """One ruler: the line, a tick at each end and its length beside it, on
    the side facing up. Shared by the preview (k=1, screen px) and the
    annotated export (k scales every size up with the image). With bounds,
    the label is kept inside them. ends = (letter at the start, letter at the
    end) names them for a height profile."""
    x0, y0, x1, y1 = ruler
    a = QPointF(ox + x0 * s, oy + y0 * s)
    b = QPointF(ox + x1 * s, oy + y1 * s)
    dx, dy = b.x() - a.x(), b.y() - a.y()
    L = math.hypot(dx, dy) or 1.0
    if ends:
        _paint_ruler_ends(p, a, b, dx / L, dy / L, ends, k, bounds)
    nx, ny = -dy / L, dx / L            # unit normal
    if ny > 0 or (ny == 0 and nx > 0):
        nx, ny = -nx, -ny               # the side that faces up, for the label
    path = QPainterPath()
    path.moveTo(a)
    path.lineTo(b)
    for q in (a, b):                    # end ticks
        path.moveTo(q.x() - 7 * k * nx, q.y() - 7 * k * ny)
        path.lineTo(q.x() + 7 * k * nx, q.y() + 7 * k * ny)
    col = QColor(255, 255, 255) if current else QColor(185, 185, 185)
    halo = QPen(QColor(0, 0, 0, 210), 4.0 * k)
    halo.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen = QPen(col, (1.6 if current else 1.3) * k)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.strokePath(path, halo)
    p.strokePath(path, pen)
    if not label:
        return
    font = QFont()
    font.setPixelSize(max(1, int(round(13 * k))))
    font.setBold(True)
    p.setFont(font)
    fm = p.fontMetrics()
    tw = fm.horizontalAdvance(label)
    cx, cy = (a.x() + b.x()) / 2.0 + 14 * k * nx, (a.y() + b.y()) / 2.0 + 14 * k * ny
    if bounds is not None:              # a ruler along an edge: slide its label back in
        m = 2.0 * k
        cx = min(max(cx, bounds.left() + tw / 2.0 + m), bounds.right() - tw / 2.0 - m)
        cy = min(max(cy, bounds.top() + fm.ascent() / 2.0 + m), bounds.bottom() - fm.ascent() / 2.0 - m)
    tpath = QPainterPath()
    tpath.addText(QPointF(cx - tw / 2.0, cy + fm.ascent() / 2.0 - 1), font, label)
    p.strokePath(tpath, QPen(QColor(0, 0, 0, 220), 3.5 * k))
    p.fillPath(tpath, QBrush(col))


def _paint_ruler_ends(p: QPainter, a, b, ux, uy, ends, k=1.0, bounds=None):
    """The profile's letters just past each end of a ruler (device px)."""
    font = QFont()
    font.setPixelSize(max(1, int(round(12 * k))))
    font.setBold(True)
    fm = QFontMetricsF(font)
    for q, sign, letter in ((a, -1.0, ends[0]), (b, 1.0, ends[1])):
        tw = fm.horizontalAdvance(letter)
        off = 9.0 * k + max(tw, fm.ascent()) / 2.0
        cx, cy = q.x() + sign * ux * off, q.y() + sign * uy * off
        if bounds is not None:
            cx = min(max(cx, bounds.left() + tw / 2.0 + 2 * k), bounds.right() - tw / 2.0 - 2 * k)
            cy = min(max(cy, bounds.top() + fm.ascent() / 2.0 + 2 * k), bounds.bottom() - fm.ascent() / 2.0 - 2 * k)
        path = QPainterPath()
        path.addText(QPointF(cx - tw / 2.0, cy + fm.ascent() / 2.0 - 1.0 * k), font, letter)
        p.strokePath(path, QPen(QColor(0, 0, 0, 220), 3.5 * k))
        p.fillPath(path, QBrush(QColor(255, 230, 120)))


def _profile_box_size(k=1.0):
    """(width, height) of a height-profile panel."""
    return 310.0 * k, 178.0 * k


def _profile_rect(area: QRectF, avoid=None, k=1.0, index=0) -> QRectF:
    """Where profile panel number index goes: bottom-right of area, stacked
    upward, lifted over the legend box (avoid) when they would overlap."""
    w, h = _profile_box_size(k)
    m = 8.0 * k
    box = QRectF(area.right() - m - w, area.bottom() - m - h - index * (h + m), w, h)
    if avoid is not None and box.intersects(avoid):
        box.moveBottom(avoid.top() - m - index * (h + m))
    return box


def _paint_profile(p: QPainter, box: QRectF, spec, k=1.0):
    """A ruler's height profile in box (device px). spec: prof (from
    lunar_elevation.ruler_profile), ends (two letters), length (text), lo/hi
    (the image's colour range, so the fill matches the overlay), or msg (a
    line shown instead while there are no heights)."""
    p.save()
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(0, 0, 0, 215))
    p.drawRoundedRect(box, 5 * k, 5 * k)
    f_title, f_small = QFont(), QFont()
    f_title.setPixelSize(max(1, int(round(11 * k))))
    f_title.setBold(True)
    f_small.setPixelSize(max(1, int(round(10 * k))))
    fmt, fms = QFontMetricsF(f_title), QFontMetricsF(f_small)
    pad = 7.0 * k
    ends = spec.get("ends") or ("A", "B")
    x0, y = box.left() + pad, box.top() + pad
    p.setPen(QColor(235, 235, 235))
    p.setFont(f_title)
    p.drawText(QPointF(x0, y + fmt.ascent()), _tr("Height profile {0}–{1}").format(*ends))
    if spec.get("length"):
        lw = fmt.horizontalAdvance(spec["length"])
        p.drawText(QPointF(box.right() - pad - lw, y + fmt.ascent()), spec["length"])
    y += fmt.height() + 4 * k
    prof = spec.get("prof")
    h = None if prof is None else np.asarray(prof["h"], np.float64)
    if h is None or not np.isfinite(h).any():
        p.setFont(f_small)
        p.setPen(QColor(200, 200, 200))
        msg = spec.get("msg") or _tr("No heights along this ruler (it lies off the Moon).")
        p.drawText(QRectF(x0, y, box.width() - 2 * pad, box.bottom() - pad - y),
                   int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap), msg)
        p.restore()
        return
    d = np.asarray(prof["d"], np.float64)
    L = max(float(d[-1]), 1e-6)
    ok = np.isfinite(h)
    hmin, hmax = float(np.min(h[ok])), float(np.max(h[ok]))
    span = max(hmax - hmin, 0.04)
    ylo, yhi = hmin - 0.1 * span, hmax + 0.12 * span
    yticks, ystep = LE.legend_ticks(ylo, yhi, n=3)
    ylab = [LE.fmt_km(v, ystep) for v in yticks]
    left = x0 + max([fms.horizontalAdvance(t) for t in ylab] + [0.0]) + 4 * k
    foot_h = fms.height() + 2 * k
    plot = QRectF(left, y + 2 * k, box.right() - pad - left, box.bottom() - pad - foot_h - fms.height() - 4 * k - y)
    if plot.width() < 20 or plot.height() < 20:
        p.restore()
        return

    def px(dv):
        return plot.left() + dv / L * plot.width()

    def py(hv):
        return plot.bottom() - (hv - ylo) / (yhi - ylo) * plot.height()

    # grid and y labels
    p.setFont(f_small)
    for v, t in zip(yticks, ylab):
        yy = py(v)
        p.setPen(QPen(QColor(255, 255, 255, 40), max(1.0, 0.8 * k)))
        p.drawLine(QPointF(plot.left(), yy), QPointF(plot.right(), yy))
        p.setPen(QColor(190, 190, 190))
        p.drawText(QPointF(left - 3 * k - fms.horizontalAdvance(t), yy + fms.ascent() / 2.0 - 1), t)
    # x labels: the end letters at 0 and L, km in between
    xticks, xstep = LE.legend_ticks(0.0, L, n=4)
    xd = LE.decimals_for(xstep)
    ty = plot.bottom() + 2 * k + fms.ascent()
    taken = []
    for v, t in [(0.0, ends[0]), (L, ends[1])] + [(v, "%.*f" % (xd, v)) for v in xticks if 0.08 * L < v < 0.92 * L]:
        tw = fms.horizontalAdvance(t)
        tx = min(max(px(v) - tw / 2.0, plot.left() - 2 * k), plot.right() + 2 * k - tw)
        if any(tx < r and tx + tw > l_ for l_, r in taken):
            continue
        taken.append((tx - 3 * k, tx + tw + 3 * k))
        p.setPen(QColor(255, 230, 120) if t in ends else QColor(190, 190, 190))
        p.drawText(QPointF(tx, ty), t)
    # filled area in the overlay's colours, then the line, run by run (gaps off the Moon)
    lo, hi = spec.get("lo"), spec.get("hi")
    lo, hi = (hmin, hmax) if lo is None or hi is None else (float(lo), float(hi))
    grad = QLinearGradient(QPointF(0, plot.bottom()), QPointF(0, plot.top()))
    ramp = LE.lut()
    for i in range(9):
        f = i / 8.0
        hv = ylo + f * (yhi - ylo)
        j = int(round(min(max((hv - lo) / max(hi - lo, 1e-6), 0.0), 1.0) * 255))
        r, g, b = (int(c) for c in ramp[j])
        grad.setColorAt(f, QColor(r, g, b, 200))
    line_pen = QPen(QColor(255, 255, 255), 1.4 * k)
    line_pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    idx = np.flatnonzero(ok)
    runs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
    for run in runs:
        if len(run) < 2:
            continue
        pts = [QPointF(px(d[i]), py(h[i])) for i in run]
        area = QPainterPath()
        area.moveTo(QPointF(pts[0].x(), plot.bottom()))
        for q in pts:
            area.lineTo(q)
        area.lineTo(QPointF(pts[-1].x(), plot.bottom()))
        area.closeSubpath()
        p.fillPath(area, QBrush(grad))
        line = QPainterPath()
        line.moveTo(pts[0])
        for q in pts[1:]:
            line.lineTo(q)
        p.strokePath(line, line_pen)
    # lowest and highest points
    i_lo, i_hi = int(idx[np.argmin(h[idx])]), int(idx[np.argmax(h[idx])])
    for i, above in ((i_hi, True), (i_lo, False)):
        q = QPointF(px(d[i]), py(h[i]))
        p.setPen(QPen(QColor(0, 0, 0, 200), 1.0 * k))
        p.setBrush(QColor(255, 255, 255))
        p.drawEllipse(q, 2.6 * k, 2.6 * k)
        t = LE.fmt_km(h[i], 0.01)
        tw = fms.horizontalAdvance(t)
        tx = min(max(q.x() - tw / 2.0, plot.left()), plot.right() - tw)
        tyv = q.y() - 5 * k if above else q.y() + 5 * k + fms.ascent()
        tyv = min(max(tyv, plot.top() + fms.ascent()), plot.bottom() - 2 * k)
        path = QPainterPath()
        path.addText(QPointF(tx, tyv), f_small, t)
        p.strokePath(path, QPen(QColor(0, 0, 0, 200), 2.5 * k))
        p.fillPath(path, QBrush(QColor(255, 255, 255)))
    # vertical exaggeration, top right of the plot
    ve = (plot.height() / (yhi - ylo)) / (plot.width() / L)
    if ve >= 1.5:
        t = _tr("vertical exaggeration ×{0}").format("%.0f" % ve if ve < 100 else "%.0f" % round(ve, -1))
        p.setPen(QColor(170, 170, 170))
        p.drawText(QPointF(plot.right() - fms.horizontalAdvance(t) - 2 * k, plot.top() + fms.ascent()), t)
    # footer: the numbers the panel is for
    p.setPen(QColor(220, 220, 220))
    foot = _tr("Lowest {0} km, highest {1} km, difference {2} km").format(
        LE.fmt_km(hmin, 0.01), LE.fmt_km(hmax, 0.01), "%.2f" % (hmax - hmin))
    p.drawText(QPointF(x0, box.bottom() - pad - fms.descent()), foot)
    p.restore()


# ---------------------------------------------------------------------------
# elevation overlay
# ---------------------------------------------------------------------------
# Contour intervals offered (km); 0 = automatic (about 12 lines over the colour range)
_ELEV_INTERVALS = (0.0, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0)
_MAX_EXPORT_PROFILES = 4            # height-profile panels an annotated image gets (one per ruler)
_LIVE_ELEV: set = set()             # running height workers, kept alive past a closed window


def _fmt_interval(km) -> str:
    km = float(km)
    if km < 1.0:
        return _tr("{0} m").format("%g" % round(km * 1000.0, 3))
    return _tr("{0} km").format("%g" % km)


class _ElevWorker(QThread):
    """LOLA height of the surface point every sampled pixel sees (the 3D view's
    ray cast), plus the first contours. Downloads the area's detailed terrain
    the first time it is needed."""
    progressed = pyqtSignal(str)
    done = pyqtSignal(object, str)          # dict or None, error ("" = cancelled)

    def __init__(self, sol, shape, data_dir, interval):
        super().__init__(None)              # parent None: Qt lifetime rule
        self.sol = sol
        self.shape = tuple(int(v) for v in shape[:2])
        self._dir = data_dir
        self._interval = float(interval)
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def run(self):
        try:
            sol, shape = self.sol, self.shape
            cam = sol.camera
            step = LE.grid_step(cam, shape)

            def _dl(got, total):
                self.progressed.emit(_tr("Downloading the LOLA terrain for this area ({0} of {1} MB)…").format(
                    got >> 20, max(1, total >> 20)))
            dem, note = LE.dem_for(cam, shape, sol.km_per_px * step, data_dir=self._dir, progress=_dl,
                                   cancel=lambda: self._cancel)
            if note:                         # the offline fallback, in plain words
                note = _tr("The detailed LOLA terrain for this area could not be downloaded, so the 1.9 km "
                           "global terrain is shown.")
            self.progressed.emit(_tr("Working out the heights…"))
            grid = LE.height_grid(cam, shape, dem, step, note=note, cancel=lambda: self._cancel)
            rng = LE.auto_range(grid.h)
            if rng is None:
                raise ValueError(_tr("No lunar surface in this image."))
            auto = LE.auto_interval(grid, rng[0], rng[1], km_per_px=sol.km_per_px)
            iv = self._interval or auto
            lines = LE.contour_lines(grid, LE.contour_levels(float(np.nanmin(grid.h)), float(np.nanmax(grid.h)), iv),
                                     km_per_px=sol.km_per_px)
            self.done.emit(dict(sol=sol, grid=grid, lo=rng[0], hi=rng[1], auto_iv=auto, lines={iv: lines}), "")
        except Exception as ex:
            if self._cancel or "cancel" in str(ex).lower():
                self.done.emit(None, "")
                return
            from setiastro.saspro import lunar_relief as LR
            if LR.is_network_error(ex):
                self.done.emit(None, _tr("Could not download the LOLA terrain for this area: {0}. Check the "
                                         "internet connection; each area is downloaded once and kept.").format(
                    LR.network_reason(ex)))
                return
            traceback.print_exc()           # worker owns its errors: log, report in the dialog
            self.done.emit(None, _tr("Could not work out the heights: {0}").format(ex))
        finally:
            self.sol = None


def _widen(mask, width):
    """A thin anti-aliased cv2 line mask widened to about width px."""
    import cv2
    wpx = max(1, int(round(width)))
    if wpx > 1:
        mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (wpx, wpx)))
        mask = cv2.convertScaleAbs(mask, alpha=1.8)        # a thin AA line seldom reaches full cover
    return mask


def _blend_ink(out, mask, rgba):
    """uint8 RGB out with colour rgba[:3] laid over it where mask (uint8
    coverage) says, at opacity rgba[3]."""
    import cv2
    a8 = cv2.convertScaleAbs(mask, alpha=rgba[3] / 255.0)
    inv = cv2.subtract(np.full_like(a8, 255), a8)
    ink = np.empty_like(out)
    ink[:] = np.array(rgba[:3], np.uint8)
    return cv2.add(cv2.multiply(out, cv2.merge([inv, inv, inv]), scale=1.0 / 255.0),
                   cv2.multiply(ink, cv2.merge([a8, a8, a8]), scale=1.0 / 255.0))


def _release_elev_worker(w):
    """Drop a finished height worker (connected to its finished signal, so it
    runs even after the window is gone). finished comes just before the thread
    ends: wait for that, or deleting it would abort the app."""
    w.wait()
    _LIVE_ELEV.discard(w)


class _ElevationDraw:
    """The elevation overlay, built once per heights and options: a colour
    layer at the height grid's resolution, contour paths in image px and the
    legend. Painted by the preview (k=1, screen px) and the annotated export
    (k scales every size with the image; its colours are blended into the
    pixels at full resolution instead of the layer)."""

    def __init__(self, grid, lo, hi, strength, interval, lines, shade=None):
        self.grid, self.lo, self.hi = grid, float(lo), float(hi)
        self.strength = float(strength)
        self.interval = float(interval) if lines is not None else 0.0
        self.layer = None
        if self.strength > 0:
            col = LE.colourise(grid.h, lo, hi).astype(np.float32)
            if shade is not None:
                col *= (LE.SHADE_FLOOR + (1.0 - LE.SHADE_FLOOR) * shade)[..., None]
            ok = np.isfinite(grid.h)
            rgba = np.empty(grid.h.shape + (4,), np.uint8)
            rgba[..., :3] = np.clip(col + 0.5, 0, 255).astype(np.uint8)
            rgba[..., 3] = np.where(ok, int(round(255 * min(1.0, self.strength))), 0).astype(np.uint8)
            gh, gw = grid.h.shape
            self.layer = QImage(rgba.data, gw, gh, 4 * gw, QImage.Format.Format_RGBA8888).copy()
        # image coords: the grid sample at pixel (x, y) is drawn on that pixel's centre (x + 0.5)
        st = grid.step
        self.layer_rect = QRectF(0.5 - st / 2.0, 0.5 - st / 2.0, grid.h.shape[1] * st, grid.h.shape[0] * st)
        self._lines = []                    # (line (N, 2) image px, index?, size px)
        self.index_lines = []               # (level, line, arc lengths, bbox) of the labelled lines
        tiles = {}                          # lines grouped by the tile their middle falls in
        n_lab = LE.label_every(self.interval, self.lo, self.hi) if self.interval > 0 else 1
        self.label_step = self.interval * n_lab if self.interval > 0 else 1.0
        self.bold_note = n_lab > 1          # the labelled lines are the bold ones
        if lines:
            for lv, segs in lines.items():
                idx = LE.is_index_level(lv, self.interval)
                labelled = int(round(lv / self.interval)) % n_lab == 0
                for seg in segs:
                    q = seg + 0.5
                    mn, mx = q.min(axis=0), q.max(axis=0)
                    i = len(self._lines)
                    self._lines.append((q, idx, float(max(mx - mn))))
                    key = (int((mn[0] + mx[0]) / 2.0 // self.TILE), int((mn[1] + mx[1]) / 2.0 // self.TILE))
                    t = tiles.setdefault(key, [np.inf, np.inf, -np.inf, -np.inf, []])
                    t[0], t[1] = min(t[0], mn[0]), min(t[1], mn[1])
                    t[2], t[3] = max(t[2], mx[0]), max(t[3], mx[1])
                    t[4].append(i)
                    if labelled:
                        self.index_lines.append((lv, q, LE.arc_lengths(q), (*mn, *mx)))
        self._tiles = list(tiles.values())  # [x0, y0, x1, y1, line indices]
        self._lod = {}                      # (zoom octave, tile) -> (minor path, index path)
        self._ramp = QImage(np.ascontiguousarray(LE.lut()[None]).data, 256, 1, 768,
                            QImage.Format.Format_RGB888).copy()

    TILE = 512.0                            # image px: contour lines are drawn (and built) per tile in view
    MINOR_RGBA = (255, 255, 255, 115)
    INDEX_RGBA = (255, 255, 255, 230)

    def has_lines(self):
        return bool(self._lines)

    def _tile_paths(self, ti, octave):
        """A tile's lines for one zoom octave: simplified to half a device px,
        loops too small to see at that zoom left out."""
        key = (octave, ti)
        got = self._lod.get(key)
        if got is None:
            sl = 2.0 ** octave              # the smallest scale of this octave
            eps = 0.5 / sl
            minor, index = [], []
            for i in self._tiles[ti][4]:
                q, idx, size = self._lines[i]
                if size * sl < 1.5:
                    continue
                (index if idx else minor).append(q)
            got = self._lod[key] = (self._qpath(minor, eps), self._qpath(index, eps))
        return got

    def burn_lines(self, u8, k):
        """The contour lines drawn into a full-resolution uint8 RGB image,
        sized with it. Thin anti-aliased cv2 lines widened by a dilation and
        blended by alpha: a full disc's ~5000 lines take 0.1 s that way, ~2 s
        as thick cv2 lines and ~20 s stroked by Qt."""
        import cv2
        H, W = u8.shape[:2]
        out = np.ascontiguousarray(u8, np.uint8)
        for want_idx, rgba, w in ((False, self.MINOR_RGBA, 1.0), (True, self.INDEX_RGBA, 1.7)):
            pts = []
            for q, idx, _s in self._lines:
                if idx != want_idx or len(q) < 2:
                    continue
                q = cv2.approxPolyDP((q - 0.5).astype(np.float32).reshape(-1, 1, 2), 0.25, False)
                pts.append(np.round(q * 8.0).astype(np.int32))     # 1/8 px (shift=3); cv2 centres pixels on integers
            if not pts:
                continue
            mask = np.zeros((H, W), np.uint8)
            cv2.polylines(mask, pts, False, 255, 1, cv2.LINE_AA, shift=3)
            out = _blend_ink(out, _widen(mask, w * k), rgba)
        return out

    @staticmethod
    def _qpath(lines, eps):
        """One QPainterPath of many polylines, built from its binary stream
        form (a point at a time takes ~0.5 s for a close-up's contours).
        eps > 0 simplifies each line to that many image px first."""
        import struct
        import cv2
        from PyQt6.QtCore import QByteArray, QDataStream
        if eps > 0:
            lines = [cv2.approxPolyDP(q.astype(np.float32).reshape(-1, 1, 2), eps, False).reshape(-1, 2)
                     for q in lines]
        lines = [q for q in lines if len(q) >= 2]
        path = QPainterPath()
        if not lines:
            return path
        xy = np.concatenate(lines).astype(np.float64)
        n = len(xy)
        el = np.empty(n, dtype=[("c", ">i4"), ("x", ">f8"), ("y", ">f8")])
        el["x"], el["y"] = xy[:, 0], xy[:, 1]
        el["c"] = 1                         # line to
        el["c"][np.cumsum([0] + [len(q) for q in lines[:-1]])] = 0      # move to: each line's start
        ds = QDataStream(QByteArray(struct.pack(">i", n) + el.tobytes() + struct.pack(">ii", 0, 0)))
        ds >> path
        return path

    def paint_under(self, p: QPainter, s, ox, oy, bounds=None):
        """Preview: the colour layer and the contour lines (under the labels).
        Lines are 1 px cosmetic strokes (Qt's fast path: wider ones take
        seconds), only the tiles in view, at the detail this zoom can show."""
        if self.layer is not None:
            r = self.layer_rect
            p.save()
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
            p.drawImage(QRectF(ox + r.x() * s, oy + r.y() * s, r.width() * s, r.height() * s), self.layer)
            p.restore()
        if not self._lines:
            return
        octave = int(math.floor(math.log2(max(s, 1e-6))))
        vis = None
        if bounds is not None:              # the view in image px
            vis = ((bounds.left() - ox) / s, (bounds.top() - oy) / s, (bounds.right() - ox) / s,
                   (bounds.bottom() - oy) / s)
        tiles = [ti for ti, t in enumerate(self._tiles)
                 if vis is None or not (t[2] < vis[0] or t[0] > vis[2] or t[3] < vis[1] or t[1] > vis[3])]
        p.save()
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.translate(ox, oy)
        p.scale(s, s)
        for which, rgba in ((0, self.MINOR_RGBA), (1, self.INDEX_RGBA)):
            pen = QPen(QColor(*rgba), 1.0)
            pen.setCosmetic(True)           # 1 device px at any zoom
            p.setPen(pen)
            for ti in tiles:
                path = self._tile_paths(ti, octave)[which]
                if not path.isEmpty():
                    p.drawPath(path)
        p.restore()

    def paint_labels(self, p: QPainter, s, ox, oy, k=1.0, bounds=None, taken=None):
        """Heights along the bold (index) contours, upright, clear of the
        feature names and of each other."""
        if not self.index_lines:
            return
        taken = [] if taken is None else taken
        font = QFont()
        font.setPixelSize(max(1, int(round(11 * k))))
        font.setBold(True)
        fm = QFontMetricsF(font)
        # a dark pill under each label breaks its line there: written along
        # the line, a minus sign would otherwise vanish into it
        pill = QBrush(QColor(0, 0, 0, 170))
        fill = QBrush(QColor(255, 255, 255))
        for lv, q, cum, (bx0, by0, bx1, by1) in self.index_lines:
            if bounds is not None and (ox + bx1 * s < bounds.left() or ox + bx0 * s > bounds.right()
                                       or oy + by1 * s < bounds.top() or oy + by0 * s > bounds.bottom()):
                continue
            txt = LE.fmt_km(lv, self.label_step)
            tw = fm.horizontalAdvance(txt)
            for ix, iy, ang in LE.label_spots(q, cum, s, every_px=280.0 * k, min_len_px=max(100.0 * k, 3.0 * tw)):
                x, y = ox + ix * s, oy + iy * s
                if bounds is not None and not bounds.contains(QPointF(x, y)):
                    continue
                tr = QTransform()
                tr.translate(x, y)
                tr.rotate(math.degrees(ang))
                local = QRectF(-tw / 2.0 - 3 * k, -fm.ascent() / 2.0 - 2 * k, tw + 6 * k, fm.ascent() + 4 * k)
                box = tr.mapRect(local)
                if any(box.intersects(b) for b in taken):
                    continue
                taken.append(box)
                path = QPainterPath()
                path.addText(QPointF(-tw / 2.0, fm.ascent() / 2.0 - 0.5 * k), font, txt)
                p.save()
                p.setTransform(tr, True)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(pill)
                p.drawRoundedRect(local, local.height() / 2.0, local.height() / 2.0)
                p.fillPath(path, fill)
                p.restore()

    def paint_legend(self, p: QPainter, area: QRectF, k=1.0):
        """Colour bar with heights and the contour interval, bottom-left of
        area. Returns the box it drew."""
        f_title, f_small = QFont(), QFont()
        f_title.setPixelSize(max(1, int(round(11 * k))))
        f_title.setBold(True)
        f_small.setPixelSize(max(1, int(round(10 * k))))
        fmt, fms = QFontMetricsF(f_title), QFontMetricsF(f_small)
        title = _tr("Height (km)")
        src = _tr("NASA LOLA, above the 1737.4 km sphere")
        lines = [src]
        if self.interval > 0 and self.bold_note:
            lines.append(_tr("Contours every {0}, bold every {1}").format(
                _fmt_interval(self.interval), _fmt_interval(self.label_step)))
        elif self.interval > 0:
            lines.append(_tr("Contours every {0}").format(_fmt_interval(self.interval)))
        if self.grid.note:
            lines.append(_tr("Coarse 1.9 km terrain (detailed map not downloaded)"))
        ticks, tstep = LE.legend_ticks(self.lo, self.hi)
        pad, bar_w, bar_h = 7.0 * k, 180.0 * k, 9.0 * k
        text_w = max([fmt.horizontalAdvance(title)] + [fms.horizontalAdvance(t) for t in lines])
        w = max(bar_w, text_w) + 2 * pad
        h = pad + fmt.height() + 3 * k + bar_h + 3 * k + fms.height() + 2 * k + len(lines) * fms.height() + pad
        m = 8.0 * k
        box = QRectF(area.left() + m, area.bottom() - m - h, w, h)
        p.save()
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(0, 0, 0, 165))
        p.drawRoundedRect(box, 5 * k, 5 * k)
        x0, y = box.left() + pad, box.top() + pad
        p.setPen(QColor(235, 235, 235))
        p.setFont(f_title)
        p.drawText(QPointF(x0, y + fmt.ascent()), title)
        y += fmt.height() + 3 * k
        bar = QRectF(x0, y, bar_w, bar_h)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        p.drawImage(bar, self._ramp)
        p.setPen(QPen(QColor(235, 235, 235, 200), max(1.0, 0.8 * k)))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(bar)
        y += bar_h
        p.setFont(f_small)
        span = max(self.hi - self.lo, 1e-9)
        last_r = -1e9
        for v in ticks:
            tx = x0 + (v - self.lo) / span * bar_w
            p.drawLine(QPointF(tx, y), QPointF(tx, y + 3 * k))
            t = LE.fmt_km(v, tstep)
            tw = fms.horizontalAdvance(t)
            lx = min(max(tx - tw / 2.0, x0 - pad / 2.0), x0 + bar_w + pad / 2.0 - tw)
            if lx < last_r + 3 * k:
                continue                    # crowded: skip this label
            p.drawText(QPointF(lx, y + 3 * k + fms.ascent()), t)
            last_r = lx + tw
        y += 3 * k + fms.height() + 2 * k
        p.setPen(QColor(200, 200, 200))
        for t in lines:
            p.drawText(QPointF(x0, y + fms.ascent()), t)
            y += fms.height()
        p.restore()
        return box


def _shown_runs(q, shown):
    """The shown stretches of a closed ring as open polylines: edge i -> i+1
    (wrapping round) belongs to one when both its ends are shown."""
    n = len(q)
    if n < 2:
        return []
    if shown.all():
        return [np.vstack([q, q[:1]])]
    e = shown & np.roll(shown, -1)
    if not e.any():
        return []
    k = int(np.argmin(e)) + 1               # start just after an edge left out: no run wraps
    e = np.roll(e, -k)
    idx = np.roll(np.arange(n), -k)
    d = np.diff(np.r_[0, e.astype(np.int8), 0])
    return [q[idx[a:b + 1]] for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0])]


def _clip_ring(q, x0, y0, x1, y1):
    """A closed ring clipped to a rectangle (Sutherland-Hodgman). Inside the
    rectangle every point is inside the result exactly when it was inside
    the ring, so an even-odd fill of clipped rings is unchanged there; off
    the frame, a close-up's huge maria would cost Qt tens of ms a paint."""
    for axis, bound, keep_ge in ((0, x0, True), (0, x1, False), (1, y0, True), (1, y1, False)):
        v = q[:, axis] - bound
        ins = v >= 0 if keep_ge else v <= 0
        if ins.all():
            continue
        if not ins.any():
            return q[:0]
        nxt = np.roll(q, -1, axis=0)
        vn = np.roll(v, -1)
        cross = ins != np.roll(ins, -1)
        t = v / np.where(cross, v - vn, 1.0)
        X = q + t[:, None] * (nxt - q)
        X[:, axis] = bound
        q = np.stack([q, X], 1).reshape(-1, 2)[np.stack([ins, cross], 1).reshape(-1)]
    return q


def _clip_run(q, x0, y0, x1, y1):
    """An open polyline cut to the stretches whose segments come near a
    rectangle (by their bounding boxes)."""
    a, b = q[:-1], q[1:]
    seg = ((np.minimum(a[:, 0], b[:, 0]) <= x1) & (np.maximum(a[:, 0], b[:, 0]) >= x0)
           & (np.minimum(a[:, 1], b[:, 1]) <= y1) & (np.maximum(a[:, 1], b[:, 1]) >= y0))
    if seg.all():
        return [q]
    d = np.diff(np.r_[0, seg.astype(np.int8), 0])       # segments s..e-1 join points s..e
    return [q[s:e + 1] for s, e in zip(np.where(d == 1)[0], np.where(d == -1)[0])]


class _MariaDraw:
    """The maria overlay: a light blue tint and a thin blue border from the
    LROC mare map (LS.maria_outlines), built once per solution and options.
    Each polygon keeps its holes (highland islands, crater ejecta) in the
    same even-odd fill. Polygons are grouped in tiles like the contours: the
    preview draws the tiles in view at the detail its zoom can show (1 px
    cosmetic border, Qt's fast path), the annotated export burns them in at
    full resolution with cv2. With lit_only everything is clipped to the
    sunlit part of the disc."""

    TILE = 512.0
    FILL_RGBA = (60, 140, 255, 56)
    LINE_RGBA = (90, 170, 255, 225)

    def __init__(self, m, shape):
        H, W = shape[:2]
        uv = np.asarray(m["uv"], np.float64) + 0.5      # image px, pixel centres at +0.5 (as the contours)
        rs, ps, vis, show = m["ring_start"], m["poly_start"], m["vis"], m["show"]
        reg = m["region"]
        self.empty = reg is not None and len(reg) == 0  # none of the disc is lit
        self.region = None if reg is None or self.empty else np.asarray(reg, np.float64) + 0.5
        self._polys = []                    # (rings [(ring, size px)], border runs [(run, size px)])
        tiles = {}
        fr = (-2.0, -2.0, W + 2.0, H + 2.0)     # the frame, just past its edges
        for j in range(0 if self.empty else len(ps) - 1):
            a, b = int(rs[ps[j]]), int(rs[ps[j + 1]])
            if not vis[a:b].any():
                continue                    # all behind the limb
            mn, mx = uv[a:b].min(axis=0), uv[a:b].max(axis=0)
            if mx[0] < fr[0] or mx[1] < fr[1] or mn[0] > fr[2] or mn[1] > fr[3]:
                continue                    # off the frame
            rings, runs = [], []
            for i in range(int(ps[j]), int(ps[j + 1])):
                r = uv[rs[i]:rs[i + 1]]
                size = float(np.max(r.max(axis=0) - r.min(axis=0)))
                c = _clip_ring(r, *fr)
                if len(c) < 3:
                    if i == ps[j]:
                        break               # the outer ring misses the frame: so do its holes
                    continue
                rings.append((c.astype(np.float32), size))
                for q in _shown_runs(r, show[rs[i]:rs[i + 1]]):
                    runs += [(s.astype(np.float32), size) for s in _clip_run(q, *fr)]
            if not rings:
                continue
            mn, mx = rings[0][0].min(axis=0), rings[0][0].max(axis=0)    # the outer ring, in frame
            i = len(self._polys)
            self._polys.append((rings, runs))
            key = (int((mn[0] + mx[0]) / 2.0 // self.TILE), int((mn[1] + mx[1]) / 2.0 // self.TILE))
            t = tiles.setdefault(key, [np.inf, np.inf, -np.inf, -np.inf, []])
            t[0], t[1] = min(t[0], mn[0]), min(t[1], mn[1])
            t[2], t[3] = max(t[2], mx[0]), max(t[3], mx[1])
            t[4].append(i)
        self._tiles = list(tiles.values())  # [x0, y0, x1, y1, polygon indices]
        self._lod = {}                      # (zoom octave, tile) -> (fill path, border path)
        self._clip = _ElevationDraw._qpath([self.region], 0.0) if self.region is not None else None

    @staticmethod
    def _simplified(q, eps, closed):
        import cv2
        return cv2.approxPolyDP(q.reshape(-1, 1, 2), eps, closed).reshape(-1, 2)

    def _tile_paths(self, ti, octave):
        key = (octave, ti)
        got = self._lod.get(key)
        if got is None:
            sl = 2.0 ** octave              # the smallest scale of this octave
            eps = 0.5 / sl
            fills, lines = [], []
            for i in self._tiles[ti][4]:
                rings, runs = self._polys[i]
                fills += [self._simplified(r, eps, True) for r, size in rings if size * sl >= 1.5]
                lines += [self._simplified(r, eps, False) for r, size in runs if size * sl >= 1.5]
            fill = _ElevationDraw._qpath(fills, 0.0)
            fill.setFillRule(Qt.FillRule.OddEvenFill)
            got = self._lod[key] = (fill, _ElevationDraw._qpath(lines, 0.0))
        return got

    def paint(self, p: QPainter, s, ox, oy, bounds=None, fill=True, border=True):
        """Preview: tint and/or border of the tiles in view."""
        if self.empty or not self._tiles or not (fill or border):
            return
        octave = int(math.floor(math.log2(max(s, 1e-6))))
        vis = None
        if bounds is not None:              # the view in image px
            vis = ((bounds.left() - ox) / s, (bounds.top() - oy) / s, (bounds.right() - ox) / s,
                   (bounds.bottom() - oy) / s)
        tiles = [ti for ti, t in enumerate(self._tiles)
                 if vis is None or not (t[2] < vis[0] or t[0] > vis[2] or t[3] < vis[1] or t[1] > vis[3])]
        if not tiles:
            return
        p.save()
        p.translate(ox, oy)
        p.scale(s, s)
        if self._clip is not None:
            p.setClipPath(self._clip, Qt.ClipOperation.IntersectClip)
        if fill:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(*self.FILL_RGBA))
            aa = p.testRenderHint(QPainter.RenderHint.Antialiasing)
            # without antialiasing it is 5x faster, and the border covers the edge
            p.setRenderHint(QPainter.RenderHint.Antialiasing, aa and not border)
            for ti in tiles:
                path = self._tile_paths(ti, octave)[0]
                if not path.isEmpty():
                    p.drawPath(path)
            p.setRenderHint(QPainter.RenderHint.Antialiasing, aa)
        if border:
            pen = QPen(QColor(*self.LINE_RGBA), 1.0)
            pen.setCosmetic(True)           # 1 device px at any zoom
            p.setPen(pen)
            p.setBrush(Qt.BrushStyle.NoBrush)
            for ti in tiles:
                path = self._tile_paths(ti, octave)[1]
                if not path.isEmpty():
                    p.drawPath(path)
        p.restore()

    def burn(self, u8, k, fill=True, border=True):
        """Tint and/or border drawn into a full-resolution uint8 RGB image,
        the border sized with it (k = the labels' scale)."""
        import cv2
        out = np.ascontiguousarray(u8, np.uint8)
        if self.empty or not self._polys or not (fill or border):
            return out
        H, W = out.shape[:2]

        def fixed(q, closed):               # 1/8 px (shift=3); cv2 centres pixels on integers
            return np.round((self._simplified(q, 0.25, closed) - 0.5) * 8.0).astype(np.int32)

        clip = None
        if self.region is not None:
            clip = np.zeros((H, W), np.uint8)
            cv2.fillPoly(clip, [np.round((self.region - 0.5) * 8.0).astype(np.int32)], 255, cv2.LINE_AA, shift=3)
        if fill:
            tint = np.zeros((H, W), np.uint8)
            for rings, _runs in self._polys:    # one call per polygon: its holes cut by the even-odd rule
                cv2.fillPoly(tint, [fixed(r, True) for r, _s in rings], 255, cv2.LINE_AA, shift=3)
            out = _blend_ink(out, tint if clip is None else cv2.min(tint, clip), self.FILL_RGBA)
        pts = [fixed(r, False) for _rings, runs in self._polys for r, _s in runs] if border else []
        if pts:
            lines = np.zeros((H, W), np.uint8)
            cv2.polylines(lines, pts, False, 255, 1, cv2.LINE_AA, shift=3)
            lines = _widen(lines, k)
            out = _blend_ink(out, lines if clip is None else cv2.min(lines, clip), self.LINE_RGBA)
        return out


class LunarSolverDialog(QDialog):
    """Standalone Lunar Solver. Follows the active view."""

    def __init__(self, parent=None, doc_manager=None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Lunar Solver"))
        self._main = parent
        self._dm = doc_manager
        self._settings = QSettings()
        self.doc = None
        self._solution = None
        self._worker = None
        self._pending_close = False
        self._follow_conn = None
        self._base_u8 = None
        self._lit_cache = None
        self._maria_cache = None        # (solution, {lit only: _MariaDraw})
        self._doc_conn = None           # the document whose edits refresh the preview
        self._shown_img = None          # weakref to the image array the preview shows
        self._copy_uids = set()         # annotated copies made here: output, never followed
        self._making_copy = False
        self._edit_timer = QTimer(self)
        self._edit_timer.setSingleShot(True)
        self._edit_timer.setInterval(150)
        self._edit_timer.timeout.connect(self._on_doc_edited)

        # ---------------- controls ----------------
        left = QVBoxLayout()
        self.lbl_target = QLabel()
        self.lbl_target.setWordWrap(True)
        left.addWidget(self.lbl_target)
        # shown only while no image is open: File > Open, then this window follows it
        self.btn_open_image = QPushButton(self.tr("Open Image…"))
        self.btn_open_image.setToolTip(self.tr("Open a lunar image (File > Open). This window then "
                                               "shows it."))
        from setiastro.saspro.widgets.action_prompt import style_action_button
        style_action_button(self.btn_open_image, "recommended")
        self.btn_open_image.clicked.connect(self._open_image)
        self.btn_open_image.setVisible(False)
        left.addWidget(self.btn_open_image, 0, Qt.AlignmentFlag.AlignLeft)

        gb_time = QGroupBox(self.tr("Capture time (UTC)"))
        tl = QVBoxLayout(gb_time)
        self.dt_edit = QDateTimeEdit()
        self.dt_edit.setDisplayFormat("yyyy-MM-dd  HH:mm:ss")
        try:
            self.dt_edit.setTimeZone(_utc_zone())     # Qt 6.7+
        except AttributeError:
            self.dt_edit.setTimeSpec(Qt.TimeSpec.UTC)
        self.dt_edit.setCalendarPopup(True)
        self.dt_edit.setToolTip(self.tr(
            "When the image was taken, in UTC: it sets the libration and the Sun angle. An hour or two "
            "off barely matters; if you know only the date, enter it with any time."))
        tl.addWidget(self.dt_edit)
        self.chk_unknown = QCheckBox(self.tr("Date unknown (slower blind search)"))
        self.chk_unknown.setToolTip(self.tr(
            "Solve without a capture time: the Sun angle and libration are searched for.\n"
            "Takes two or three times as long as a dated solve.\n"
            "A crescent (under a third lit) can't be solved this way: enter its capture date. "
            "Any time on that date will do."))
        tl.addWidget(self.chk_unknown)
        self.lbl_time_src = QLabel()
        self.lbl_time_src.setWordWrap(True)
        soft_text(self.lbl_time_src, "font-size: 11px;")
        tl.addWidget(self.lbl_time_src)
        self.btn_reread = QPushButton(self.tr("Read From Image"))
        self.btn_reread.setToolTip(self.tr("Read the capture time from the image's header or file name again"))
        tl.addWidget(self.btn_reread, 0, Qt.AlignmentFlag.AlignLeft)
        left.addWidget(gb_time)

        self.gb_site = QGroupBox(self.tr("Observing site"))
        self.gb_site.setCheckable(True)
        self.gb_site.setToolTip(self.tr(
            "Your site refines the libration by up to 1 degree.\n"
            "Without it the Earth's centre is used and the fit absorbs the difference."))
        sf = QFormLayout(self.gb_site)
        self.spin_lat = QDoubleSpinBox()
        self.spin_lat.setRange(-90.0, 90.0)
        self.spin_lat.setDecimals(4)
        self.spin_lat.setSuffix(" °")
        self.spin_lat.setToolTip(self.tr("North positive (south latitudes are negative). Taken from "
                                         "What's In My Sky the first time."))
        self.spin_lon = QDoubleSpinBox()
        self.spin_lon.setRange(-180.0, 180.0)
        self.spin_lon.setDecimals(4)
        self.spin_lon.setSuffix(" °")
        self.spin_lon.setToolTip(self.tr("East positive (west longitudes are negative)"))
        sf.addRow(self.tr("Latitude:"), self.spin_lat)
        sf.addRow(self.tr("Longitude (E+):"), self.spin_lon)
        for w in (self.spin_lat, self.spin_lon):
            lbl = sf.labelForField(w)
            if lbl is not None:
                lbl.setToolTip(w.toolTip())
        left.addWidget(self.gb_site)

        self.gb_scale = QGroupBox(self.tr("Image scale (helps small fields)"))
        self.gb_scale.setCheckable(True)
        self.gb_scale.setChecked(False)
        self.gb_scale.setToolTip(self.tr(
            "Arcseconds per pixel. Fields smaller than about 200 km have too few surface features to find\n"
            "by matching alone; with the scale known, every rotation and position on the near side is searched.\n"
            "Read from the image's FITS header when it has one, otherwise taken from your last solve."))
        scl = QVBoxLayout(self.gb_scale)
        self.spin_scale = QDoubleSpinBox()
        self.spin_scale.setRange(0.01, 200.0)
        self.spin_scale.setDecimals(3)
        self.spin_scale.setSingleStep(0.01)
        self.spin_scale.setSuffix(" ″/px")
        self.spin_scale.setValue(0.5)
        self.spin_scale.setToolTip(self.tr("This image's arcseconds per pixel. It is used only when the "
                                           "ordinary search fails, so a wrong value costs time, never a "
                                           "wrong answer."))
        scl.addWidget(self.spin_scale)
        self.lbl_scale_src = QLabel()
        self.lbl_scale_src.setWordWrap(True)
        scl.addWidget(self.lbl_scale_src)
        left.addWidget(self.gb_scale)

        self.gb_maps = QGroupBox(self.tr("Detailed maps (small fields)"))
        self.gb_maps.setToolTip(self.tr(
            "Small, sharp fields are checked against 64 px/° maps (0.47 km per pixel) of their own area.\n"
            "Each area is downloaded the first time a solve needs it and kept. Download them all to solve\n"
            "small fields without an internet connection."))
        mpl = QVBoxLayout(self.gb_maps)
        self.lbl_maps = QLabel()
        self.lbl_maps.setWordWrap(True)
        mpl.addWidget(self.lbl_maps)
        self.btn_maps = QPushButton(self.tr("Download for Offline Use"))
        self.btn_maps.setToolTip(self.tr(
            "Download the detailed maps of the whole near side ({0} MB) so small fields solve without "
            "an internet connection. Cancel at any time: what has downloaded is kept.").format(LS.DETAILED_MAPS_MB))
        mpl.addWidget(self.btn_maps, 0, Qt.AlignmentFlag.AlignLeft)

        gb_lab = QGroupBox(self.tr("Labels"))
        ll = QVBoxLayout(gb_lab)
        self.chk_craters = QCheckBox(self.tr("Named craters"))
        self.chk_craters.setChecked(True)
        self.chk_areas = QCheckBox(self.tr("Maria, mountains and valleys"))
        self.chk_areas.setChecked(True)
        self.chk_linear = QCheckBox(self.tr("Rilles, ridges and crater chains"))
        self.chk_linear.setChecked(False)
        self.chk_linear.setToolTip(self.tr("Off by default: their listed size is their length, so they crowd "
                                           "a full-disc view."))
        self.chk_lettered = QCheckBox(self.tr("Lettered craters (Copernicus A, ...)"))
        self.chk_lettered.setChecked(False)
        self.chk_lettered.setToolTip(self.tr("Smaller craters named after a nearby crater plus a letter, "
                                             "7,064 of them. Off by default: they crowd a full disc."))
        self.chk_sites = QCheckBox(self.tr("Spacecraft landing sites"))
        self.chk_sites.setChecked(True)
        self.chk_sites.setToolTip(self.tr(
            "Mark the Apollo, Luna, Chang'e and other landers with a pink target and the mission's name "
            "and year. Hover over one to read its country and kind in the line under the image."))
        self.chk_night = QCheckBox(self.tr("Label the unlit side too"))
        self.chk_night.setChecked(False)
        for w in (self.chk_craters, self.chk_areas, self.chk_linear, self.chk_lettered, self.chk_sites,
                  self.chk_night):
            ll.addWidget(w)
        row = QHBoxLayout()
        lbl_min_px = QLabel(self.tr("Smallest feature:"))
        row.addWidget(lbl_min_px)
        self.spin_min_px = QSpinBox()
        self.spin_min_px.setRange(4, 2000)
        self.spin_min_px.setValue(40)
        self.spin_min_px.setSuffix(" px")
        self.spin_min_px.setToolTip(self.tr("Label only features at least this wide in the image"))
        lbl_min_px.setToolTip(self.spin_min_px.toolTip())
        row.addWidget(self.spin_min_px)
        row.addStretch(1)
        ll.addLayout(row)
        left.addWidget(gb_lab)

        btns = QHBoxLayout()
        self.btn_solve = QPushButton(self.tr("Solve"))
        self.btn_solve.setDefault(True)
        self.btn_solve.setToolTip(self.tr("Find which part of the Moon the image shows, with its scale, rotation "
                                          "and mirroring, then label its features. The solution is stored with "
                                          "the image."))
        self.btn_cancel = QPushButton(self.tr("Cancel"))
        self.btn_cancel.setVisible(False)
        self.btn_reset = make_reset_button(self)
        btns.addWidget(self.btn_solve)
        btns.addWidget(self.btn_cancel)
        btns.addWidget(self.btn_reset)
        left.addLayout(btns)

        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setTextVisible(False)
        self.progress.setVisible(False)
        left.addWidget(self.progress)
        self.lbl_status = QLabel()
        self.lbl_status.setWordWrap(True)
        left.addWidget(self.lbl_status)

        gb_res = QGroupBox(self.tr("Solution"))
        self.res_form = QFormLayout(gb_res)
        self._res = {}
        res_tips = {
            "fit": self.tr("Number of surface matches and their RMS residual in pixels. Under about 1 px is typical."),
            "mirror": self.tr("Yes when the image is a mirror image of the sky, for example from a star diagonal."),
            "libration": self.tr("The point on the Moon directly facing you (the sub-Earth point)."),
            "time": self.tr("The capture time used. When the lighting did not match the time entered, this is "
                            "the time the lighting shows, to about an hour."),
        }
        for key, label in (("fit", self.tr("Fit:")), ("confidence", self.tr("Confidence:")),
                           ("scale", self.tr("Scale:")), ("north", self.tr("Lunar north:")),
                           ("mirror", self.tr("Mirrored:")), ("libration", self.tr("Libration:")),
                           ("sun", self.tr("Sun:")), ("phase", self.tr("Phase:")),
                           ("centre", self.tr("Frame centre:")), ("time", self.tr("Solved for:"))):
            v = QLabel("—")
            v.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            v.setWordWrap(True)
            self._res[key] = v
            self.res_form.addRow(label, v)
            if key in res_tips:
                v.setToolTip(res_tips[key])
                lbl = self.res_form.labelForField(v)
                if lbl is not None:
                    lbl.setToolTip(res_tips[key])

        self.btn_annotate = QPushButton(self.tr("Create Annotated Image"))
        self.btn_annotate.setToolTip(self.tr("Open a copy of the image with the labels and rulers drawn in, as a new view"))
        self.btn_annotate.setEnabled(False)

        # outlines and the maria tint: overlays like the elevation colours,
        # beside them (the label column has no height to spare at 1080p)
        self.chk_rims = QCheckBox(self.tr("Crater circles"))
        self.chk_rims.setChecked(True)
        self.chk_rims.setToolTip(self.tr(
            "Draw the rim of each labelled crater as a yellow circle, foreshortened toward the limb.\n"
            "Off: the names stay, without the circles. Create Annotated Image follows this too."))
        self.chk_maria_lines = QCheckBox(self.tr("Maria borders"))
        self.chk_maria_lines.setChecked(True)
        self.chk_maria_lines.setToolTip(self.tr(
            "Outline the maria in blue, from the same LROC map as the tint, with or without the tint.\n"
            "Only the sunlit part is outlined unless 'Label the unlit side too' is checked."))
        self.chk_maria = QCheckBox(self.tr("Tint the maria blue"))
        self.chk_maria.setChecked(True)
        self.chk_maria.setToolTip(self.tr(
            "Tint the maria light blue, from the LROC map of the lunar maria (Nelson et al., 2014).\n"
            "Gaps in the tint are highland islands and crater ejecta inside a mare.\n"
            "Only the sunlit part is tinted unless 'Label the unlit side too' is checked.\n"
            "Create Annotated Image draws it in."))

        # elevation: colours and contour lines from LOLA, read off under the cursor
        self.gb_elev = QGroupBox(self.tr("Elevation"))
        self.gb_elev.setCheckable(True)
        self.gb_elev.setChecked(False)
        self.gb_elev.setToolTip(self.tr(
            "Colour the Moon by height and draw contour lines, from NASA's LOLA terrain: heights in km above the\n"
            "1737.4 km reference sphere. Hover over the image to read the height under the cursor.\n"
            "Create Annotated Image draws the colours and contour lines in, with the colour scale.\n"
            "Close-ups use the detailed terrain of their area, downloaded the first time and kept."))
        el = QVBoxLayout(self.gb_elev)
        srow = QHBoxLayout()
        lbl_strength = QLabel(self.tr("Colour strength:"))
        srow.addWidget(lbl_strength)
        self.sld_elev = QSlider(Qt.Orientation.Horizontal)
        self.sld_elev.setRange(0, 100)
        self.sld_elev.setValue(60)
        self.sld_elev.setToolTip(self.tr("How strongly the height colours cover the image. 0 shows the contour "
                                         "lines alone."))
        lbl_strength.setToolTip(self.sld_elev.toolTip())
        srow.addWidget(self.sld_elev, 1)
        self.lbl_elev_pct = QLabel("60 %")
        self.lbl_elev_pct.setMinimumWidth(self.lbl_elev_pct.fontMetrics().horizontalAdvance("100 %") + 4)
        srow.addWidget(self.lbl_elev_pct)
        el.addLayout(srow)
        crow = QHBoxLayout()
        self.chk_contours = QCheckBox(self.tr("Contour lines every"))
        self.chk_contours.setChecked(True)
        self.chk_contours.setToolTip(self.tr("Lines of equal height. Every fourth or fifth line is bold and "
                                             "labelled with its height in km."))
        crow.addWidget(self.chk_contours)
        self.cmb_interval = QComboBox()
        for iv in _ELEV_INTERVALS:
            self.cmb_interval.addItem(self.tr("Auto") if iv == 0 else _fmt_interval(iv), iv)
        self.cmb_interval.setToolTip(self.tr("Height between contour lines. Auto picks about a dozen lines over "
                                             "the image's range of heights, fewer when steep slopes would crowd "
                                             "them together."))
        crow.addWidget(self.cmb_interval)
        crow.addStretch(1)
        el.addLayout(crow)
        self.lbl_elev = QLabel(" ")
        self.lbl_elev.setWordWrap(True)
        soft_text(self.lbl_elev, "font-size: 11px;")
        el.addWidget(self.lbl_elev)
        self._elev_cache = None             # {sol, grid, lo, hi, auto_iv, lines {interval: ...}}
        self._elev_worker = None
        self._elev_error = ""               # why the last height worker failed, for the profile panel
        left.addStretch(1)

        # grip + help: own bottom row of the left column. No addStretch() in
        # this row: a stretch makes the column claim half of the window.
        from setiastro.saspro.shortcuts import ShortcutGrip
        grip_row = QHBoxLayout()
        grip_row.setContentsMargins(0, 0, 0, 0)
        grip_row.addWidget(ShortcutGrip("lunar_solver", self))
        grip_row.addWidget(make_help_button("lunar_solver", self), 0, Qt.AlignmentFlag.AlignRight)
        left.addLayout(grip_row)

        left_w = QWidget()
        left_w.setLayout(left)
        left_w.setFixedWidth(330)

        centre = QVBoxLayout()
        self.view = _OverlayView(self)
        self.view.setToolTip(self.tr("Wheel: zoom. Drag: pan. Double-click: fit. Shift+drag: measure. "
                                     "Right-click a feature for its details."))
        centre.addWidget(self.view, 1)
        zrow = QHBoxLayout()
        self.btn_fit = QPushButton(self.tr("Fit"))
        self.btn_fit.setToolTip(self.tr("Fit the whole image in the view (double-click the image does the same)"))
        self.btn_one = QPushButton(self.tr("1:1"))
        self.btn_one.setToolTip(self.tr("One image pixel per screen pixel"))
        self.btn_measure = QPushButton(self.tr("Measure"))
        self.btn_measure.setCheckable(True)
        self.btn_measure.setToolTip(self.tr(
            "Drag across the image to measure a distance along the Moon's surface,\n"
            "for example across a crater. Shift+drag measures without this button.\n"
            "Every drag adds a ruler. Drag an end to adjust it or the line to move it;\n"
            "right-click a ruler to delete it."))
        self.btn_profile = QPushButton(self.tr("Profile"))
        self.btn_profile.setCheckable(True)
        self.btn_profile.setToolTip(self.tr(
            "Show the height profile along the ruler under the mouse (or the one you touched last),\n"
            "from NASA's LOLA terrain: its ends are lettered on the image. Create Annotated Image\n"
            "draws a profile for each ruler. Right-click a ruler to copy its profile as CSV."))
        self.lbl_zoom = QLabel("")
        self.lbl_zoom.setMinimumWidth(48)
        for b in (self.btn_fit, self.btn_one, self.btn_measure, self.btn_profile):
            # compact, but as wide as the translated text needs ("Einpassen")
            b.setFixedWidth(max(48, b.fontMetrics().horizontalAdvance(b.text()) + 20))
            zrow.addWidget(b)
        zrow.addWidget(self.lbl_zoom)
        self.lbl_hover = QLabel(" ")
        self.lbl_hover.setStyleSheet("font-family: Consolas, monospace;")
        zrow.addWidget(self.lbl_hover, 1)
        centre.addLayout(zrow)
        # always there, one line: a row that appeared or wrapped would resize the
        # view and slide the image under the cursor in the middle of a drag.
        # With no ruler yet it says, greyed, how to measure.
        self.lbl_ruler = QLabel(" ")
        self.lbl_ruler.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.lbl_ruler.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self._ruler_readouts = []           # one line per ruler, in the view's order
        self._ruler_hint_shown = None       # the style the line has now: hint (soft) or readout
        keep_themed(self.lbl_ruler, self._ruler_sheet)
        centre.addWidget(self.lbl_ruler)

        # results in their own column on the far side of the image: stacked
        # under the controls they made the window too tall for a 1080p screen
        results = QVBoxLayout()
        results.addWidget(gb_res)
        results.addWidget(self.btn_annotate)
        outline_row = QHBoxLayout()
        outline_row.addWidget(self.chk_rims)
        outline_row.addWidget(self.chk_maria_lines)
        outline_row.addStretch(1)
        results.addLayout(outline_row)
        results.addWidget(self.chk_maria)
        results.addWidget(self.gb_elev)
        results.addStretch(1)
        results.addWidget(self.gb_maps)       # reference data: bottom of the right column, out of the way
        results_w = QWidget()
        results_w.setLayout(results)
        results_w.setFixedWidth(300)

        main = QHBoxLayout(self)
        main.addWidget(left_w, 0)
        main.addLayout(centre, 1)
        main.addWidget(results_w, 0)
        self.resize(1480, 760)

        # ---------------- wiring ----------------
        self.btn_solve.clicked.connect(self._start_solve)
        self.btn_cancel.clicked.connect(self._cancel_solve)
        self.btn_maps.clicked.connect(self._start_maps_download)
        self.btn_reread.clicked.connect(self._read_time_from_doc)
        self.btn_annotate.clicked.connect(self._create_annotated)
        self.btn_reset.clicked.connect(self._reset_to_factory)
        self.chk_unknown.toggled.connect(lambda on: self.dt_edit.setEnabled(not on))
        for w in (self.chk_craters, self.chk_areas, self.chk_maria, self.chk_linear, self.chk_lettered,
                  self.chk_sites, self.chk_night, self.chk_rims, self.chk_maria_lines):
            w.toggled.connect(self._on_label_options)
        self.spin_min_px.valueChanged.connect(self._on_label_options)
        self.gb_elev.toggled.connect(self._on_elev_options)
        self.sld_elev.valueChanged.connect(self._on_elev_options)
        self.chk_contours.toggled.connect(self._on_elev_options)
        self.cmb_interval.currentIndexChanged.connect(self._on_elev_options)
        self.gb_site.toggled.connect(self._save_site)
        self.spin_lat.valueChanged.connect(self._save_site)
        self.spin_lon.valueChanged.connect(self._save_site)
        self.view.hovered.connect(self._on_hover)
        self.view.context.connect(self._on_context)
        self.view.zoomed.connect(lambda s: self.lbl_zoom.setText("%d %%" % round(100.0 * s) if s > 0 else ""))
        self.btn_fit.clicked.connect(lambda _=False: self.view.fit())
        self.btn_one.clicked.connect(lambda _=False: self.view.set_scale(1.0))
        self.btn_measure.toggled.connect(self.view.set_measure_mode)
        self.btn_measure.toggled.connect(lambda _on: self._on_rulers())     # the hint names the next step
        self.btn_profile.toggled.connect(self._on_profile_toggled)
        self.view.rulers_changed.connect(self._on_rulers)

        # factory defaults: label options only. The site is the observer's own
        # data and the date belongs to the image, so Reset leaves both alone.
        self._factory = snapshot_controls(self, exclude=(self.gb_site, gb_time, self.gb_scale))
        self._load_settings()
        self._update_maps_status()

        # follow the active view
        if self._main is not None and hasattr(self._main, "currentDocumentChanged"):
            try:
                self._main.currentDocumentChanged.connect(self._on_active_doc_changed)
                self._follow_conn = True
            except Exception:
                self._follow_conn = None
        self._set_doc(self._active_doc())

    # ---------------- documents ----------------
    def _active_doc(self):
        dm = self._dm
        doc = None
        try:
            if dm is not None:
                doc = (dm.get_active_document() if hasattr(dm, "get_active_document")
                       else getattr(dm, "active_document", None))
        except Exception:
            doc = None
        return doc

    def _open_image(self):
        """File > Open; the opened image becomes the active view, which this
        window follows. Picked up here as well in case that signal is not sent."""
        act = getattr(self._main, "act_open", None)
        if act is None:
            return
        act.trigger()
        if self.doc is None:
            doc = self._active_doc()
            if doc is not None and getattr(doc, "image", None) is not None:
                self._set_doc(doc)

    def _on_active_doc_changed(self, doc):
        if self._worker is not None:
            return                      # a solve is pinned to its document
        if doc is None or getattr(doc, "image", None) is None:
            return
        if self._making_copy or getattr(doc, "uid", None) in self._copy_uids:
            return                      # an annotated copy: stay on the image it was made from
        self._set_doc(doc)

    def _shows(self, doc):
        """doc is the document this window shows, with the same image array:
        activating its view again (say, after looking at the annotated copy)
        changes nothing, so the rulers, the zoom and a typed time all stay."""
        if doc is None or self.doc is None or self._shown_img is None:
            return False
        uid = getattr(doc, "uid", None)
        same = doc is self.doc or (uid is not None and uid == getattr(self.doc, "uid", None))
        img = getattr(doc, "image", None)
        return same and img is not None and self._shown_img() is img

    def _doc_title(self, doc):
        for attr in ("display_name",):
            f = getattr(doc, attr, None)
            if callable(f):
                try:
                    return str(f())
                except Exception:
                    pass
        meta = getattr(doc, "metadata", {}) or {}
        return str(meta.get("display_name") or meta.get("file_path") or self.tr("Untitled"))

    def _watch_doc(self, doc):
        """Refresh the preview when the shown image is edited (a flip or crop
        moves its stored placement with it)."""
        if self._doc_conn is not None and self._doc_conn is not doc:
            try:
                self._doc_conn.changed.disconnect(self._on_doc_changed)
            except Exception:
                pass
            self._doc_conn = None
        if doc is not None and self._doc_conn is None and hasattr(doc, "changed"):
            try:
                doc.changed.connect(self._on_doc_changed)
                self._doc_conn = doc
            except Exception:
                self._doc_conn = None

    def _on_doc_changed(self):
        if self._worker is None and self.isVisible():
            self._edit_timer.start()        # an edit can emit several times: refresh once

    def _on_doc_edited(self):
        doc = self.doc
        if doc is None or self._worker is not None or not self.isVisible():
            return
        img = getattr(doc, "image", None)
        if img is None:
            return
        self._show_doc_image(img)
        sol = self._existing_solution(doc)
        if sol is not None:
            self._apply_solution(sol, store=False)
        else:
            self._solution = None
            self._show_result(None)
            self.btn_annotate.setEnabled(False)
            self.view.set_items([])
            self._on_rulers()               # the hint: no features to right-click now
            self._update_elevation()

    def _show_doc_image(self, img):
        h, w = img.shape[:2]
        try:
            self._shown_img = weakref.ref(img)
        except TypeError:
            self._shown_img = None
        self._base_u8 = None
        self._lit_cache = None
        u8 = _display_rgb8(img)
        k = min(1.0, 1600.0 / max(h, w))
        if k < 1.0:
            import cv2
            small = cv2.resize(u8, (max(1, int(w * k)), max(1, int(h * k))), interpolation=cv2.INTER_AREA)
        else:
            small = u8
        full = _qimage_rgb(np.ascontiguousarray(u8)) if k < 1.0 else None
        self.view.set_image(_qimage_rgb(np.ascontiguousarray(small)), w, h, full=full)
        self.view.set_items([])
        self._on_rulers()                   # an image to measure on: the hint

    def _set_doc(self, doc):
        if self._shows(doc):
            return
        self._watch_doc(doc)
        self.doc = doc
        self._solution = None
        self.lbl_hover.setText(" ")
        self.btn_annotate.setEnabled(False)
        self.lbl_status.setText("")
        self._show_result(None)
        img = getattr(doc, "image", None) if doc is not None else None
        self.btn_open_image.setVisible(img is None and getattr(self._main, "act_open", None) is not None)
        if img is None:
            self.lbl_target.setText(self.tr("No image open. Open a lunar image first (File > Open, or drag a "
                                            "file onto SASpro), then click its window so it is the active image."))
            self._shown_img = None
            self.view.set_image(None)
            self._on_rulers()
            self.btn_solve.setEnabled(False)
            self._update_elevation()
            return
        self.btn_solve.setEnabled(True)
        self.lbl_target.setText(self.tr("Image: {0}").format(self._doc_title(doc)))
        self._show_doc_image(img)
        self._read_time_from_doc()
        self._read_scale_from_doc()
        sol = self._existing_solution(doc)
        if sol is not None:
            self._apply_solution(sol, store=False)
            self.lbl_status.setText(self.tr("This image already has a lunar solution. Solve again to replace it."))
        else:
            self._update_elevation()

    def _read_scale_from_doc(self):
        """Image scale hint: the FITS header first (WCS, a pixel-scale card, or
        pixel size and focal length, the plate solver's reading), else the
        last solve's scale."""
        doc = self.doc
        meta = getattr(doc, "metadata", None) or {}
        val = None
        # a reopened FITS keeps its header as fits_header
        hdr = next((meta.get(k) for k in ("original_header", "fits_header", "header") if meta.get(k) is not None), None)
        if hdr is not None:
            try:
                from astropy.io.fits import Header
                from setiastro.saspro.plate_solver import _estimate_scale_arcsec_from_header
                if isinstance(hdr, Header):
                    val = _estimate_scale_arcsec_from_header(hdr)
            except Exception:
                val = None
        if val:
            self.spin_scale.setValue(float(val))
            self.gb_scale.setChecked(True)
            self.lbl_scale_src.setText(self.tr("From the image header."))
            return
        last = self._settings.value("lunar_solver/last_scale", None)
        try:
            last = float(last) if last is not None else None
        except (TypeError, ValueError):
            last = None
        if last and last > 0:
            self.spin_scale.setValue(last)
            self.gb_scale.setChecked(True)
            self.lbl_scale_src.setText(self.tr("From your last solve. Uncheck if this image was taken "
                                               "with a different telescope or camera."))
        else:
            self.gb_scale.setChecked(False)
            self.lbl_scale_src.setText(self.tr("Not in the image. Enter it if you know it."))

    def _existing_solution(self, doc):
        meta = getattr(doc, "metadata", None) or {}
        # None when stale: resized or cropped outside SASpro's geometry tools since
        return LS.solution_from_metadata(meta, doc.image.shape[:2])

    def _read_time_from_doc(self):
        doc = self.doc
        if doc is None:
            return
        meta = getattr(doc, "metadata", None) or {}
        try:
            when, src = LS.capture_time(meta)
        except Exception:
            when, src = None, "No capture time found in the image."
        if when is not None:
            qdt = QDateTime(QDate(when.year, when.month, when.day),
                            QTime(when.hour, when.minute, when.second), _utc_zone())
            self.dt_edit.setDateTime(qdt)
            self.chk_unknown.setChecked(False)
            self.lbl_time_src.setText(LS.capture_time_text(src))    # src itself stays English (FITS HISTORY)
        else:
            self.chk_unknown.setChecked(True)
            self.lbl_time_src.setText(self.tr("No capture time found in the image. Enter it, or leave "
                                              "“Date unknown” checked for a blind search."))

    # ---------------- settings ----------------
    def _load_settings(self):
        s = self._settings
        lat = s.value("lunar_solver/lat", None)
        lon = s.value("lunar_solver/lon", None)
        if lat is None or lon is None:        # first use: the What's In My Sky location
            try:
                lat = float(s.value("latitude", 0.0))
                lon = float(s.value("longitude", 0.0))
            except Exception:
                lat, lon = 0.0, 0.0
            use = not (abs(float(lat)) < 1e-9 and abs(float(lon)) < 1e-9)
        else:
            use = s.value("lunar_solver/use_site", True, type=bool)
        for w in (self.gb_site, self.spin_lat, self.spin_lon):
            w.blockSignals(True)
        self.spin_lat.setValue(float(lat))
        self.spin_lon.setValue(float(lon))
        self.gb_site.setChecked(bool(use))
        for w in (self.gb_site, self.spin_lat, self.spin_lon):
            w.blockSignals(False)
        self.chk_craters.setChecked(s.value("lunar_solver/labels_craters", True, type=bool))
        self.chk_areas.setChecked(s.value("lunar_solver/labels_areas", True, type=bool))
        self.chk_maria.setChecked(s.value("lunar_solver/labels_maria", True, type=bool))
        self.chk_maria_lines.setChecked(s.value("lunar_solver/maria_borders", True, type=bool))
        self.chk_rims.setChecked(s.value("lunar_solver/crater_circles", True, type=bool))
        self.chk_lettered.setChecked(s.value("lunar_solver/labels_lettered", False, type=bool))
        self.chk_linear.setChecked(s.value("lunar_solver/labels_linear", False, type=bool))
        self.chk_night.setChecked(s.value("lunar_solver/labels_night", False, type=bool))
        self.chk_sites.setChecked(s.value("lunar_solver/labels_sites", True, type=bool))
        self.spin_min_px.setValue(int(s.value("lunar_solver/min_px", 40)))
        elev_w = (self.gb_elev, self.sld_elev, self.chk_contours, self.cmb_interval, self.btn_profile)
        for w in elev_w:
            w.blockSignals(True)
        self.btn_profile.setChecked(s.value("lunar_solver/ruler_profile", False, type=bool))
        self.gb_elev.setChecked(s.value("lunar_solver/elev_on", False, type=bool))
        self.sld_elev.setValue(int(s.value("lunar_solver/elev_strength", 60)))
        self.chk_contours.setChecked(s.value("lunar_solver/elev_contours", True, type=bool))
        try:
            i = self.cmb_interval.findData(float(s.value("lunar_solver/elev_interval", 0.0)))
        except (TypeError, ValueError):
            i = -1
        self.cmb_interval.setCurrentIndex(max(0, i))
        for w in elev_w:
            w.blockSignals(False)
        self.lbl_elev_pct.setText("%d %%" % self.sld_elev.value())
        self.cmb_interval.setEnabled(self.chk_contours.isChecked())

    def _save_site(self, *_):
        s = self._settings
        s.setValue("lunar_solver/use_site", bool(self.gb_site.isChecked()))
        s.setValue("lunar_solver/lat", float(self.spin_lat.value()))
        s.setValue("lunar_solver/lon", float(self.spin_lon.value()))

    def _on_label_options(self, *_):
        s = self._settings
        s.setValue("lunar_solver/labels_craters", bool(self.chk_craters.isChecked()))
        s.setValue("lunar_solver/labels_areas", bool(self.chk_areas.isChecked()))
        s.setValue("lunar_solver/labels_maria", bool(self.chk_maria.isChecked()))
        s.setValue("lunar_solver/maria_borders", bool(self.chk_maria_lines.isChecked()))
        s.setValue("lunar_solver/crater_circles", bool(self.chk_rims.isChecked()))
        s.setValue("lunar_solver/labels_lettered", bool(self.chk_lettered.isChecked()))
        s.setValue("lunar_solver/labels_linear", bool(self.chk_linear.isChecked()))
        s.setValue("lunar_solver/labels_night", bool(self.chk_night.isChecked()))
        s.setValue("lunar_solver/labels_sites", bool(self.chk_sites.isChecked()))
        s.setValue("lunar_solver/min_px", int(self.spin_min_px.value()))
        self._refresh_items()

    def _reset_to_factory(self):
        restore_controls(self._factory)

    # ---------------- solving ----------------
    def _start_solve(self):
        if self._worker is not None or self.doc is None or getattr(self.doc, "image", None) is None:
            return
        when = None
        if not self.chk_unknown.isChecked():
            qdt = self.dt_edit.dateTime().toUTC()
            d, t = qdt.date(), qdt.time()
            when = _dt.datetime(d.year(), d.month(), d.day(), t.hour(), t.minute(), t.second())
        site = (float(self.spin_lat.value()), float(self.spin_lon.value()), 0.0) if self.gb_site.isChecked() else None
        self._solve_doc = self.doc
        self._solve_img = self.doc.image    # an edit during the solve replaces this array
        scale = float(self.spin_scale.value()) if self.gb_scale.isChecked() else None
        w = _SolveWorker(self.doc.image, when, site, scale)
        # bound methods (not lambdas): queued onto the GUI thread; sender()
        # tells an older run's late signals apart
        w.progressed.connect(self._on_progress)
        w.done.connect(self._on_done)
        w.finished.connect(self._on_thread_finished)
        self._worker = w
        self.btn_solve.setVisible(False)
        self.btn_cancel.setVisible(True)
        self.btn_annotate.setEnabled(False)
        self.btn_maps.setEnabled(False)
        self.progress.setValue(0)
        self.progress.setVisible(True)
        self.lbl_status.setText(self.tr("Starting…"))
        w.start()

    def _update_maps_status(self):
        """How much of the near side's detailed maps is on this computer."""
        try:
            have, total = LS.detailed_maps_status()
            ready = LS.detailed_maps_ready()
        except Exception:
            have, total, ready = 0, LS.DETAILED_MAPS_MB, False
        if ready:
            self.lbl_maps.setText(self.tr("All {0} MB are on this computer: small fields solve offline.").format(total))
        elif have <= 0:
            self.lbl_maps.setText(self.tr("None on this computer yet ({0} MB in all). Each area is downloaded "
                                          "when a solve first needs it.").format(total))
        else:
            self.lbl_maps.setText(self.tr("{0} of {1} MB on this computer. Each missing area is downloaded "
                                          "when a solve first needs it.").format(have, total))
        self.btn_maps.setVisible(not ready)
        self.btn_maps.setEnabled(self._worker is None)

    def _start_maps_download(self):
        if self._worker is not None:
            return
        w = _MapsWorker()
        w.progressed.connect(self._on_progress)
        w.done.connect(self._on_maps_done)
        w.finished.connect(self._on_thread_finished)
        self._worker = w
        self.btn_solve.setVisible(False)
        self.btn_cancel.setVisible(True)
        self.btn_maps.setEnabled(False)
        self.progress.setValue(0)
        self.progress.setVisible(True)
        self.lbl_status.setText(self.tr("Starting the download…"))
        w.start()

    def _on_maps_done(self, _none, err):
        if self.sender() is not self._worker:
            return
        self.progress.setVisible(False)
        self.btn_cancel.setVisible(False)
        self.btn_solve.setVisible(True)
        if self._pending_close:
            return
        try:
            ready = LS.detailed_maps_ready()
        except Exception:
            ready = False
        if err:
            self.lbl_status.setText(err)
        elif ready:
            self.lbl_status.setText(self.tr("The detailed maps are on this computer."))
        else:
            self.lbl_status.setText(self.tr("Download stopped. What was downloaded is kept: press the button "
                                            "again to continue."))

    def _cancel_solve(self):
        if self._worker is not None:
            self._worker.cancel()
            self.lbl_status.setText(self.tr("Cancelling…"))

    def _on_progress(self, frac, msg):
        if self.sender() is not self._worker:
            return
        self.progress.setValue(int(max(0.0, min(1.0, frac)) * 1000))
        self.lbl_status.setText(msg)

    def _on_done(self, sol, err):
        if self.sender() is not self._worker:
            return                       # a late signal from an older run
        self.progress.setVisible(False)
        self.btn_cancel.setVisible(False)
        self.btn_solve.setVisible(True)
        if self._pending_close:
            return
        if sol is None:
            self.lbl_status.setText(err or self.tr("Cancelled."))
            return
        doc = getattr(self, "_solve_doc", None)
        solved_img, self._solve_img = getattr(self, "_solve_img", None), None
        if doc is not None and not _same_pixels(getattr(doc, "image", None), solved_img):
            # the image was edited while solving: this placement fits the old pixels
            self.lbl_status.setText(self.tr("The image changed while it was being solved, so the solution was not "
                                            "stored. Solve again."))
            if doc is self.doc:
                self._on_doc_edited()
            return
        self._apply_solution(sol, store=True, doc=doc)
        try:                                 # the next image from the same setup gets it as a hint
            if sol.arcsec_per_px:
                scale = float(sol.arcsec_per_px)
            else:                            # no date: the mean distance, good to a few percent
                scale = math.degrees(math.asin(LS.R_MOON / 384400.0)) * 3600.0 / float(sol.radius_px)
            self._settings.setValue("lunar_solver/last_scale", scale)
        except Exception:
            pass
        took = next((n for n in sol.notes if n.startswith("solved in")), "")
        msg = self.tr("Solved ({0}). The solution is stored with the image.").format(
            took.replace("solved in ", "") if took else "")
        if getattr(sol, "utc_entered", ""):
            msg += " " + self.tr("The time entered did not match the lighting, so it was solved for about {0} UTC, "
                                 "the time the lighting shows.").format(sol.utc.replace("T", " ")[:16])
        self.lbl_status.setText(msg)

    def _on_thread_finished(self):
        if self.sender() is self._worker:
            self._worker = None
        if self._pending_close:
            self._pending_close = False
            self.close()
            return
        if self._worker is None:
            self._update_maps_status()      # a solve may have fetched an area too

    # ---------------- results ----------------
    def _apply_solution(self, sol, store, doc=None):
        doc = doc if doc is not None else self.doc
        if store and doc is not None:
            self._store_on_doc(doc, sol)
        if doc is not self.doc:
            return
        self._solution = sol
        self._show_result(sol)
        self._refresh_items()
        self.btn_annotate.setEnabled(True)
        self._on_rulers()                       # rulers drawn before the solve now read in km
        self._update_elevation()

    def _store_on_doc(self, doc, sol):
        meta = getattr(doc, "metadata", None)
        if meta is None:
            return
        try:
            # into the header a save writes (a reopened file keeps it as fits_header)
            LS.store_solution_in_metadata(meta, sol)
        except Exception:
            traceback.print_exc()
            meta["lunar_solution"] = sol
        # same refresh Plate Solve does, so the Header Viewer shows the cards
        try:
            meta.pop("__header_snapshot__", None)
            from setiastro.saspro.doc_manager import _snapshot_header_for_metadata
            _snapshot_header_for_metadata(meta)
        except Exception:
            pass
        # tell the document's listeners: the Header Viewer rebuilds only on
        # doc.changed (its set_document is a no-op for the document it already
        # shows), and 3D Projection re-reads the stored placement. This window
        # ignores the echo while its worker is still set.
        if hasattr(doc, "changed"):
            try:
                doc.changed.emit()
            except Exception:
                pass
        if self._main is not None and hasattr(self._main, "_refresh_header_viewer"):
            try:
                self._main._refresh_header_viewer(doc)
            except Exception:
                pass

    def _show_result(self, sol):
        if sol is None:
            for v in self._res.values():
                v.setText("—")
            return
        mode = {"disc": self.tr("full disc"), "closeup": self.tr("close-up"),
                "blind": self.tr("blind search")}.get(sol.mode, sol.mode)
        self._res["fit"].setText(self.tr("{0} matches, {1:.2f} px RMS ({2})").format(sol.n_matches, sol.rms_px, mode))
        conf = getattr(sol, "confidence", None)
        if conf is None:
            self._res["confidence"].setText("—")
        else:
            txt = self.tr("{0:.0f} % of the photo explained").format(100.0 * conf)
            run = getattr(sol, "runner_up", None)
            if run is not None:
                txt += self.tr("; runner-up {0:.1f} %").format(100.0 * run)
            self._res["confidence"].setText(txt)
        self._res["confidence"].setToolTip(self.tr(
            "How much of the band-passed photo the Moon's albedo and slope maps explain at this placement, "
            "under the best-fitting Sun. The runner-up is the best other placement the search found."))
        self._res["phase"].setText(self._phase_text(sol))
        fc = sol.frame_centre() if hasattr(sol, "frame_centre") else None
        if fc is None:
            self._res["centre"].setText(self.tr("off the Moon"))
        else:
            self._res["centre"].setText(self.tr("{0:.2f}° {1}, {2:.2f}° {3}").format(
                abs(fc[0]), "N" if fc[0] >= 0 else "S", abs(fc[1]), "E" if fc[1] >= 0 else "W"))
        if sol.arcsec_per_px:
            self._res["scale"].setText(self.tr("{0:.3f}″/px, {1:.3f} km/px at disc centre").format(
                sol.arcsec_per_px, sol.km_per_px))
        else:
            self._res["scale"].setText(self.tr("{0:.3f} km/px at disc centre").format(sol.km_per_px))
        self._res["north"].setText(self.tr("{0:.1f}° clockwise from up").format(sol.north_up_deg))
        self._res["mirror"].setText(self.tr("Yes (mirror image of the sky)") if sol.mirrored else self.tr("No"))
        la, lo = sol.sub_earth
        self._res["libration"].setText(self.tr("{0:+.2f}° latitude, {1:+.2f}° longitude").format(la, lo))
        sla, slo = sol.sub_solar
        if getattr(sol, "sun_approximate", False):
            self._res["sun"].setText(self.tr("colongitude ≈ {0:.0f}° (approximate: too little shading in "
                                             "view to pin it down)").format(sol.colongitude))
        else:
            self._res["sun"].setText(self.tr("colongitude {0:.1f}°").format(sol.colongitude))
        self._res["sun"].setToolTip(self.tr("Sub-solar point {0:+.2f}° latitude, {1:+.2f}° longitude").format(sla, slo))
        if sol.date_known and getattr(sol, "utc_entered", ""):
            self._res["time"].setText(self.tr("about {0} UTC, read from the lighting ({1} UTC was entered)").format(
                sol.utc.replace("T", " ")[:16], sol.utc_entered.replace("T", " ")[:16]))
        elif sol.date_known:
            self._res["time"].setText(sol.utc.replace("T", " ")[:19] + " UTC")
        else:
            self._res["time"].setText(self.tr("no date (Sun angle and libration found by search)"))

    def _phase_text(self, sol):
        k = sol.illuminated_fraction
        if k < 0.03:
            name = self.tr("New Moon")
        elif k > 0.97:
            name = self.tr("Full Moon")
        elif 0.47 <= k <= 0.53:
            name = self.tr("First quarter") if sol.waxing else self.tr("Last quarter")
        elif sol.waxing:
            name = self.tr("Waxing crescent") if k < 0.5 else self.tr("Waxing gibbous")
        else:
            name = self.tr("Waning crescent") if k < 0.5 else self.tr("Waning gibbous")
        return self.tr("{0}, {1:.0f} % lit, phase angle {2:.1f}°").format(name, 100.0 * k, sol.phase_angle_deg)

    def _feature_items(self, sol, min_px):
        types = []
        if self.chk_craters.isChecked():
            types += list(_CRATER_TYPES)
        if self.chk_areas.isChecked():
            types += list(_AREA_TYPES)
        if self.chk_linear.isChecked():
            types += list(_LINEAR_TYPES)
        if self.chk_lettered.isChecked():
            types += list(_LETTERED_TYPES)
        sites = self._site_items(sol)        # landing sites don't depend on the feature boxes
        if not types:
            return sites
        feats = LS.visible_features(sol, min_px=float(min_px), types=tuple(types), max_count=1500)
        if not feats:
            return sites
        F = LS.load_features()
        index = {n: i for i, n in enumerate(F["name"])}
        if not self.chk_night.isChecked():
            # keep features whose centre sees the Sun (or sits on the terminator); with
            # an undated solve's approximate Sun, those the photo itself shows lit
            ids = np.array([index[f[0]] for f in feats])
            la, lo = np.radians(F["lat"][ids]), np.radians(F["lon"][ids])
            vec = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1)
            lit = self._lit_flags(sol, vec @ np.asarray(sol.S) > -0.01, [(f[2], f[3], f[4]) for f in feats])
            feats = [f for f, ok in zip(feats, lit) if ok]
        craters = [f for f in feats if f[1] not in _AREA_SET]
        items = []
        if craters:
            ids = [index[f[0]] for f in craters]
            polys, vis = LS.feature_outlines(sol, F["lat"][ids], F["lon"][ids], F["diam"][ids])
            for f, poly, v in zip(craters, polys, vis):
                items.append(dict(name=f[0], area=False, anchor=(f[2], f[3]), r=f[4], poly=poly, vis=v))
        H, W = sol.shape
        for f in feats:
            # a region's name sits on its centre: only label regions centred in frame
            if f[1] in _AREA_SET and 0 <= f[2] < W and 0 <= f[3] < H:
                items.append(dict(name=f[0], area=True, anchor=(f[2], f[3]), r=f[4], poly=None, vis=None))
        return items + sites

    def _site_items(self, sol):
        if not self.chk_sites.isChecked():
            return []
        out = []
        for name, country, year, kind, approx, lat, lon, u, v in LS.visible_sites(sol):
            if not self.chk_night.isChecked():
                la, lo = math.radians(lat), math.radians(lon)
                vec = np.array([math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la)])
                if not self._lit_flags(sol, np.array([float(vec @ np.asarray(sol.S)) >= -0.01]), [(u, v, 0.0)])[0]:
                    continue
            out.append(dict(name="%s (%d)" % (name, year), area=False, site=True, anchor=(u, v), r=0.0,
                            poly=None, vis=None))
        return out

    def _image_lit(self, sol):
        """Where the photo itself shows sunlit surface: (integral image of the
        lit mask on a <= 1024 px copy, scale), or (None, 1.0). Cached per solution."""
        img = getattr(self.doc, "image", None) if self.doc is not None else None
        c = self._lit_cache
        if c is not None and c[0] is sol and c[1] is img:
            return c[2], c[3]
        if img is None:
            return None, 1.0
        import cv2
        a = np.asarray(img)
        if a.ndim == 3 and a.shape[2] == 1:
            a = a[..., 0]
        elif a.ndim == 3 and a.shape[2] > 4:
            a = a[..., :3]
        H, W = a.shape[:2]
        f = min(1.0, 1024.0 / max(H, W))
        a = np.nan_to_num(a.astype(np.float32, copy=False))
        if f < 1.0:
            a = cv2.resize(a, (max(1, int(round(W * f))), max(1, int(round(H * f)))), interpolation=cv2.INTER_AREA)
        if a.ndim == 3:
            a = a.mean(axis=2)
        lo, hi = float(np.percentile(a, 1.0)), float(np.percentile(a, 99.5))
        lit = cv2.GaussianBlur(a, (0, 0), 2.0) > lo + 0.08 * max(hi - lo, 1e-12)
        ii = cv2.integral(lit.astype(np.uint8))
        self._lit_cache = (sol, img, ii, f)          # holds sol and img: no id() reuse
        return ii, f

    def _lit_flags(self, sol, by_sun, places):
        """Lit test for labels. With a known Sun: by_sun (bool array, does the
        centre see the Sun). With the approximate Sun angle of an undated solve
        (it can be 10-20 deg off and put the terminator through lit ground):
        the photo decides, at least 10 % lit pixels within each place's
        (u, v, r) core."""
        by_sun = np.asarray(by_sun, bool)
        if not getattr(sol, "sun_approximate", False):
            return by_sun
        ii, f = self._image_lit(sol)
        if ii is None:
            return np.ones(len(places), bool)
        h, w = ii.shape[0] - 1, ii.shape[1] - 1
        out = np.zeros(len(places), bool)
        for i, (u, v, r) in enumerate(places):
            hr = max(0.7 * float(r) * f, 2.0)
            x0, x1 = int(np.clip(math.floor(u * f - hr), 0, w)), int(np.clip(math.ceil(u * f + hr), 0, w))
            y0, y1 = int(np.clip(math.floor(v * f - hr), 0, h)), int(np.clip(math.ceil(v * f + hr), 0, h))
            if x1 <= x0 or y1 <= y0:
                continue
            n = int(ii[y1, x1]) - int(ii[y0, x1]) - int(ii[y1, x0]) + int(ii[y0, x0])
            out[i] = n >= 0.1 * (x1 - x0) * (y1 - y0)
        return out

    def _refresh_items(self):
        sol = self._solution
        if sol is None:
            self.view.set_maria(None)
            self.view.set_items([])
            return
        self.view.set_maria(self._maria_draw(sol), fill=self.chk_maria.isChecked(),
                            border=self.chk_maria_lines.isChecked())
        self.view.set_items(self._feature_items(sol, self.spin_min_px.value()), rims=self.chk_rims.isChecked())

    def _maria_draw(self, sol):
        """The maria overlay for this solution and the label options (None when
        both its tint and its borders are off). Cached: the label options
        refresh often. With an undated solve's approximate Sun the whole
        visible disc is tinted, as that only happens when the photo shows too
        little shading to place the terminator."""
        if not (self.chk_maria.isChecked() or self.chk_maria_lines.isChecked()):
            return None
        lit_only = not self.chk_night.isChecked() and not getattr(sol, "sun_approximate", False)
        c = self._maria_cache
        if c is None or c[0] is not sol:
            c = self._maria_cache = (sol, {})       # holds sol: no id() reuse
        if lit_only not in c[1]:
            try:
                c[1][lit_only] = _MariaDraw(LS.maria_outlines(sol, lit_only=lit_only), sol.shape)
            except Exception:
                traceback.print_exc()       # e.g. a build without the data file: the labels still work
                c[1][lit_only] = None
        return c[1][lit_only]

    def _on_hover(self, x, y):
        sol = self._solution
        if sol is None or x < 0:
            self.lbl_hover.setText(" ")
            return
        lat, lon = sol.pixel_to_latlon(np.array([[x, y]]))
        lat, lon = float(lat[0]), float(lon[0])
        if not math.isfinite(lat):
            self.lbl_hover.setText(self.tr("x {0:.0f}  y {1:.0f}   off the Moon").format(x, y))
            return
        ns = "N" if lat >= 0 else "S"
        ew = "E" if lon >= 0 else "W"
        txt = self.tr("x {0:.0f}  y {1:.0f}   {2:.3f}° {3}  {4:.3f}° {5}").format(
            x, y, abs(lat), ns, abs(lon), ew)
        c = self._elev_ready()
        if c is not None:
            h = float(c["grid"].at(x, y))
            if math.isfinite(h):
                txt += "   " + self.tr("height {0} km").format(("%+.2f" % h).replace("-", LE.MINUS))
        name = self._feature_at(lat, lon)
        if name:
            txt += "   " + name
        self.lbl_hover.setText(txt)

    # ---------------- elevation ----------------
    def _on_elev_options(self, *_):
        s = self._settings
        s.setValue("lunar_solver/elev_on", bool(self.gb_elev.isChecked()))
        s.setValue("lunar_solver/elev_strength", int(self.sld_elev.value()))
        s.setValue("lunar_solver/elev_contours", bool(self.chk_contours.isChecked()))
        s.setValue("lunar_solver/elev_interval", float(self.cmb_interval.currentData() or 0.0))
        self.lbl_elev_pct.setText("%d %%" % self.sld_elev.value())
        self.cmb_interval.setEnabled(self.chk_contours.isChecked())
        self._update_elevation()

    def _elev_ready(self):
        """The heights for the shown solution, or None. They depend only on the
        placement and the image size, so a tonal edit keeps them."""
        c, sol = self._elev_cache, self._solution
        if c is None or sol is None or c["sol"] is not sol:
            return None
        return c

    def _elev_interval(self, c):
        """Contour interval in use (km), 0 when the lines are off."""
        if not self.chk_contours.isChecked():
            return 0.0
        return float(self.cmb_interval.currentData() or 0.0) or c["auto_iv"]

    def _elev_lines(self, c, iv):
        """Contour lines at interval iv, worked out once per interval."""
        if iv <= 0:
            return None
        lines = c["lines"].get(iv)
        if lines is None:
            g = c["grid"]
            QGuiApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            try:
                lines = LE.contour_lines(g, LE.contour_levels(float(np.nanmin(g.h)), float(np.nanmax(g.h)), iv),
                                         km_per_px=c["sol"].km_per_px)
            finally:
                QGuiApplication.restoreOverrideCursor()
            c["lines"][iv] = lines
        return lines

    def _elev_shade(self, grid):
        """The preview's brightness (0..1) on the height grid, for the colours."""
        img = self.view._img
        if img is None:
            return None
        try:
            import cv2
            q = img.convertToFormat(QImage.Format.Format_RGB888)
            w, h = q.width(), q.height()
            ptr = q.constBits()
            ptr.setsize(q.sizeInBytes())
            a = np.frombuffer(ptr, np.uint8).reshape(h, q.bytesPerLine())[:, :3 * w].reshape(h, w, 3)
            lum = (0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]).astype(np.float32) / 255.0
            gh, gw = grid.h.shape
            return cv2.resize(lum, (gw, gh), interpolation=cv2.INTER_AREA)
        except Exception:
            traceback.print_exc()
            return None

    @staticmethod
    def _tint_full(u8, c, strength):
        """The height colours blended into a full-resolution display image, in
        row strips (a large disc would need several GB at once)."""
        g = c["grid"]
        H, W = u8.shape[:2]
        out = np.empty_like(u8)
        rows = max(1, 2_000_000 // max(W, 1))
        for y0 in range(0, H, rows):
            y1 = min(H, y0 + rows)
            hh = g.full_res((H, W), y0, y1)
            ok = np.isfinite(hh)
            out[y0:y1] = LE.tint(u8[y0:y1], LE.colourise(hh, c["lo"], c["hi"]), ok, strength)
        return out

    def _elev_draw(self, c, shade=True):
        iv = self._elev_interval(c)
        return _ElevationDraw(c["grid"], c["lo"], c["hi"], self.sld_elev.value() / 100.0, iv,
                              self._elev_lines(c, iv), self._elev_shade(c["grid"]) if shade else None)

    def _update_elevation(self):
        """Show the overlay for the current solution, working the heights out
        in the background first when needed."""
        sol = self._solution
        img = getattr(self.doc, "image", None) if self.doc is not None else None
        off_text = self.tr("Off. Check to colour the Moon by height.")
        if not (self.gb_elev.isChecked() or self.btn_profile.isChecked()):     # heights not needed
            self.view.set_elevation(None)
            self.lbl_elev.setText(off_text)
            return
        if sol is None or img is None:
            self._stop_elev_worker()
            self.view.set_elevation(None)
            self.lbl_elev.setText(self.tr("Solve the image first: the heights come from its place on the Moon."))
            return
        c = self._elev_ready()
        if c is not None and not self.gb_elev.isChecked():                   # heights for the profile only
            self.view.set_elevation(None)
            self.lbl_elev.setText(off_text)
            return
        if c is not None:
            self.view.set_elevation(self._elev_draw(c))
            g = c["grid"]
            txt = self.tr("LOLA terrain, {0:g} px/° ({1:.2f} km). Colours from {2} to {3} km.").format(
                g.ppd, LE.LOLA16_KM * 16.0 / g.ppd, LE.fmt_km(c["lo"], 0.01), LE.fmt_km(c["hi"], 0.01))
            if g.note:
                txt += " " + g.note
            self.lbl_elev.setText(txt)
            return
        w = self._elev_worker
        if w is not None:
            if w.sol is sol:
                return                      # already working on this one
            self._stop_elev_worker()
        self.view.set_elevation(None)
        self.lbl_elev.setText(self.tr("Working out the heights…"))
        from setiastro.saspro import lunar_relief as LR
        iv = float(self.cmb_interval.currentData() or 0.0) if self.chk_contours.isChecked() else 0.0
        w = _ElevWorker(sol, img.shape[:2], LR.LolaDEM.default_dir(), iv)
        # bound methods: queued onto the GUI thread; sender() tells runs apart
        w.progressed.connect(self._on_elev_progress)
        w.done.connect(self._on_elev_done)
        w.finished.connect(self._on_elev_finished)
        w.finished.connect(lambda w=w: _release_elev_worker(w))
        _LIVE_ELEV.add(w)
        self._elev_worker = w
        w.start()

    def _stop_elev_worker(self):
        """Cancel the running height worker and stop listening to it; it is
        released when it ends (_LIVE_ELEV)."""
        w, self._elev_worker = self._elev_worker, None
        if w is None:
            return
        w.cancel()
        for sig, slot in ((w.progressed, self._on_elev_progress), (w.done, self._on_elev_done),
                          (w.finished, self._on_elev_finished)):
            try:
                sig.disconnect(slot)
            except Exception:
                pass

    def _on_elev_progress(self, msg):
        if self.sender() is self._elev_worker:
            self.lbl_elev.setText(msg)
            if self.btn_profile.isChecked():
                self._on_rulers()           # the profile panel says what it waits for

    def _on_elev_done(self, res, err):
        if self.sender() is not self._elev_worker:
            return
        if res is None:
            self._elev_error = err or ""
            if err:
                self.lbl_elev.setText(err)
            self._on_rulers()
            return
        self._elev_error = ""
        if res["sol"] is self._solution:
            self._elev_cache = res
        else:
            self._stop_elev_worker()        # placed differently meanwhile: start again
        self._update_elevation()
        self._on_rulers()                   # rulers' heights and profile

    def _on_profile_toggled(self, on):
        self._settings.setValue("lunar_solver/ruler_profile", bool(on))
        self._update_elevation()            # the profile needs the heights
        self._on_rulers()

    def _profile_spec(self, ruler, ends=("A", "B")):
        """A _paint_profile spec for one ruler: its profile, or a line saying
        why there is none yet."""
        sol = self._solution
        if sol is None:
            return dict(ends=ends, msg=self.tr("Solve the image to see the height profile."))
        c = self._elev_ready()
        if c is None:
            if self._elev_worker is not None:
                msg = self.tr("Working out the heights…")
            else:
                msg = getattr(self, "_elev_error", "") or self.tr("No heights yet.")
            return dict(ends=ends, msg=msg)
        prof = LE.ruler_profile(c["grid"], sol, ruler)
        if prof is None:
            return None
        return dict(prof=prof, ends=ends, length=self._fmt_km(prof["length_km"]), lo=c["lo"], hi=c["hi"])

    def _on_elev_finished(self):
        if self.sender() is self._elev_worker:
            self._elev_worker = None

    # ---------------- ruler ----------------
    def _fmt_km(self, km):
        if km < 1.0:
            return self.tr("{0} m").format("%.0f" % (km * 1000.0))
        return self.tr("{0} km").format("%.2f" % km if km < 10.0 else "%.1f" % km if km < 100.0 else "%.0f" % km)

    def _ruler_texts(self, rulers):
        """(label on the image, readout line) per ruler. The length is along the
        surface: the great circle between the ground points the two ends see,
        so foreshortening toward the limb is taken out (a flat km/px is right
        only at the disc centre)."""
        sol = self._solution
        n = len(rulers)
        if n == 0:
            return []
        c = None
        if sol is not None:
            ends = np.array([r[:2] for r in rulers] + [r[2:] for r in rulers], np.float64)
            lat, lon = sol.pixel_to_latlon(ends)
            c = self._elev_ready()

        def fh(v):
            return LE.fmt_km(v, 0.01) if math.isfinite(v) else "—"
        out = []
        for i, (x0, y0, x1, y1) in enumerate(rulers):
            px = math.hypot(x1 - x0, y1 - y0)
            if sol is None:
                out.append(("%.0f px" % px, self.tr("Ruler: {0:.0f} px (solve the image to measure in km)").format(px)))
                continue
            la0, lo0, la1, lo1 = float(lat[i]), float(lon[i]), float(lat[n + i]), float(lon[n + i])
            if not all(math.isfinite(v) for v in (la0, lo0, la1, lo1)):
                out.append(("%.0f px" % px, self.tr("Ruler: {0:.0f} px (an end is off the Moon)").format(px)))
                continue
            dist = self._fmt_km(_surface_km(la0, lo0, la1, lo1))
            text = self.tr("Ruler: {0} along the surface, {1:.0f} px, from {2} to {3}").format(
                dist, px, self._fmt_latlon(la0, lo0), self._fmt_latlon(la1, lo1))
            prof = LE.ruler_profile(c["grid"], sol, rulers[i]) if c is not None else None
            if prof is not None and np.isfinite(prof["h"]).any():
                hh = prof["h"]
                text += self.tr("; height {0} km at the start, {1} km at the end, lowest {2} km, "
                                "highest {3} km").format(fh(float(hh[0])), fh(float(hh[-1])),
                                                         fh(float(np.nanmin(hh))), fh(float(np.nanmax(hh))))
            out.append((dist, text))
        return out

    def _on_rulers(self):
        rulers = self.view.rulers()
        texts = self._ruler_texts(rulers)
        self._ruler_readouts = [t for _, t in texts]
        self.view.set_ruler_labels([lab for lab, _ in texts])
        cur = self.view.current_ruler()
        spec = None
        if self.btn_profile.isChecked() and rulers and cur is not None and cur < len(rulers):
            spec = self._profile_spec(rulers[cur])
        self.view.set_profile(spec)
        text = self._ruler_readouts[cur] if cur is not None and cur < len(texts) else ""
        hint = not text
        if hint and self.view.has_image():
            if self.btn_measure.isChecked():
                text = self.tr("Drag across the image to measure a distance; every drag adds a ruler. Drag a "
                               "ruler's end to adjust it, or right-click it to delete it.")
            elif self._solution is not None:
                text = self.tr("Measure distances: press Measure and drag across the image, or Shift+drag at "
                               "any time. Right-click a feature for its details.")
            else:
                text = self.tr("Measure distances: press Measure and drag across the image, or Shift+drag at any time.")
        if hint != self._ruler_hint_shown:   # only on a change: the readout updates on every mouse move
            self._ruler_hint_shown = hint
            restyle(self.lbl_ruler, self._ruler_sheet())
        self.lbl_ruler.setText(text or " ")
        self.lbl_ruler.setToolTip(text)      # in full, if a narrow window cuts the line

    def _ruler_sheet(self):
        # the hint in the theme's soft text colour; colour only, since a
        # different font size would change the line's height and move the view
        return "color: %s;" % theme_colors().soft.name() if self._ruler_hint_shown else ""

    def _add_this_ruler_actions(self, menu):
        """Top of the right-click menu, when it was on a ruler."""
        i = self.view.context_ruler()
        if i is None or i >= len(self._ruler_readouts):
            return
        menu.addAction(self.tr("Copy the measurement"),
                       lambda _=False, t=self._ruler_readouts[i]: QGuiApplication.clipboard().setText(t))
        c = self._elev_ready()
        rulers = self.view.rulers()
        if c is not None and self._solution is not None and i < len(rulers):
            prof = LE.ruler_profile(c["grid"], self._solution, rulers[i])
            if prof is not None and np.isfinite(prof["h"]).any():
                menu.addAction(self.tr("Copy the height profile (CSV)"),
                               lambda _=False, t=LE.profile_csv(prof): QGuiApplication.clipboard().setText(t))
        menu.addAction(self.tr("Delete this ruler"), lambda _=False, k=i: self.view.delete_ruler(k))
        menu.addSeparator()

    def _add_ruler_actions(self, menu):
        """Bottom of the right-click menu, whenever there are rulers."""
        if not self._ruler_readouts:
            return
        menu.addSeparator()
        menu.addAction(self.tr("Copy all measurements"),
                       lambda _=False: QGuiApplication.clipboard().setText("\n".join(self._ruler_readouts)))
        menu.addAction(self.tr("Clear all rulers"), lambda _=False: self.view.clear_rulers())

    _TYPE_NAMES = {
        "AA": "crater", "SF": "satellite crater", "RI": "rille (rima)", "MO": "mountain (mons, montes)",
        "DO": "wrinkle ridge (dorsum)", "ME": "sea (mare)", "LC": "lake (lacus)", "CA": "crater chain (catena)",
        "VA": "valley (vallis)", "SI": "bay (sinus)", "PR": "cape (promontorium)", "RU": "scarp (rupes)",
        "ST": "station (statio)", "PA": "marsh (palus)", "OC": "ocean (oceanus)", "PL": "plain (planitia)",
        "LF": "landing-site name", "AL": "albedo feature",
    }

    def _features_under(self, lat, lon):
        """Named features containing the point, smallest first: (index, distance km)."""
        F = LS.load_features()
        la, lo = np.radians(lat), np.radians(lon)
        fl, fo = np.radians(F["lat"]), np.radians(F["lon"])
        cosd = np.sin(la) * np.sin(fl) + np.cos(la) * np.cos(fl) * np.cos(fo - lo)
        dist_km = np.arccos(np.clip(cosd, -1, 1)) * LS.R_MOON
        inside = dist_km <= np.maximum(F["diam"] / 2.0, 1.0)
        if not self.chk_lettered.isChecked():
            inside &= F["type"] != "SF"
        idx = np.where(inside)[0]
        idx = idx[np.argsort(F["diam"][idx])]
        return [(int(i), float(dist_km[i])) for i in idx[:4]]

    def _site_near(self, lat, lon):
        sol = self._solution
        near_km = max(3.0, 6.0 * sol.km_per_px) if sol is not None else 3.0
        la, lo = math.radians(lat), math.radians(lon)
        best = None
        for row in LS.LANDING_SITES:
            a, b = math.radians(row[4]), math.radians(row[5])
            c = math.sin(la) * math.sin(a) + math.cos(la) * math.cos(a) * math.cos(b - lo)
            d = math.acos(max(-1.0, min(1.0, c))) * LS.R_MOON
            if d <= near_km and (best is None or d < best[0]):
                best = (d, row)
        return best[1] if best else None

    @staticmethod
    def _fmt_latlon(lat, lon, nd=3):
        return "%.*f° %s, %.*f° %s" % (nd, abs(lat), "N" if lat >= 0 else "S", nd, abs(lon), "E" if lon >= 0 else "W")

    def _sun_at(self, lat, lon):
        """Sun elevation (deg) at a surface point under the solution's Sun."""
        sol = self._solution
        la, lo = math.radians(lat), math.radians(lon)
        r = np.array([math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la)])
        S = np.asarray(sol.S, np.float64)
        return math.degrees(math.asin(max(-1.0, min(1.0, float(r @ S) / float(np.linalg.norm(S))))))

    def _on_context(self, x, y, gpos):
        sol = self._solution
        menu = QMenu(self)
        self._add_this_ruler_actions(menu)
        if sol is None:
            a = menu.addAction(self.tr("Solve the image to identify features"))
            a.setEnabled(False)
            self._add_ruler_actions(menu)
            menu.exec(gpos)
            return
        lat, lon = sol.pixel_to_latlon(np.array([[x, y]]))
        lat, lon = float(lat[0]), float(lon[0])
        if not math.isfinite(lat):
            a = menu.addAction(self.tr("Off the Moon"))
            a.setEnabled(False)
            self._add_ruler_actions(menu)
            menu.exec(gpos)
            return
        F = LS.load_features()
        site = self._site_near(lat, lon) if self.chk_sites.isChecked() else None
        feats = self._features_under(lat, lon)
        targets = []
        if site is not None:
            targets.append(("site", site))
        targets += [("feature", i) for i, _ in feats[:3]]
        for kind, t in targets:
            if kind == "site":
                name, slat, slon = t[0], t[4], t[5]
                title = self.tr("{0} landing site").format(name)
                radius_km = 10.0
            else:
                name, slat, slon = F["name"][t], float(F["lat"][t]), float(F["lon"][t])
                title = "%s — %s" % (name, self.tr(self._TYPE_NAMES.get(str(F["type"][t]), str(F["type"][t]))))
                radius_km = max(5.0, float(F["diam"][t]) / 2.0)
            sub = menu.addMenu(title)
            sub.addAction(self.tr("Details…"), lambda _=False, k=kind, v=t, la_=lat, lo_=lon: self._show_details(k, v, la_, lo_))
            uv, vis = sol.latlon_to_pixel(slat, slon, relief=False)
            if bool(vis[0]):
                r_px = radius_km / sol.km_per_px
                sub.addAction(self.tr("Zoom to it"),
                              lambda _=False, u=float(uv[0, 0]), v=float(uv[0, 1]), r=r_px: self.view.zoom_to(u, v, r))
            sub.addAction(self.tr("Copy name"), lambda _=False, n=name: QGuiApplication.clipboard().setText(n))
            sub.addAction(self.tr("Copy its coordinates"),
                          lambda _=False, a=slat, b=slon: QGuiApplication.clipboard().setText("%.4f, %.4f" % (a, b)))
            sub.addAction(self.tr("Look up on Wikipedia"), lambda _=False, n=name, k=kind, v=t: self._lookup(n, k, v))
        if targets:
            menu.addSeparator()
        here = menu.addAction(self.tr("This point: {0}").format(self._fmt_latlon(lat, lon)))
        here.setEnabled(False)
        menu.addAction(self.tr("Copy this point's coordinates"),
                       lambda _=False: QGuiApplication.clipboard().setText("%.4f, %.4f" % (lat, lon)))
        menu.addAction(self.tr("Zoom in here"), lambda _=False: self.view.set_scale(self.view.scale() * 2.0, about=(x, y)))
        menu.addAction(self.tr("Fit the image"), lambda _=False: self.view.fit())
        self._add_ruler_actions(menu)
        menu.exec(gpos)

    def _lookup(self, name, kind, t):
        from urllib.parse import quote
        q = name
        if kind == "feature" and str(LS.load_features()["type"][t]) in ("AA", "SF"):
            q = name + " (lunar crater)"
        elif kind == "site":
            q = name + " Moon landing"
        QDesktopServices.openUrl(QUrl("https://en.wikipedia.org/w/index.php?search=" + quote(q)))

    def _show_details(self, kind, t, lat, lon):
        """A small non-modal window: what the feature is, its size and place, and
        how it is lit in this image."""
        sol = self._solution
        if sol is None:
            return
        rows = []
        if kind == "site":
            name, country, year, mk, slat, slon, approx = t
            title = self.tr("{0} landing site").format(name)
            rows += [(self.tr("Mission"), "%s, %s, %d" % (self.tr(country), self.tr(mk), year)),
                     (self.tr("Position"), self._fmt_latlon(slat, slon, 4)),
                     (self.tr("Accuracy"), self.tr("as announced at the time, not confirmed from orbit") if approx
                      else self.tr("measured from Lunar Reconnaissance Orbiter images (tens of metres)"))]
        else:
            F = LS.load_features()
            name, code = F["name"][t], str(F["type"][t])
            slat, slon, diam = float(F["lat"][t]), float(F["lon"][t]), float(F["diam"][t])
            title = name
            rows += [(self.tr("Kind"), self.tr(self._TYPE_NAMES.get(code, code))),
                     (self.tr("Size"), self.tr("{0:.1f} km across ({1:.0f} px in this image)").format(
                         diam, diam / sol.km_per_px) if diam > 0 else "—"),
                     (self.tr("Centre"), self._fmt_latlon(slat, slon, 3))]
        el = self._sun_at(slat, slon)
        if el > 0.5:
            light = self.tr("lit, Sun {0:.1f}° above the horizon").format(el)
        elif el > -0.5:
            light = self.tr("on the terminator (Sun on the horizon)")
        else:
            light = self.tr("in darkness, Sun {0:.1f}° below the horizon").format(-el)
        if getattr(sol, "sun_approximate", False):
            light += " " + self.tr("(from the approximate Sun angle of an undated solve)")
        rows.append((self.tr("Lighting"), light))
        if _maps_height_km(slat, slon) is not None:
            rows.append((self.tr("Height"), self.tr("{0:+.2f} km against the 1737.4 km sphere (LOLA)").format(
                _maps_height_km(slat, slon))))
        rows.append((self.tr("You clicked"), self._fmt_latlon(lat, lon, 3)))
        html = "<h3>%s</h3><table cellspacing='4'>%s</table>" % (
            _html_escape(title), "".join("<tr><td><b>%s</b></td><td>%s</td></tr>" % (_html_escape(a), _html_escape(b))
                                         for a, b in rows))
        w = QDialog(self)
        w.setWindowTitle(title)
        w.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        lay = QVBoxLayout(w)
        tb = QTextBrowser(w)
        tb.setHtml(html)
        tb.setOpenExternalLinks(True)
        lay.addWidget(tb)
        w.resize(460, 260)
        w.show()

    def _feature_at(self, lat, lon):
        """A landing site within a few km, else the smallest named crater or
        area containing the point."""
        if self.chk_sites.isChecked():
            sol = self._solution
            near_km = max(3.0, 6.0 * sol.km_per_px) if sol is not None else 3.0
            la, lo = math.radians(lat), math.radians(lon)
            best = None
            for name, country, year, kind, slat, slon, approx in LS.LANDING_SITES:
                a, b = math.radians(slat), math.radians(slon)
                c = math.sin(la) * math.sin(a) + math.cos(la) * math.cos(a) * math.cos(b - lo)
                d = math.acos(max(-1.0, min(1.0, c))) * LS.R_MOON
                if d <= near_km and (best is None or d < best[0]):
                    best = (d, name, country, year, kind, approx)
            if best is not None:
                d, name, country, year, kind, approx = best
                txt = self.tr("{0} landing site ({1}, {2}, {3})").format(name, self.tr(country), self.tr(kind), year)
                if approx:
                    txt += self.tr(", position as announced, not confirmed from orbit")
                return txt
        F = LS.load_features()
        la, lo = np.radians(lat), np.radians(lon)
        fl, fo = np.radians(F["lat"]), np.radians(F["lon"])
        cosd = np.sin(la) * np.sin(fl) + np.cos(la) * np.cos(fl) * np.cos(fo - lo)
        dist_km = np.arccos(np.clip(cosd, -1, 1)) * LS.R_MOON
        inside = dist_km <= F["diam"] / 2.0
        if not self.chk_lettered.isChecked():
            inside &= F["type"] != "SF"
        if not inside.any():
            return ""
        i = np.where(inside)[0]
        return F["name"][int(i[np.argmin(F["diam"][i])])]

    # ---------------- annotated copy ----------------
    def _create_annotated(self):
        sol, doc = self._solution, self.doc
        if sol is None or doc is None or getattr(doc, "image", None) is None:
            return
        rulers = self.view.rulers()
        with_prof = self.btn_profile.isChecked() and bool(rulers)
        c = self._elev_ready()
        if (self.gb_elev.isChecked() or with_prof) and c is None:
            self.lbl_status.setText(self.tr("The heights are still being worked out. Wait for them, or turn off "
                                            "Elevation and Profile."))
            return
        u8 = _display_rgb8(doc.image)
        h, w = u8.shape[:2]
        el = None
        if self.gb_elev.isChecked():
            el = self._elev_draw(c, shade=False)
            if el.strength > 0:             # colours at full resolution, shaded by each pixel
                u8 = self._tint_full(u8, c, el.strength)
        font_px = max(12, int(round(max(w, h) / 110.0)))
        k = font_px / 11.0
        if el is not None and el.has_lines():
            u8 = el.burn_lines(np.ascontiguousarray(u8), k)
        md = self._maria_draw(sol)
        if md is not None:
            u8 = md.burn(u8, k, fill=self.chk_maria.isChecked(), border=self.chk_maria_lines.isChecked())
        qimg = _qimage_rgb(u8).convertToFormat(QImage.Format.Format_RGB888)
        bounds = QRectF(0, 0, w, h)
        p = QPainter(qimg)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        taken = []
        _paint_items(p, self._feature_items(sol, self.spin_min_px.value()), 1.0, 0.0, 0.0,
                     font_px=font_px, bounds=bounds, taken=taken, rims=self.chk_rims.isChecked())
        if el is not None:
            el.paint_labels(p, 1.0, 0.0, 0.0, k=k, bounds=bounds, taken=taken)
        # the rulers are part of the annotation: drawn on top, all alike, sized
        # with the labels (the preview draws 11 px names and 13 px lengths).
        # With Profile on, the first few are lettered A-B, C-D ... and each
        # gets its height profile, stacked bottom right.
        n_prof = min(len(rulers), _MAX_EXPORT_PROFILES) if with_prof else 0
        letters = [(chr(65 + 2 * i), chr(66 + 2 * i)) for i in range(n_prof)]
        for i, (ruler, (label, _)) in enumerate(zip(rulers, self._ruler_texts(rulers))):
            _paint_ruler(p, 1.0, 0.0, 0.0, ruler, label, True, k=k, bounds=bounds,
                         ends=letters[i] if i < n_prof else None)
        leg = el.paint_legend(p, bounds, k=k) if el is not None else None
        for i in range(n_prof):
            spec = self._profile_spec(rulers[i], ends=letters[i])
            if spec is not None:
                _paint_profile(p, _profile_rect(bounds, leg, k=k, index=i), spec, k=k)
        p.end()
        if with_prof and len(rulers) > n_prof:
            self.lbl_status.setText(self.tr("Only the first {0} rulers got a height profile.").format(n_prof))
        ptr = qimg.constBits()
        ptr.setsize(qimg.sizeInBytes())
        arr = np.frombuffer(ptr, np.uint8).reshape(h, qimg.bytesPerLine())[:, :3 * w].reshape(h, w, 3)
        out = arr.astype(np.float32) / np.float32(255.0)
        title = self.tr("{0} (lunar labels)").format(self._doc_title(doc))
        # The copy is the image pixel for pixel, so the placement holds for it:
        # it carries the source's header (capture time, site, camera, history;
        # a save rebuilds the structural cards) and the solution (the live
        # object, plus LUN* cards in the header a save writes) for this window,
        # 3D Projection and a reopen.
        meta = {"is_mono": False}
        src_meta = getattr(doc, "metadata", None) or {}
        for key in ("original_header", "fits_header", "header"):
            hd = src_meta.get(key)
            if hd is None:
                continue
            try:
                meta[key] = copy.deepcopy(hd) if isinstance(hd, dict) else hd.copy()
            except Exception:
                traceback.print_exc()
        try:
            LS.store_solution_in_metadata(meta, sol)
        except Exception:
            traceback.print_exc()
            meta["lunar_solution"] = sol
        dm = self._dm
        new = None
        # the new view becomes the active one: this window stays on the image
        # it was made from, with its rulers (the flag covers an activation
        # inside the call, the uid one that comes later)
        self._making_copy = True
        try:
            if hasattr(dm, "open_array"):
                new = dm.open_array(out, metadata=meta, title=title)
            elif hasattr(dm, "create_document"):
                new = dm.create_document(image=out, metadata=meta, name=title)
        except Exception as ex:
            self.lbl_status.setText(self.tr("Could not open the annotated image: {0}").format(ex))
        finally:
            self._making_copy = False
        uid = getattr(new, "uid", None)
        if uid is not None:
            self._copy_uids.add(uid)

    # ---------------- lifetime ----------------
    def reject(self):
        # Esc goes through close() so a running solve is never torn down mid-run
        self.close()

    def closeEvent(self, ev):
        if self._worker is not None:
            self._pending_close = True
            self._worker.cancel()
            self.hide()
            ev.ignore()
            return
        try:
            if self._follow_conn and self._main is not None and hasattr(self._main, "currentDocumentChanged"):
                self._main.currentDocumentChanged.disconnect(self._on_active_doc_changed)
        except Exception:
            pass
        self._follow_conn = None
        self._edit_timer.stop()
        self._stop_elev_worker()            # cancelled; released when it ends, never reports here
        self._watch_doc(None)
        # not super(): QDialog's goes back through reject(), and with that calling
        # close() the window then refused Esc and close()
        ev.accept()
