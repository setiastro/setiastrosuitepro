# ============================================================
#  Layers Dock  (src/setiastro/saspro/layers_dock.py)
#  Part of Seti Astro Suite Pro
#  Copyright © 2026 Franklin Marek  |  www.setiastro.com
#  All rights reserved.
# ============================================================
from __future__ import annotations
from setiastro.saspro.widgets.preview_zoom import PreviewZoomBar, zoom_step
from typing import Optional
import dataclasses
import json
import math
import time
import numpy as np

from PyQt6.QtCore import (
    Qt, pyqtSignal, QByteArray, QTimer, QPoint, QPointF, QRect, QRectF, QSize,
    QThread, QObject, QCoreApplication, QT_TRANSLATE_NOOP,
)
from PyQt6.QtWidgets import (
    QDockWidget, QWidget, QVBoxLayout, QHBoxLayout, QLabel, QComboBox,
    QListWidget, QListWidgetItem, QAbstractItemView, QSlider, QCheckBox,
    QPushButton, QFrame, QMessageBox, QDialog, QDoubleSpinBox,
    QSizePolicy, QToolButton, QScrollArea, QSpinBox,
    QGridLayout, QMenu, QStyledItemDelegate, QStyle, QApplication, QAbstractSpinBox,
)
from PyQt6.QtGui import (
    QIcon, QDragEnterEvent, QDropEvent, QPixmap, QCursor, QImage, QPainter,
    QPen, QColor, QFont, QPainterPath, QFontMetrics, QPolygonF,
)

from setiastro.saspro.layers import LayerTransform
from setiastro.saspro.dnd_mime import MIME_VIEWSTATE, MIME_MASK
from setiastro.saspro.layers import (
    composite_stack, ImageLayer, BLEND_MODES, _apply_levels, _ensure_3c, _float01,
    _is_identity_transform, collapse_mono_composite,
)
from setiastro.saspro.help_support import make_help_button
from setiastro.saspro.shortcut_registry import declare_gesture
from setiastro.saspro.widgets.theme_colors import (
    theme_colors, restyle, PALETTE_EVENTS, CARD_RADIUS, CONTROL_RADIUS,
)
from setiastro.saspro.widgets.guide_hint import point_at
from setiastro.saspro.widgets.hold_preview import HoldPreview
from setiastro.saspro.widgets.star_brightness import (
    StarBrightnessSlider, star_brightness_label, star_brightness_tip)

# Cheat sheet: what LayersDock.dropEvent accepts.
declare_gesture(QT_TRANSLATE_NOOP("CheatSheet", "Drag a view's ⧉ tab onto the Layers list"),
                QT_TRANSLATE_NOOP("CheatSheet", "Layers"),
                QT_TRANSLATE_NOOP("CheatSheet", "Add that image as a new layer on top"))
declare_gesture(QT_TRANSLATE_NOOP("CheatSheet", "Shift+drag a view's ⧉ tab onto the Layers list"),
                QT_TRANSLATE_NOOP("CheatSheet", "Layers"),
                QT_TRANSLATE_NOOP("CheatSheet", "Attach that image as a mask to the selected layer"))

# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────

def _arr_to_pixmap(arr: np.ndarray) -> QPixmap:
    """float32 H×W×3 [0,1] → QPixmap."""
    rgb8 = np.clip(arr[:, :, :3] * 255.0, 0, 255).astype(np.uint8)
    h, w = rgb8.shape[:2]
    img = QImage(rgb8.tobytes(), w, h, w * 3, QImage.Format.Format_RGB888)
    return QPixmap.fromImage(img)


# ─────────────────────────────────────────────────────────────
# Background composite worker
# ─────────────────────────────────────────────────────────────

class _CompositeWorker(QObject):
    """
    Runs composite_stack off the GUI thread.
    Emits done(gen, result_array) — caller discards if gen < current_gen.
    """
    done = pyqtSignal(int, object)   # (generation, np.ndarray)

    def __init__(self, gen: int, working_base: np.ndarray,
                 layers: list, parent=None):
        super().__init__(parent)
        self._gen         = gen
        self._working_base = working_base
        self._layers      = layers

    def run(self):
        try:
            if self._layers:
                result = composite_stack(self._working_base, self._layers)
                out = result if result is not None else self._working_base
            else:
                out = _ensure_3c(_float01(self._working_base))
            self.done.emit(self._gen, out)
        except Exception as ex:
            print("[CompositeWorker] error:", ex)
            self.done.emit(self._gen, self._working_base)



# ─────────────────────────────────────────────────────────────
# Layer transform geometry (the on-canvas transform)
# ─────────────────────────────────────────────────────────────
# Before its transform a layer covers the base canvas, W x H pixels. With the
# pivot at the canvas centre P, a layer point p lands at
#     C + R(rot) S(sx, sy) (p - P),   C = P + (tx, ty)
# (layers._affine_matrix_from_transform). Pixel centres are whole numbers, so
# the layer's outer edges are at -0.5 and W - 0.5. y points down, so a
# positive rotation turns the layer clockwise on screen.

_TF_MIN_SCALE = 0.01


def _tf_copy(t) -> LayerTransform:
    t = t or LayerTransform()
    return LayerTransform(tx=float(t.tx), ty=float(t.ty), rot_deg=float(t.rot_deg),
                          sx=float(t.sx), sy=float(t.sy),
                          pivot_x=t.pivot_x, pivot_y=t.pivot_y)


def _tf_centered(t, W: int, H: int) -> LayerTransform:
    """The same placement with the pivot at the canvas centre, which is what
    the transform tools work with."""
    t = _tf_copy(t)
    if t.pivot_x is None and t.pivot_y is None:
        return t
    cx, cy = (W - 1) * 0.5, (H - 1) * 0.5
    dx = (cx if t.pivot_x is None else float(t.pivot_x)) - cx
    dy = (cy if t.pivot_y is None else float(t.pivot_y)) - cy
    th = math.radians(t.rot_deg)
    c, s = math.cos(th), math.sin(th)
    # T + Pp + RS(p - Pp) == T' + Pc + RS(p - Pc)  =>  T' = T + d - RS d
    rx = c * t.sx * dx - s * t.sy * dy
    ry = s * t.sx * dx + c * t.sy * dy
    return LayerTransform(tx=t.tx + dx - rx, ty=t.ty + dy - ry,
                          rot_deg=t.rot_deg, sx=t.sx, sy=t.sy)


def _tf_point(t, W: int, H: int, hx: float, hy: float) -> tuple[float, float]:
    """Where a point of the layer lands, in base pixels. hx: -1 left edge,
    0 centre, +1 right edge; hy the same for top/bottom."""
    th = math.radians(t.rot_deg)
    c, s = math.cos(th), math.sin(th)
    lx, ly = hx * W * 0.5 * t.sx, hy * H * 0.5 * t.sy
    cx, cy = (W - 1) * 0.5 + t.tx, (H - 1) * 0.5 + t.ty
    return cx + c * lx - s * ly, cy + s * lx + c * ly


def _tf_move(t0, dx: float, dy: float) -> LayerTransform:
    t = _tf_copy(t0)
    t.tx += dx
    t.ty += dy
    return t


def _tf_rotate(t0, W: int, H: int, q0, q, *, snap: bool = False) -> LayerTransform:
    """Turn about the layer's centre by the angle the pointer swept from q0 to q."""
    cx, cy = (W - 1) * 0.5 + t0.tx, (H - 1) * 0.5 + t0.ty
    a0 = math.atan2(q0[1] - cy, q0[0] - cx)
    a1 = math.atan2(q[1] - cy, q[0] - cx)
    rot = t0.rot_deg + math.degrees(a1 - a0)
    if snap:
        rot = round(rot / 15.0) * 15.0
    t = _tf_copy(t0)
    t.rot_deg = (rot + 180.0) % 360.0 - 180.0
    return t


def _tf_scale(t0, W: int, H: int, hx: int, hy: int, q, *,
              uniform: bool = True, from_center: bool = False) -> LayerTransform:
    """Scale by taking the handle (hx, hy) to base point q. The opposite
    handle stays put (or the centre, from_center). uniform keeps the
    width:height ratio; it applies to corner handles only."""
    th = math.radians(t0.rot_deg)
    c, s = math.cos(th), math.sin(th)
    ax, ay = (0, 0) if from_center else (-hx, -hy)
    A = _tf_point(t0, W, H, ax, ay)
    dx, dy = q[0] - A[0], q[1] - A[1]
    ux, uy = c * dx + s * dy, -s * dx + c * dy          # in the layer's own axes
    span_x, span_y = (hx - ax) * W * 0.5, (hy - ay) * H * 0.5
    sx, sy = t0.sx, t0.sy
    if uniform and hx and hy:
        ex, ey = span_x * t0.sx, span_y * t0.sy
        f = (ux * ex + uy * ey) / max(1e-12, ex * ex + ey * ey)
        f = max(f, _TF_MIN_SCALE / max(1e-12, min(t0.sx, t0.sy)))
        sx, sy = t0.sx * f, t0.sy * f
    else:
        if hx:
            sx = ux / span_x
        if hy:
            sy = uy / span_y
    sx, sy = max(_TF_MIN_SCALE, sx), max(_TF_MIN_SCALE, sy)
    lax, lay = ax * W * 0.5 * sx, ay * H * 0.5 * sy
    cx = A[0] - (c * lax - s * lay)
    cy = A[1] - (s * lax + c * lay)
    return LayerTransform(tx=cx - (W - 1) * 0.5, ty=cy - (H - 1) * 0.5,
                          rot_deg=t0.rot_deg, sx=sx, sy=sy)


_ROTATE_CURSOR = None


def _rotate_cursor() -> QCursor:
    """A curved double arrow (Qt has no rotate cursor)."""
    global _ROTATE_CURSOR
    if _ROTATE_CURSOR is None:
        pm = QPixmap(48, 48)
        pm.setDevicePixelRatio(2.0)
        pm.fill(Qt.GlobalColor.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        path = QPainterPath()
        box = QRectF(5.0, 5.0, 14.0, 14.0)
        path.arcMoveTo(box, 200.0)
        path.arcTo(box, 200.0, -220.0)
        heads = QPainterPath()
        for ang, sign in ((200.0, 1.0), (-20.0, -1.0)):
            r = math.radians(ang)
            x, y = 12.0 + 7.0 * math.cos(r), 12.0 - 7.0 * math.sin(r)
            # tangent of the arc at that end, pointing outwards
            tx, ty = -math.sin(r) * sign, -math.cos(r) * sign
            nx, ny = -ty, tx
            heads.moveTo(x + 3.2 * (tx + nx), y + 3.2 * (ty + ny))
            heads.lineTo(x, y)
            heads.lineTo(x + 3.2 * (tx - nx), y + 3.2 * (ty - ny))
        for pen in (QPen(QColor(0, 0, 0), 3.6), QPen(QColor(255, 255, 255), 1.6)):
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            p.setPen(pen)
            p.drawPath(path)
            p.drawPath(heads)
        p.end()
        _ROTATE_CURSOR = QCursor(pm, 12, 12)
    return _ROTATE_CURSOR


# ─────────────────────────────────────────────────────────────
# Split-preview canvas  (before/after or after-only)
# ─────────────────────────────────────────────────────────────

_TF_CORNERS = ((-1, -1), (1, -1), (1, 1), (-1, 1))
_TF_EDGES = ((0, -1), (1, 0), (0, 1), (-1, 0))


class _PreviewCanvas(QWidget):
    """Zoom/pan canvas with optional vertical split before/after line, and
    the on-canvas transform of one layer: a box with handles to move, scale
    and rotate it."""

    _HANDLE = 4.5        # half the side of a handle square, px
    _HIT = 8.0           # this close to a handle is on it, px
    _ROT_ZONE = 30.0     # outside the box, this close to a corner rotates, px
    _ROT_STALK = 26.0    # the rotate handle's distance from the top edge, px
    _FIT_MARGIN = 44     # room around the image while transforming, px

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(300, 200)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        self._before: Optional[QPixmap] = None   # raw base image
        self._after:  Optional[QPixmap] = None   # composited result
        self._split_mode = True                  # True = before/after split
        self._split = 0.5

        self._zoom   = 1.0
        self._offset = QPoint(0, 0)
        self._fit_mode = True

        self._panning = False
        self._pan_start_mouse  = QPoint()
        self._pan_start_offset = QPoint()
        self._dragging_split   = False
        self._space_down = False
        self.hold_before = False   # Space held: the whole frame shows Before

        # On-canvas transform: {"W", "H", "get": () -> t, "set": (t, final)}
        self._tf: Optional[dict] = None
        self._tf_drag: Optional[dict] = None

    # ── public API ───────────────────────────────────────────

    def set_images(self, before: QPixmap, after: QPixmap):
        self._before = before
        self._after  = after
        self._fit_mode = True
        self._fit()
        self.update()

    def set_after(self, after: QPixmap):
        self._after = after
        self.update()

    def set_split_mode(self, on: bool):
        self._split_mode = bool(on)
        self.update()

    def reset_view(self):
        self._fit_mode = True
        self._fit()
        self.update()

    def begin_transform(self, W: int, H: int, get_t, set_t):
        """Show the transform box for a layer covering W x H base pixels.
        get_t() returns its transform; set_t(t, final) is called as it changes
        (final=False while a drag is under way)."""
        self._tf = {"W": int(W), "H": int(H), "get": get_t, "set": set_t}
        self._tf_drag = None
        self.reset_view()
        self.setFocus()

    def end_transform(self):
        self._tf = None
        self._tf_drag = None
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        self.reset_view()

    # ── geometry ─────────────────────────────────────────────

    def _fit(self):
        src = self._before or self._after
        if src is None:
            return
        pw, ph = src.width(), src.height()
        ww, wh = self.width(), self.height()
        if pw <= 0 or ph <= 0 or ww <= 0 or wh <= 0:
            return
        # The image; while transforming, also the layer's box (it can be
        # bigger than the image or moved off it), so every handle is in view.
        x0, y0, x1, y1 = 0.0, 0.0, float(pw), float(ph)
        m = 0
        if self._tf is not None:
            m = self._FIT_MARGIN
            t = self._tf["get"]()
            W, H = self._tf["W"], self._tf["H"]
            for hx, hy in _TF_CORNERS:
                x, y = _tf_point(t, W, H, hx, hy)
                x, y = (x + 0.5) * pw / W, (y + 0.5) * ph / H
                x0, x1 = min(x0, x), max(x1, x)
                y0, y1 = min(y0, y), max(y1, y)
        bw, bh = max(1e-6, x1 - x0), max(1e-6, y1 - y0)
        scale = min(max(1, ww - 2 * m) / bw, max(1, wh - 2 * m) / bh)
        self._zoom   = scale
        self._offset = QPoint(
            int((ww - bw * scale) / 2 - x0 * scale),
            int((wh - bh * scale) / 2 - y0 * scale),
        )

    def _img_rect(self) -> QRectF:
        src = self._before or self._after
        if src is None:
            return QRectF()
        return QRectF(
            self._offset.x(), self._offset.y(),
            src.width()  * self._zoom,
            src.height() * self._zoom,
        )

    def _near_split(self, x: int) -> bool:
        if not self._split_mode:
            return False
        r = self._img_rect()
        sx = r.left() + self._split * r.width()
        return abs(x - sx) < 7

    # Base pixel (x, y) <-> widget point, through the drawn image rectangle.
    def _to_widget(self, x: float, y: float) -> QPointF:
        r = self._img_rect()
        W, H = self._tf["W"], self._tf["H"]
        return QPointF(r.left() + (x + 0.5) * r.width() / W,
                       r.top() + (y + 0.5) * r.height() / H)

    def _to_image(self, pt: QPointF) -> tuple[float, float]:
        r = self._img_rect()
        W, H = self._tf["W"], self._tf["H"]
        return ((pt.x() - r.left()) * W / max(1e-9, r.width()) - 0.5,
                (pt.y() - r.top()) * H / max(1e-9, r.height()) - 0.5)

    def _tf_geometry(self):
        """Box corners, edge midpoints, centre and rotate handle, in widget px."""
        t = self._tf["get"]()
        W, H = self._tf["W"], self._tf["H"]
        corners = [self._to_widget(*_tf_point(t, W, H, hx, hy)) for hx, hy in _TF_CORNERS]
        edges = [self._to_widget(*_tf_point(t, W, H, hx, hy)) for hx, hy in _TF_EDGES]
        center = self._to_widget(*_tf_point(t, W, H, 0, 0))
        top = edges[0]
        vx, vy = top.x() - center.x(), top.y() - center.y()
        n = math.hypot(vx, vy)
        if n < 1e-6:
            th = math.radians(t.rot_deg)
            vx, vy, n = math.sin(th), -math.cos(th), 1.0
        rot = QPointF(top.x() + vx / n * self._ROT_STALK, top.y() + vy / n * self._ROT_STALK)
        side = min(math.hypot(corners[1].x() - corners[0].x(), corners[1].y() - corners[0].y()),
                   math.hypot(corners[3].x() - corners[0].x(), corners[3].y() - corners[0].y()))
        return corners, edges, center, rot, side > 48

    def _tf_hit(self, pos: QPointF):
        """("scale", hx, hy, handle) / ("rotate",) / ("move",), or None (pan)."""
        if self._img_rect().width() <= 0:
            return None
        corners, edges, center, rot, show_edges = self._tf_geometry()

        def near(p, d):
            return math.hypot(pos.x() - p.x(), pos.y() - p.y()) <= d

        for (hx, hy), p in zip(_TF_CORNERS, corners):
            if near(p, self._HIT):
                return ("scale", hx, hy, p)
        if show_edges:
            for (hx, hy), p in zip(_TF_EDGES, edges):
                if near(p, self._HIT):
                    return ("scale", hx, hy, p)
        if near(rot, self._HIT + 1):
            return ("rotate",)
        if QPolygonF(corners).containsPoint(pos, Qt.FillRule.OddEvenFill):
            return ("move",)
        if any(near(p, self._ROT_ZONE) for p in corners):
            return ("rotate",)
        return None

    def _tf_cursor(self, hit):
        if hit is None:
            return QCursor(Qt.CursorShape.OpenHandCursor)
        if hit[0] == "move":
            return QCursor(Qt.CursorShape.SizeAllCursor)
        if hit[0] == "rotate":
            return _rotate_cursor()
        center = self._tf_geometry()[2]
        p = hit[3]
        ang = math.degrees(math.atan2(p.y() - center.y(), p.x() - center.x())) % 180.0
        if ang < 22.5 or ang >= 157.5:
            shape = Qt.CursorShape.SizeHorCursor
        elif ang < 67.5:
            shape = Qt.CursorShape.SizeFDiagCursor
        elif ang < 112.5:
            shape = Qt.CursorShape.SizeVerCursor
        else:
            shape = Qt.CursorShape.SizeBDiagCursor
        return QCursor(shape)

    # ── paint ─────────────────────────────────────────────────

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(25, 25, 28))

        src = self._before or self._after
        if src is None:
            p.setPen(QColor(100, 100, 110))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                       self.tr("No image — add a layer or click Preview."))
            p.end()
            return

        r = self._img_rect()

        if self.hold_before and self._before is not None:
            p.drawPixmap(r, self._before, QRectF(0, 0, self._before.width(), self._before.height()))
        elif not self._split_mode or self._before is None or self._after is None:
            # Single-view: show after (or before if after missing)
            pm = self._after if self._after is not None else self._before
            p.drawPixmap(r, pm, QRectF(0, 0, pm.width(), pm.height()))
        else:
            split_x = r.left() + self._split * r.width()
            src_w = self._before.width()
            src_split = int(self._split * src_w)

            # Before (left)
            p.drawPixmap(
                QRectF(r.left(), r.top(), split_x - r.left(), r.height()),
                self._before,
                QRectF(0, 0, src_split, self._before.height()),
            )
            # After (right)
            after_src_w = self._after.width()
            after_split = int(self._split * after_src_w)
            p.drawPixmap(
                QRectF(split_x, r.top(), r.right() - split_x, r.height()),
                self._after,
                QRectF(after_split, 0, after_src_w - after_split, self._after.height()),
            )

            # Split line
            p.setPen(QPen(QColor(255, 220, 60), 2))
            p.drawLine(QPointF(split_x, r.top()), QPointF(split_x, r.bottom()))

            # Labels
            p.setFont(QFont("Segoe UI", 9))
            lbl_w = 54
            if split_x - r.left() > lbl_w + 4:
                p.setPen(QColor(200, 200, 200, 180))
                p.fillRect(QRectF(r.left() + 4, r.top() + 4, lbl_w, 18), QColor(0, 0, 0, 120))
                p.drawText(QRectF(r.left() + 4, r.top() + 4, lbl_w, 18),
                           Qt.AlignmentFlag.AlignCenter, self.tr("Before"))
            if r.right() - split_x > lbl_w + 4:
                p.setPen(QColor(200, 200, 200, 180))
                p.fillRect(QRectF(r.right() - lbl_w - 4, r.top() + 4, lbl_w, 18), QColor(0, 0, 0, 120))
                p.drawText(QRectF(r.right() - lbl_w - 4, r.top() + 4, lbl_w, 18),
                           Qt.AlignmentFlag.AlignCenter, self.tr("After"))
        if self._tf is not None:
            self._paint_transform(p)
        p.end()

    def _paint_transform(self, p: QPainter):
        corners, edges, center, rot, show_edges = self._tf_geometry()
        accent = theme_colors().accent
        shadow = QColor(0, 0, 0, 170)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setBrush(Qt.BrushStyle.NoBrush)
        poly = QPolygonF(corners)
        for pen in (QPen(shadow, 3.2), QPen(accent, 1.4)):
            p.setPen(pen)
            p.drawPolygon(poly)
            p.drawLine(edges[0], rot)
            p.drawLine(QPointF(center.x() - 5, center.y()), QPointF(center.x() + 5, center.y()))
            p.drawLine(QPointF(center.x(), center.y() - 5), QPointF(center.x(), center.y() + 5))
        h = self._HANDLE
        p.setPen(QPen(QColor(0, 0, 0, 210), 1.0))
        p.setBrush(QColor(255, 255, 255))
        for pt in corners + (edges if show_edges else []):
            p.drawRect(QRectF(pt.x() - h, pt.y() - h, 2 * h, 2 * h))
        p.setBrush(accent)
        p.drawEllipse(rot, h + 0.5, h + 0.5)

    # ── mouse ─────────────────────────────────────────────────

    def _start_pan(self, pos: QPointF):
        self._panning = True
        self._pan_start_mouse  = pos.toPoint()
        self._pan_start_offset = QPoint(self._offset)
        self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def mousePressEvent(self, ev):
        pos = ev.position()
        if self._tf is not None:
            self.setFocus()
        if ev.button() == Qt.MouseButton.MiddleButton:
            self._start_pan(pos)
            return
        if ev.button() != Qt.MouseButton.LeftButton:
            return
        if self._tf is not None and not self._space_down:
            hit = self._tf_hit(pos)
            if hit is not None:
                t0 = _tf_copy(self._tf["get"]())
                q0 = self._to_image(pos)
                grab = (0.0, 0.0)
                if hit[0] == "scale":
                    # Where on the handle it was grabbed, so it doesn't jump.
                    hp = _tf_point(t0, self._tf["W"], self._tf["H"], hit[1], hit[2])
                    grab = (q0[0] - hp[0], q0[1] - hp[1])
                self._tf_drag = {"hit": hit, "t0": t0, "q0": q0, "grab": grab}
                return
        if self._near_split(int(pos.x())):
            self._dragging_split = True
        else:
            self._start_pan(pos)

    def _tf_drag_to(self, pos: QPointF, mods):
        d = self._tf_drag
        hit, t0 = d["hit"], d["t0"]
        W, H = self._tf["W"], self._tf["H"]
        q = self._to_image(pos)
        shift = bool(mods & Qt.KeyboardModifier.ShiftModifier)
        alt = bool(mods & Qt.KeyboardModifier.AltModifier)
        if hit[0] == "move":
            dx, dy = q[0] - d["q0"][0], q[1] - d["q0"][1]
            if shift:                                  # straight across or down
                dx, dy = (dx, 0.0) if abs(dx) >= abs(dy) else (0.0, dy)
            t = _tf_move(t0, dx, dy)
        elif hit[0] == "rotate":
            t = _tf_rotate(t0, W, H, d["q0"], q, snap=shift)
        else:
            hx, hy = hit[1], hit[2]
            qq = (q[0] - d["grab"][0], q[1] - d["grab"][1])
            t = _tf_scale(t0, W, H, hx, hy, qq,
                          uniform=bool(hx and hy) and not shift, from_center=alt)
        self._tf["set"](t, False)
        self.update()

    def mouseMoveEvent(self, ev):
        pos = ev.position()
        if self._tf_drag is not None:
            self._tf_drag_to(pos, ev.modifiers())
            return
        if self._dragging_split:
            r = self._img_rect()
            if r.width() > 0:
                self._split = max(0.02, min(0.98,
                    (pos.x() - r.left()) / r.width()))
            self.update()
        elif self._panning:
            delta        = pos.toPoint() - self._pan_start_mouse
            self._offset = self._pan_start_offset + delta
            if delta.manhattanLength() > 3:
                self._fit_mode = False
            self.update()
        elif self._tf is not None:
            self.setCursor(QCursor(Qt.CursorShape.OpenHandCursor) if self._space_down
                           else self._tf_cursor(self._tf_hit(pos)))
        else:
            if self._near_split(int(pos.x())):
                self.setCursor(Qt.CursorShape.SplitHCursor)
            else:
                self.setCursor(Qt.CursorShape.OpenHandCursor)

    def mouseReleaseEvent(self, ev):
        if self._tf_drag is not None:
            self._tf_drag = None
            if self._tf is not None:
                self._tf["set"](_tf_copy(self._tf["get"]()), True)
            return
        self._dragging_split = False
        if self._panning:
            self._panning = False
            self.setCursor(Qt.CursorShape.OpenHandCursor)

    def mouseDoubleClickEvent(self, ev):
        if self._tf is not None and self._tf_hit(ev.position()) is not None:
            return
        if not self._near_split(int(ev.position().x())):
            self.reset_view()

    def wheelEvent(self, ev):
        dy = ev.pixelDelta().y() or ev.angleDelta().y()
        if dy == 0:
            return
        factor = 1.15 if dy > 0 else 1.0 / 1.15
        self._zoom_around(factor, ev.position().toPoint())
        ev.accept()

    def _zoom_around(self, factor, pos):
        old_zoom = self._zoom
        self._zoom = zoom_step(self._zoom, factor, 1e-6, 32.0)
        self._fit_mode = False
        self._offset = QPoint(
            int(pos.x() - (pos.x() - self._offset.x()) * self._zoom / old_zoom),
            int(pos.y() - (pos.y() - self._offset.y()) * self._zoom / old_zoom),
        )
        self.update()

    # ── keys ─────────────────────────────────────────────────

    _NUDGE = {Qt.Key.Key_Left: (-1, 0), Qt.Key.Key_Right: (1, 0),
              Qt.Key.Key_Up: (0, -1), Qt.Key.Key_Down: (0, 1)}

    def keyPressEvent(self, ev):
        k = ev.key()
        if k == Qt.Key.Key_Space:
            if not ev.isAutoRepeat():
                self._space_down = True
                self.setCursor(Qt.CursorShape.OpenHandCursor)
            ev.accept()
            return
        if self._tf is not None and k in self._NUDGE:
            mods = ev.modifiers()
            if mods & Qt.KeyboardModifier.ShiftModifier:
                step = 10.0
            elif mods & Qt.KeyboardModifier.ControlModifier:
                step = 0.1
            else:
                step = 1.0
            ux, uy = self._NUDGE[k]
            self._tf["set"](_tf_move(self._tf["get"](), ux * step, uy * step), False)
            self.update()
            ev.accept()
            return
        super().keyPressEvent(ev)

    def keyReleaseEvent(self, ev):
        k = ev.key()
        if k == Qt.Key.Key_Space and not ev.isAutoRepeat():
            self._space_down = False
            ev.accept()
            return
        if self._tf is not None and k in self._NUDGE and not ev.isAutoRepeat():
            # Nudging done: now the full-resolution composite.
            self._tf["set"](_tf_copy(self._tf["get"]()), True)
            ev.accept()
            return
        super().keyReleaseEvent(ev)

    def focusOutEvent(self, ev):
        self._space_down = False
        super().focusOutEvent(ev)

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        if self._fit_mode:
            self._fit()
            self.update()

    def pan_by(self, delta):
        self._offset += delta
        self._fit_mode = False
        self.update()


    def zoom_by(self, factor):
        self._zoom_around(factor, self.rect().center())



# ─────────────────────────────────────────────────────────────
# Layers Preview Window
# ─────────────────────────────────────────────────────────────

class LayersPreviewWindow(QDialog):
    """
    Floating non-modal preview window for the Layers dock.

    Shows the composited result against the raw base image.
    Never touches the base document — read-only display only.
    Also hosts the on-canvas transform of a layer (begin_transform).
    """

    refreshRequested = pyqtSignal()   # user asked to re-pull source data & recomposite
    transformEnded = pyqtSignal(bool)     # True = applied, False = cancelled
    compareChanged = pyqtSignal(bool)     # Difference view toggled while transforming

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Layers Preview"))
        self.setWindowFlag(Qt.WindowType.Window, True)
        self.setWindowModality(Qt.WindowModality.NonModal)
        self.setModal(False)
        self._last_before_id: int = 0
        try:
            self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, False)
        except Exception:
            pass
        self.resize(900, 640)

        root = QVBoxLayout(self)
        root.setContentsMargins(4, 4, 4, 4)
        root.setSpacing(4)

        # ── toolbar ──────────────────────────────────────────
        bar = QHBoxLayout()

        self.btn_split = QPushButton(self.tr("⧉  Split Before/After"))
        self.btn_split.setCheckable(True)
        self.btn_split.setChecked(True)
        self.btn_split.setToolTip(self.tr(
            "Show the base image left of the line and the layered result right of it; drag the "
            "line to move it. In the preview, the wheel zooms, dragging pans and double-click fits.")
            + " " + self.tr("Hold Space in the preview to see the base image."))
        self.btn_split.toggled.connect(self._on_split_toggled)


        self.btn_refresh = QPushButton(self.tr("⟳  Refresh"))
        self.btn_refresh.setToolTip(
            self.tr("Recompute the composite from the current source views.\n"
            "Use this after editing a view that feeds one of the layers\n"
            "(e.g. running Curves on it) to pull in the latest pixels."))
        self.btn_refresh.clicked.connect(self.refreshRequested.emit)

        self.lbl_info = QLabel(self.tr("Ready."))
        self.lbl_info.setStyleSheet("color: #888; font-size: 10px;")

        bar.addWidget(self.btn_split)
        zoom_position = bar, bar.count()
        bar.addWidget(self.btn_refresh)
        bar.addStretch(1)
        bar.addWidget(self.lbl_info)
        root.addLayout(bar)

        # ── transform bar (only while a layer is being transformed) ──
        self._build_transform_bar()
        root.addWidget(self.tf_bar)

        # ── canvas ───────────────────────────────────────────
        self.canvas = _PreviewCanvas(self)
        root.addWidget(self.canvas, 1)

        self.zoom_bar = PreviewZoomBar.insert(
            self,
            self.canvas,
            position=zoom_position,
            zoom_in=lambda: self.canvas._zoom_around(
                1.25,
                self.canvas.rect().center(),
            ),
            zoom_out=lambda: self.canvas._zoom_around(
                0.8,
                self.canvas.rect().center(),
            ),
            actual=lambda: self._actual_preview_size(),
            fit=self.canvas.reset_view,
            scale=lambda: self.canvas._zoom,
            native_middle=True,
            auto_refit=False,
        )
        # Hold Space to see Before across the whole preview. Not while
        # transforming: there Space+drag pans the canvas.
        self._comparison = HoldPreview(
            self, self.canvas, self._show_before,
            lambda: (self.canvas._before is not None and self.canvas._after is not None
                     and not self.is_transforming()))

        # Enter must not "click" whichever button has focus.
        for b in self.findChildren(QPushButton):
            b.setAutoDefault(False)
            b.setDefault(False)

        self._tf_t: Optional[LayerTransform] = None      # the transform being edited
        self._tf_orig: Optional[LayerTransform] = None   # put back on Cancel
        self._tf_cb = None                               # (t, final) -> None
        self._tf_split_was = True

    def _actual_preview_size(self):
        self.canvas._zoom_around(1.0 / max(self.canvas._zoom, 1e-9),
                                 self.canvas.rect().center())

    # ── transform bar ────────────────────────────────────────

    def _build_transform_bar(self):
        self.tf_bar = QFrame()
        self.tf_bar.setObjectName("LayersTfBar")
        v = QVBoxLayout(self.tf_bar)
        v.setContentsMargins(8, 6, 8, 6)
        v.setSpacing(4)

        r1 = QHBoxLayout()
        r1.setSpacing(6)
        self.lbl_tf_title = QLabel()
        f = QFont(self.lbl_tf_title.font())
        f.setBold(True)
        self.lbl_tf_title.setFont(f)
        r1.addWidget(self.lbl_tf_title)
        r1.addStretch(1)
        self.chk_diff = QCheckBox(self.tr("Difference view"))
        self.chk_diff.setToolTip(
            self.tr("Show this layer in Difference mode while you line it up:\n"
                    "where it matches the image below, it goes black.\n"
                    "Only the preview; the layer keeps its blend mode."))
        self.chk_diff.toggled.connect(self.compareChanged.emit)
        r1.addWidget(self.chk_diff)
        r1.addSpacing(8)
        self.btn_tf_reset = QPushButton(QCoreApplication.translate("_TransformDialog", "Reset"))
        self.btn_tf_reset.setToolTip(self.tr("Put the layer back where it was before any transform"))
        self.btn_tf_cancel = QPushButton(self.tr("Cancel"))
        self.btn_tf_cancel.setToolTip(self.tr("Undo the changes made since Transform was clicked  (Esc)"))
        self.btn_tf_done = QPushButton(self.tr("Done"))
        self.btn_tf_done.setToolTip(self.tr("Keep the transform  (Enter)"))
        for b in (self.btn_tf_reset, self.btn_tf_cancel, self.btn_tf_done):
            r1.addWidget(b)
        v.addLayout(r1)

        r2 = QHBoxLayout()
        r2.setSpacing(6)

        def spin(lo, hi, step, dec, suffix):
            s = QDoubleSpinBox()
            s.setRange(lo, hi)
            s.setSingleStep(step)
            s.setDecimals(dec)
            s.setSuffix(suffix)
            s.setKeyboardTracking(False)
            s.setAccelerated(True)
            return s

        self.sp_tx = spin(-100000.0, 100000.0, 1.0, 2, " px")
        self.sp_ty = spin(-100000.0, 100000.0, 1.0, 2, " px")
        self.sp_rot = spin(-180.0, 180.0, 0.1, 3, "°")
        self.sp_rot.setWrapping(True)
        self.sp_sx = spin(1.0, 10000.0, 0.5, 2, " %")
        self.sp_sy = spin(1.0, 10000.0, 0.5, 2, " %")
        self.btn_link = QToolButton()
        self.btn_link.setCheckable(True)
        self.btn_link.setAutoRaise(True)
        self.btn_link.setToolTip(self.tr("Keep width and height scaled together"))
        self.sp_tx.setToolTip(self.tr(
            "Move the layer sideways, in image pixels (positive = right). Arrow keys on the preview nudge it."))
        self.sp_ty.setToolTip(self.tr(
            "Move the layer up or down, in image pixels (positive = down). Arrow keys on the preview nudge it."))
        self.sp_rot.setToolTip(self.tr("Turn the layer about its center, in degrees."))
        self.sp_sx.setToolTip(self.tr(
            "Layer width as a percent of its original size (100% = unchanged). "
            "With the link button on, the height follows."))
        self.sp_sy.setToolTip(self.tr(
            "Layer height as a percent of its original size (100% = unchanged)."))
        for text, w in ((self.tr("X"), self.sp_tx), (self.tr("Y"), self.sp_ty),
                        (self.tr("Rotate"), self.sp_rot), (self.tr("Scale"), self.sp_sx)):
            lab = QLabel(text)
            lab.setToolTip(w.toolTip())
            r2.addWidget(lab)
            r2.addWidget(w)
            r2.addSpacing(6)
        r2.addWidget(self.btn_link)
        r2.addWidget(self.sp_sy)
        r2.addStretch(1)
        v.addLayout(r2)

        self.lbl_tf_hint = QLabel(
            self.tr("Drag inside the box to move · a corner to scale (Shift: free, Alt: from the centre) · "
                    "the round handle or just outside a corner to rotate (Shift: 15° steps) · "
                    "arrow keys nudge 1 px (Shift: 10, Ctrl: 0.1) · Space+drag or middle button pans · "
                    "Enter keeps, Esc cancels"))
        self.lbl_tf_hint.setWordWrap(True)
        v.addWidget(self.lbl_tf_hint)

        for s in (self.sp_tx, self.sp_ty, self.sp_rot, self.sp_sx, self.sp_sy):
            s.valueChanged.connect(self._on_tf_spin)
        self.btn_tf_reset.clicked.connect(self.reset_transform)
        self.btn_tf_cancel.clicked.connect(lambda: self.end_transform(False))
        self.btn_tf_done.clicked.connect(lambda: self.end_transform(True))
        self.tf_bar.hide()
        self._style_transform_bar()

    def _style_transform_bar(self):
        c = theme_colors()
        restyle(self.tf_bar,
                f"QFrame#LayersTfBar {{ background: {c.raised.name()}; "
                f"border: 1px solid {c.line.name()}; border-radius: {CARD_RADIUS}px; }}")
        restyle(self.lbl_tf_hint, f"color: {c.soft.name()};")
        ic = QIcon()
        ic.addPixmap(_glyph_pixmap("link", c.text), QIcon.Mode.Normal, QIcon.State.On)
        ic.addPixmap(_glyph_pixmap("unlink", c.muted), QIcon.Mode.Normal, QIcon.State.Off)
        self.btn_link.setIcon(ic)

    def changeEvent(self, ev):
        if ev.type() in PALETTE_EVENTS:
            QTimer.singleShot(0, self._style_transform_bar)
        super().changeEvent(ev)

    def is_transforming(self) -> bool:
        return self._tf_t is not None

    def compare_difference(self) -> bool:
        return self._tf_t is not None and self.chk_diff.isChecked()

    def begin_transform(self, t, W: int, H: int, title: str, on_change):
        """Transform a layer on the canvas. on_change(t, final) gets every
        change (final=False while dragging); Cancel sends the original back."""
        if self._tf_t is not None:
            self.end_transform(True)
        self._tf_orig = _tf_copy(t)
        self._tf_t = _tf_centered(t, W, H)
        self._tf_cb = on_change
        self.lbl_tf_title.setText(self.tr("Transform: {0}").format(title))
        self.btn_link.setChecked(abs(self._tf_t.sx - self._tf_t.sy) < 1e-9)
        self._sync_tf_spins()
        self._comparison.release()
        self._tf_split_was = self.btn_split.isChecked()
        self.btn_split.setChecked(False)
        self.btn_split.setEnabled(False)
        self.tf_bar.show()
        self.canvas.begin_transform(W, H, lambda: self._tf_t, self._tf_from_canvas)

    def end_transform(self, accept: bool = True):
        if self._tf_t is None:
            return
        cb, orig = self._tf_cb, self._tf_orig
        self._tf_t = self._tf_orig = self._tf_cb = None
        if not accept and cb is not None:
            cb(_tf_copy(orig), True)
        self.canvas.end_transform()
        self.tf_bar.hide()
        self.btn_split.setEnabled(True)
        self.btn_split.setChecked(self._tf_split_was)
        if self.chk_diff.isChecked():
            self.chk_diff.blockSignals(True)
            self.chk_diff.setChecked(False)
            self.chk_diff.blockSignals(False)
        self.transformEnded.emit(bool(accept))

    def reset_transform(self):
        if self._tf_t is not None:
            self._tf_apply(LayerTransform(), True)

    def _tf_from_canvas(self, t, final: bool):
        self._tf_apply(t, final)

    def _tf_apply(self, t, final: bool):
        self._tf_t = _tf_copy(t)
        self._sync_tf_spins()
        self.canvas.update()
        if self._tf_cb is not None:
            self._tf_cb(_tf_copy(t), bool(final))

    def _sync_tf_spins(self):
        t = self._tf_t
        if t is None:
            return
        for s, v in ((self.sp_tx, t.tx), (self.sp_ty, t.ty), (self.sp_rot, t.rot_deg),
                     (self.sp_sx, t.sx * 100.0), (self.sp_sy, t.sy * 100.0)):
            s.blockSignals(True)
            s.setValue(float(v))
            s.blockSignals(False)

    def _on_tf_spin(self, *_):
        if self._tf_t is None:
            return
        t = _tf_copy(self._tf_t)
        t.tx, t.ty = float(self.sp_tx.value()), float(self.sp_ty.value())
        t.rot_deg = float(self.sp_rot.value())
        sx, sy = self.sp_sx.value() / 100.0, self.sp_sy.value() / 100.0
        if self.btn_link.isChecked():
            if self.sender() is self.sp_sx and t.sx > 0:
                sy = t.sy * sx / t.sx
            elif self.sender() is self.sp_sy and t.sy > 0:
                sx = t.sx * sy / t.sy
        t.sx, t.sy = max(_TF_MIN_SCALE, sx), max(_TF_MIN_SCALE, sy)
        self._tf_apply(t, True)

    def keyPressEvent(self, ev):
        if self._tf_t is not None and ev.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            # In a number field, Enter only applies the number.
            if not isinstance(QApplication.focusWidget(), QAbstractSpinBox):
                self.end_transform(True)
            ev.accept()
            return
        super().keyPressEvent(ev)

    def reject(self):
        # Esc while transforming cancels the transform, not the window.
        if self._tf_t is not None:
            self.end_transform(False)
            return
        super().reject()

    def hideEvent(self, ev):
        if self._tf_t is not None:
            self.end_transform(True)
        super().hideEvent(ev)

    def _show_before(self, before):
        self.canvas.hold_before = bool(before)
        self.canvas.update()

    def _on_split_toggled(self, on: bool):
        self.canvas.set_split_mode(on)
        self.btn_split.setText(self.tr("⧉  Split Before/After") if on else self.tr("□  After Only"))

    def update_composite(self, before_arr: Optional[np.ndarray],
                          after_arr: Optional[np.ndarray]):
        """Called by the dock whenever a new composite is ready."""
        # Converting the full-size base is slow on a big image: only when it
        # changed (or there is none yet), never for each composite update.
        before_id = id(before_arr) if before_arr is not None else 0
        before_px = None
        if before_arr is not None and (before_id != self._last_before_id
                                       or self.canvas._before is None):
            before_px = _arr_to_pixmap(
                _ensure_3c(_float01(np.asarray(before_arr, dtype=np.float32)))
            )

        if after_arr is not None:
            after_px = _arr_to_pixmap(
                _ensure_3c(_float01(np.asarray(after_arr, dtype=np.float32)))
            )
        else:
            after_px = None

        # set_images resets zoom/pan — only call when base actually changes.
        # For parameter tweaks id() of before_arr stays the same → set_after only.
        if before_id != self._last_before_id:
            self._last_before_id = before_id
            self.canvas.set_images(before_px, after_px)
        else:
            if before_px is not None and self.canvas._before is None:
                self.canvas._before = before_px
            if after_px is not None:
                self.canvas.set_after(after_px)

        n_px = after_arr.size if after_arr is not None else 0
        self.lbl_info.setText(self.tr("Composite ready — {0:,} px").format(n_px))

    def closeEvent(self, ev):
        # Hide rather than destroy so the dock can reopen it cheaply.
        # Emit finished manually so the dock untoggles the Preview button.
        ev.ignore()
        self.hide()
        self.finished.emit(0)


# ─────────────────────────────────────────────────────────────
# Glyphs and thumbnails for the layer list
# ─────────────────────────────────────────────────────────────

def _rt(text: str) -> str:
    """Labels the old per-row widget (_LayerRow) had, under its context so
    their existing translations still apply."""
    return QCoreApplication.translate("_LayerRow", text)


# Blend modes in families, as the help page lists them. Anything added to
# BLEND_MODES later lands in the last group.
_BLEND_GROUPS = (
    ("Normal",),
    ("Multiply", "Darken", "Darker Color", "Color Burn", "Linear Burn"),
    ("Screen", "Star Screen", "Lighten", "Lighter Color", "Color Dodge", "Add",
     "Relativistic Addition"),
    ("Overlay", "Soft Light", "Hard Light", "Vivid Light", "Linear Light", "Pin Light"),
    ("Difference", "Difference (Squared)", "Exclusion", "Negation",
     "Subtract", "Divide", "Grain Extract", "Grain Merge"),
    ("Average", "Geometric Mean"),
    ("Luminosity", "Color", "Sigmoid"),
)


def _grouped_blend_modes() -> list[tuple[str, ...]]:
    known = set(BLEND_MODES)
    groups = [tuple(m for m in g if m in known) for g in _BLEND_GROUPS]
    listed = {m for g in groups for m in g}
    extra = tuple(m for m in BLEND_MODES if m not in listed)
    if extra:
        groups[-1] = groups[-1] + extra
    return [g for g in groups if g]


# What each blend mode does and its equation, for the Blend list's tooltips.
# a = the image below the layer, s = the layer (layers.py _apply_mode). The
# help page (docs/layers.html §6) has the same sentences and the equations
# typeset, one row per mode, anchored at _blend_anchor(mode). Change a mode
# there and here together. Descriptions are translated under "LayersDock";
# equations are not translated.
_BLEND_INFO = {
    "Normal": ("The layer covers what is below. Opacity and the mask set how much of it shows.",
               "s"),
    "Multiply": ("Darkens. White in the layer changes nothing; black makes black. For darkening "
                 "layers and applying a star mask.",
                 "a · s"),
    "Darken": ("Keeps the darker of the two, channel by channel.",
               "min(a, s)"),
    "Darker Color": ("Keeps the whole pixel (all three channels) with the lower luminance, so "
                     "colors are never mixed.",
                     "Y(s) ≤ Y(a):  s\nY(s) > Y(a):  a"),
    "Color Burn": ("Darkens and adds contrast: the darker the layer, the harder it burns the image "
                   "below. Deepens shadows; clips to black quickly.",
                   "clip(1 − (1 − a) / max(s, ε))"),
    "Linear Burn": ("Darkens more than Multiply: adds the two and subtracts 1. White in the layer "
                    "changes nothing; anything below 0 clips to black.",
                    "clip(a + s − 1)"),
    "Screen": ("Brightens. Black in the layer changes nothing; white makes white. Never clips. The "
               "usual way to put a stars-only layer back on a starless image.",
               "1 − (1 − a)(1 − s)"),
    "Star Screen": ("Screen for putting stars back, with Star brightness in place of opacity: it works like the midtones slider reversed, so right brightens the stars and left dims them. Black in the layer changes nothing and white stays white, so the background is not lifted and clipped cores stay white.",
                    "1 − (1 − a)(1 − M(s))\nM = midtones transfer at m = 1 − b,  b = Star brightness"),
    "Lighten": ("Keeps the brighter of the two, channel by channel.",
                "max(a, s)"),
    "Lighter Color": ("Keeps the whole pixel (all three channels) with the higher luminance, so "
                      "colors are never mixed.",
                      "Y(s) ≥ Y(a):  s\nY(s) < Y(a):  a"),
    "Color Dodge": ("Brightens strongly: the brighter the layer, the more it lifts the image below. "
                    "Clips to white quickly; for boosting highlights.",
                    "clip(a / max(1 − s, ε))"),
    "Add": ("Adds the two. Anything over 1 clips to white; Relativistic Addition avoids that.",
            "clip(a + s)"),
    "Relativistic Addition": ("Adds the two without clipping: the sum approaches 1 but never goes "
                              "past it. For adding Hα or other signal on top without blowing out "
                              "the cores.",
                              "(a + s) / (1 + a·s)"),
    "Overlay": ("Adds contrast, steered by the image below: its dark half is multiplied and its "
                "bright half screened. A mid-gray layer changes nothing.",
                "a ≤ 0.5:  2·a·s\na > 0.5:  1 − 2(1 − a)(1 − s)"),
    "Soft Light": ("A gentler Overlay: layer values above 0.5 brighten, below 0.5 darken, and 0.5 "
                   "changes nothing. For texture and contrast layers.",
                   "(1 − 2s)·a² + 2s·a"),
    "Hard Light": ("Overlay steered by the layer instead of the image below: the layer's dark half "
                   "multiplies, its bright half screens. A mid-gray layer changes nothing.",
                   "s ≤ 0.5:  2·a·s\ns > 0.5:  1 − 2(1 − a)(1 − s)"),
    "Vivid Light": ("Color Burn for the layer's dark half, Color Dodge for its bright half: a "
                    "strong contrast boost. A mid-gray layer changes nothing; clips quickly at "
                    "both ends.",
                    "s ≤ 0.5:  clip(1 − (1 − a) / max(2s, ε))\n"
                    "s > 0.5:  clip(a / max(2(1 − s), ε))"),
    "Linear Light": ("Adds twice the layer's distance from mid-gray: layer values above 0.5 "
                     "brighten, below 0.5 darken, and 0.5 changes nothing. Strong; clips at both "
                     "ends.",
                     "clip(a + 2s − 1)"),
    "Pin Light": ("Dark parts of the layer replace brighter pixels below, bright parts replace "
                  "darker ones, and mid-gray changes nothing. For selective shadow or highlight "
                  "replacement.",
                  "s ≤ 0.5:  min(a, 2s)\ns > 0.5:  max(a, 2s − 1)"),
    "Difference": ("How far apart the two are; where they match it is black. For checking "
                   "alignment and revealing gradients.",
                   "|a − s|"),
    "Difference (Squared)": ("Like Difference, but small differences sink toward black and large "
                             "ones stand out.",
                             "(a − s)²"),
    "Exclusion": ("A softer, lower-contrast Difference. A black layer changes nothing; a white "
                  "layer inverts the image below.",
                  "a + s − 2·a·s"),
    "Negation": ("White where the two add up to 1, darker the further their sum is from 1. A black "
                 "layer changes nothing.",
                 "1 − |1 − a − s|"),
    "Subtract": ("Subtracts the layer from the image below; anything below 0 clips to black. For "
                 "removing an additive gradient or pedestal.",
                 "clip(a − s)"),
    "Divide": ("Divides by the layer; anything over 1 clips to white. For flat-fielding and "
               "correcting uneven illumination.",
               "clip(a / max(s, ε))"),
    "Grain Extract": ("The difference, centered on mid-gray: shows what the layer takes away. For "
                      "pulling a gradient out as a map to inspect.",
                      "clip(a − s + 0.5)"),
    "Grain Merge": ("Adds the layer around mid-gray, which undoes Grain Extract. For putting an "
                    "extracted layer back.",
                    "clip(a + s − 0.5)"),
    "Average": ("The mean of the two. At 100 % opacity it is the same as Normal at 50 %.",
                "(a + s) / 2"),
    "Geometric Mean": ("The square root of the product: between Multiply and Average, and black "
                       "wherever either is black.",
                       "√(a·s)"),
    "Luminosity": ("Keeps the color below and takes this layer's luminance: every channel of a, "
                   "lifted by p, is scaled by the same factor, so the pixel's luminance becomes "
                   "the layer's. For LRGB: put a sharper L on a color image.",
                   "clip((a + p)·(Y(s) + p) / (Y(a) + p) − p),   p = 0.05"),
    "Color": ("Keeps the luminance below and takes this layer's color: the layer is scaled to the "
              "luminance of the image below. For coloring a mono image.",
              "clip(s · Y(a) / max(Y(s), ε))"),
    "Sigmoid": ("Blends by the brightness below: dark parts keep the image below, bright parts take "
                "the layer, with a smooth S-shaped switch at Center (c); Strength (k) sets how "
                "sharp the switch is. For putting short-exposure star cores over bloated ones.",
                "(1 − w)·a + w·s\nw = 1 / (1 + exp(−k·(Y(a) − c)))"),
}

_BLEND_LEGEND = ("a = the image below this layer, s = this layer, each channel from 0 to 1. "
                 "Y = luminance, ε = 0.000001, clip keeps the result between 0 and 1.")


def _dt(text: str) -> str:
    """A LayersDock string looked up outside the class (same context as its self.tr)."""
    return QCoreApplication.translate("LayersDock", text)


def _blend_anchor(mode: str) -> str:
    """The help page anchor of a blend mode's row: 'Difference (Squared)' ->
    'blend-difference-squared'."""
    import re
    return "blend-" + re.sub(r"[^a-z0-9]+", "-", str(mode).lower()).strip("-")


def _blend_tooltip(mode: str) -> str:
    """Rich-text tooltip for a blend mode: what it does, its equation, the legend."""
    import html
    desc, eq = _BLEND_INFO.get(mode, ("", ""))
    parts = [f"<b>{html.escape(mode)}</b>"]
    if desc:
        parts.append(html.escape(_dt(desc)))
    if eq:
        # _dt: an equation with words in it (Star Screen) has a translation;
        # pure maths has none and comes back unchanged.
        lines = "<br>".join(html.escape(ln).replace("  ", "&nbsp;&nbsp;") for ln in _dt(eq).split("\n"))
        parts.append(f"<span style='font-size:large;'>{lines}</span>")
    parts.append(f"<small>{html.escape(_dt(_BLEND_LEGEND))}</small>")
    return "<qt>" + "<br><br>".join(parts) + "</qt>"


_GLYPH_PX = 16          # logical size of every glyph
_GLYPH_DPR = 2.0        # drawn at 2x so they stay sharp on HiDPI screens


def _glyph_pixmap(kind: str, color: QColor) -> QPixmap:
    """Small line glyphs for the layer list and its buttons, drawn in the
    theme's text colour (theme icons don't exist on every platform)."""
    s = float(_GLYPH_PX)
    pm = QPixmap(int(s * _GLYPH_DPR), int(s * _GLYPH_DPR))
    pm.setDevicePixelRatio(_GLYPH_DPR)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    pen = QPen(color, 1.4)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.BrushStyle.NoBrush)

    def eye_outline():
        path = QPainterPath()
        path.moveTo(1.5, s / 2)
        path.quadTo(s / 2, s * 0.08, s - 1.5, s / 2)
        path.quadTo(s / 2, s * 0.92, 1.5, s / 2)
        p.drawPath(path)

    def lozenge(cy, filled=False):
        path = QPainterPath()
        path.moveTo(s / 2, cy - 3.2)
        path.lineTo(s - 2.0, cy)
        path.lineTo(s / 2, cy + 3.2)
        path.lineTo(2.0, cy)
        path.closeSubpath()
        if filled:
            p.fillPath(path, QColor(color.red(), color.green(), color.blue(), 70))
        p.drawPath(path)

    if kind == "eye":
        eye_outline()
        p.setBrush(color)
        p.drawEllipse(QPointF(s / 2, s / 2), 2.4, 2.4)
    elif kind == "eye_off":
        path = QPainterPath()                      # a closed lid with lashes
        path.moveTo(1.5, s * 0.45)
        path.quadTo(s / 2, s * 0.85, s - 1.5, s * 0.45)
        p.drawPath(path)
        for x0, x1 in ((4.0, 3.0), (s / 2, s / 2), (s - 4.0, s - 3.0)):
            p.drawLine(QPointF(x0, s * 0.68), QPointF(x1, s * 0.86))
    elif kind == "lock":
        p.drawRoundedRect(QRectF(3.5, 7.0, s - 7.0, s - 9.0), 1.5, 1.5)
        path = QPainterPath()
        path.moveTo(5.5, 7.0)
        path.lineTo(5.5, 5.0)
        path.arcTo(QRectF(5.5, 2.0, s - 11.0, 6.0), 180.0, -180.0)
        path.lineTo(s - 5.5, 7.0)
        p.drawPath(path)
    elif kind == "plus":
        p.drawLine(QPointF(s / 2, 3.0), QPointF(s / 2, s - 3.0))
        p.drawLine(QPointF(3.0, s / 2), QPointF(s - 3.0, s / 2))
    elif kind == "dup":
        p.drawRoundedRect(QRectF(2.5, 2.5, 8.0, 8.0), 1.5, 1.5)
        p.setBrush(QColor(color.red(), color.green(), color.blue(), 70))
        p.drawRoundedRect(QRectF(5.5, 5.5, 8.0, 8.0), 1.5, 1.5)
    elif kind in ("up", "down"):
        sign = -1.0 if kind == "up" else 1.0
        tip = s / 2 + sign * 5.0
        p.drawLine(QPointF(s / 2, s / 2 - sign * 5.0), QPointF(s / 2, tip))
        p.drawLine(QPointF(s / 2 - 4.0, tip - sign * 4.0), QPointF(s / 2, tip))
        p.drawLine(QPointF(s / 2 + 4.0, tip - sign * 4.0), QPointF(s / 2, tip))
    elif kind == "merge":
        lozenge(4.5)
        lozenge(8.0)
        lozenge(12.0, filled=True)
    elif kind == "trash":
        p.drawLine(QPointF(2.5, 4.0), QPointF(s - 2.5, 4.0))
        p.drawLine(QPointF(6.0, 4.0), QPointF(6.5, 2.0))
        p.drawLine(QPointF(6.5, 2.0), QPointF(s - 6.5, 2.0))
        p.drawLine(QPointF(s - 6.5, 2.0), QPointF(s - 6.0, 4.0))
        path = QPainterPath()
        path.moveTo(4.0, 4.0)
        path.lineTo(5.0, s - 1.5)
        path.lineTo(s - 5.0, s - 1.5)
        path.lineTo(s - 4.0, 4.0)
        p.drawPath(path)
        p.drawLine(QPointF(s / 2 - 1.5, 6.5), QPointF(s / 2 - 1.5, s - 4.0))
        p.drawLine(QPointF(s / 2 + 1.5, 6.5), QPointF(s / 2 + 1.5, s - 4.0))
    elif kind in ("link", "unlink"):
        gap = 0.0 if kind == "link" else 1.8
        p.drawRoundedRect(QRectF(1.5 - gap, 5.5, 8.0, 5.0), 2.5, 2.5)
        p.drawRoundedRect(QRectF(6.5 + gap, 5.5, 8.0, 5.0), 2.5, 2.5)
    elif kind == "clear":
        lozenge(5.0)
        lozenge(9.5)
        p.drawLine(QPointF(s - 5.5, s - 5.5), QPointF(s - 1.5, s - 1.5))
        p.drawLine(QPointF(s - 1.5, s - 5.5), QPointF(s - 5.5, s - 1.5))
    p.end()
    return pm


def _thumb_qimage(arr, box_w: int, box_h: int, *, stretch=None,
                  luma: bool = False) -> Optional[QImage]:
    """A small thumbnail of an image array that fits box_w x box_h (aspect
    kept). stretch=True autostretches, False shows the data as it is, None
    autostretches only clearly linear data (no view to ask)."""
    if arr is None:
        return None
    a = np.asarray(arr)
    if a.ndim == 3 and a.shape[2] == 1:
        a = a[..., 0]
    if a.ndim == 3:
        a = a[..., :3]
    if a.ndim not in (2, 3) or min(a.shape[:2]) < 2:
        return None
    H, W = int(a.shape[0]), int(a.shape[1])
    scale = min(box_w / W, box_h / H)
    tw, th = max(1, int(round(W * scale))), max(1, int(round(H * scale)))
    # Strided first, leaving a few times the pixels for the area resize below.
    step = max(1, min(H // (2 * th), W // (2 * tw)))
    kind = a.dtype
    s = np.array(a[::step, ::step], dtype=np.float32)
    np.nan_to_num(s, copy=False, nan=0.0, posinf=1.0, neginf=0.0)
    if np.issubdtype(kind, np.integer):
        s /= float(np.iinfo(kind).max)
    elif s.size and float(s.max()) > 1.0:
        s /= float(s.max())
    np.clip(s, 0.0, 1.0, out=s)
    if luma and s.ndim == 3:
        s = (0.2126 * s[..., 0] + 0.7152 * s[..., 1] + 0.0722 * s[..., 2]).astype(np.float32)
    try:
        import cv2
        s = cv2.resize(s, (tw, th), interpolation=cv2.INTER_AREA)
    except Exception:
        tw, th = s.shape[1], s.shape[0]
    if stretch is None:
        # A stretched image of a dark sky can have a median near 0.05, so
        # only call it linear well below that.
        stretch = bool(s.size) and float(np.median(s)) < 0.02
    if stretch and s.size:
        try:
            from setiastro.saspro.autostretch import autostretch
            s = np.asarray(autostretch(np.ascontiguousarray(s), 0.25), dtype=np.float32)
            if s.size and float(s.max()) > 1.0:
                s = s / 255.0
        except Exception:
            pass
    u = np.ascontiguousarray((np.clip(s, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8))
    th, tw = u.shape[0], u.shape[1]
    if u.ndim == 2:
        return QImage(u.data, tw, th, tw, QImage.Format.Format_Grayscale8).copy()
    return QImage(u.data, tw, th, 3 * tw, QImage.Format.Format_RGB888).copy()


# ─────────────────────────────────────────────────────────────
# The layer list: one painted row per layer, the base image last
# ─────────────────────────────────────────────────────────────

_ROLE_KIND = Qt.ItemDataRole.UserRole + 1    # "layer" or "base"
_ROLE_INDEX = Qt.ItemDataRole.UserRole + 2   # index into LayersDock._row_layers
_ROLE_INFO = Qt.ItemDataRole.UserRole + 3    # dict the delegate paints from

_ROW_H = 46
_THUMB_W, _THUMB_H = 46, 34
_MASK_W = 30


def _eye_rect(r: QRect) -> QRect:
    return QRect(r.left() + 7, r.center().y() - _GLYPH_PX // 2, _GLYPH_PX, _GLYPH_PX)


def _thumb_rect(r: QRect) -> QRect:
    return QRect(r.left() + 30, r.center().y() - _THUMB_H // 2, _THUMB_W, _THUMB_H)


def _mask_rect(r: QRect) -> QRect:
    return QRect(r.left() + 30 + _THUMB_W + 4, r.center().y() - _THUMB_H // 2, _MASK_W, _THUMB_H)


class _LayerDelegate(QStyledItemDelegate):
    """Paints a layer row: eye (or the base's lock), thumbnail, mask
    thumbnail when there is a mask, name, and a one-line summary."""

    def __init__(self, glyph, parent=None):
        super().__init__(parent)
        self._glyph = glyph          # callable(kind) -> QPixmap

    def sizeHint(self, option, index):
        return QSize(160, _ROW_H)

    @staticmethod
    def _draw_thumb(p: QPainter, box: QRect, pm: Optional[QPixmap], c, dim: bool):
        if pm is None or pm.isNull():
            p.setPen(QPen(c.line, 1))
            p.setBrush(c.raised)
            p.drawRoundedRect(QRectF(box).adjusted(0.5, 0.5, -0.5, -0.5), 2, 2)
            return
        sz = pm.deviceIndependentSize()
        if sz.width() <= 0 or sz.height() <= 0:
            return
        k = min(box.width() / sz.width(), box.height() / sz.height())
        w, h = sz.width() * k, sz.height() * k
        tgt = QRectF(box.center().x() + 0.5 - w / 2, box.center().y() + 0.5 - h / 2, w, h)
        if dim:
            p.setOpacity(0.35)
        p.drawPixmap(tgt, pm, QRectF(pm.rect()))
        p.setOpacity(1.0)
        p.setPen(QPen(c.line, 1))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(tgt.adjusted(-0.5, -0.5, 0.5, 0.5))

    def paint(self, p: QPainter, option, index):
        info = index.data(_ROLE_INFO) or {}
        c = theme_colors()
        r = option.rect
        p.save()
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        hovered = bool(option.state & QStyle.StateFlag.State_MouseOver)
        bg = c.selected if selected else (c.hover if hovered else None)
        if bg is not None:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(bg)
            p.drawRoundedRect(QRectF(r).adjusted(2, 1, -2, -1), CONTROL_RADIUS, CONTROL_RADIUS)

        kind = info.get("kind")
        visible = bool(info.get("visible", True))
        if kind == "base":
            # The base sits under the stack: a rule above it.
            p.setPen(QPen(c.line, 1))
            p.drawLine(QPointF(r.left() + 6, r.top() + 0.5), QPointF(r.right() - 6, r.top() + 0.5))
        glyph = "lock" if kind == "base" else ("eye" if visible else "eye_off")
        p.drawPixmap(_eye_rect(r), self._glyph(glyph))

        tb = _thumb_rect(r)
        self._draw_thumb(p, tb, info.get("thumb"), c, dim=not visible)
        x = tb.right() + 9
        mpm = info.get("mask_thumb")
        if mpm is not None:
            mb = _mask_rect(r)
            self._draw_thumb(p, mb, mpm, c, dim=not visible)
            x = mb.right() + 9

        text_r = QRect(x, r.top() + 5, max(10, r.right() - x - 6), r.height() - 10)
        half = text_r.height() // 2
        f = QFont(option.font)
        p.setFont(f)
        fm = QFontMetrics(f)
        p.setPen(c.text if visible else c.muted)
        p.drawText(QRect(text_r.left(), text_r.top(), text_r.width(), half),
                   Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                   fm.elidedText(str(info.get("name", "")), Qt.TextElideMode.ElideRight, text_r.width()))
        small = QFont(option.font)
        if small.pointSizeF() > 0:
            small.setPointSizeF(max(6.5, small.pointSizeF() - 1.0))
        elif small.pixelSize() > 0:
            small.setPixelSize(max(9, small.pixelSize() - 1))
        p.setFont(small)
        fm2 = QFontMetrics(small)
        p.setPen(c.soft if visible else c.muted)
        p.drawText(QRect(text_r.left(), text_r.top() + half, text_r.width(), text_r.height() - half),
                   Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                   fm2.elidedText(str(info.get("summary", "")), Qt.TextElideMode.ElideRight, text_r.width()))
        p.restore()


class _LayerList(QListWidget):
    """The stack, top layer first. Rows reorder by dragging; a view's tab
    dropped on it adds a layer where it lands (Shift+drag: a mask for the
    layer under the cursor); clicking the eye shows or hides a layer."""

    eyeClicked = pyqtSignal(int)              # row
    externalDrop = pyqtSignal(str, object, int)   # mime format, payload bytes, row
    deletePressed = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        self.setDefaultDropAction(Qt.DropAction.MoveAction)
        self.setDragDropOverwriteMode(False)
        self.setDropIndicatorShown(True)
        self.setMouseTracking(True)
        self.viewport().setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self.setUniformItemSizes(True)
        self.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self._hint = ""
        self._drop_line = -1     # insertion row for a dropped view
        self._drop_row = -1      # row a dropped mask would go to

    def set_hint(self, text: str):
        if text != self._hint:
            self._hint = text
            self.viewport().update()

    # ── eye clicks ──
    def _eye_hit(self, pos: QPoint) -> int:
        it = self.itemAt(pos)
        if it is None or it.data(_ROLE_KIND) != "layer":
            return -1
        if _eye_rect(self.visualItemRect(it)).adjusted(-5, -8, 5, 8).contains(pos):
            return self.row(it)
        return -1

    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton:
            row = self._eye_hit(e.position().toPoint())
            if row >= 0:
                self.eyeClicked.emit(row)
                e.accept()
                return
        super().mousePressEvent(e)

    def mouseDoubleClickEvent(self, e):
        # The second click of a quick double click on the eye is a click too.
        if e.button() == Qt.MouseButton.LeftButton:
            row = self._eye_hit(e.position().toPoint())
            if row >= 0:
                self.eyeClicked.emit(row)
                e.accept()
                return
        super().mouseDoubleClickEvent(e)

    def keyPressEvent(self, e):
        if e.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            self.deletePressed.emit()
            e.accept()
            return
        super().keyPressEvent(e)

    # ── drops from views ──
    @staticmethod
    def _ext_format(md) -> Optional[str]:
        if md.hasFormat(MIME_MASK):
            return MIME_MASK
        if md.hasFormat(MIME_VIEWSTATE):
            return MIME_VIEWSTATE
        return None

    def _layer_rows(self) -> int:
        return sum(1 for i in range(self.count()) if self.item(i).data(_ROLE_KIND) == "layer")

    def _insert_row_at(self, pos: QPoint) -> int:
        it = self.itemAt(pos)
        if it is None:
            return 0                                  # empty space: on top
        if it.data(_ROLE_KIND) != "layer":
            return self._layer_rows()                 # on the base: just above it
        r = self.row(it)
        return r if pos.y() < self.visualItemRect(it).center().y() else r + 1

    def _mask_row_at(self, pos: QPoint) -> int:
        it = self.itemAt(pos)
        return self.row(it) if (it is not None and it.data(_ROLE_KIND) == "layer") else -1

    def _track_external(self, fmt: str, pos: QPoint):
        if fmt == MIME_MASK:
            self._drop_row, self._drop_line = self._mask_row_at(pos), -1
        else:
            self._drop_row, self._drop_line = -1, self._insert_row_at(pos)
        self.viewport().update()

    def _clear_drop(self):
        if self._drop_row != -1 or self._drop_line != -1:
            self._drop_row = self._drop_line = -1
            self.viewport().update()

    def dragEnterEvent(self, e):
        fmt = self._ext_format(e.mimeData())
        if fmt:
            e.setDropAction(Qt.DropAction.CopyAction)
            e.accept()
            self._track_external(fmt, e.position().toPoint())
            return
        super().dragEnterEvent(e)

    def dragMoveEvent(self, e):
        fmt = self._ext_format(e.mimeData())
        if fmt:
            e.setDropAction(Qt.DropAction.CopyAction)
            e.accept()
            self._track_external(fmt, e.position().toPoint())
            return
        super().dragMoveEvent(e)

    def dragLeaveEvent(self, e):
        self._clear_drop()
        super().dragLeaveEvent(e)

    def dropEvent(self, e):
        fmt = self._ext_format(e.mimeData())
        if fmt:
            pos = e.position().toPoint()
            row = self._mask_row_at(pos) if fmt == MIME_MASK else self._insert_row_at(pos)
            payload = bytes(e.mimeData().data(fmt))
            self._clear_drop()
            e.setDropAction(Qt.DropAction.CopyAction)
            e.accept()
            # After the drag source's exec() has returned.
            QTimer.singleShot(0, lambda: self.externalDrop.emit(fmt, payload, row))
            return
        super().dropEvent(e)
        self._clear_drop()

    # ── empty-stack hint and drop markers ──
    def paintEvent(self, e):
        super().paintEvent(e)
        if not (self._hint or self._drop_line >= 0 or self._drop_row >= 0):
            return
        c = theme_colors()
        p = QPainter(self.viewport())
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        vw = self.viewport().width()
        if self._hint:
            top = 14
            if self.count():
                top = self.visualItemRect(self.item(self.count() - 1)).bottom() + 16
            box = QRect(14, top, max(10, vw - 28), max(0, self.viewport().height() - top - 8))
            if box.height() > 24:
                p.setPen(c.soft)
                p.drawText(box, Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop
                           | Qt.TextFlag.TextWordWrap, self._hint)
        if self._drop_line >= 0:
            n = self._layer_rows()
            if self._drop_line < self.count() and self._drop_line <= n:
                y = self.visualItemRect(self.item(self._drop_line)).top() + 1
            elif self.count():
                y = self.visualItemRect(self.item(self.count() - 1)).bottom()
            else:
                y = 2
            p.setPen(QPen(c.accent, 2))
            p.drawLine(QPointF(6, y), QPointF(vw - 6, y))
        if 0 <= self._drop_row < self.count():
            rr = QRectF(self.visualItemRect(self.item(self._drop_row))).adjusted(2, 1, -2, -1)
            p.setPen(QPen(c.accent, 2))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRoundedRect(rr, CONTROL_RADIUS, CONTROL_RADIUS)
        p.end()


class _ElidedLabel(QLabel):
    """A label that shortens its text with … instead of widening the dock."""

    def __init__(self, text: str = "", parent=None):
        super().__init__(parent)
        self._full = ""
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.setMinimumWidth(10)
        self.set_full_text(text)

    def set_full_text(self, text: str):
        self._full = str(text or "")
        self.setToolTip(self._full)
        self._elide()

    def _elide(self):
        super().setText(self.fontMetrics().elidedText(
            self._full, Qt.TextElideMode.ElideRight, max(10, self.width())))

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._elide()


# ─────────────────────────────────────────────────────────────
# Layers Dock
# ─────────────────────────────────────────────────────────────

class LayersDock(QDockWidget):
    def __init__(self, main_window):
        super().__init__(QCoreApplication.translate("LayersDock", "Layers"), main_window)
        self.setObjectName("LayersDock")
        self.mw     = main_window
        self.docman = main_window.docman
        self._wired_title_sources = set()
        self._views_sig = None

        # ── Preview window (lazy-created) ─────────────────────
        self._preview_win: Optional[LayersPreviewWindow] = None

        # ── Cached composite (numpy float32) ─────────────────
        # The base view is NEVER updated by layers — only push/merge touches it.
        self._cached_composite: Optional[np.ndarray] = None
        self._cached_before:    Optional[np.ndarray] = None   # raw base image

        # Cached converted before — only rebuilt when base_doc.image identity changes
        self._cached_before_display: Optional[np.ndarray] = None
        self._cached_before_img_id:  int = 0

        # Full-resolution composite: one background job at a time. A change
        # while one runs queues exactly one more, started when it finishes.
        self._composite_gen:     int = 0
        self._composite_job:     Optional[tuple] = None   # (QThread, _CompositeWorker)
        self._composite_pending: bool = False

        # ── Timers ────────────────────────────────────────────
        # Fast debounce → immediate downsampled preview on GUI thread.
        # Slow debounce → full-res composite on worker thread.
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(80)    # ms — snappy fast preview
        self._preview_timer.timeout.connect(self._run_fast_preview)

        self._composite_timer = QTimer(self)
        self._composite_timer.setSingleShot(True)
        self._composite_timer.setInterval(350)  # ms — full-res after drag settles
        self._composite_timer.timeout.connect(self._run_composite_threaded)

        # Thumbnails follow edits to the base or a layer's source view.
        self._thumb_timer = QTimer(self)
        self._thumb_timer.setSingleShot(True)
        self._thumb_timer.setInterval(250)
        self._thumb_timer.timeout.connect(self._refresh_items)

        # We listen to the picked view's document.changed (base edits) and
        # layer_sources_changed (a layer's source/mask view edited).
        self._watched_view = None

        # On-canvas transform: the layer being transformed in the preview, and
        # a ~30 fps preview-size composite while it is dragged.
        self._tf_layer = None
        self._live_last = 0.0
        self._live_timer = QTimer(self)
        self._live_timer.setSingleShot(True)
        self._live_timer.timeout.connect(self._run_live_preview)
        # A drag that pauses gets a sharp (canvas-size) preview.
        self._pause_timer = QTimer(self)
        self._pause_timer.setSingleShot(True)
        self._pause_timer.setInterval(200)
        self._pause_timer.timeout.connect(self._run_fast_preview)
        # Resized/converted sources kept between preview composites (GUI thread
        # only): an opacity or transform change then redoes only the blend.
        self._prep_cache: dict = {}

        # Base levels applied to the full-size base, kept until they change.
        self._leveled: Optional[np.ndarray] = None
        self._leveled_key = None

        self._row_layers: list = []        # the view's layers in list order, at the last rebuild
        self._thumbs: dict = {}            # (key) -> QPixmap
        self._glyphs: dict = {}            # kind -> QPixmap, in the current theme
        self._loading_props = False

        self._build_ui()
        self._apply_theme()

        self.setAcceptDrops(True)
        self.visibilityChanged.connect(self._on_dock_visibility_changed)

        self.view_combo.currentIndexChanged.connect(self._on_pick_view)
        self.mw.mdi.subWindowActivated.connect(lambda _sw: self._refresh_views())
        self.docman.documentAdded.connect(lambda _d: self._refresh_views())
        self.docman.documentRemoved.connect(lambda _d: self._refresh_views())
        app = QCoreApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(self._stop_composite_thread)

        self._refresh_views()

    # ─────────────────────────────────────────────────────────
    # UI
    # ─────────────────────────────────────────────────────────

    def _build_ui(self):
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(8, 8, 8, 8)
        v.setSpacing(6)

        # Which image's stack, and the preview
        top = QHBoxLayout()
        top.setSpacing(6)
        lbl_view = QLabel(self.tr("View:"))
        top.addWidget(lbl_view)
        self.view_combo = QComboBox()
        self.view_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.view_combo.setMinimumContentsLength(8)
        self.view_combo.setToolTip(
            self.tr("The image the layers sit on. Every open view keeps its own layer stack."))
        lbl_view.setToolTip(self.view_combo.toolTip())
        top.addWidget(self.view_combo, 1)
        self.btn_preview = QPushButton(self.tr("👁  Preview"))
        self.btn_preview.setCheckable(True)
        self.btn_preview.setChecked(False)
        self.btn_preview.setToolTip(
            self.tr("Open the composite preview window.\n"
            "The base image in the main view is never modified\n"
            "until you click Merge → Push to View.")
        )
        self.btn_preview.toggled.connect(self._on_preview_toggled)
        top.addWidget(self.btn_preview)
        top.addWidget(make_help_button("layers", self))
        v.addLayout(top)

        # The stack
        self.list = _LayerList(self)
        self.list.setItemDelegate(_LayerDelegate(self._glyph, self.list))
        self.list.setMinimumHeight(3 * _ROW_H + 8)
        self.list.setToolTip(self.tr(
            "Top of the list is the top of the stack. Click an eye to hide or show a layer, drag "
            "rows to reorder, right-click for more. Drag an image's ⧉ tab here to add it as a "
            "layer; Shift+drag the tab onto a layer to make it that layer's mask."))
        v.addWidget(self.list, 1)

        # What you can do to the stack
        bar = QHBoxLayout()
        bar.setSpacing(1)
        self.btn_add = QToolButton()
        self.btn_add.setText(self.tr("Add Layer"))
        self.btn_add.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.btn_add.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.btn_add.setToolTip(
            self.tr("Add an open view as a layer above the selected one.\n"
                    "You can also drag a view's ⧉ tab onto the list."))
        self._add_menu = QMenu(self.btn_add)
        self._add_menu.setTitle(self.tr("Add Layer"))
        self._add_menu.aboutToShow.connect(self._fill_add_menu)
        self.btn_add.setMenu(self._add_menu)
        bar.addWidget(self.btn_add)
        bar.addStretch(1)

        def tool(tip: str) -> QToolButton:
            b = QToolButton()
            b.setAutoRaise(True)
            b.setToolTip(tip)
            b.setIconSize(QSize(_GLYPH_PX, _GLYPH_PX))
            bar.addWidget(b)
            return b

        self.btn_dup = tool(self.tr("Duplicate the selected layer"))
        self.btn_up = tool(self.tr("Move the selected layer up"))
        self.btn_down = tool(self.tr("Move the selected layer down"))
        self.btn_merge_sel = tool(self.tr(
            "Combine the selected layers into one layer. Ctrl+click or Shift+click to select "
            "two or more."))
        self.btn_delete = tool(self.tr("Delete the selected layers (Del)"))
        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.VLine)
        sep.setFrameShadow(QFrame.Shadow.Plain)
        sep.setFixedHeight(16)
        bar.addSpacing(3)
        bar.addWidget(sep)
        bar.addSpacing(3)
        self._bar_sep = sep
        self.btn_clear = tool(self.tr(
            "Clear All Layers: remove every layer from this image's stack. The base image and "
            "the source images are not changed."))
        v.addLayout(bar)

        # The selected layer
        self.props = QFrame()
        self.props.setObjectName("LayersProps")
        g = QGridLayout(self.props)
        g.setContentsMargins(10, 8, 10, 10)
        g.setHorizontalSpacing(8)
        g.setVerticalSpacing(6)
        g.setColumnStretch(1, 1)

        self.lbl_props = _ElidedLabel()
        f = QFont(self.lbl_props.font())
        f.setBold(True)
        self.lbl_props.setFont(f)
        g.addWidget(self.lbl_props, 0, 0, 1, 3)

        self.lbl_blend = QLabel(self.tr("Blend"))
        self.mode_combo = QComboBox()
        self.mode_combo.setMaxVisibleItems(40)     # 32 modes + 6 family separators, no scrolling
        for gi, group in enumerate(_grouped_blend_modes()):
            if gi:
                self.mode_combo.insertSeparator(self.mode_combo.count())
            for m in group:
                self.mode_combo.addItem(m, m)
                # hovering a mode in the open list shows what it does and its equation
                self.mode_combo.setItemData(self.mode_combo.count() - 1, _blend_tooltip(m),
                                            Qt.ItemDataRole.ToolTipRole)
        # ƒx: the help page at the selected mode's row (equation typeset, what it is for)
        self.btn_blend_info = QToolButton()
        self.btn_blend_info.setText("ƒx")
        self.btn_blend_info.setAutoRaise(True)
        self.btn_blend_info.setCursor(Qt.CursorShape.PointingHandCursor)
        _f = QFont(self.btn_blend_info.font())
        _f.setItalic(True)
        self.btn_blend_info.setFont(_f)
        self.btn_blend_info.setToolTip(self.tr(
            "Open the help page at this blend mode: its equation and what it does. While that "
            "page is open it follows the mode you pick."))
        blend_row = QHBoxLayout()
        blend_row.setContentsMargins(0, 0, 0, 0)
        blend_row.setSpacing(2)
        blend_row.addWidget(self.mode_combo, 1)
        blend_row.addWidget(self.btn_blend_info)
        g.addWidget(self.lbl_blend, 1, 0)
        g.addLayout(blend_row, 1, 1, 1, 2)
        self.lbl_blend.setToolTip(
            self.tr("How this layer combines with what is below it. Normal covers it; Screen and "
                    "Add brighten; Multiply darkens; Luminosity keeps the color below and takes "
                    "this layer's brightness. The help page lists every mode.")
            + "\n\n" + self.tr("Hover a mode in the open list for its equation; ƒx opens the "
                               "selected mode in the help page."))
        self._blend_doc = None      # the help viewer ƒx opened, while it is open
        self._sync_blend_tip()

        self.lbl_opacity = QLabel(_rt("Opacity"))
        self.sld_opacity = QSlider(Qt.Orientation.Horizontal)
        self.sld_opacity.setRange(0, 100)
        self.spin_opacity = QSpinBox()
        self.spin_opacity.setRange(0, 100)
        self.spin_opacity.setSuffix(" %")
        _tip = self.tr("How strongly this layer shows: 100% = its full effect, 0% = no effect.")
        for _w in (self.lbl_opacity, self.sld_opacity, self.spin_opacity):
            _w.setToolTip(_tip)
        g.addWidget(self.lbl_opacity, 2, 0)
        g.addWidget(self.sld_opacity, 2, 1)
        g.addWidget(self.spin_opacity, 2, 2)

        def dspin(lo, hi, step, dec, val, tip=""):
            s = QDoubleSpinBox()
            s.setRange(lo, hi)
            s.setSingleStep(step)
            s.setDecimals(dec)
            s.setValue(float(val))
            if tip:
                s.setToolTip(tip)
            return s

        self.lbl_sigmoid = QLabel(self.tr("Sigmoid"))
        self.sig_row = QWidget()
        sr = QHBoxLayout(self.sig_row)
        sr.setContentsMargins(0, 0, 0, 0)
        sr.setSpacing(6)
        self.sig_center = dspin(0.0, 1.0, 0.01, 3, 0.5, self.tr(
            "Base brightness (0 to 1) at which the result is half base, half layer. Brighter "
            "parts of the base take more of this layer. Default 0.5."))
        self.sig_strength = dspin(0.1, 50.0, 0.5, 2, 10.0, self.tr(
            "How sharply the result switches from base to layer around Center. "
            "Higher = harder switch. Default 10."))
        lab_sig_c = QLabel(self.tr("Center"))
        lab_sig_c.setToolTip(self.sig_center.toolTip())
        lab_sig_s = QLabel(_rt("Strength"))
        lab_sig_s.setToolTip(self.sig_strength.toolTip())
        sr.addWidget(lab_sig_c)
        sr.addWidget(self.sig_center)
        sr.addWidget(lab_sig_s)
        sr.addWidget(self.sig_strength)
        sr.addStretch(1)
        g.addWidget(self.lbl_sigmoid, 3, 0)
        g.addWidget(self.sig_row, 3, 1, 1, 2)

        # Star Screen: Star brightness (the midtones slider reversed), shown for that mode only
        self.lbl_star = QLabel(star_brightness_label())
        self.lbl_star.setToolTip(star_brightness_tip())
        self.star_bright = StarBrightnessSlider()
        g.addWidget(self.lbl_star, 4, 0)
        # Hidden rows give no width: reserve this label's so picking Star Screen
        # doesn't shift the other rows' controls sideways.
        g.setColumnMinimumWidth(0, self.lbl_star.sizeHint().width())
        g.addWidget(self.star_bright, 4, 1, 1, 2)

        self.lbl_mask = QLabel(_rt("Mask"))
        self.mask_combo = QComboBox()
        self.mask_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.mask_combo.setMinimumContentsLength(6)
        self.mask_combo.setToolTip(
            self.tr("Use another view's brightness as this layer's mask:\n"
                    "white shows the layer, black hides it.\n"
                    "Shift+drag a view's ⧉ tab onto a layer does the same."))
        self.lbl_mask.setToolTip(self.mask_combo.toolTip())
        self.mask_invert = QCheckBox(_rt("Invert"))
        self.mask_invert.setToolTip(self.tr(
            "Swap the mask: black areas of the mask image show the layer, white areas hide it."))
        g.addWidget(self.lbl_mask, 5, 0)
        g.addWidget(self.mask_combo, 5, 1)
        g.addWidget(self.mask_invert, 5, 2)

        self.levels_enable = QCheckBox(self.tr("Levels"))
        self.levels_enable.setToolTip(self.tr(
            "Adjust this layer's black point, midtones and white point before it is blended. "
            "On the base row (the last one, with the lock) they adjust the base image."))
        lv = QGridLayout()
        lv.setContentsMargins(0, 0, 0, 0)
        lv.setHorizontalSpacing(6)
        lv.setVerticalSpacing(1)
        self.levels_bp = dspin(0.0, 1.0, 0.01, 3, 0.0, self.tr(
            "Black point (0 to 1): values at or below it become black. Raise it to darken "
            "the background. Default 0."))
        self.levels_mt = dspin(0.01, 1.0, 0.01, 3, 0.5, self.tr(
            "Midtones: 0.5 = no change, lower brightens, higher darkens."))
        self.levels_wp = dspin(0.0, 1.0, 0.01, 3, 1.0, self.tr(
            "White point (0 to 1): values at or above it become white. Lower it to "
            "brighten. Default 1."))
        self._levels_labels = []
        for col, (text, spin) in enumerate(((_rt("Black"), self.levels_bp),
                                            (_rt("Midtones"), self.levels_mt),
                                            (_rt("White"), self.levels_wp))):
            lab = QLabel(text)
            lab.setToolTip(spin.toolTip())
            self._levels_labels.append(lab)
            lv.addWidget(lab, 0, col)
            lv.addWidget(spin, 1, col)
        g.addWidget(self.levels_enable, 6, 0, Qt.AlignmentFlag.AlignBottom)
        g.addLayout(lv, 6, 1, 1, 2)

        self.lbl_tf_head = QLabel(self.tr("Transform"))
        tfw = QWidget()
        tl = QHBoxLayout(tfw)
        tl.setContentsMargins(0, 0, 0, 0)
        tl.setSpacing(6)
        self.btn_tf = QPushButton(_rt("Transform…"))
        self.btn_tf.setCheckable(True)
        self.btn_tf.setToolTip(self.tr("Move, rotate or scale this layer with handles on the preview\n"
                                       "(its mask follows). Click again to finish."))
        self.lbl_tf = _ElidedLabel()
        tl.addWidget(self.btn_tf)
        tl.addWidget(self.lbl_tf, 1)
        g.addWidget(self.lbl_tf_head, 7, 0)
        g.addWidget(tfw, 7, 1, 1, 2)
        v.addWidget(self.props)

        # Commit
        row = QHBoxLayout()
        row.setSpacing(6)
        self.btn_merge     = QPushButton(self.tr("Merge → Push to View"))
        self.btn_merge_new = QPushButton(self.tr("Merge → New Document"))
        self.btn_merge.setObjectName("LayersPrimary")
        self.btn_merge_new.setObjectName("LayersSecondary")
        self.btn_merge.setToolTip(
            self.tr("Combine the visible layers with the base and write the result into that image "
                    "as one step (Undo brings the original back). The layer stack is then cleared."))
        self.btn_merge_new.setToolTip(
            self.tr("Combine the visible layers into a new image window. The original image and "
                    "its layers stay as they are."))
        row.addWidget(self.btn_merge, 1)
        row.addWidget(self.btn_merge_new, 1)
        v.addLayout(row)
        self.setWidget(w)

        # Widgets that only mean something for a layer (not the base)
        self._layer_only = (self.lbl_blend, self.mode_combo, self.btn_blend_info, self.lbl_opacity,
                            self.sld_opacity, self.spin_opacity, self.lbl_mask,
                            self.mask_combo, self.mask_invert, self.lbl_tf_head,
                            self.btn_tf, self.lbl_tf)

        # Signals
        self.list.currentItemChanged.connect(lambda *_: self._on_current_row_changed())
        self.list.itemSelectionChanged.connect(self._update_actions)
        self.list.eyeClicked.connect(self._toggle_visible_row)
        self.list.externalDrop.connect(self._handle_drop_payload)
        self.list.deletePressed.connect(self._delete_selected)
        self.list.customContextMenuRequested.connect(self._show_context_menu)
        self.list.model().rowsMoved.connect(
            lambda *_: QTimer.singleShot(0, self._on_rows_reordered))

        self.btn_dup.clicked.connect(self._duplicate_layer)
        self.btn_up.clicked.connect(lambda: self._move_current(-1))
        self.btn_down.clicked.connect(lambda: self._move_current(+1))
        self.btn_merge_sel.clicked.connect(self._merge_selected_to_single_layer)
        self.btn_delete.clicked.connect(self._delete_selected)
        self.btn_clear.clicked.connect(self._clear_layers)
        self.btn_merge.clicked.connect(self._merge_and_push)
        self.btn_merge_new.clicked.connect(self._merge_to_new_doc)

        self.mode_combo.currentIndexChanged.connect(self._on_mode_edit)
        self.btn_blend_info.clicked.connect(self._show_blend_help)
        self.sld_opacity.valueChanged.connect(self._on_opacity_slider)
        self.spin_opacity.valueChanged.connect(self._on_opacity_spin)
        self.sig_center.valueChanged.connect(self._on_sigmoid_edit)
        self.sig_strength.valueChanged.connect(self._on_sigmoid_edit)
        self.star_bright.valueChanged.connect(self._on_star_brightness_edit)
        self.mask_combo.currentIndexChanged.connect(self._on_mask_edit)
        self.mask_invert.toggled.connect(self._on_mask_invert)
        self.levels_enable.toggled.connect(self._on_levels_edit)
        self.levels_bp.valueChanged.connect(self._on_levels_edit)
        self.levels_mt.valueChanged.connect(self._on_levels_edit)
        self.levels_wp.valueChanged.connect(self._on_levels_edit)
        self.btn_tf.clicked.connect(self._on_tf_button)

    def _glyph(self, kind: str) -> QPixmap:
        pm = self._glyphs.get(kind)
        if pm is None:
            c = theme_colors()
            pm = _glyph_pixmap(kind, c.muted if kind in ("eye_off", "lock") else c.text)
            self._glyphs[kind] = pm
        return pm

    def _apply_theme(self):
        """Glyphs, the layer card and the commit buttons in the theme's
        colours; run again when the theme changes."""
        c = theme_colors()
        self._glyphs.clear()
        for btn, kind in ((self.btn_add, "plus"), (self.btn_dup, "dup"), (self.btn_up, "up"),
                          (self.btn_down, "down"), (self.btn_merge_sel, "merge"),
                          (self.btn_delete, "trash"), (self.btn_clear, "clear")):
            ic = QIcon()
            ic.addPixmap(_glyph_pixmap(kind, c.text), QIcon.Mode.Normal)
            ic.addPixmap(_glyph_pixmap(kind, c.muted), QIcon.Mode.Disabled)
            btn.setIcon(ic)
        restyle(self.props,
                f"QFrame#LayersProps {{ background: {c.raised.name()}; "
                f"border: 1px solid {c.line.name()}; border-radius: {CARD_RADIUS}px; }}")
        restyle(self._bar_sep, f"color: {c.line.name()};")
        restyle(self.btn_merge,
                f"QPushButton#LayersPrimary {{ background: {c.accent.name()}; color: {c.on_accent.name()}; "
                f"border: 1px solid {c.accent.name()}; border-radius: {CONTROL_RADIUS}px; padding: 5px 8px; }}"
                f"QPushButton#LayersPrimary:hover {{ background: {c.accent_hover.name()}; }}"
                f"QPushButton#LayersPrimary:disabled {{ background: {c.raised.name()}; "
                f"color: {c.muted.name()}; border-color: {c.line.name()}; }}")
        restyle(self.btn_merge_new,
                f"QPushButton#LayersSecondary {{ background: {c.raised.name()}; color: {c.text.name()}; "
                f"border: 1px solid {c.border.name()}; border-radius: {CONTROL_RADIUS}px; padding: 5px 8px; }}"
                f"QPushButton#LayersSecondary:hover {{ background: {c.hover.name()}; }}"
                f"QPushButton#LayersSecondary:disabled {{ color: {c.muted.name()}; "
                f"border-color: {c.line.name()}; }}")
        for lab in (*self._levels_labels, self.lbl_tf):
            restyle(lab, f"color: {c.soft.name()};")
        self.list.viewport().update()

    def changeEvent(self, ev):
        if ev.type() in PALETTE_EVENTS:
            QTimer.singleShot(0, self._apply_theme)
        super().changeEvent(ev)

    # ─────────────────────────────────────────────────────────
    # Preview window management
    # ─────────────────────────────────────────────────────────

    def _ensure_preview_win(self) -> LayersPreviewWindow:
        if self._preview_win is None:
            self._preview_win = LayersPreviewWindow(parent=self.mw)
            self._preview_win.finished.connect(self._on_preview_win_closed)
            self._preview_win.refreshRequested.connect(self._force_refresh_preview)
            self._preview_win.transformEnded.connect(self._on_transform_ended)
            self._preview_win.compareChanged.connect(self._on_compare_changed)
        return self._preview_win

    def _preview_open(self) -> bool:
        return self._preview_win is not None and self._preview_win.isVisible()

    def _force_refresh_preview(self):
        """Re-pull source pixels and recomposite.

        composite_stack() reads each layer's src_doc.image live, so recompositing
        picks up any edit made to a source view. We also drop the base-image
        identity cache so an in-place edit to the base document is reflected too.

        Fully debounced via _schedule_composite() (fast preview ~80 ms, full-res
        ~350 ms) so a burst of document.changed signals coalesces into one pass.
        """
        self._cached_before_img_id = 0
        self._leveled_key = None
        self._prep_cache.clear()
        self._cached_composite = None
        if self._preview_open():
            self._preview_win.lbl_info.setText(self.tr("Refreshing from source views…"))
        self._schedule_composite()

    def _on_sources_changed(self):
        """The base or a layer's source/mask view was edited."""
        self._thumb_timer.start()
        if self._preview_open():
            self._force_refresh_preview()

    def _connect_source_watch(self, vw):
        """Listen to the given view for base or layer-source edits.
        Idempotent — drops any prior watch first."""
        self._disconnect_source_watch()
        if vw is None:
            return
        # Ensure the subwindow's own source/mask watchers are live so its
        # layer_sources_changed signal actually fires for the current stack.
        try:
            if hasattr(vw, "_reinstall_layer_watchers"):
                vw._reinstall_layer_watchers()
        except Exception:
            pass
        # Base document edits.
        try:
            doc = getattr(vw, "document", None)
            if doc is not None and hasattr(doc, "changed"):
                doc.changed.connect(self._on_sources_changed)
        except Exception:
            pass
        # Layer source/mask document edits (relayed by the subwindow).
        try:
            if hasattr(vw, "layer_sources_changed"):
                vw.layer_sources_changed.connect(self._on_sources_changed)
        except Exception:
            pass
        self._watched_view = vw

    def _disconnect_source_watch(self):
        vw = getattr(self, "_watched_view", None)
        self._watched_view = None
        if vw is None:
            return
        try:
            doc = getattr(vw, "document", None)
            if doc is not None and hasattr(doc, "changed"):
                doc.changed.disconnect(self._on_sources_changed)
        except Exception:
            pass
        try:
            if hasattr(vw, "layer_sources_changed"):
                vw.layer_sources_changed.disconnect(self._on_sources_changed)
        except Exception:
            pass
        # Leaving the view: make sure it is showing its real pixels, not a
        # leftover layer-preview override.
        self._restore_base_view(vw)

    def _restore_base_view(self, vw):
        """Drop any layer-preview display override so the base subwindow shows
        its true committed pixels. No-op if nothing was overridden.

        The base view is never edited by the layers workflow — layers live only
        in the preview window until an explicit merge — so this only clears a
        transient display state (including any left by older builds)."""
        if vw is None:
            return
        try:
            if getattr(vw, "_display_override", None) is not None:
                vw._display_override = None
                vw._render(rebuild=True)
        except Exception:
            pass

    def _on_preview_toggled(self, on: bool):
        if on:
            pw = self._ensure_preview_win()
            pw.show(); pw.raise_(); pw.activateWindow()
            # Show what we have at once, then bring it up to date.
            if self._cached_before is not None or self._cached_composite is not None:
                pw.update_composite(self._cached_before, self._cached_composite)
            self._schedule_composite()
        else:
            if self._preview_win is not None:
                self._preview_win.hide()

    def _on_preview_win_closed(self, *_):
        self.btn_preview.blockSignals(True)
        self.btn_preview.setChecked(False)
        self.btn_preview.blockSignals(False)

    def _on_dock_visibility_changed(self, visible: bool):
        if not visible and self._preview_win is not None:
            self._preview_win.hide()
            self._on_preview_win_closed()

    def _push_to_preview(self):
        """Send the current cached composite to the preview window (if open)."""
        if not self._preview_open():
            return
        self._preview_win.update_composite(self._cached_before, self._cached_composite)

    # ─────────────────────────────────────────────────────────
    # Composite engine
    # ─────────────────────────────────────────────────────────

    def _schedule_composite(self):
        """
        Kick off both tiers:
          - fast preview fires after 80 ms (GUI thread, downsampled)
          - full-res composite fires after 350 ms (worker thread)
        Both timers restart on every call so rapid changes coalesce.
        """
        self._preview_timer.start()
        self._composite_timer.start()

    def _get_working_base(self, vw) -> Optional[np.ndarray]:
        """
        Return the base image with levels applied, using a cached
        converted copy so we never re-convert on every composite call
        unless base_doc.image actually changes.
        """
        base_doc = getattr(vw, "document", None)
        if base_doc is None or getattr(base_doc, "image", None) is None:
            return None

        base_img = base_doc.image
        img_id   = id(base_img)

        # Cache raw before (for id() tracking in preview window)
        if img_id != self._cached_before_img_id:
            self._cached_before_img_id    = img_id
            self._cached_before           = np.asarray(base_img, dtype=np.float32)
            # Also invalidate the display-ready conversion
            self._cached_before_display   = _ensure_3c(_float01(self._cached_before))

        # Apply base levels on top of the cached 3c float version
        base_levels = getattr(vw, "_base_levels", None)
        if base_levels and base_levels.get("enabled", False):
            key = (img_id,
                   float(base_levels.get("black_point", 0.0)),
                   float(base_levels.get("white_point", 1.0)),
                   float(base_levels.get("midtones",    0.5)))
            if key != self._leveled_key or self._leveled is None:
                self._leveled = _apply_levels(self._cached_before_display, *key[1:])
                self._leveled_key = key
            return self._leveled
        return self._cached_before_display

    def _preview_layers(self, vw) -> list:
        """The stack as the preview shows it. With Difference view on, the
        layer being transformed draws in Difference mode, at full strength and
        unmasked, so whatever lines up turns black."""
        layers = list(getattr(vw, "_layers", []) or [])
        L = self._tf_layer
        pw = self._preview_win
        if L is None or pw is None or not pw.compare_difference():
            return layers
        return [dataclasses.replace(x, mode="Difference", opacity=1.0, visible=True, mask_doc=None)
                if x is L else x for x in layers]

    def _run_fast_preview(self, live: bool = False):
        """
        Immediate downsampled composite on the GUI thread.
        Runs at preview-window resolution so it's cheap and fast; live=True
        (a transform being dragged) at no more than 720 px.
        """
        if not self._preview_open():
            return

        vw = self.current_view()
        if vw is None:
            return

        working_base = self._get_working_base(vw)
        if working_base is None:
            return

        # Determine a sensible max_dim from the preview canvas size
        try:
            cw = self._preview_win.canvas.width()
            ch = self._preview_win.canvas.height()
            max_dim = max(cw, ch, 512)
        except Exception:
            max_dim = 900
        if live:
            max_dim = min(max_dim, 720)

        layers = self._preview_layers(vw)
        try:
            if layers:
                result = composite_stack(working_base, layers, max_dim=max_dim,
                                         prep_cache=self._prep_cache)
                fast_composite = result if result is not None else working_base
            else:
                fast_composite = _ensure_3c(_float01(working_base))
        except Exception as ex:
            print("[LayersDock] fast preview error:", ex)
            return

        # Push fast result — will be overwritten by full-res shortly
        self._preview_win.update_composite(self._cached_before, fast_composite)
        self._preview_win.lbl_info.setText(self.tr("Fast composite ready — rendering full resolution…"))

    def _run_composite_threaded(self):
        """
        Full-resolution composite on a worker thread, for the preview window.
        One job at a time: a request while one runs is remembered and started
        when it finishes. A generation counter discards stale results.
        """
        if not self._preview_open():
            return
        if self._composite_job is not None:
            self._composite_pending = True
            return

        vw = self.current_view()
        if vw is None:
            return

        working_base = self._get_working_base(vw)
        if working_base is None:
            return

        layers = self._preview_layers(vw)

        self._composite_gen += 1
        gen = self._composite_gen

        worker = _CompositeWorker(gen, working_base, layers)
        thread = QThread()                     # no parent: SASpro's QThread rule
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.done.connect(self._on_composite_done)
        worker.done.connect(thread.quit)
        thread.finished.connect(self._on_composite_thread_finished)
        # Python owns both; they are dropped once the thread has finished.
        self._composite_job = (thread, worker)
        thread.start()

    def _on_composite_thread_finished(self):
        self._composite_job = None
        if self._composite_pending:
            self._composite_pending = False
            self._run_composite_threaded()

    def _stop_composite_thread(self):
        """At quit: let a running composite finish so Qt never destroys a
        running thread."""
        self._composite_pending = False
        job = self._composite_job
        if job is None:
            return
        try:
            job[0].quit()
            job[0].wait(5000)
        except Exception:
            pass

    def _on_composite_done(self, gen: int, result: np.ndarray):
        """Receive full-res composite — discard if a newer render is pending."""
        if gen < self._composite_gen:
            return   # stale — a newer render is already in flight
        self._cached_composite = result
        self._push_to_preview()  # lbl_info updated inside update_composite

    def _run_composite(self):
        """
        Synchronous full-res composite — used only by merge/push operations
        where we need the result immediately on the calling thread.
        """
        vw = self.current_view()
        if vw is None:
            return

        working_base = self._get_working_base(vw)
        if working_base is None:
            return

        layers = list(getattr(vw, "_layers", []) or [])
        if layers:
            result = composite_stack(working_base, layers)
            self._cached_composite = result if result is not None else working_base
        else:
            self._cached_composite = _ensure_3c(_float01(working_base))

        self._push_to_preview()

    # ─────────────────────────────────────────────────────────
    # View management
    # ─────────────────────────────────────────────────────────

    @staticmethod
    def _real_doc(sw):
        """A view's own document. sw.document is a proxy that follows the
        view's Preview tab; layers and masks keep the document itself."""
        d = getattr(sw, "document", None)
        base = getattr(d, "_base_doc", None)
        return base if base is not None else d

    @staticmethod
    def _doc_key(doc):
        """Compare documents by uid: a proxy and its document are different
        objects for the same image."""
        if doc is None:
            return None
        return getattr(doc, "uid", None) or id(doc)

    def _mask_choices(self):
        return [(sw._effective_title() or "Untitled", self._real_doc(sw))
                for sw in self._all_subwindows()]

    def _all_subwindows(self):
        from setiastro.saspro.subwindow import ImageSubWindow
        return [sw.widget() for sw in self.mw.mdi.subWindowList()
                if isinstance(sw.widget(), ImageSubWindow)]

    def _refresh_views(self):
        subs = self._all_subwindows()
        sig = [((getattr(getattr(w, "document", None), "uid", None) or id(w)),
                w._effective_title() or "Untitled") for w in subs]
        current_uid = self._current_view_uid()
        self._wire_title_change_listeners(subs)
        if sig == self._views_sig and current_uid is not None:
            self._thumb_timer.start()   # same views; a display stretch may have changed
            return
        self._views_sig = sig

        self.view_combo.blockSignals(True)
        self.view_combo.clear()
        for w in subs:
            title = w._effective_title() or "Untitled"
            uid   = getattr(getattr(w, "document", None), "uid", None) or id(w)
            self.view_combo.addItem(title, userData=uid)
        self.view_combo.blockSignals(False)

        if current_uid is not None:
            for i in range(self.view_combo.count()):
                if self.view_combo.itemData(i) == current_uid:
                    self.view_combo.setCurrentIndex(i); break
            else:
                if subs: self.view_combo.setCurrentIndex(0)
        elif subs:
            self.view_combo.setCurrentIndex(0)

        self._rebuild_list()
        # The current view may have changed (e.g. a view was closed); keep the
        # watchers pointed at whatever's picked now.
        if self.current_view() is not self._watched_view:
            self._connect_source_watch(self.current_view())

    def _wire_title_change_listeners(self, subs):
        for sw in subs:
            if sw in self._wired_title_sources:
                continue
            if hasattr(sw, "viewTitleChanged"):
                try:
                    sw.viewTitleChanged.connect(lambda *_: self._refresh_titles_only())
                except Exception:
                    pass
            self._wired_title_sources.add(sw)

    def _refresh_titles_only(self):
        subs = self._all_subwindows()
        uid_to_title = {
            (getattr(getattr(sw, "document", None), "uid", None) or id(sw)):
            (sw._effective_title() or "Untitled")
            for sw in subs
        }
        self.view_combo.blockSignals(True)
        cur = self.view_combo.currentIndex()
        for i in range(self.view_combo.count()):
            uid = self.view_combo.itemData(i)
            if uid in uid_to_title:
                self.view_combo.setItemText(i, uid_to_title[uid])
        self.view_combo.blockSignals(False)
        if 0 <= cur < self.view_combo.count():
            self.view_combo.setCurrentIndex(cur)
        self._views_sig = None
        # Layer names follow their source views' titles.
        self._refresh_items()
        self._load_props()

    def _current_view_uid(self):
        idx = self.view_combo.currentIndex()
        return self.view_combo.itemData(idx) if idx >= 0 else None

    def current_view(self):
        uid = self._current_view_uid()
        if uid is None:
            return None
        for sw in self._all_subwindows():
            doc   = getattr(sw, "document", None)
            sw_uid = getattr(doc, "uid", None) or id(sw)
            if sw_uid == uid:
                return sw
        return None

    def _on_pick_view(self, _i):
        self._prep_cache.clear()
        self._rebuild_list()
        self._connect_source_watch(self.current_view())
        self._schedule_composite()

    # ─────────────────────────────────────────────────────────
    # Names and thumbnails
    # ─────────────────────────────────────────────────────────

    def _title_for_doc(self, doc):
        """Best-effort human-readable title for a document.

        Prefers the live subwindow's effective title (so a renamed view is
        reflected immediately), matching by uid *or* object identity so a
        reloaded / re-wrapped document still resolves. Falls back to the
        document's own display name or source file name when no subwindow
        is currently open for it.
        """
        if doc is None:
            return None

        target_uid = getattr(doc, "uid", None)
        for sw in self._all_subwindows():
            sw_doc = getattr(sw, "document", None)
            if sw_doc is doc or (
                target_uid is not None
                and getattr(sw_doc, "uid", None) == target_uid
            ):
                t = getattr(sw, "_effective_title", None)
                t = t() if callable(t) else t
                if t:
                    return t

        # No live subwindow — use the document's own name fields.
        dn = getattr(doc, "display_name", None)
        dn = dn() if callable(dn) else dn
        if dn:
            return dn

        meta = getattr(doc, "metadata", None) or {}
        fp = (meta.get("file_path") or "").strip()
        if fp:
            import os
            return os.path.splitext(os.path.basename(fp))[0]

        nm = getattr(doc, "name", None)
        return nm or None

    def _resolve_layer_title(self, lyr) -> str:
        """Resolve the label shown for a layer row.

        A layer that references a source view shows that view's live title,
        so you always know what you're looking at. Layers with no resolvable
        source (e.g. a merged raster) keep their stored name.
        """
        try:
            title = self._title_for_doc(getattr(lyr, "src_doc", None))
            if title:
                return title
        except Exception:
            pass
        nm = str(getattr(lyr, "name", "") or "").strip()
        return nm or "Layer"

    def _view_stretch(self, doc):
        """Whether the view showing `doc` has its display stretch on (None
        when no view shows it), so a thumbnail looks like that view."""
        key = self._doc_key(doc)
        if key is None:
            return None
        for sw in self._all_subwindows():
            if self._doc_key(self._real_doc(sw)) == key:
                return bool(getattr(sw, "autostretch_enabled", False))
        return None

    def _thumb(self, arr, tag, *, stretch=None, luma=False, invert=False) -> Optional[QPixmap]:
        """Cached row thumbnail. Keyed on the array object, so an edit that
        replaces a document's image makes a new one."""
        if arr is None:
            return None
        try:
            key = (tag, id(arr), tuple(np.shape(arr)), stretch, bool(luma), bool(invert))
        except Exception:
            return None
        pm = self._thumbs.get(key)
        if pm is None:
            try:
                qi = _thumb_qimage(arr, 2 * _THUMB_W, 2 * _THUMB_H, stretch=stretch, luma=luma)
            except Exception as ex:
                print("[LayersDock] thumbnail:", ex)
                qi = None
            if qi is None:
                return None
            if invert:
                qi.invertPixels()
            pm = QPixmap.fromImage(qi)
            pm.setDevicePixelRatio(2.0)
            if len(self._thumbs) > 96:
                self._thumbs.clear()
            self._thumbs[key] = pm
        return pm

    def _mask_thumb(self, lyr) -> Optional[QPixmap]:
        doc = getattr(lyr, "mask_doc", None)
        if doc is None:
            return None
        inv = bool(getattr(lyr, "mask_invert", False))
        if getattr(lyr, "mask_use_luma", False):
            return self._thumb(getattr(doc, "image", None), ("M", self._doc_key(doc)),
                               stretch=False, luma=True, invert=inv)
        masks = getattr(doc, "masks", {}) or {}
        mid = getattr(doc, "active_mask_id", None)
        data = getattr(masks.get(mid), "data", None) if mid else None
        return self._thumb(data, ("M", self._doc_key(doc)), stretch=False, invert=inv)

    def _layer_info(self, lyr) -> dict:
        parts = [str(getattr(lyr, "mode", "Normal") or "Normal"),
                 f"{int(round(float(getattr(lyr, 'opacity', 1.0)) * 100))}%"]
        if getattr(lyr, "levels_enabled", False):
            parts.append(self.tr("Levels"))
        if not _is_identity_transform(getattr(lyr, "transform", None)):
            parts.append(self.tr("Transformed"))
        if getattr(lyr, "pixels", None) is not None:
            src = lyr.pixels
            tag = ("P", id(lyr))
            vw = self.current_view()
            stretch = bool(getattr(vw, "autostretch_enabled", False)) if vw is not None else None
        else:
            sd = getattr(lyr, "src_doc", None)
            src = getattr(sd, "image", None)
            tag = ("S", self._doc_key(sd))
            stretch = self._view_stretch(sd)
        return {
            "kind": "layer",
            "name": self._resolve_layer_title(lyr),
            "summary": " · ".join(parts),
            "visible": bool(getattr(lyr, "visible", True)),
            "thumb": self._thumb(src, tag, stretch=stretch),
            "mask_thumb": self._mask_thumb(lyr),
        }

    def _base_info(self, vw) -> dict:
        doc = getattr(vw, "document", None)
        summary = self.tr("Base image")
        bl = getattr(vw, "_base_levels", None) or {}
        if bl.get("enabled", False):
            summary += " · " + self.tr("Levels")
        return {
            "kind": "base",
            "name": vw._effective_title() or "Untitled",
            "summary": summary,
            "visible": True,
            "thumb": self._thumb(getattr(doc, "image", None), ("B", self._doc_key(doc)),
                                 stretch=bool(getattr(vw, "autostretch_enabled", False))),
            "mask_thumb": None,
        }

    # ─────────────────────────────────────────────────────────
    # List building
    # ─────────────────────────────────────────────────────────

    def _layers(self, vw=None) -> list:
        """The picked view's layer list (created if missing)."""
        vw = vw if vw is not None else self.current_view()
        if vw is None:
            return []
        if getattr(vw, "_layers", None) is None:
            vw._layers = []
        return vw._layers

    @staticmethod
    def _index_of(layers, lyr) -> int:
        """By identity: ImageLayer is a dataclass, so == compares fields
        (and pixel arrays), and duplicates are equal."""
        for i, L in enumerate(layers):
            if L is lyr:
                return i
        return -1

    def _current_target(self):
        """("layer", layer), ("base", None) or (None, None) for the current row."""
        it = self.list.currentItem()
        if it is None:
            return None, None
        kind = it.data(_ROLE_KIND)
        if kind == "layer":
            idx = it.data(_ROLE_INDEX)
            if isinstance(idx, int) and 0 <= idx < len(self._row_layers):
                return "layer", self._row_layers[idx]
            return None, None
        if kind == "base":
            return "base", None
        return None, None

    def _on_current_row_changed(self):
        if self._tf_layer is not None and self._current_target()[1] is not self._tf_layer:
            self._end_transform_session(True)        # keep it, as clicking away does
        self._load_props()

    def _rebuild_list(self, select=None):
        """Fill the list from the picked view's stack (top layer first, the
        base last) and select `select` (a layer, or "base"), else keep the
        current choice, else the top layer."""
        if select is None:
            kind, cur = self._current_target()
            select = cur if kind == "layer" else ("base" if kind == "base" else None)
        vw = self.current_view()
        self.list.blockSignals(True)
        try:
            self.list.clear()
            self._row_layers = list(self._layers(vw)) if vw is not None else []
            if vw is not None:
                for i in range(len(self._row_layers)):
                    it = QListWidgetItem()
                    it.setData(_ROLE_KIND, "layer")
                    it.setData(_ROLE_INDEX, i)
                    it.setFlags(Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsEnabled
                                | Qt.ItemFlag.ItemIsDragEnabled)
                    self.list.addItem(it)
                itb = QListWidgetItem()
                itb.setData(_ROLE_KIND, "base")
                itb.setData(_ROLE_INDEX, -1)
                itb.setFlags(Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsEnabled)
                self.list.addItem(itb)
                self._refresh_items()

            row = -1
            if isinstance(select, str) and select == "base":
                row = len(self._row_layers)
            elif select is not None:
                row = self._index_of(self._row_layers, select)
            if row < 0 and self.list.count():
                row = 0                     # the top layer, or the base on its own
            if row >= 0:
                self.list.setCurrentRow(row)
        finally:
            self.list.blockSignals(False)

        if vw is None:
            self.list.set_hint(self.tr("Open an image to start a layer stack."))
        elif not self._row_layers:
            self.list.set_hint(self.tr("Drag a view's ⧉ tab here to add it as a layer,\n"
                                       "or click Add Layer."))
        else:
            self.list.set_hint("")
        if self._tf_layer is not None and self._index_of(self._row_layers, self._tf_layer) < 0:
            self._end_transform_session(True)        # its layer is gone
        self._load_props()
        self._update_actions()

    def _refresh_items(self):
        """Names, summaries and thumbnails, without rebuilding the list."""
        vw = self.current_view()
        if vw is None:
            return
        for i in range(self.list.count()):
            it = self.list.item(i)
            if it.data(_ROLE_KIND) == "layer":
                idx = it.data(_ROLE_INDEX)
                if not (isinstance(idx, int) and 0 <= idx < len(self._row_layers)):
                    continue
                info = self._layer_info(self._row_layers[idx])
            else:
                info = self._base_info(vw)
            it.setData(_ROLE_INFO, info)
            it.setToolTip(f"{info['name']}\n{info['summary']}")

    def _update_actions(self):
        vw = self.current_view()
        n = len(self._layers(vw)) if vw is not None else 0
        kind, lyr = self._current_target()
        is_layer = kind == "layer"
        i = self._index_of(self._row_layers, lyr) if is_layer else -1
        self.btn_add.setEnabled(vw is not None)
        self.btn_dup.setEnabled(is_layer)
        self.btn_up.setEnabled(is_layer and i > 0)
        self.btn_down.setEnabled(is_layer and 0 <= i < n - 1)
        self.btn_delete.setEnabled(bool(self._selected_layers()))
        self.btn_merge_sel.setEnabled(len(self._selected_layers()) >= 2)
        self.btn_clear.setEnabled(n > 0)
        self.btn_merge.setEnabled(n > 0)
        self.btn_merge_new.setEnabled(n > 0)

    # ─────────────────────────────────────────────────────────
    # The selected layer's settings
    # ─────────────────────────────────────────────────────────

    def _transform_text(self, t) -> str:
        if _is_identity_transform(t):
            return ""
        parts = []
        if abs(t.tx) > 1e-6 or abs(t.ty) > 1e-6:
            parts.append(self.tr("Shift {0}, {1} px").format(f"{t.tx:g}", f"{t.ty:g}"))
        if abs(t.rot_deg) > 1e-6:
            parts.append(self.tr("Rotate {0}°").format(f"{t.rot_deg:g}"))
        if abs(t.sx - 1.0) > 1e-6 or abs(t.sy - 1.0) > 1e-6:
            parts.append(self.tr("Scale {0} × {1}").format(f"{t.sx:g}", f"{t.sy:g}"))
        return " · ".join(parts)

    def _fill_mask_combo(self, lyr):
        cb = self.mask_combo
        cb.blockSignals(True)
        try:
            cb.clear()
            cb.addItem(self.tr("(none)"), None)
            cur = 0
            mdoc = getattr(lyr, "mask_doc", None) if lyr is not None else None
            mkey = self._doc_key(mdoc)
            for title, d in self._mask_choices():
                cb.addItem(title, d)
                if mkey is not None and self._doc_key(d) == mkey:
                    cur = cb.count() - 1
            if mdoc is not None and cur == 0:
                # Its view is closed, but the mask still applies: show it
                # rather than "(none)".
                cb.addItem(self._title_for_doc(mdoc) or self.tr("(closed view)"), mdoc)
                cur = cb.count() - 1
            cb.setCurrentIndex(cur)
        finally:
            cb.blockSignals(False)

    def _load_props(self):
        kind, lyr = self._current_target()
        vw = self.current_view()
        is_layer = kind == "layer"
        self._loading_props = True
        try:
            for w in self._layer_only:
                w.setEnabled(is_layer)
            self.levels_enable.setEnabled(kind is not None)
            if is_layer:
                self.lbl_props.set_full_text(self._resolve_layer_title(lyr))
                i = self.mode_combo.findData(getattr(lyr, "mode", "Normal") or "Normal")
                self.mode_combo.setCurrentIndex(i if i >= 0 else self.mode_combo.findData("Normal"))
                op = int(round(float(getattr(lyr, "opacity", 1.0)) * 100))
                self.sld_opacity.setValue(op)
                self.spin_opacity.setValue(op)
                self.sig_center.setValue(float(getattr(lyr, "sigmoid_center", 0.5)))
                self.sig_strength.setValue(float(getattr(lyr, "sigmoid_strength", 10.0)))
                self.star_bright.setValue(float(getattr(lyr, "star_brightness", 0.5)))
                self._fill_mask_combo(lyr)
                self.mask_invert.setChecked(bool(getattr(lyr, "mask_invert", False)))
                lv = (bool(getattr(lyr, "levels_enabled", False)),
                      getattr(lyr, "black_point", 0.0), getattr(lyr, "midtones", 0.5),
                      getattr(lyr, "white_point", 1.0))
                self.lbl_tf.set_full_text(self._transform_text(getattr(lyr, "transform", None)))
            else:
                if kind == "base" and vw is not None:
                    self.lbl_props.set_full_text(
                        self.tr("Base • {0}").format(vw._effective_title() or "Untitled"))
                    bl = getattr(vw, "_base_levels", None) or {}
                    lv = (bool(bl.get("enabled", False)), bl.get("black_point", 0.0),
                          bl.get("midtones", 0.5), bl.get("white_point", 1.0))
                else:
                    self.lbl_props.set_full_text(self.tr("No layer selected"))
                    lv = (False, 0.0, 0.5, 1.0)
                self.mode_combo.setCurrentIndex(self.mode_combo.findData("Normal"))
                self.sld_opacity.setValue(100)
                self.spin_opacity.setValue(100)
                self._fill_mask_combo(None)
                self.mask_invert.setChecked(False)
                self.lbl_tf.set_full_text("")
            self.levels_enable.setChecked(bool(lv[0]))
            self.levels_bp.setValue(float(lv[1]))
            self.levels_mt.setValue(float(lv[2]))
            self.levels_wp.setValue(float(lv[3]))
        finally:
            self._loading_props = False
        self._update_levels_ui()
        self._update_sigmoid_ui()
        self._update_actions()
        self._sync_tf_button()

    def _update_levels_ui(self):
        on = self.levels_enable.isEnabled() and self.levels_enable.isChecked()
        for w in (self.levels_bp, self.levels_mt, self.levels_wp, *self._levels_labels):
            w.setEnabled(on)

    def _update_sigmoid_ui(self):
        kind, _ = self._current_target()
        show = kind == "layer" and self.mode_combo.currentData() == "Sigmoid"
        self.lbl_sigmoid.setVisible(show)
        self.sig_row.setVisible(show)
        star = kind == "layer" and self.mode_combo.currentData() == "Star Screen"
        self.lbl_star.setVisible(star)
        self.star_bright.setVisible(star)

    def _layer_edited(self, *, rewatch: bool = False):
        """After a change to a layer: its row, the watchers, the composite."""
        if rewatch:
            vw = self.current_view()
            try:
                if vw is not None and hasattr(vw, "_reinstall_layer_watchers"):
                    vw._reinstall_layer_watchers()
            except Exception:
                pass
        self._refresh_items()
        self._schedule_composite()

    def _edit_current(self, fn, **kw):
        if self._loading_props:
            return
        kind, lyr = self._current_target()
        if kind != "layer":
            return
        fn(lyr)
        self._layer_edited(**kw)

    def _on_mode_edit(self, *_):
        mode = self.mode_combo.currentData()
        if mode:
            self._edit_current(lambda L: setattr(L, "mode", mode))
        self._update_sigmoid_ui()
        self._sync_blend_tip()
        self._follow_blend_help()

    # ── what each blend mode does ──
    def _sync_blend_tip(self):
        """The Blend list's own tooltip describes the mode it shows."""
        self.mode_combo.setToolTip(_blend_tooltip(self.mode_combo.currentData() or "Normal"))

    def _blend_doc_alive(self):
        dlg = self._blend_doc
        if dlg is None:
            return None
        try:
            if dlg.isVisible():
                return dlg
        except RuntimeError:            # closed: the viewer deletes itself
            pass
        self._blend_doc = None
        return None

    def _scroll_blend_help(self, dlg):
        """Scroll the help viewer to the row of the selected mode. Called through
        a zero timer so a page that was just loaded is laid out first."""
        mode = self.mode_combo.currentData() or "Normal"
        try:
            dlg.browser.scrollToAnchor(_blend_anchor(mode))
        except (RuntimeError, AttributeError):
            pass

    def _show_blend_help(self):
        from setiastro.saspro.help_support import show_tool_doc
        dlg = show_tool_doc("layers", self)
        if dlg is None:
            return
        self._blend_doc = dlg
        QTimer.singleShot(0, lambda d=dlg: self._scroll_blend_help(d))

    def _follow_blend_help(self):
        """While the page ƒx opened is up, it follows the mode picked."""
        dlg = self._blend_doc_alive()
        if dlg is not None:
            self._scroll_blend_help(dlg)

    def _on_opacity_slider(self, v: int):
        self.spin_opacity.blockSignals(True)
        self.spin_opacity.setValue(int(v))
        self.spin_opacity.blockSignals(False)
        self._edit_current(lambda L: setattr(L, "opacity", int(v) / 100.0))

    def _on_opacity_spin(self, v: int):
        self.sld_opacity.blockSignals(True)
        self.sld_opacity.setValue(int(v))
        self.sld_opacity.blockSignals(False)
        self._edit_current(lambda L: setattr(L, "opacity", int(v) / 100.0))

    def _on_sigmoid_edit(self, *_):
        c, s = float(self.sig_center.value()), float(self.sig_strength.value())

        def apply(L):
            L.sigmoid_center = c
            L.sigmoid_strength = s
        self._edit_current(apply)

    def _on_star_brightness_edit(self, v: float):
        self._edit_current(lambda L: setattr(L, "star_brightness", float(v)))

    def _on_mask_edit(self, *_):
        doc = self.mask_combo.currentData()

        def apply(L):
            L.mask_doc = doc
            L.mask_use_luma = True
        self._edit_current(apply, rewatch=True)

    def _on_mask_invert(self, on: bool):
        self._edit_current(lambda L: setattr(L, "mask_invert", bool(on)))

    def _on_levels_edit(self, *_):
        if self._loading_props:
            return
        # Keep black below white, moving whichever one wasn't touched.
        bp, wp = float(self.levels_bp.value()), float(self.levels_wp.value())
        if wp <= bp:
            if self.sender() is self.levels_wp:
                self.levels_bp.blockSignals(True)
                self.levels_bp.setValue(max(0.0, wp - 0.001))
                self.levels_bp.blockSignals(False)
            else:
                self.levels_wp.blockSignals(True)
                self.levels_wp.setValue(min(1.0, bp + 0.001))
                self.levels_wp.blockSignals(False)
        self._update_levels_ui()
        vals = {
            "enabled":     bool(self.levels_enable.isChecked()),
            "black_point": float(self.levels_bp.value()),
            "white_point": float(self.levels_wp.value()),
            "midtones":    float(self.levels_mt.value()),
        }
        kind, lyr = self._current_target()
        if kind == "layer":
            lyr.levels_enabled = vals["enabled"]
            lyr.black_point = vals["black_point"]
            lyr.white_point = vals["white_point"]
            lyr.midtones = vals["midtones"]
        elif kind == "base":
            vw = self.current_view()
            if vw is None:
                return
            vw._base_levels = vals
        else:
            return
        self._layer_edited()

    # ─────────────────────────────────────────────────────────
    # Transform editing
    # ─────────────────────────────────────────────────────────

    def _after_transform(self):
        kind, lyr = self._current_target()
        if kind == "layer":
            self.lbl_tf.set_full_text(self._transform_text(getattr(lyr, "transform", None)))
        self._layer_edited()

    def _on_tf_button(self, checked: bool):
        if checked:
            self._edit_transform_current()
        else:
            self._end_transform_session(True)

    def _edit_transform_current(self):
        """Transform the selected layer with handles on the preview canvas."""
        kind, lyr = self._current_target()
        vw = self.current_view()
        img = getattr(getattr(vw, "document", None), "image", None) if vw is not None else None
        if kind != "layer" or img is None:
            self._sync_tf_button()
            return
        H, W = int(img.shape[0]), int(img.shape[1])
        if not self.btn_preview.isChecked():
            self.btn_preview.setChecked(True)          # opens it and composites
        pw = self._ensure_preview_win()
        if not pw.isVisible():
            pw.show()
        pw.raise_()
        pw.activateWindow()
        if pw.is_transforming():
            pw.end_transform(True)                     # one layer at a time
        self._tf_layer = lyr
        pw.begin_transform(getattr(lyr, "transform", None) or LayerTransform(), W, H,
                           self._resolve_layer_title(lyr), self._on_transform_change)
        self._sync_tf_button()

    def _on_transform_change(self, t, final: bool):
        """From the preview: the transform changed (final=False mid-drag)."""
        L = self._tf_layer
        if L is None:
            return
        L.transform = t
        if self._current_target()[1] is L:
            self.lbl_tf.set_full_text(self._transform_text(t))
        if final:
            self._live_timer.stop()
            self._pause_timer.stop()
            self._refresh_items()
            self._schedule_composite()
        else:
            self._preview_timer.stop()
            self._composite_timer.stop()
            self._live_preview()
            self._pause_timer.start()

    def _live_preview(self):
        """While dragging: a preview-size composite now, at most ~30 a second."""
        wait = 0.033 - (time.perf_counter() - self._live_last)
        if wait <= 0:
            self._run_live_preview()
        elif not self._live_timer.isActive():
            self._live_timer.start(max(1, int(wait * 1000)))

    def _run_live_preview(self):
        self._run_fast_preview(live=True)
        self._live_last = time.perf_counter()

    def _on_transform_ended(self, accepted: bool):
        self._tf_layer = None
        self._live_timer.stop()
        self._pause_timer.stop()
        self._sync_tf_button()
        self._after_transform()

    def _on_compare_changed(self, _on: bool):
        self._run_fast_preview()
        self._schedule_composite()

    def _end_transform_session(self, accept: bool = True):
        pw = self._preview_win
        if pw is not None and pw.is_transforming():
            pw.end_transform(accept)                   # -> _on_transform_ended
        self._tf_layer = None
        self._sync_tf_button()

    def _sync_tf_button(self):
        on = self._tf_layer is not None and self._current_target()[1] is self._tf_layer
        self.btn_tf.blockSignals(True)
        self.btn_tf.setChecked(on)
        self.btn_tf.blockSignals(False)
        # A pressed button is hard to see in some themes: say what a click does.
        self.btn_tf.setText(self.tr("Finish") if on else _rt("Transform…"))

    def _reset_transform_current(self):
        kind, lyr = self._current_target()
        if kind != "layer":
            return
        pw = self._preview_win
        if lyr is self._tf_layer and pw is not None and pw.is_transforming():
            pw.reset_transform()                       # keeps the session's fields in step
            return
        lyr.transform = LayerTransform()
        self._after_transform()

    # ─────────────────────────────────────────────────────────
    # Stack editing
    # ─────────────────────────────────────────────────────────

    def _rewatch(self, vw):
        try:
            if vw is not None and hasattr(vw, "_reinstall_layer_watchers"):
                vw._reinstall_layer_watchers()
        except Exception:
            pass

    def _selected_layers(self) -> list:
        """Selected layers, top first (the base never counts)."""
        out = []
        for i in range(self.list.count()):
            it = self.list.item(i)
            if it.isSelected() and it.data(_ROLE_KIND) == "layer":
                idx = it.data(_ROLE_INDEX)
                if isinstance(idx, int) and 0 <= idx < len(self._row_layers):
                    out.append(self._row_layers[idx])
        return out

    def _selected_layer_indices(self) -> list[int]:
        layers = self._layers()
        return sorted(i for i in (self._index_of(layers, L) for L in self._selected_layers()) if i >= 0)

    def _insert_layer(self, lyr, index=None):
        """Into the picked view's stack at `index` (0 = top); by default just
        above the selected layer."""
        vw = self.current_view()
        if vw is None:
            return
        layers = self._layers(vw)
        if index is None:
            kind, cur = self._current_target()
            index = self._index_of(layers, cur) if kind == "layer" else 0
            if index < 0:
                index = 0
        index = max(0, min(int(index), len(layers)))
        layers.insert(index, lyr)
        self._rewatch(vw)
        self._rebuild_list(select=lyr)
        self._schedule_composite()

    def _add_layer_from_doc(self, doc, index=None):
        if doc is None:
            return
        name = self._title_for_doc(doc) or "Layer"
        self._insert_layer(ImageLayer(name=name, src_doc=doc, visible=True,
                                      opacity=1.0, mode="Normal"), index)

    def _fill_add_menu(self):
        m = self._add_menu
        m.clear()
        vw = self.current_view()
        subs = self._all_subwindows()
        if vw is None or not subs:
            a = m.addAction(self.tr("Open an image first"))
            a.setEnabled(False)
            return
        for sw in subs:
            doc = self._real_doc(sw)
            title = sw._effective_title() or "Untitled"
            if sw is vw:
                title = self.tr("{0} (this view)").format(title)
            act = m.addAction(title)
            pm = self._thumb(getattr(doc, "image", None), ("S", self._doc_key(doc)),
                             stretch=bool(getattr(sw, "autostretch_enabled", False)))
            if pm is not None:
                act.setIcon(QIcon(pm))
            act.triggered.connect(lambda _=False, d=doc: self._add_layer_from_doc(d))

    def _toggle_visible_row(self, row: int):
        it = self.list.item(row)
        if it is None or it.data(_ROLE_KIND) != "layer":
            return
        idx = it.data(_ROLE_INDEX)
        if not (isinstance(idx, int) and 0 <= idx < len(self._row_layers)):
            return
        L = self._row_layers[idx]
        L.visible = not bool(getattr(L, "visible", True))
        self._layer_edited()

    def _duplicate_layer(self):
        kind, lyr = self._current_target()
        if kind != "layer":
            return
        t = getattr(lyr, "transform", None)
        new = dataclasses.replace(
            lyr, transform=dataclasses.replace(t) if t is not None else LayerTransform())
        self._insert_layer(new, self._index_of(self._layers(), lyr))   # just above it

    def _move_current(self, delta: int):
        kind, lyr = self._current_target()
        if kind != "layer":
            return
        layers = self._layers()
        i = self._index_of(layers, lyr)
        j = i + delta
        if i < 0 or not (0 <= j < len(layers)):
            return
        layers[i], layers[j] = layers[j], layers[i]
        self._rebuild_list(select=lyr)
        self._schedule_composite()

    def _on_rows_reordered(self):
        """A row was dragged to a new place: reorder the stack to match."""
        vw = self.current_view()
        if vw is None:
            return
        kind, cur = self._current_target()
        order = []
        for i in range(self.list.count()):
            it = self.list.item(i)
            if it.data(_ROLE_KIND) == "layer":
                idx = it.data(_ROLE_INDEX)
                if isinstance(idx, int) and 0 <= idx < len(self._row_layers):
                    order.append(self._row_layers[idx])
        layers = self._layers(vw)
        if (len(order) == len(layers)
                and all(self._index_of(layers, L) >= 0 for L in order)
                and any(a is not b for a, b in zip(order, layers))):
            layers[:] = order
            self._schedule_composite()
        # Rebuilt either way: the base row goes back to the bottom.
        self._rebuild_list(select=cur if kind == "layer" else ("base" if kind == "base" else None))

    def _delete_selected(self):
        vw = self.current_view()
        if vw is None:
            return
        doomed = self._selected_layers()
        if not doomed:
            return
        layers = self._layers(vw)
        first = min(self._index_of(layers, L) for L in doomed)
        keep = [L for L in layers if all(L is not d for d in doomed)]
        layers[:] = keep
        self._rewatch(vw)
        if not keep:
            # Stack is empty — make sure the base view isn't left overridden.
            self._restore_base_view(vw)
        nxt = keep[min(first, len(keep) - 1)] if keep else "base"
        self._rebuild_list(select=nxt)
        self._schedule_composite()

    def _go_to_source(self, doc):
        """Bring up the view a layer comes from."""
        key = self._doc_key(doc)
        if key is None:
            return
        for sub in self.mw.mdi.subWindowList():
            w = sub.widget()
            if w is None or not sub.isVisible() or not hasattr(w, "_effective_title"):
                continue
            if self._doc_key(self._real_doc(w)) == key:
                self.mw.mdi.setActiveSubWindow(sub)
                return

    def _source_view_open(self, doc) -> bool:
        key = self._doc_key(doc)
        return key is not None and any(
            self._doc_key(self._real_doc(w)) == key for w in self._all_subwindows())

    def _show_context_menu(self, pos: QPoint):
        it = self.list.itemAt(pos)
        if it is not None and not it.isSelected():
            self.list.setCurrentItem(it)
        kind, lyr = self._current_target()
        m = QMenu(self)
        if kind == "layer":
            row = self.list.currentRow()
            a = m.addAction(self.tr("Hide Layer") if lyr.visible else self.tr("Show Layer"))
            a.triggered.connect(lambda: self._toggle_visible_row(row))
            src = getattr(lyr, "src_doc", None)
            a = m.addAction(self.tr("Go to Source View"))
            a.setEnabled(src is not None and self._source_view_open(src))
            a.triggered.connect(lambda: self._go_to_source(src))
            m.addSeparator()
            m.addAction(self.tr("Duplicate Layer"), self._duplicate_layer)
            a = m.addAction(self.tr("Move Up"), lambda: self._move_current(-1))
            a.setEnabled(self.btn_up.isEnabled())
            a = m.addAction(self.tr("Move Down"), lambda: self._move_current(+1))
            a.setEnabled(self.btn_down.isEnabled())
            m.addSeparator()
            m.addAction(_rt("Transform…"), self._edit_transform_current)
            a = m.addAction(self.tr("Reset Transform"), self._reset_transform_current)
            a.setEnabled(not _is_identity_transform(getattr(lyr, "transform", None)))
            a = m.addAction(self.tr("Remove Mask"), lambda: self.mask_combo.setCurrentIndex(0))
            a.setEnabled(getattr(lyr, "mask_doc", None) is not None)
            m.addSeparator()
            a = m.addAction(self.tr("Merge Selected → Single Layer"),
                            self._merge_selected_to_single_layer)
            a.setEnabled(len(self._selected_layers()) >= 2)
            m.addAction(self.tr("Delete Layer"), self._delete_selected)
            m.addSeparator()
        if self.current_view() is not None:
            m.addMenu(self._add_menu)
            a = m.addAction(self.tr("Clear All Layers"), self._clear_layers)
            a.setEnabled(bool(self._layers()))
        if not m.isEmpty():
            m.exec(self.list.viewport().mapToGlobal(pos))
        m.deleteLater()

    # ─────────────────────────────────────────────────────────
    # Merge / push operations  (use cached composite)
    # ─────────────────────────────────────────────────────────

    def _status(self, text: str):
        try:
            self.mw.statusBar().showMessage(text, 6000)
        except Exception:
            pass

    def _get_composite_for_push(self) -> Optional[np.ndarray]:
        """A fresh full-resolution composite of the current stack."""
        if not self.current_view():
            return None
        self._run_composite()                   # synchronous — called directly
        return self._cached_composite

    def _merge_and_push(self):
        vw = self.current_view()
        if not vw: return
        layers = list(getattr(vw, "_layers", []) or [])
        if not layers:
            point_at(self.btn_add, self.tr(
                "There are no layers yet. Click Add Layer, or drag an image's ⧉ tab onto the layer list."))
            return
        try:
            base_doc = getattr(vw, "document", None)
            if base_doc is None or getattr(base_doc, "image", None) is None:
                QMessageBox.warning(self, self.tr("Layers"), self.tr("No base image for this view."))
                return
            merged = self._get_composite_for_push()
            if merged is None:
                QMessageBox.warning(self, self.tr("Layers"), self.tr("Composite failed."))
                return
            # Mono base and all-mono layers: the composite is 3 identical
            # channels (the canvas needs RGB); keep the document mono.
            merged = collapse_mono_composite(merged, base_doc.image)
            meta = dict(getattr(base_doc, "metadata", {}) or {})
            meta["step_name"] = "Layers Merge"
            meta["is_mono"] = (merged.ndim == 2 or (merged.ndim == 3 and merged.shape[-1] == 1))
            base_doc.apply_edit(merged.copy(), metadata=meta, step_name="Layers Merge")
            vw._layers      = []
            vw._base_levels = None
            self._rewatch(vw)
            self._cached_composite = None
            self._rebuild_list()
            # Tell the view to re-render normally now (no composite active)
            try: vw._render(rebuild=True)
            except Exception: pass
            self._status(self.tr("Merged visible layers and pushed to the current view."))
        except Exception as ex:
            print("[LayersDock] merge error:", ex)
            QMessageBox.critical(self, self.tr("Layers"), self.tr("Merge failed:\n{0}").format(ex))

    def _merge_to_new_doc(self):
        vw = self.current_view()
        if not vw: return
        if not getattr(vw, "_layers", []):
            point_at(self.btn_add, self.tr(
                "There are no layers yet. Click Add Layer, or drag an image's ⧉ tab onto the layer list."))
            return
        try:
            base_doc = getattr(vw, "document", None)
            if base_doc is None or getattr(base_doc, "image", None) is None:
                QMessageBox.warning(self, self.tr("Layers"), self.tr("No base image for this view."))
                return
            merged = self._get_composite_for_push()
            if merged is None:
                QMessageBox.warning(self, self.tr("Layers"), self.tr("Composite failed."))
                return
            # Keep a mono image mono: see _merge_and_push.
            merged = collapse_mono_composite(merged, base_doc.image)
            self._push_merged_as_new_doc(base_doc, merged)
            self._status(self.tr("Merged visible layers and created a new document."))
        except Exception as ex:
            print("[LayersDock] merge_to_new_doc error:", ex)
            QMessageBox.critical(self, self.tr("Layers"), self.tr("Merge failed:\n{0}").format(ex))

    def _merge_selected_to_single_layer(self):
        vw = self.current_view()
        if not vw: return
        layers = list(getattr(vw, "_layers", []) or [])
        if not layers:
            point_at(self.btn_add, self.tr(
                "There are no layers yet. Click Add Layer, or drag an image's ⧉ tab onto the layer list."))
            return
        sel = self._selected_layer_indices()
        if len(sel) < 2:
            point_at(self.list, self.tr(
                "Ctrl+click or Shift+click two or more layers in this list, then merge them."))
            return
        try:
            base_doc = getattr(vw, "document", None)
            if base_doc is None or getattr(base_doc, "image", None) is None:
                QMessageBox.warning(self, self.tr("Layers"), self.tr("No base image.")); return
            base_img     = base_doc.image
            i0, i1       = sel[0], sel[-1]
            layers_above = layers[:i0]
            layers_sel   = layers[i0:i1+1]
            layers_below = layers[i1+1:]
            under        = composite_stack(base_img, layers_below)
            baked        = composite_stack(under, layers_sel)
            merged_layer = ImageLayer(
                name=f"Merged ({len(layers_sel)})",
                pixels=baked.astype(np.float32, copy=False),
                visible=True, opacity=1.0, mode="Normal",
            )
            merged_layer.mask_doc = None; merged_layer.mask_use_luma = True
            vw._layers = layers_above + [merged_layer] + layers_below
            self._rewatch(vw)
            self._rebuild_list(select=merged_layer)
            self._schedule_composite()
            self._status(self.tr("Merged {0} layers into one.").format(len(layers_sel)))
        except Exception as ex:
            print("[LayersDock] merge_selected error:", ex)
            QMessageBox.critical(self, self.tr("Layers"), self.tr("Merge Selected failed:\n{0}").format(ex))

    def _push_merged_as_new_doc(self, base_doc, arr: np.ndarray):
        dm = getattr(self.mw, "docman", None)
        if not dm or not hasattr(dm, "open_array"):
            return
        try:
            vw   = self.current_view()
            base = ""
            if vw and hasattr(vw, "_effective_title"):
                base = (vw._effective_title() or "").strip()
            if not base:
                dn = getattr(base_doc, "display_name", None)
                base = (dn() if callable(dn) else (dn or "Untitled"))
            title = base if base.endswith("_merged") else f"{base}_merged"
            meta  = dict(getattr(base_doc, "metadata", {}) or {})
            meta.update({"bit_depth": "32-bit floating point",
                         "is_mono": (arr.ndim == 2 or (arr.ndim == 3 and arr.shape[-1] == 1)),
                         "source": "Layers Merge", "step_name": "Layers Merge"})
            newdoc = dm.open_array(arr.astype(np.float32, copy=False), metadata=meta, title=title)
            if hasattr(self.mw, "_spawn_subwindow_for"):
                self.mw._spawn_subwindow_for(newdoc)
        except Exception as ex:
            print("[LayersDock] _push_merged_as_new_doc:", ex)

    def _clear_layers(self):
        vw = self.current_view()
        if not vw: return
        n = len(getattr(vw, "_layers", None) or [])
        if n == 0:
            return
        if n > 1:
            # No undo for the layer stack: its blend modes, opacities and masks go too.
            from setiastro.saspro.widgets.action_prompt import Action, ask_action
            if ask_action(
                self, self.tr("Clear All Layers"),
                self.tr("Remove all {0} layers from this view?\n"
                        "Their source views stay open.").format(n), [
                    Action("clear", self.tr("Remove All Layers"), "risky",
                           self.tr("Drops every layer with its settings. This can't be undone.")),
                ], icon="question", cancel_label=self.tr("Keep Layers"),
            ) != "clear":
                return
        vw._layers = []
        self._rewatch(vw)
        self._cached_composite = None
        self._rebuild_list()
        # Restore the base view to its true pixels (drop any preview override).
        self._restore_base_view(vw)
        try: vw._render(rebuild=True)
        except Exception: pass
        self._schedule_composite()

    # ─────────────────────────────────────────────────────────
    # Drag and drop
    # ─────────────────────────────────────────────────────────

    def dragEnterEvent(self, e: QDragEnterEvent):
        md = e.mimeData()
        if md.hasFormat(MIME_VIEWSTATE) or md.hasFormat(MIME_MASK):
            e.acceptProposedAction()
        else:
            e.ignore()

    def dragMoveEvent(self, e):
        self.dragEnterEvent(e)

    def dropEvent(self, e: QDropEvent):
        """A view dropped anywhere on the dock but the list: a layer on top,
        or (Shift+drag) a mask for the selected layer."""
        md = e.mimeData()
        fmt = MIME_MASK if md.hasFormat(MIME_MASK) else (
            MIME_VIEWSTATE if md.hasFormat(MIME_VIEWSTATE) else None)
        if fmt is None or self.current_view() is None:
            e.ignore()
            return
        payload = bytes(md.data(fmt))
        e.acceptProposedAction()
        row = -1 if fmt == MIME_MASK else 0
        QTimer.singleShot(0, lambda: self._handle_drop_payload(fmt, payload, row))

    def _handle_drop_payload(self, fmt: str, payload, row: int):
        """A view dropped on the dock. MIME_VIEWSTATE: add it as a layer at
        `row` (0 = top). MIME_MASK: make it the mask of the layer at `row`
        (-1 = the selected layer)."""
        vw = self.current_view()
        if vw is None:
            return
        try:
            st = json.loads(bytes(payload).decode("utf-8"))
        except Exception as ex:
            print("[LayersDock] drop: bad payload:", ex)
            return
        doc = self._resolve_doc_from_state(st)
        if doc is None:
            print("[LayersDock] drop: the dropped view's document is gone")
            return
        if fmt == MIME_VIEWSTATE:
            self._add_layer_from_doc(doc, index=max(0, row))
            return

        layers = self._layers(vw)
        if not layers:
            point_at(self.btn_add, self.tr(
                "Add a layer first (Add Layer, or drag an image's ⧉ tab onto the list), then "
                "Shift+drag the mask image's ⧉ tab onto that layer."))
            return
        if 0 <= row < len(self._row_layers):
            L = self._row_layers[row]
        else:
            kind, cur = self._current_target()
            L = cur if kind == "layer" else layers[0]
        L.mask_doc = doc
        L.mask_use_luma = True          # the dropped view's image is the mask
        L.mask_invert = bool(st.get("invert", False))
        try: L.mask_feather = float(st.get("feather", 0.0) or 0.0)
        except Exception: L.mask_feather = 0.0
        self._rewatch(vw)
        self._rebuild_list(select=L)
        self._schedule_composite()

    # ─────────────────────────────────────────────────────────
    # Doc resolution helpers
    # ─────────────────────────────────────────────────────────

    def _resolve_doc_ptr(self, ptr: int):
        try:
            for d in self.docman.all_documents():
                if id(d) == ptr:
                    return d
        except Exception:
            pass
        return None

    def _resolve_doc_from_state(self, st):
        if isinstance(st, int):
            return self._resolve_doc_ptr(st)
        if not isinstance(st, dict):
            return None
        for uid_key in ("doc_uid", "base_doc_uid"):
            uid = st.get(uid_key)
            if uid and hasattr(self.docman, "get_document_by_uid"):
                d = self.docman.get_document_by_uid(uid)
                if d is not None:
                    return d
        ptr = st.get("doc_ptr") or st.get("mask_doc_ptr")
        if isinstance(ptr, int):
            d = self._resolve_doc_ptr(ptr)
            if d is not None:
                return d
        fp = (st.get("file_path") or "").strip()
        if fp:
            try:
                for d in self.docman.all_documents():
                    if (getattr(d, "metadata", {}) or {}).get("file_path") == fp:
                        return d
            except Exception:
                pass
        return None
