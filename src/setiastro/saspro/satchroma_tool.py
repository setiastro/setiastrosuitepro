# ============================================================
#  ____  _         _____           _ _    _ _
# / ___|| |    __ |_   _|__   ___ | | | _(_) |_
# \___ \| |   / _` || |/ _ \ / _ \| | |/ / | __|
#  ___) | |__| (_| || | (_) | (_) | |   <| | |_
# |____/|_____\__,_||_|\___/ \___/|_|_|\_\_|\__|
#
#  Saturation / Chroma Tool  (SatChroma)
#  src/setiastro/saspro/satchroma_tool.py
#
#  Hue-selective saturation (HSV) and chroma (Lab) adjustment
#  using a draggable PCHIP spline curve over the hue wheel.
#  End control points are linked to wrap seamlessly at 0°/360°.
#  Preview uses an embedded split-view widget — never touches
#  the document image until Apply is clicked.
#
#  Part of Seti Astro Suite Pro
#  Copyright © 2025 Franklin Marek  |  www.setiastro.com
#  All rights reserved.
# ============================================================
from __future__ import annotations

from setiastro.saspro.widgets.preview_zoom import PreviewZoomBar, preview_ratio, zoom_step
import math
from typing import List, Optional, Tuple

import numpy as np
from PyQt6.QtGui import (
    QColor, QFont, QImage, QLinearGradient, QPainter, QPainterPath,
    QPen, QBrush, QPixmap, QIcon,
)
from PyQt6.QtCore import (
    QPoint, QPointF, QRectF, QSettings, QSize, Qt, QTimer, QThread, QObject, pyqtSignal,
)
from PyQt6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFrame,
    QHBoxLayout, QLabel, QMessageBox, QPushButton,
    QSizePolicy, QSlider, QSplitter, QVBoxLayout, QWidget,
)
from setiastro.saspro.widgets.factory_reset import (
    make_reset_button, snapshot_controls, restore_controls)
from setiastro.saspro.widgets.theme_colors import soft_text
from setiastro.saspro.tool_cores.satchroma import (   # noqa: F401  (the processing moved to the core)
    Y_MIN, Y_MAX, Y_NEUT, N_CURVE, _DEFAULT_POINTS, _pchip_lut,
    _apply_saturation_hsv, _apply_chroma_lab)

# ─────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────

DEBOUNCE_MS = 180
MAX_PREVIEW = 1200    # max pixel dimension for the preview ROI

_HUE_STOPS = [
    (0.000, "#ff0000"), (0.167, "#ffff00"), (0.333, "#00ff00"),
    (0.500, "#00ffff"), (0.667, "#0000ff"), (0.833, "#ff00ff"),
    (1.000, "#ff0000"),
]



from setiastro.saspro.console_lines import _describe_satchroma   # noqa: F401  (Qt-free, shared with the tool core)


def _mask_name(doc, mid) -> Optional[str]:
    try:
        layer = (getattr(doc, "masks", {}) or {}).get(mid) if mid else None
        return (getattr(layer, "name", None) or "mask") if layer is not None else None
    except Exception:
        return None


# ─────────────────────────────────────────────────────────────
# numpy → QPixmap helper  (32-bit float RGB → 8-bit QPixmap)
# ─────────────────────────────────────────────────────────────

def _arr_to_pixmap(arr: np.ndarray) -> QPixmap:
    """Convert float32 H×W×3 [0,1] array to QPixmap."""
    rgb8 = np.clip(arr[:, :, :3] * 255.0, 0, 255).astype(np.uint8)
    h, w = rgb8.shape[:2]
    img  = QImage(rgb8.tobytes(), w, h, w * 3, QImage.Format.Format_RGB888)
    return QPixmap.fromImage(img)


# ─────────────────────────────────────────────────────────────
# Split-preview widget
# ─────────────────────────────────────────────────────────────

class _SplitPreviewWidget(QWidget):
    """
    Side-by-side before/after preview with a draggable vertical split line.
    Left  = before (original)
    Right = after  (processed)
    Supports mouse-wheel zoom and click-drag pan. Auto-fits to the widget
    size until the user manually zooms or pans, after which the view is
    left alone across preview refreshes (via set_after()). Double-click
    anywhere off the split line to snap back to fit.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(300, 200)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMouseTracking(True)

        self._before: Optional[QPixmap] = None
        self._after:  Optional[QPixmap] = None
        self._split   = 0.5
        self._dragging_split = False
        self._zoom    = 1.0
        self._offset  = QPoint(0, 0)
        self._panning = False
        self._pan_start_mouse  = QPoint()
        self._pan_start_offset = QPoint()
        self._fit_mode = True   # True until the user manually zooms/pans

    def set_images(self, before: QPixmap, after: QPixmap):
        """Load a new baseline image pair — resets to fit."""
        self._before = before
        self._after  = after
        self._fit_mode = True
        self._fit()
        self.update()

    def set_after(self, after: QPixmap):
        """Update only the after pixmap (before + current view stay put)."""
        self._after = after
        self.update()

    def reset_view(self):
        """Explicitly re-fit to the widget (e.g. from a 'Fit' button)."""
        self._fit_mode = True
        self._fit()
        self.update()

    def _fit(self):
        if self._before is None:
            return
        pw, ph = self._before.width(), self._before.height()
        ww, wh = self.width(), self.height()
        if pw <= 0 or ph <= 0 or ww <= 0 or wh <= 0:
            return
        scale = min(ww / pw, wh / ph)
        self._zoom   = scale
        self._offset = QPoint(
            int((ww - pw * scale) / 2),
            int((wh - ph * scale) / 2),
        )

    def _img_rect(self) -> QRectF:
        if self._before is None:
            return QRectF()
        pw = self._before.width()  * self._zoom
        ph = self._before.height() * self._zoom
        return QRectF(self._offset.x(), self._offset.y(), pw, ph)

    def _near_split(self, x: int) -> bool:
        r = self._img_rect()
        sx = r.left() + self._split * r.width()
        return abs(x - sx) < 6

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(25, 25, 28))

        if self._before is None:
            p.setPen(QColor(100, 100, 110))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                       self.tr("Open an image to see the preview."))
            p.end()
            return

        r = self._img_rect()
        split_x = r.left() + self._split * r.width()

        # Before (left)
        src_w = self._before.width()
        src_split = int(self._split * src_w)
        p.drawPixmap(
            QRectF(r.left(), r.top(), split_x - r.left(), r.height()),
            self._before,
            QRectF(0, 0, src_split, self._before.height()),
        )

        # After (right)
        if self._after is not None:
            after_src_w = self._after.width()
            after_split  = int(self._split * after_src_w)
            p.drawPixmap(
                QRectF(split_x, r.top(), r.right() - split_x, r.height()),
                self._after,
                QRectF(after_split, 0,
                       after_src_w - after_split, self._after.height()),
            )

        # Split line
        pen = QPen(QColor(255, 220, 60), 2)
        p.setPen(pen)
        p.drawLine(QPointF(split_x, r.top()), QPointF(split_x, r.bottom()))

        # Labels
        p.setFont(QFont("Segoe UI", 9))
        lbl_r = 60
        if split_x - r.left() > lbl_r + 4:
            p.setPen(QColor(200, 200, 200, 180))
            p.fillRect(QRectF(r.left() + 4, r.top() + 4, lbl_r, 18),
                       QColor(0, 0, 0, 100))
            p.drawText(QRectF(r.left() + 4, r.top() + 4, lbl_r, 18),
                       Qt.AlignmentFlag.AlignCenter, self.tr("Before"))
        if r.right() - split_x > lbl_r + 4:
            p.setPen(QColor(200, 200, 200, 180))
            p.fillRect(QRectF(r.right() - lbl_r - 4, r.top() + 4, lbl_r, 18),
                       QColor(0, 0, 0, 100))
            p.drawText(QRectF(r.right() - lbl_r - 4, r.top() + 4, lbl_r, 18),
                       Qt.AlignmentFlag.AlignCenter, self.tr("After"))
        p.end()

    def mousePressEvent(self, ev):
        x = int(ev.position().x())
        if self._near_split(x):
            self._dragging_split = True
        else:
            self._panning = True
            self._pan_start_mouse  = ev.position().toPoint()
            self._pan_start_offset = QPoint(self._offset)

    def mouseMoveEvent(self, ev):
        x = int(ev.position().x())
        if self._dragging_split:
            r = self._img_rect()
            if r.width() > 0:
                self._split = max(0.02, min(0.98,
                    (ev.position().x() - r.left()) / r.width()))
            self.update()
        elif self._panning:
            delta        = ev.position().toPoint() - self._pan_start_mouse
            self._offset = self._pan_start_offset + delta
            if delta.manhattanLength() > 3:
                self._fit_mode = False
            self.update()
        else:
            if self._near_split(x):
                self.setCursor(Qt.CursorShape.SplitHCursor)
            else:
                self.setCursor(Qt.CursorShape.OpenHandCursor)

    def mouseReleaseEvent(self, ev):
        self._dragging_split = False
        self._panning        = False

    def mouseDoubleClickEvent(self, ev):
        x = int(ev.position().x())
        if not self._near_split(x):
            self.reset_view()

    def wheelEvent(self, ev):
        dy = ev.pixelDelta().y() or ev.angleDelta().y()
        if dy == 0:
            return
        factor = 1.15 if dy > 0 else 1.0 / 1.15
        self.zoom_by(factor, ev.position().toPoint(), minimum=0.05, maximum=32.0)
        ev.accept()

    def zoom_by(self, factor, pos=None, *, minimum=1e-6, maximum=128.0):
        """Zoom around a viewport point, defaulting to its center."""
        old_zoom = self._zoom
        self._zoom = zoom_step(self._zoom, factor, minimum, maximum)
        self._fit_mode = False
        if pos is None:
            pos = self.rect().center()
        self._offset = QPoint(
            int(pos.x() - (pos.x() - self._offset.x()) * self._zoom / old_zoom),
            int(pos.y() - (pos.y() - self._offset.y()) * self._zoom / old_zoom),
        )
        self.update()

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        if self._before is not None and self._fit_mode:
            self._fit()
            self.update()

    def pan_by(self, delta):
        self._offset += delta
        self._fit_mode = False
        self.update()


# ─────────────────────────────────────────────────────────────
# Hue-curve canvas widget
# ─────────────────────────────────────────────────────────────

class HueCurveCanvas(QWidget):
    curve_changed = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(400, 220)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMouseTracking(True)
        self._pts: List[List[float]] = [list(p) for p in _DEFAULT_POINTS]
        self._drag_idx: Optional[int] = None
        self._hover_idx: Optional[int] = None
        self._pad = (38, 14, 12, 34)

    def _plot_rect(self) -> QRectF:
        pl, pt, pr, pb = self._pad
        return QRectF(pl, pt, self.width() - pl - pr, self.height() - pt - pb)

    def _to_px(self, h: float, m: float) -> QPointF:
        r = self._plot_rect()
        return QPointF(
            r.left() + h * r.width(),
            r.bottom() - (m - Y_MIN) / (Y_MAX - Y_MIN) * r.height(),
        )

    def _from_px(self, px: QPointF) -> Tuple[float, float]:
        r = self._plot_rect()
        h = max(0.0, min(1.0, (px.x() - r.left()) / r.width()))
        m = Y_MIN + (r.bottom() - px.y()) / r.height() * (Y_MAX - Y_MIN)
        return h, max(Y_MIN, min(Y_MAX, m))

    def _hit_test(self, pos: QPointF) -> Optional[int]:
        for i, (h, m) in enumerate(self._pts):
            if (self._to_px(h, m) - pos).manhattanLength() < 12:
                return i
        return None

    def get_points(self) -> List[Tuple[float, float]]:
        return [(p[0], p[1]) for p in self._pts]

    def set_points(self, pts: List[Tuple[float, float]]):
        self._pts = [list(p) for p in pts]
        self.update()

    def reset_points(self):
        self._pts = [list(p) for p in _DEFAULT_POINTS]
        self.curve_changed.emit()
        self.update()

    def build_lut(self) -> np.ndarray:
        return _pchip_lut(self.get_points())

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = self._plot_rect()
        p.fillRect(self.rect(), QColor(30, 30, 35))

        # Hue gradient strip
        strip_h = 12
        strip_r = QRectF(r.left(), r.bottom() + 4, r.width(), strip_h)
        grad = QLinearGradient(strip_r.left(), 0, strip_r.right(), 0)
        for stop, col in _HUE_STOPS:
            grad.setColorAt(stop, QColor(col))
        p.fillRect(strip_r, grad)
        p.setPen(QPen(QColor(70, 70, 70), 1))
        p.drawRect(strip_r)

        # Grid
        p.setPen(QPen(QColor(55, 55, 60), 1, Qt.PenStyle.DotLine))
        for m in [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]:
            py = self._to_px(0, m).y()
            p.drawLine(QPointF(r.left(), py), QPointF(r.right(), py))
        for i in range(7):
            px = self._to_px(i / 6.0, Y_MIN).x()
            p.drawLine(QPointF(px, r.top()), QPointF(px, r.bottom()))

        # Axis labels
        p.setPen(QColor(130, 130, 140))
        p.setFont(QFont("Segoe UI", 8))
        hue_lbls = ["0°", "60°", "120°", "180°", "240°", "300°", "360°"]
        for i, lbl in enumerate(hue_lbls):
            px = self._to_px(i / 6.0, Y_MIN).x()
            p.drawText(QRectF(px - 18, r.bottom() + 17, 36, 14),
                       Qt.AlignmentFlag.AlignHCenter, lbl)
        for m in [0.0, 1.0, 2.0, 3.0]:
            py = self._to_px(0, m).y()
            p.drawText(QRectF(0, py - 8, r.left() - 3, 16),
                       Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                       f"{m:.0f}×")

        # Neutral line
        p.setPen(QPen(QColor(90, 160, 90, 120), 1, Qt.PenStyle.DashLine))
        ny = self._to_px(0, Y_NEUT).y()
        p.drawLine(QPointF(r.left(), ny), QPointF(r.right(), ny))

        # Border
        p.setPen(QPen(QColor(75, 75, 85), 1))
        p.drawRect(r)

        # Spline
        lut  = self.build_lut()
        path = QPainterPath()
        first = True
        step  = max(1, len(lut) // 512)
        for i in range(0, len(lut), step):
            pt = self._to_px(i / (len(lut) - 1), float(lut[i]))
            if first:
                path.moveTo(pt); first = False
            else:
                path.lineTo(pt)
        p.setPen(QPen(QColor(255, 220, 60), 2))
        p.drawPath(path)

        # Control points
        for i, (h, m) in enumerate(self._pts):
            pt      = self._to_px(h, m)
            linked  = (i == 0 or i == len(self._pts) - 1)
            hovered = (i == self._hover_idx)
            drag    = (i == self._drag_idx)
            if drag:
                oc, ic, ro, ri = QColor(255,255,80), QColor(255,200,0), 9, 5
            elif hovered:
                oc, ic, ro, ri = QColor(200,200,255), QColor(160,160,255), 8, 4
            elif linked:
                oc, ic, ro, ri = QColor(255,120,80), QColor(220,80,40), 7, 3
            else:
                oc, ic, ro, ri = QColor(200,200,200), QColor(255,255,255), 7, 3
            p.setPen(QPen(oc, 2)); p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(pt, ro, ro)
            p.setBrush(QBrush(ic)); p.setPen(Qt.PenStyle.NoPen)
            p.drawEllipse(pt, ri, ri)
            if drag or hovered:
                lbl = f"{h*360:.0f}°  ×{m:.2f}"
                p.setPen(QColor(255,240,180))
                p.setFont(QFont("Segoe UI", 8))
                tx = min(pt.x() + 10, self.width() - 72)
                ty = max(pt.y() - 14, 4)
                p.drawText(QRectF(tx, ty, 70, 14), Qt.AlignmentFlag.AlignLeft, lbl)
        p.end()

    def mousePressEvent(self, ev):
        if ev.button() != Qt.MouseButton.LeftButton:
            return
        pos = QPointF(ev.position())
        idx = self._hit_test(pos)
        if idx is not None:
            self._drag_idx = idx
        else:
            h, m = self._from_px(pos)
            ins  = 1
            for i, (ph, _) in enumerate(self._pts[1:-1], start=1):
                if ph < h: ins = i + 1
            self._pts.insert(ins, [h, m])
            self._drag_idx = ins
            self.curve_changed.emit()
        self.update()

    def mouseMoveEvent(self, ev):
        pos = QPointF(ev.position())
        if self._drag_idx is not None:
            h, m = self._from_px(pos)
            idx  = self._drag_idx
            if idx == 0:
                self._pts[0][1] = m; self._pts[-1][1] = m
            elif idx == len(self._pts) - 1:
                self._pts[-1][1] = m; self._pts[0][1] = m
            else:
                xlo = self._pts[idx-1][0] + 0.002
                xhi = self._pts[idx+1][0] - 0.002
                if xlo < xhi:
                    self._pts[idx][0] = max(xlo, min(xhi, h))
                    self._pts[idx][1] = m
                else:
                    # neighbours too close to move horizontally — only allow vertical
                    self._pts[idx][1] = m
            self.curve_changed.emit()
            self.update()
        else:
            new_hover = self._hit_test(pos)
            if new_hover != self._hover_idx:
                self._hover_idx = new_hover
                self.update()
            r = self._plot_rect()
            if new_hover is not None:
                self.setCursor(Qt.CursorShape.SizeAllCursor)
            elif r.contains(pos):
                self.setCursor(Qt.CursorShape.CrossCursor)
            else:
                self.unsetCursor()

    def mouseReleaseEvent(self, ev):
        if ev.button() == Qt.MouseButton.LeftButton:
            self._drag_idx = None
            self.update()

    def mouseDoubleClickEvent(self, ev):
        pos = QPointF(ev.position())
        idx = self._hit_test(pos)
        if idx is not None and 0 < idx < len(self._pts) - 1:
            self._pts.pop(idx)
            self._hover_idx = None
            self.curve_changed.emit()
            self.update()

    def contextMenuEvent(self, ev):
        from PyQt6.QtWidgets import QMenu
        pos = QPointF(ev.pos())
        idx = self._hit_test(pos)
        menu = QMenu(self)
        if idx is not None and 0 < idx < len(self._pts) - 1:
            menu.addAction(self.tr("Delete point")).triggered.connect(
                lambda: self._delete_point(idx))
        menu.addAction(self.tr("Reset curve")).triggered.connect(self.reset_points)
        menu.exec(ev.globalPos())

    def _delete_point(self, idx: int):
        if 0 < idx < len(self._pts) - 1:
            self._pts.pop(idx)
            self.curve_changed.emit()
            self.update()

class _SatChromaApplyWorker(QObject):
    """Runs the full-resolution SatChroma processing off the GUI thread."""
    finished = pyqtSignal(bool, str, object)  # ok, error_message, result_array

    def __init__(self, source: np.ndarray, preset: dict,
                 mask: Optional[np.ndarray] = None):
        super().__init__()
        self._source = source
        self._preset = preset
        self._mask   = mask

    def run(self):
        try:
            from setiastro.saspro.ops.tool_registry import ToolContext
            from setiastro.saspro.tool_cores.satchroma import SPEC
            if self._source.ndim != 3 or self._source.shape[2] < 3:
                # the dialog's _apply refuses mono with a translated message first
                raise ValueError("SatChroma needs a colour (RGB) image.")
            img3 = self._source[:, :, :3]
            out = SPEC.core(img3, self._preset, ToolContext())

            if self._mask is not None:
                m = self._mask
                if m.ndim == 2:
                    m = m[:, :, None]
                out = (m * out + (1.0 - m) * img3).astype(np.float32)

            out = np.clip(out, 0.0, 1.0).astype(np.float32)

            if self._source.ndim == 3 and self._source.shape[2] == 4:
                out = np.concatenate([out, self._source[:, :, 3:4]], axis=2)

            self.finished.emit(True, "", out)
        except Exception as e:
            import traceback
            self.finished.emit(False, f"{e}\n\n{traceback.format_exc()}", None)

# ─────────────────────────────────────────────────────────────
# Main dialog
# ─────────────────────────────────────────────────────────────

class SatChromaTool(QDialog):
    """
    Hue-selective Saturation / Chroma adjustment tool.

    Preview is rendered into an embedded split-view widget using a
    downsampled ROI of the source image — the document is never
    touched until Apply is clicked.
    """

    def __init__(self, doc_manager=None, document=None, parent=None):
        super().__init__(parent)
        self.docman   = doc_manager
        self.document = document
        self.settings = QSettings("SetiAstro", "SASpro")

        self.setWindowTitle(self.tr("Saturation / Chroma Tool"))
        self.setWindowFlag(Qt.WindowType.Window, True)
        self.setModal(False)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self.resize(1000, 620)

        # Debounce timer for live preview
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(DEBOUNCE_MS)
        self._preview_timer.timeout.connect(self._update_preview)

        # Source image: full-res float32 RGB, never modified here
        self._source: Optional[np.ndarray] = None
        # Downsampled ROI for preview (keeps things fast)
        self._preview_src: Optional[np.ndarray] = None
        self._before_px:   Optional[QPixmap]    = None
        self._apply_thread: Optional[QThread] = None
        self._apply_worker: Optional[_SatChromaApplyWorker] = None
        self._build_ui()
        # Factory defaults for Reset: controls plus the hue curve. Live
        # preview is a preview preference, so Reset leaves it alone.
        self._factory = snapshot_controls(self, exclude=(self.chk_live,))
        self._factory_points = self.canvas.get_points()
        self._restore_geometry()

        if document is not None and getattr(document, "image", None) is not None:
            self._load_source(np.asarray(document.image, dtype=np.float32).copy())

    # ── source setup ─────────────────────────────────────────

    def _load_source(self, img: np.ndarray):
        """Store full-res source and build the downsampled preview buffer."""
        self._source = img

        # Ensure RGB
        if img.ndim == 2:
            img3 = np.stack([img, img, img], axis=-1)
        elif img.ndim == 3 and img.shape[2] == 1:
            img3 = np.repeat(img, 3, axis=2)
        elif img.ndim == 3 and img.shape[2] >= 3:
            img3 = img[:, :, :3]
        else:
            img3 = img

        # Downsample for preview
        h, w = img3.shape[:2]
        scale = min(1.0, MAX_PREVIEW / max(h, w, 1))
        if scale < 1.0:
            nh, nw = int(h * scale), int(w * scale)
            try:
                import cv2
                prev = cv2.resize(img3, (nw, nh), interpolation=cv2.INTER_AREA)
            except ImportError:
                yi = np.linspace(0, h-1, nh).astype(np.int32)
                xi = np.linspace(0, w-1, nw).astype(np.int32)
                prev = img3[yi][:, xi]
        else:
            prev = img3.copy()

        self._preview_src = prev.astype(np.float32)
        self._before_px   = _arr_to_pixmap(self._preview_src)

        # Reset zoom/pan exactly once, for this new baseline image.
        self.preview.set_images(self._before_px, self._before_px)
        self._update_preview()

    # ── UI ────────────────────────────────────────────────────
    def _build_ui(self):
        root = QHBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(6)

        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        splitter.setChildrenCollapsible(False)
        root.addWidget(splitter, 1)

        # ── Left column: mode, curve, controls ────────────────────
        left = QWidget(self)
        left_lay = QVBoxLayout(left)
        left_lay.setContentsMargins(0, 0, 0, 0)
        left_lay.setSpacing(5)

        mode_row = QHBoxLayout()
        tip_mode = self.tr(
            "Saturation (HSV) scales color purity; quick, but big boosts can shift "
            "hue and brightness. Chroma (CIE Lab) scales color strength while "
            "keeping each pixel's hue and lightness.")
        lbl_mode = QLabel(self.tr("Mode:"))
        lbl_mode.setToolTip(tip_mode)
        mode_row.addWidget(lbl_mode)
        self.combo_mode = QComboBox(self)
        self.combo_mode.addItems(["Saturation  (HSV)", "Chroma  (CIE Lab)"])
        self.combo_mode.setToolTip(tip_mode)
        self.combo_mode.currentIndexChanged.connect(self._on_changed)
        mode_row.addWidget(self.combo_mode, 1)
        left_lay.addLayout(mode_row)

        lbl_curve_help = QLabel(self.tr(
            "On the hue curve below: drag a point up to boost that hue's color, "
            "down to mute it, sideways to move it along the hue strip. Click empty "
            "space to add a point; double-click or right-click a point to delete "
            "it. The two red end points move together."
        ), self)
        lbl_curve_help.setWordWrap(True)
        soft_text(lbl_curve_help, "font-size: 10px;")
        left_lay.addWidget(lbl_curve_help)

        self.canvas = HueCurveCanvas(self)
        self.canvas.setToolTip(self.tr(
            "Left to right is hue (0-360°, colors in the strip below); height is "
            "that hue's color multiplier: 1× = no change, 0 = gray, up to 3×. "
            "Right-click for Delete point and Reset curve."))
        self.canvas.curve_changed.connect(self._on_changed)
        left_lay.addWidget(self.canvas, 1)

        str_row = QHBoxLayout()
        tip_str = self.tr(
            "Multiplies the whole curve: 1.00 uses it as drawn, 2.00 doubles every "
            "hue's multiplier, 0 removes all color. The result is capped at 3×.")
        lbl_str = QLabel(self.tr("Global strength:"))
        lbl_str.setToolTip(tip_str)
        str_row.addWidget(lbl_str)
        self.sld_strength = QSlider(Qt.Orientation.Horizontal, self)
        self.sld_strength.setRange(0, 300)
        self.sld_strength.setValue(100)
        self.sld_strength.setToolTip(tip_str)
        self.spin_strength = QDoubleSpinBox(self)
        self.spin_strength.setToolTip(tip_str)
        self.spin_strength.setRange(0.0, 3.0)
        self.spin_strength.setSingleStep(0.05)
        self.spin_strength.setValue(1.0)
        self.spin_strength.setDecimals(2)
        self.spin_strength.setFixedWidth(64)
        self.sld_strength.valueChanged.connect(
            lambda v: self.spin_strength.setValue(v / 100.0))
        self.spin_strength.valueChanged.connect(
            lambda v: self.sld_strength.setValue(int(v * 100)))
        self.spin_strength.valueChanged.connect(self._on_changed)
        self.sld_strength.valueChanged.connect(self._on_changed)   

        btn_reset = QPushButton(self.tr("Reset Curve"))
        btn_reset.setFixedWidth(88)
        btn_reset.setToolTip(self.tr(
            "Return every hue to 1× (no change). Mode and Global strength are kept."))
        btn_reset.clicked.connect(self.canvas.reset_points)

        str_row.addWidget(self.sld_strength, 1)
        str_row.addWidget(self.spin_strength)
        str_row.addWidget(btn_reset)
        left_lay.addLayout(str_row)

        opt_row = QHBoxLayout()
        self.chk_mask = QCheckBox(self.tr("Respect active mask"), self)
        self.chk_mask.setChecked(True)
        self.chk_mask.setToolTip(self.tr(
            "When the image has an active mask, change only the masked (white) "
            "areas; black areas keep their original color. No effect without a mask."))
        self.chk_live = QCheckBox(self.tr("Live preview"), self)
        self.chk_live.setChecked(True)
        self.chk_live.setToolTip(self.tr(
            "Update the preview automatically shortly after each change. Turn off "
            "to update it only when you click Preview."))
        self.chk_live.toggled.connect(self._on_live_toggled)

        self.btn_prev = QPushButton(self.tr("Preview"))
        self.btn_prev.setToolTip(self.tr(
            "Update the preview now with the current settings (for use when Live "
            "preview is off)."))
        self.btn_prev.clicked.connect(self._update_preview)

        opt_row.addWidget(self.chk_mask)
        opt_row.addStretch(1)
        opt_row.addWidget(self.chk_live)
        opt_row.addWidget(self.btn_prev)
        left_lay.addLayout(opt_row)

        self.lbl_status = QLabel(self.tr("Ready."), self)
        self.lbl_status.setStyleSheet("color: #777; font-size: 10px;")
        left_lay.addWidget(self.lbl_status)

        line = QFrame(self)
        line.setFrameShape(QFrame.Shape.HLine)
        line.setStyleSheet("color: rgba(255,255,255,18);")
        left_lay.addWidget(line)

        btn_row = QHBoxLayout()
        self.btn_apply = QPushButton(self.tr("Apply to Document"))
        self.btn_apply.setDefault(True)
        self.btn_apply.setToolTip(self.tr(
            "Process the full-resolution image (the preview is a reduced copy) and "
            "add the result as an undoable step. The dialog stays open."))
        self.btn_apply.clicked.connect(self._apply)
        self.btn_cancel = QPushButton(self.tr("Cancel"))
        self.btn_cancel.clicked.connect(self.close)
        self.btn_reset = make_reset_button(self)
        self.btn_reset.clicked.connect(self._reset_to_factory)
        btn_row.addStretch(1)
        btn_row.addWidget(self.btn_apply)
        btn_row.addWidget(self.btn_reset)
        btn_row.addWidget(self.btn_cancel)
        left_lay.addLayout(btn_row)

        # ── Drag-to-canvas grip (PI-style "new instance") ─────────────────
        # Reuses the dialog's existing get_preset() as the single source of
        # truth — same dict _remember_last_headless_command and the headless
        # apply_satchroma_headless already use.
        # Deferred import avoids any shortcuts.py <-> satchroma_tool cycle.
        from setiastro.saspro.shortcuts import PresetDragHandle
        from setiastro.saspro.help_support import make_help_button
        try:
            from setiastro.saspro.resources import satchroma_path
            _sc_icon = QIcon(satchroma_path)
        except Exception:
            _sc_icon = QIcon()

        drag_row = QHBoxLayout()
        drag_row.setContentsMargins(0, 0, 0, 0)
        self.preset_drag_handle = PresetDragHandle(
            "satchroma",
            self.get_preset,
            icon=_sc_icon,
            tooltip=self.tr(
                "Drag to the canvas to create a SatChroma shortcut with the\n"
                "current mode, curve, strength, and mask setting.\n"
                "Drop directly on an image to apply them headlessly."
            ),
            parent=self,
        )
        drag_row.addWidget(self.preset_drag_handle)
        drag_row.addStretch(1)
        self.btn_help = make_help_button("satchroma", self)
        drag_row.addWidget(self.btn_help)
        left_lay.addLayout(drag_row)

        splitter.addWidget(left)

        # ── Right column: preview ─────────────────────────────────
        right = QWidget(self)
        right_lay = QVBoxLayout(right)
        right_lay.setContentsMargins(0, 0, 0, 0)
        right_lay.setSpacing(4)

        prev_hdr_row = QHBoxLayout()
        prev_hdr = QLabel(self.tr("Preview"), self)
        prev_hdr.setStyleSheet("color: #999; font-size: 10px; font-weight: bold;")
        prev_hdr_row.addWidget(prev_hdr)
        prev_hdr_row.addStretch(1)
        zoom_position = prev_hdr_row, prev_hdr_row.count()
        right_lay.addLayout(prev_hdr_row)

        self.preview = _SplitPreviewWidget(self)
        self.preview.setToolTip(self.tr(
            "Left of the yellow line is before, right is after. Drag the yellow "
            "line to move the split; drag elsewhere to pan, wheel to zoom, "
            "double-click to fit."))
        right_lay.addWidget(self.preview, 1)

        lbl_prev_help = QLabel(self.tr(
            "Drag the yellow line on the preview to compare before and after. "
            "Wheel zooms, drag pans, double-click fits."), self)
        lbl_prev_help.setWordWrap(True)
        soft_text(lbl_prev_help, "font-size: 10px;")
        right_lay.addWidget(lbl_prev_help)

        splitter.addWidget(right)
        splitter.setSizes([380, 340])
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)

        def ratio():
            return preview_ratio(self._preview_src, self._source)

        self.zoom_bar = PreviewZoomBar.insert(
            self,
            self.preview,
            position=zoom_position,
            zoom_in=lambda: self.preview.zoom_by(1.25),
            zoom_out=lambda: self.preview.zoom_by(0.8),
            actual=lambda: self.preview.zoom_by(
                1.0 / max(self.preview._zoom * ratio(), 1e-09),
            ),
            fit=self._fit_preview_view,
            scale=lambda: self.preview._zoom * ratio(),
            reduced=lambda: ratio() < 0.999,
            auto_refit=False,
        )
    # ── change / debounce ─────────────────────────────────────

    def _on_changed(self):
        if self.chk_live.isChecked():
            self._preview_timer.start()

    def _on_live_toggled(self, checked: bool):
        if checked:
            self._preview_timer.start()

    def _reset_to_factory(self):
        if self._apply_thread is not None:
            return      # full-resolution Apply still running
        restore_controls(self._factory)
        self.canvas.set_points(self._factory_points)
        self._on_changed()

    # ── LUT + processing ──────────────────────────────────────

    def _build_lut(self) -> np.ndarray:
        lut   = self.canvas.build_lut()
        scale = float(self.spin_strength.value())
        return np.clip(lut * scale, Y_MIN, Y_MAX).astype(np.float32)

    def _process(self, img: np.ndarray) -> np.ndarray:
        if img.ndim != 3 or img.shape[2] < 3:
            return img
        lut = self._build_lut()
        if self.combo_mode.currentIndex() == 0:
            return _apply_saturation_hsv(img[:, :, :3].copy(), lut)
        else:
            return _apply_chroma_lab(img[:, :, :3].copy(), lut)

    def _blend_mask(self, out: np.ndarray, src: np.ndarray,
                    use_full_res: bool = False) -> np.ndarray:
        """Blend with active mask. use_full_res=True for Apply path."""
        if not self.chk_mask.isChecked() or self.document is None:
            return out
        mid = getattr(self.document, "active_mask_id", None)
        if not mid:
            return out
        masks = getattr(self.document, "masks", {}) or {}
        layer = masks.get(mid)
        m = np.asarray(getattr(layer, "data", None)) if layer else None
        if m is None or m.size == 0:
            return out
        m = np.clip(m.astype(np.float32), 0.0, 1.0)

        # For the preview ROI, downsample the mask to match preview_src size
        if not use_full_res and m.shape[:2] != out.shape[:2]:
            nh, nw = out.shape[:2]
            yi = np.linspace(0, m.shape[0]-1, nh).astype(np.int32)
            xi = np.linspace(0, m.shape[1]-1, nw).astype(np.int32)
            m  = m[yi][:, xi]

        if m.ndim == 2 and out.ndim == 3:
            m = m[:, :, None]
        return (m * out + (1.0 - m) * src).astype(np.float32)

    # ── Preview (never touches document) ──────────────────────

    def _update_preview(self):
        if self._preview_src is None or self._before_px is None:
            return
        if getattr(self, "_preview_busy", False):
            return                       # a run is already in progress
        self._preview_busy = True
        self.btn_prev.setEnabled(False)
        try:
            self.lbl_status.setText(self.tr("Updating preview…"))
            out   = self._process(self._preview_src)
            out   = self._blend_mask(out, self._preview_src, use_full_res=False)
            after = _arr_to_pixmap(out)
            self.preview.set_after(after)
            self.lbl_status.setText(self.tr("Preview updated."))
        except Exception as e:
            self.lbl_status.setText(self.tr("Preview error: {0}").format(e))
        finally:
            self._preview_busy = False
            self.btn_prev.setEnabled(True)

    def _fit_preview_view(self):
        self.preview.reset_view()

    # ── Apply ─────────────────────────────────────────────────

    def _get_full_res_mask(self) -> Optional[np.ndarray]:
        if not self.chk_mask.isChecked() or self.document is None:
            return None
        mid = getattr(self.document, "active_mask_id", None)
        if not mid:
            return None
        masks = getattr(self.document, "masks", {}) or {}
        layer = masks.get(mid)
        m = np.asarray(getattr(layer, "data", None)) if layer else None
        if m is None or m.size == 0:
            return None
        return np.clip(m.astype(np.float32), 0.0, 1.0)

    def _set_apply_controls_enabled(self, enabled: bool):
        self.btn_apply.setEnabled(enabled)
        self.btn_cancel.setEnabled(enabled)
        self.canvas.setEnabled(enabled)
        self.combo_mode.setEnabled(enabled)
        self.spin_strength.setEnabled(enabled)
        self.sld_strength.setEnabled(enabled)
        self.btn_prev.setEnabled(enabled)
        self.chk_live.setEnabled(enabled)
        self.chk_mask.setEnabled(enabled)

    def _apply(self):
        if self.document is None or self._source is None:
            from setiastro.saspro.widgets.action_prompt import offer_open_image
            offer_open_image(self, "SatChroma")
            return
        if self._apply_thread is not None:
            return  # already running
        if self._source.ndim != 3 or self._source.shape[2] < 3:
            QMessageBox.information(self, "SatChroma", self.tr(
                "This image is mono, so it has no color to adjust. "
                "SatChroma works on color (RGB) images."))
            return

        try:
            preset     = {"mode": self.combo_mode.currentIndex(),
                          "strength": self.spin_strength.value(),
                          "points": self.canvas.get_points()}
            mask       = self._get_full_res_mask()

            self.lbl_status.setText(self.tr("Applying — processing full-resolution image…"))
            self._set_apply_controls_enabled(False)
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)

            self._apply_thread = QThread(self)
            self._apply_worker = _SatChromaApplyWorker(
                self._source.copy(), preset, mask
            )
            self._apply_worker.moveToThread(self._apply_thread)
            self._apply_thread.started.connect(
                self._apply_worker.run, Qt.ConnectionType.QueuedConnection)
            self._apply_worker.finished.connect(
                self._on_apply_finished, Qt.ConnectionType.QueuedConnection)
            self._apply_thread.start()
        except Exception:
            import traceback
            QMessageBox.critical(self, "SatChroma", traceback.format_exc())
            self._teardown_apply_thread()
            self._set_apply_controls_enabled(True)
            QApplication.restoreOverrideCursor()

    def _teardown_apply_thread(self):
        if self._apply_thread is not None:
            try:
                self._apply_thread.quit()
                self._apply_thread.wait()
            except Exception:
                pass
        self._apply_thread = None
        self._apply_worker = None

    def _on_apply_finished(self, ok: bool, message: str, out):
        self._teardown_apply_thread()
        self._set_apply_controls_enabled(True)
        QApplication.restoreOverrideCursor()

        if not ok:
            self.lbl_status.setText(self.tr("Apply failed."))
            QMessageBox.critical(self, "SatChroma", message)
            return

        try:
            mid = getattr(self.document, "active_mask_id", None) \
                  if self.chk_mask.isChecked() else None

            self._remember_last_headless_command()
            self._commit(out, mid)
            self._load_source(out.copy())
            self.lbl_status.setText(self.tr("Applied."))
        except Exception:
            import traceback
            self.lbl_status.setText(self.tr("Apply failed."))
            QMessageBox.critical(self, "SatChroma", traceback.format_exc())

    def _commit(self, out: np.ndarray, mid) -> None:
        """Commit an already-masked result through the shared apply step."""
        import dataclasses
        from setiastro.saspro.ops.apply_result import apply_result
        from setiastro.saspro.ops.tool_registry import ToolContext
        from setiastro.saspro.tool_cores.satchroma import SPEC, resolve_params
        mode_name = self.combo_mode.currentText().split("(")[0].strip()
        # the dialog has always named its step by the combo text, not the headless label
        spec = dataclasses.replace(SPEC, step_name=lambda p, masked: f"SatChroma \u2014 {mode_name}")
        # the keys this dialog's edit has always recorded beyond the standard three
        extra = {"preset": self.get_preset(),
                 "mode": self.combo_mode.currentText(),
                 "strength": self.spin_strength.value(),
                 "points": self.canvas.get_points(),
                 "masked": bool(mid),
                 "mask_id": mid}
        tc = ToolContext(info={"mask_name": _mask_name(self.document, mid), "edit_metadata": extra})
        params = resolve_params(self.get_preset())
        apply_result(self.document, out, spec=spec, params=params, tc=tc, masked=bool(mid))

    # ── preset save / load ───────────────────────────────────

    def get_preset(self) -> dict:
        """Return the current UI state as a serialisable preset dict."""
        return {
            "command_id": "satchroma",
            "mode":       self.combo_mode.currentIndex(),
            "strength":   self.spin_strength.value(),
            "points":     self.canvas.get_points(),
            "use_mask":   self.chk_mask.isChecked(),
        }

    def load_preset(self, preset: dict):
        """Restore UI state from a preset dict (e.g. from replay)."""
        if "mode" in preset:
            self.combo_mode.setCurrentIndex(int(preset["mode"]))
        if "strength" in preset:
            self.spin_strength.setValue(float(preset["strength"]))
        if "points" in preset:
            pts = [(float(x), float(y)) for x, y in preset["points"]]
            self.canvas.set_points(pts)
        if "use_mask" in preset:
            self.chk_mask.setChecked(bool(preset["use_mask"]))
        self._update_preview()

    def _remember_last_headless_command(self):
        """
        Register this tool's current state with the main window so the
        workflow replay / history system can re-run it headlessly.
        """
        try:
            from PyQt6.QtWidgets import QApplication
            for w in QApplication.instance().topLevelWidgets():
                if hasattr(w, "_last_headless_command"):
                    w._last_headless_command = {
                        "command_id": "satchroma",
                        "preset":     self.get_preset(),
                    }
                    break
        except Exception:
            pass

    # ── geometry persistence ──────────────────────────────────

    def _restore_geometry(self):
        try:
            g = self.settings.value("satchroma/geometry")
            if g:
                self.restoreGeometry(g)
        except Exception:
            pass

    def closeEvent(self, event):
        # _apply_thread is a child of this WA_DeleteOnClose dialog: closing
        # during Apply would destroy a running QThread (qFatal, silent exit).
        # The full-res apply cannot be interrupted, so stay open until it ends.
        if self._apply_thread is not None:
            event.ignore()
            return
        try:
            self.settings.setValue("satchroma/geometry", self.saveGeometry())
        except Exception:
            pass
        super().closeEvent(event)

    def reject(self):
        # Esc deletes a WA_DeleteOnClose dialog without a closeEvent.
        if self._apply_thread is not None:
            return
        super().reject()


# ─────────────────────────────────────────────────────────────
# Headless runner  (called by replay / workflow / history)
# ─────────────────────────────────────────────────────────────

def apply_satchroma_headless(doc, preset: dict, main_window=None) -> bool:
    """
    Apply SatChroma to *doc* from a preset dict without opening any dialog.
    Used by the workflow assistant replay system and command-drop.

    Returns True on success, False on failure.

    preset keys (all optional, fall back to defaults):
        mode      : int   0=HSV saturation, 1=Lab chroma
        strength  : float global multiplier scale (default 1.0)
        points    : list  of [hue_norm, multiplier] pairs
        use_mask  : bool  respect active mask (default True)
    """
    if doc is None or getattr(doc, "image", None) is None:
        return False
    try:
        from setiastro.saspro.tool_cores.satchroma import apply_to_document
        apply_to_document(doc, preset, main_window)
        return True
    except Exception:
        import traceback
        traceback.print_exc()
        return False


# ─────────────────────────────────────────────────────────────
# Replay entry point  (called by main_window.replay_last_action_on_base)
# ─────────────────────────────────────────────────────────────

def replay_satchroma(main_window, target_sw=None):
    """
    Re-apply the last SatChroma operation headlessly on the base document.
    Mirrors the replay pattern used by Curves, Cosmic Clarity, etc.
    """
    last = getattr(main_window, "_last_headless_command", None) or {}
    if last.get("command_id") != "satchroma":
        return False

    preset = dict(last.get("preset") or {})

    # Resolve the target document
    doc = None
    try:
        if target_sw is not None:
            sw_widget = target_sw.widget() if hasattr(target_sw, "widget") else target_sw
            doc = getattr(sw_widget, "document", None)
        if doc is None and hasattr(main_window, "_active_doc"):
            doc = main_window._active_doc()
        if doc is None and getattr(main_window, "docman", None):
            doc = main_window.docman.get_active_document()
    except Exception:
        pass

    if doc is None:
        return False

    return apply_satchroma_headless(doc, preset, main_window=main_window)