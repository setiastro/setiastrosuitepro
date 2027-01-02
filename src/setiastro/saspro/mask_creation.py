# saspro/mask_creation.py
from __future__ import annotations
from setiastro.saspro.widgets.preview_zoom import PreviewZoomBar, zoom_step
import uuid
import numpy as np
import math

# Optional deps
try:
    import cv2
except Exception:
    cv2 = None
try:
    import sep
except Exception:
    sep = None

from PyQt6.QtCore import Qt, QPointF, QRectF, QTimer, QEvent, QCoreApplication, pyqtSignal
from PyQt6.QtGui import (
    QImage, QPixmap, QPainter, QColor, QPen, QBrush,
    QPainterPath, QWheelEvent, QPolygonF, QMouseEvent, QShortcut, QKeySequence,
    QIcon,
)
from PyQt6.QtWidgets import (
    QApplication,
    QInputDialog, QMessageBox, QFileDialog,
    QDialog, QDialogButtonBox,
    QVBoxLayout, QHBoxLayout, QGridLayout,
    QLabel, QPushButton, QComboBox, QSlider, QCheckBox, QButtonGroup, QGroupBox,
    QSpinBox, QDoubleSpinBox,
    QScrollArea, QSizePolicy,
    QGraphicsView, QGraphicsScene, QGraphicsItem,
    QGraphicsPixmapItem, QGraphicsPathItem, QGraphicsPolygonItem,
    QGraphicsEllipseItem, QGraphicsRectItem, QMdiSubWindow, QLabel, QWidget
)

from .masks_core import MaskLayer
from setiastro.saspro.widgets.image_utils import run_row_blocks
from setiastro.saspro.imageops.stretch import stretch_color_image
from setiastro.saspro.imageops.diffuse_structure_mask import (
    diffuse_structure_mask,
    suggest_diffuse_structure_settings,
)
from setiastro.saspro.help_support import make_help_button
from setiastro.saspro.widgets.factory_reset import (
    make_reset_button, snapshot_controls, restore_controls)
from setiastro.saspro.widgets.theme_colors import soft_text


def _tr(text: str) -> str:
    return QCoreApplication.translate("MaskCreation", text)

# PI-style "new instance" grip. Imported lazily inside _build_ui below so this
# module stays importable even in a build where shortcuts.py was trimmed.
# ---------- small utils ----------

def _u8_rows(a: np.ndarray) -> np.ndarray:
    """``(np.clip(a, 0, 1) * 255).astype(np.uint8)``, the same bytes, in row
    blocks on threads. Whole-image it was ~1.2 s on a 96 MP RGB frame, single
    threaded, for every canvas and preview pixmap."""
    out = np.empty(a.shape, dtype=np.uint8)

    def _rows(r0, r1):
        out[r0:r1] = (np.clip(a[r0:r1], 0.0, 1.0) * 255).astype(np.uint8)

    run_row_blocks(a.shape[0], _rows)
    return out


# The top of Edge Blur, here and in the preset window (shortcuts.py).
EDGE_BLUR_MAX = 1000


def _run_cv2_rows(n_rows: int, fn, *, block: int = 256) -> None:
    """run_row_blocks for blocks that call cv2: the pool owns the cores, so
    cv2's own threads are off for the duration (restored afterwards)."""
    if cv2 is None:
        run_row_blocks(n_rows, fn, block=block)
        return
    n = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        run_row_blocks(n_rows, fn, block=block)
    finally:
        cv2.setNumThreads(n)


def _to_qpixmap01(img01: np.ndarray) -> QPixmap:
    buf = _u8_rows(img01)
    if buf.ndim == 2:
        h, w = buf.shape
        qimg = QImage(buf.data, w, h, w, QImage.Format.Format_Grayscale8)
    else:
        h, w, _ = buf.shape
        qimg = QImage(buf.data, w, h, buf.strides[0], QImage.Format.Format_RGB888)
    return QPixmap.fromImage(qimg)


def _clip01_rows(a: np.ndarray) -> np.ndarray:
    """np.clip(a, 0, 1) as float32, in row blocks on threads."""
    out = np.empty(a.shape, dtype=np.float32)

    def _rows(r0, r1):
        out[r0:r1] = np.clip(a[r0:r1], 0.0, 1.0)

    run_row_blocks(a.shape[0], _rows)
    return out


def _display_stretch_rgb(a: np.ndarray) -> np.ndarray:
    """Statistical Stretch's unlinked colour stretch (target 0.25), with the
    per-channel black point and median measured on a ~4 MP strided sample.
    Display only: on 96 MP the exact full-frame statistics alone took 3.2 s
    of the 6.5 s toggle; a sample of the same pixels gives the same picture."""
    from setiastro.saspro.imageops.stretch import (
        _blackpoint_and_median_per_channel, numba_color_unlinked_from_img)
    h, w = a.shape[:2]
    step = max(1, int((h * w / 4.0e6) ** 0.5))
    sample = np.clip(a[::step, ::step], 0.0, 1.0).astype(np.float32)
    bp3, med3 = _blackpoint_and_median_per_channel(sample, 5.0)
    denom3 = np.maximum(1.0 - bp3, 1e-12).astype(np.float32)
    meds3 = (med3 - bp3) / denom3
    out = numba_color_unlinked_from_img(_clip01_rows(a), bp3, denom3, meds3, 0.25)
    return _clip01_rows(out)


def _display_stretch(img01: np.ndarray) -> np.ndarray:
    a = np.asarray(img01, dtype=np.float32)
    if a.ndim == 3 and a.shape[2] == 3:
        try:
            return _display_stretch_rgb(a)
        except Exception:
            pass
    a = np.clip(a, 0.0, 1.0)
    if a.ndim == 3 and a.shape[2] == 3 and stretch_color_image is not None:
        try:
            return np.clip(
                stretch_color_image(a, 0.25, linked=False, normalize=False),
                0.0, 1.0
            ).astype(np.float32)
        except Exception:
            pass
    step = max(1, int((a.shape[0] * a.shape[1] / 4.0e6) ** 0.5))
    m = float(np.nanmedian(a[::step, ::step]))
    if not np.isfinite(m):
        return a.astype(np.float32, copy=False)
    target = 0.25
    eps = 1e-8
    scale = target / max(m, eps)
    out = np.clip(a * scale, 0.0, 1.0)
    out = np.sqrt(out)
    return np.clip(out, 0.0, 1.0).astype(np.float32, copy=False)


def _find_main_window(w):
    p = w
    from PyQt6.QtWidgets import QMainWindow
    while p is not None and not isinstance(p, QMainWindow):
        p = p.parent()
    return p


def _derive_mask_name(mask_type: str) -> str:
    """Pick a descriptive default name from a mask-type label.

    Examples:
        "Color: Green"      → "ColorMaskGreen"
        "Diffuse Structure" → "DiffuseMask"
        "Range Selection"   → "RangeSelectionMask"
        "Star Mask"         → "StarMask"
        "Binary"            → "BinaryMask"

    Used as the default both for:
      • the New Document name prompt / the headless push title
      • the preset editor's "Mask name:" field, which auto-syncs when
        the mask-type combo changes (see _MaskCreationPresetDialog)

    Anything we don't recognize falls back to a plain "Mask" so a build
    that adds a new mask type without updating this map still produces
    a usable name.
    """
    t = (mask_type or "").strip()
    if t.startswith("Color:"):
        color = t.split(":", 1)[1].strip().replace(" ", "")
        return f"ColorMask{color}" if color else "ColorMask"
    _MAP = {
        "Binary":            "BinaryMask",
        "Range Selection":   "RangeSelectionMask",
        "Diffuse Structure": "DiffuseMask",
        "Lightness":         "LightnessMask",
        "Chrominance":       "ChrominanceMask",
        "Star Mask":         "StarMask",
    }
    return _MAP.get(t, "Mask")


# Snapshot of every name _derive_mask_name can produce, so UI code can tell
# "the user hasn't customized the name" (its current value is a derived
# name for SOME type) from "the user typed something custom". Computed
# once at import; mask types this build knows about are stable.
KNOWN_MASK_NAMES: set[str] = {
    _derive_mask_name(t) for t in (
        "Binary", "Range Selection", "Diffuse Structure",
        "Lightness", "Chrominance", "Star Mask",
        "Color: Red", "Color: Orange", "Color: Yellow", "Color: Green",
        "Color: Cyan", "Color: Blue", "Color: Magenta",
    )
} | {"Mask"}  # include the plain fallback


def _push_numpy_as_new_document(
    owner_widget, arr01: np.ndarray, default_name: str = "Mask"
) -> bool:
    mw = _find_main_window(owner_widget)
    if mw is None or not hasattr(mw, "docman"):
        QMessageBox.warning(
            owner_widget, _tr("Cannot Create Document"),
            _tr("Main window / DocManager not found.")
        )
        return False
    name, ok = QInputDialog.getText(
        owner_widget, _tr("New Document Name"), _tr("Name:"), text=default_name
    )
    if not ok:
        return False
    img = np.clip(arr01.astype(np.float32, copy=False), 0.0, 1.0)
    doc = mw.docman.open_array(img, title=name)
    if hasattr(mw, "_log"):
        mw._log(f"Created new document from mask: {doc.display_name()}")
    return True


def _downsample_for_preview(
    img: np.ndarray, max_dim: int = 1000
) -> tuple[np.ndarray, float]:
    a = np.asarray(img, dtype=np.float32)
    h, w = a.shape[:2]
    longest = max(h, w)
    if longest <= max_dim:
        return a, 1.0
    scale = float(max_dim) / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    if cv2 is not None:
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        out = cv2.resize(a, (new_w, new_h), interpolation=interp)
        return out.astype(np.float32, copy=False), scale
    ys = np.linspace(0, h - 1, new_h).astype(np.int32)
    xs = np.linspace(0, w - 1, new_w).astype(np.int32)
    out = a[ys][:, xs] if a.ndim == 2 else a[ys][:, xs, :]
    return out.astype(np.float32, copy=False), scale

class _ZoomableImageView(QGraphicsView):
    """
    A QGraphicsView that displays a single pixmap with:
    - Ctrl+Wheel or plain wheel zoom
    - Middle-button or right-button drag pan
    - Keyboard +/- zoom, F fit
    - zoom_to_rect(scene_rect) for syncing with the canvas
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)

        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)

        self._pix_item = QGraphicsPixmapItem()
        self._pix_item.setTransformationMode(
            Qt.TransformationMode.SmoothTransformation
        )
        # the view shows item tooltips only, so the hint sits on the image
        self._pix_item.setToolTip(self.tr(
            "Mouse wheel zooms, drag pans. Keys: + and - zoom, F fits the window."))
        self._scene.addItem(self._pix_item)

        self._zoom = 1.0
        self._min_zoom = 0.02
        self._max_zoom = 32.0
        self._pan_active = False
        self._pan_start = None

    # ── pixmap API ────────────────────────────────────────────────────────────

    def set_pixmap(self, pm: QPixmap):
        self._pix_item.setPixmap(pm)
        self._scene.setSceneRect(self._pix_item.boundingRect())

    def pixmap(self) -> QPixmap:
        return self._pix_item.pixmap()

    # ── zoom API ──────────────────────────────────────────────────────────────

    def set_zoom(self, z: float, *, fitting=False):
        self._zoom = max(1e-6, float(z)) if fitting else zoom_step(
            self._zoom, float(z) / self._zoom, self._min_zoom, self._max_zoom)
        self.resetTransform()
        self.scale(self._zoom, self._zoom)
        self._update_zoom_label()

    def _update_zoom_label(self):
        try:
            lbl = getattr(self.parent(), "_zoom_lbl", None)
            if lbl is not None:
                lbl.setText(f"{int(round(self._zoom * 100))}%")
        except Exception:
            pass

    def zoom_in(self):
        self.set_zoom(self._zoom * 1.25)

    def zoom_out(self):
        self.set_zoom(self._zoom / 1.25)

    def fit_to_view(self):
        pm = self._pix_item.pixmap()
        if pm.isNull():
            return
        vw = max(1, self.viewport().width())
        vh = max(1, self.viewport().height())
        iw, ih = pm.width(), pm.height()
        if iw == 0 or ih == 0:
            return
        s = min(vw / iw, vh / ih)
        self.set_zoom(s, fitting=True)

    def sync_view_from(self, other: "QGraphicsView"):
        """
        Copy the zoom and center from another QGraphicsView so both
        canvas and live preview stay locked together.
        """
        try:
            t = other.transform()
            # Extract uniform scale from the transform (m11 = x scale)
            self.set_zoom(t.m11())
            center = other.mapToScene(other.viewport().rect().center())
            self.centerOn(center)
        except Exception:
            pass

    # ── events ────────────────────────────────────────────────────────────────

    def wheelEvent(self, ev):
        dy = ev.pixelDelta().y()
        if dy != 0:
            abs_dy = abs(dy)
            if abs_dy <= 3:
                base = 1.015
            elif abs_dy <= 10:
                base = 1.03
            else:
                base = 1.06
            factor = base if dy > 0 else 1.0 / base
        else:
            ad = ev.angleDelta().y()
            if ad == 0:
                ev.accept()
                return
            factor = 1.25 if ad > 0 else 0.8
        self.set_zoom(self._zoom * factor)
        ev.accept()

    def mousePressEvent(self, ev):
        if ev.button() in (
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.MiddleButton,
            Qt.MouseButton.RightButton
        ):
            self._pan_active = True
            self._pan_start = ev.position().toPoint()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            ev.accept()
            return
        super().mousePressEvent(ev)

    def mouseMoveEvent(self, ev):
        if self._pan_active and self._pan_start is not None:
            delta = ev.position().toPoint() - self._pan_start
            self._pan_start = ev.position().toPoint()
            self.horizontalScrollBar().setValue(
                self.horizontalScrollBar().value() - delta.x()
            )
            self.verticalScrollBar().setValue(
                self.verticalScrollBar().value() - delta.y()
            )
            ev.accept()
            return
        super().mouseMoveEvent(ev)

    def mouseReleaseEvent(self, ev):
        if ev.button() in (
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.MiddleButton,
            Qt.MouseButton.RightButton
        ):
            self._pan_active = False
            self._pan_start = None
            self.unsetCursor()
            ev.accept()
            return
        super().mouseReleaseEvent(ev)

    def keyPressEvent(self, ev):
        if ev.key() in (Qt.Key.Key_Plus, Qt.Key.Key_Equal):
            self.zoom_in(); ev.accept()
        elif ev.key() == Qt.Key.Key_Minus:
            self.zoom_out(); ev.accept()
        elif ev.key() == Qt.Key.Key_F:
            self.fit_to_view(); ev.accept()
        else:
            super().keyPressEvent(ev)

    def showEvent(self, ev):
        super().showEvent(ev)
        QTimer.singleShot(0, self.fit_to_view)
        QTimer.singleShot(50, self._update_zoom_label)

class LivePreviewDialog(QDialog):
    """
    Floating live mask preview — zoomable/pannable, stays in sync with
    the main canvas zoom when sync_with_canvas() is called.
    """

    def __init__(self, original_image01: np.ndarray, parent=None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Live Mask Preview"))
        self.setWindowFlag(Qt.WindowType.Tool, True)
        self.resize(480, 400)

        self._base_image01 = np.asarray(original_image01, dtype=np.float32)
        self._current_mask01: np.ndarray | None = None
        self.max_alpha = 150

        # ── view FIRST so toolbar buttons can connect to it ────────────────
        self._view = _ZoomableImageView(self)
        self._view.set_pixmap(_to_qpixmap01(self._base_image01))

        # ── toolbar ────────────────────────────────────────────────────────
        tb = QHBoxLayout()

        tb.addStretch()

        self._zoom_lbl = QLabel("100%")
        tb.addWidget(self._zoom_lbl)

        # ── layout ─────────────────────────────────────────────────────────
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.setSpacing(2)
        lay.addLayout(tb)
        lay.addWidget(self._view, 1)

        self.zoom_bar = PreviewZoomBar.under(
            self,
            self._view.viewport(),
            actual=lambda: self._view.set_zoom(1.0),
            zoom_out=self._view.zoom_out,
            zoom_in=self._view.zoom_in,
            fit=self._view.fit_to_view,
            scale=lambda: self._view._zoom,
            pinch_zoom=lambda f: self._view.set_zoom(self._view._zoom * f),
            native_middle=True,
        )

    # ── public API ────────────────────────────────────────────────────────────

    def update_mask(self, mask01: np.ndarray):
        self._current_mask01 = mask01
        self._render()

    def set_base_image(self, image01: np.ndarray):
        self._base_image01 = np.asarray(image01, dtype=np.float32)
        if self._current_mask01 is not None:
            self._render()
        else:
            self._view.set_pixmap(_to_qpixmap01(self._base_image01))

    def sync_with_canvas(self, canvas: "MaskCanvas"):
        """Lock zoom/pan to match the drawing canvas."""
        self._view.sync_view_from(canvas)

    # ── internal ──────────────────────────────────────────────────────────────

    def _render(self):
        if self._current_mask01 is None:
            return
        h, w = self._current_mask01.shape[:2]
        alpha = (
            np.clip(self._current_mask01, 0, 1) * self.max_alpha
        ).astype(np.uint8)

        # Build base RGB from stored image
        base = np.clip(self._base_image01, 0, 1)
        if base.ndim == 2:
            base_rgb = np.stack([base, base, base], axis=2)
        else:
            base_rgb = base[..., :3]
        base8 = (base_rgb * 255).astype(np.uint8)

        # Resize base to match mask if they differ (preview vs full)
        if base8.shape[:2] != (h, w):
            if cv2 is not None:
                base8 = cv2.resize(base8, (w, h), interpolation=cv2.INTER_LINEAR)
            else:
                base8 = base8  # best effort

        # Red overlay composited onto base
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        rgba[..., :3] = base8
        rgba[..., 3] = 255

        # Screen-blend red channel where mask > 0
        mask_f = np.clip(self._current_mask01, 0, 1)[..., None]
        red_overlay = np.array([255, 50, 50], dtype=np.float32)
        blended = base8.astype(np.float32) * (1 - mask_f * 0.55) + red_overlay * (mask_f * 0.55)
        rgba[..., :3] = np.clip(blended, 0, 255).astype(np.uint8)

        qimg = QImage(
            rgba.data, w, h, 4 * w, QImage.Format.Format_RGBA8888
        )
        pm = QPixmap.fromImage(qimg)

        old_zoom = self._view._zoom
        old_center = self._view.mapToScene(
            self._view.viewport().rect().center()
        )
        self._view.set_pixmap(pm)
        # restore view position
        self._view.set_zoom(old_zoom)
        self._view.centerOn(old_center)

# ---------- Interactive ellipse handles ----------
class HandleItem(QGraphicsRectItem):
    SIZE = 8
    def __init__(self, role: str, parent_ellipse: QGraphicsEllipseItem):
        super().__init__(-self.SIZE/2, -self.SIZE/2, self.SIZE, self.SIZE, parent_ellipse)
        self.role = role
        self.parent_ellipse = parent_ellipse
        self.setBrush(QColor(255, 0, 0))
        self.setAcceptedMouseButtons(Qt.MouseButton.LeftButton)
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsMovable, False)
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges, False)
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations, True)

        cursors = {
            'top': Qt.CursorShape.SizeVerCursor,
            'bottom': Qt.CursorShape.SizeVerCursor,
            'left': Qt.CursorShape.SizeHorCursor,
            'right': Qt.CursorShape.SizeHorCursor,
            'rotate': Qt.CursorShape.OpenHandCursor,
        }
        self.setCursor(cursors[role])

        self._lastScenePos = None
        # extra state for rotation
        self._centerScene = None
        self._startAngle = None
        self._startRotation = None

    def mousePressEvent(self, ev):
        if self.role == 'rotate':
            # Store center of ellipse in scene coords
            rect = self.parent_ellipse.rect()
            center_item = rect.center()
            self._centerScene = self.parent_ellipse.mapToScene(center_item)

            # Starting angle from center → mouse
            p = ev.scenePos()
            dx = p.x() - self._centerScene.x()
            dy = p.y() - self._centerScene.y()
            self._startAngle = math.degrees(math.atan2(dy, dx))

            # Store current item rotation
            self._startRotation = self.parent_ellipse.rotation()

            # Optional: change cursor to "grabbing"
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            ev.accept()
            return

        # Non-rotate handles use the old dx/dy code path
        self._lastScenePos = ev.scenePos()
        ev.accept()

    def mouseMoveEvent(self, ev):
        if self.role == 'rotate':
            if self._centerScene is None or self._startAngle is None or self._startRotation is None:
                ev.accept()
                return

            p = ev.scenePos()
            dx = p.x() - self._centerScene.x()
            dy = p.y() - self._centerScene.y()

            # Current angle from center → mouse
            current_angle = math.degrees(math.atan2(dy, dx))

            # Delta relative to the original grab angle
            delta = current_angle - self._startAngle

            # Set absolute rotation: starting rotation + delta
            self.parent_ellipse.setRotation(self._startRotation + delta)
            ev.accept()
            return

        # Resize handles: same as before
        if self._lastScenePos is None:
            self._lastScenePos = ev.scenePos()
        dx = ev.scenePos().x() - self._lastScenePos.x()
        dy = ev.scenePos().y() - self._lastScenePos.y()
        self.parent_ellipse.interactiveResize(self.role, dx, dy)
        self._lastScenePos = ev.scenePos()
        ev.accept()

    def mouseReleaseEvent(self, ev):
        # Reset rotation state and cursor
        if self.role == 'rotate':
            self._centerScene = None
            self._startAngle = None
            self._startRotation = None
            self.setCursor(Qt.CursorShape.OpenHandCursor)

        self._lastScenePos = None
        ev.accept()



class InteractiveEllipseItem(QGraphicsEllipseItem):
    def __init__(self, rect: QRectF):
        super().__init__(rect)
        self._resizing = False
        self.setTransformOriginPoint(self.rect().center())
        self.setFlags(
            QGraphicsItem.GraphicsItemFlag.ItemIsMovable |
            QGraphicsItem.GraphicsItemFlag.ItemIsSelectable |
            QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges
        )

        # Cosmetic pen: stays the same thickness on screen regardless of zoom
        pen = QPen(QColor(0, 255, 0), 2)
        pen.setCosmetic(True)
        self.setPen(pen)

        self.handles = {r: HandleItem(r, self) for r in ('top','bottom','left','right','rotate')}
        self.updateHandles()

    def updateHandles(self):
        r = self.rect()
        cx, cy = r.center().x(), r.center().y()
        for h in self.handles.values():
            h.setFlag(QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges, False)
        positions = {
            'top':    QPointF(cx, r.top()),
            'bottom': QPointF(cx, r.bottom()),
            'left':   QPointF(r.left(), cy),
            'right':  QPointF(r.right(), cy),
            'rotate': QPointF(cx, r.top()-20)
        }
        for role, h in self.handles.items():
            h.setPos(self.mapFromScene(self.mapToScene(positions[role])))
        for h in self.handles.values():
            h.setFlag(QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges, True)

    def itemChange(self, change, value):
        if change in (QGraphicsItem.GraphicsItemChange.ItemPositionChange,
                      QGraphicsItem.GraphicsItemChange.ItemTransformChange,
                      QGraphicsItem.GraphicsItemChange.ItemSelectedHasChanged):
            QTimer.singleShot(0, self.updateHandles)
        return super().itemChange(change, value)

    def interactiveResize(self, role: str, dx: float, dy: float):
        if self._resizing:
            return
        r = QRectF(self.rect())
        if role == 'top':
            r.setTop(r.top() + dy)
        elif role == 'bottom':
            r.setBottom(r.bottom() + dy)
        elif role == 'left':
            r.setLeft(r.left() + dx)
        elif role == 'right':
            r.setRight(r.right() + dx)
        elif role == 'rotate':
            # rotation is handled in HandleItem.mouseMoveEvent now
            return
        self._resizing = True
        self.prepareGeometryChange()
        self.setRect(r)
        self.updateHandles()
        self._resizing = False


# ---------- Canvas ----------

class MaskCanvas(QGraphicsView):
    # A shape was added, removed, moved, resized or rotated. Emitted on every
    # mouse release (drawing ends there, and so does any drag of an ellipse,
    # its handles or a polygon) plus undo / clear / select-all.
    shapesChanged = pyqtSignal()

    def __init__(self, image01: np.ndarray, parent=None):
        super().__init__(parent)
        self.setRenderHint(QPainter.RenderHint.Antialiasing)

        self._base_image01 = np.asarray(image01, dtype=np.float32)
        self._display_stretch_enabled = False

        # scene + background image
        self.scene = QGraphicsScene(self)
        self.setScene(self.scene)

        self.bg_item = QGraphicsPixmapItem(_to_qpixmap01(self._base_image01))
        self.scene.addItem(self.bg_item)

        # Live mask overlay: the preview-size mask as translucent red, scaled
        # up over the image. Above the image, below the shapes (z 1).
        self.overlay_item = QGraphicsPixmapItem()
        self.overlay_item.setZValue(0.5)
        self.overlay_item.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
        self.overlay_item.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self.overlay_item.setVisible(False)
        self.scene.addItem(self.overlay_item)

        # --- NEW: basic zoom state ---
        self._zoom = 1.0
        self._min_zoom = 0.05
        self._max_zoom = 8.0
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        # Make sure the scene rect matches the image so fit works perfectly
        self.setSceneRect(self.bg_item.boundingRect())

        self.mode = 'polygon'
        self.temp_path: QGraphicsPathItem | None = None
        self.poly_points: list[QPointF] = []
        self.temp_ellipse: QGraphicsEllipseItem | None = None
        self.ellipse_origin: QPointF | None = None
        self.shapes: list[QGraphicsItem] = []

        # Panning: middle-drag, or left-drag while Space is held (the dialog
        # sets set_space_pan from its app-level key filter; nothing is drawn
        # or moved then). _pan_last: the last mouse position of a pan drag.
        self._space_pan = False
        self._pan_button = None
        self._pan_last = None

    # ------------------- Panning -------------------
    def set_space_pan(self, on: bool):
        """Space held (on) or released. Held, a left-drag pans: the open hand
        shows, and a stroke being drawn ends as a shape (as on a release)."""
        on = bool(on)
        if on == self._space_pan:
            return
        self._space_pan = on
        if on and ((self.mode == 'polygon' and self.temp_path is not None)
                   or (self.mode == 'ellipse' and self.temp_ellipse is not None)):
            self._handle_release(None)
            self.shapesChanged.emit()
        if self._pan_last is None:          # a drag under way keeps its hand
            if on:
                self.viewport().setCursor(Qt.CursorShape.OpenHandCursor)
            else:
                self.viewport().unsetCursor()

    def _is_pan_press(self, ev) -> bool:
        return (ev.button() == Qt.MouseButton.MiddleButton
                or (self._space_pan and ev.button() == Qt.MouseButton.LeftButton))

    def mouseDoubleClickEvent(self, ev):
        # the second click of a quick pair, while panning, pans as well
        # (QGraphicsView would hand it to the shape under the mouse)
        if self._pan_last is not None or self._is_pan_press(ev):
            self.mousePressEvent(ev)
            return
        super().mouseDoubleClickEvent(ev)

    # ------------------- NEW: Zoom API -------------------
    def set_zoom(self, z: float, *, fitting=False):
        """Absolute zoom setter (resets transform, then scales)."""
        self._zoom = max(1e-6, float(z)) if fitting else zoom_step(
            self._zoom, float(z) / self._zoom, self._min_zoom, self._max_zoom)
        self.resetTransform()
        self.scale(self._zoom, self._zoom)

    def zoom_in(self):
        self.set_zoom(self._zoom * 1.25)

    def zoom_out(self):
        self.set_zoom(self._zoom / 1.25)

    def fit_to_view(self):
        """Fit the background image into the viewport (Keeps aspect)."""
        pm = self.bg_item.pixmap()
        if pm.isNull():
            return
        vw = max(1, self.viewport().width())
        vh = max(1, self.viewport().height())
        iw = pm.width()
        ih = pm.height()
        if iw == 0 or ih == 0:
            return
        s = min(vw / iw, vh / ih)
        self.set_zoom(s, fitting=True)

    def wheelEvent(self, ev):
        """Wheel zooms at the cursor, like the other SASpro image views
        (Ctrl+wheel in bigger steps). It used to scroll whenever a scrollbar
        had room and zoom only at the ends."""
        ctrl_down = bool(ev.modifiers() & Qt.KeyboardModifier.ControlModifier)
        dy = ev.pixelDelta().y()
        if dy != 0:
            abs_dy = abs(dy)
            if abs_dy <= 3:
                base_factor = 1.012 if ctrl_down else 1.010
            elif abs_dy <= 10:
                base_factor = 1.025 if ctrl_down else 1.020
            else:
                base_factor = 1.040 if ctrl_down else 1.030
            factor = base_factor if dy > 0 else 1.0 / base_factor
        else:
            ad = ev.angleDelta().y()
            if ad == 0:
                ev.accept()
                return
            step = 1.25 if ctrl_down else 1.15
            factor = step if ad > 0 else 1.0 / step
        self.set_zoom(self._zoom * factor)
        ev.accept()
    # ----------------- END: Zoom API ---------------------

    def set_display_stretch_enabled(self, enabled: bool):
        enabled = bool(enabled)
        if enabled == self._display_stretch_enabled:
            return
        self._display_stretch_enabled = enabled
        self._refresh_background_pixmap(keep_view=True)

    def display_stretch_enabled(self) -> bool:
        return bool(self._display_stretch_enabled)

    def set_mask_overlay(self, mask01: np.ndarray | None, opacity: float = 0.55):
        """Show mask01 (any size; scaled to cover the image) as a red tint,
        like the Live Mask Preview window. None hides it."""
        if mask01 is None:
            self.overlay_item.setVisible(False)
            self.overlay_item.setPixmap(QPixmap())
            return
        m = np.clip(np.asarray(mask01, dtype=np.float32), 0.0, 1.0)
        h, w = m.shape[:2]
        rgba = np.empty((h, w, 4), dtype=np.uint8)
        rgba[..., 0] = 255
        rgba[..., 1] = 50
        rgba[..., 2] = 50
        rgba[..., 3] = (m * (255.0 * float(opacity))).astype(np.uint8)
        qimg = QImage(rgba.data, w, h, 4 * w, QImage.Format.Format_RGBA8888)
        self.overlay_item.setPixmap(QPixmap.fromImage(qimg))
        bw = max(1, self.bg_item.pixmap().width())
        bh = max(1, self.bg_item.pixmap().height())
        from PyQt6.QtGui import QTransform
        self.overlay_item.setTransform(QTransform.fromScale(bw / float(w), bh / float(h)))
        self.overlay_item.setVisible(True)

    def current_display_image01(self) -> np.ndarray:
        """Returns the image currently used for *display* (not for mask math)."""
        if self._display_stretch_enabled:
            if getattr(self, "_stretched01", None) is None:
                self._stretched01 = _display_stretch(self._base_image01)
            return self._stretched01
        return self._base_image01

    def _refresh_background_pixmap(self, keep_view: bool = True):
        # Preserve current view transform/center so toggling doesn't “jump”
        old_transform = self.transform()
        old_center = self.mapToScene(self.viewport().rect().center())

        disp = self.current_display_image01()
        self.bg_item.setPixmap(_to_qpixmap01(disp))

        # Ensure scene rect still matches image pixels
        self.setSceneRect(self.bg_item.boundingRect())

        if keep_view:
            self.setTransform(old_transform)
            self.centerOn(old_center)


    def set_mode(self, mode: str):
        assert mode in ('polygon', 'ellipse', 'select')
        self.mode = mode

    def clear_shapes(self):
        for it in list(self.shapes):
            try:
                self.scene.removeItem(it)
            except Exception:
                pass
        self.shapes.clear()
        self.shapesChanged.emit()

    def undo_last_shape(self) -> bool:
        if not self.shapes:
            return False
        it = self.shapes.pop()
        try:
            self.scene.removeItem(it)
        except Exception:
            pass
        self.shapesChanged.emit()
        return True


    def select_entire_image(self):
        self.clear_shapes()
        rect = self.bg_item.boundingRect()
        poly = QGraphicsPolygonItem(QPolygonF([rect.topLeft(), rect.topRight(),
                                            rect.bottomRight(), rect.bottomLeft()]))
        poly.setBrush(QColor(0, 255, 0, 50))
        pen = QPen(QColor(0, 255, 0), 2)
        pen.setCosmetic(True)
        poly.setPen(pen)
        poly.setFlags(QGraphicsItem.GraphicsItemFlag.ItemIsSelectable |
                    QGraphicsItem.GraphicsItemFlag.ItemIsMovable)
        poly.setZValue(1)               # above the mask overlay
        self.scene.addItem(poly); self.shapes.append(poly)
        self.shapesChanged.emit()


    def mousePressEvent(self, ev):
        if self._pan_last is not None:      # another button during a pan
            ev.accept()
            return
        if self._is_pan_press(ev):
            self._pan_button = ev.button()
            self._pan_last = ev.position().toPoint()
            self.viewport().setCursor(Qt.CursorShape.ClosedHandCursor)
            ev.accept()
            return
        pt = self.mapToScene(ev.pos())
        if self.mode == 'ellipse' and ev.button() == Qt.MouseButton.LeftButton:
            for it in self.items(ev.pos()):
                if isinstance(it, (InteractiveEllipseItem, HandleItem)):
                    return super().mousePressEvent(ev)

        if self.mode == 'polygon' and ev.button() == Qt.MouseButton.LeftButton:
            self.poly_points = [pt]
            path = QPainterPath(pt)
            self.temp_path = QGraphicsPathItem(path)
            pen = QPen(QColor(255, 0, 0), 2, Qt.PenStyle.DashLine)
            pen.setCosmetic(True)
            self.temp_path.setPen(pen)
            self.temp_path.setZValue(2)
            self.scene.addItem(self.temp_path)
            return

        if self.mode == 'ellipse' and ev.button() == Qt.MouseButton.LeftButton:
            self.ellipse_origin = pt
            self.temp_ellipse = QGraphicsEllipseItem(QRectF(pt, pt))
            pen = QPen(QColor(0, 255, 0), 2, Qt.PenStyle.DashLine)
            pen.setCosmetic(True)
            self.temp_ellipse.setPen(pen)
            self.temp_ellipse.setZValue(2)
            self.scene.addItem(self.temp_ellipse)
            return

        super().mousePressEvent(ev)

    def mouseMoveEvent(self, ev):
        if self._pan_last is not None:
            p = ev.position().toPoint()
            d = p - self._pan_last
            self._pan_last = p
            h, v = self.horizontalScrollBar(), self.verticalScrollBar()
            h.setValue(h.value() - d.x())
            v.setValue(v.value() - d.y())
            ev.accept()
            return
        pt = self.mapToScene(ev.pos())
        if self.mode == 'ellipse' and self.temp_ellipse is not None:
            self.temp_ellipse.setRect(QRectF(self.ellipse_origin, pt).normalized())
        elif self.mode == 'polygon' and self.temp_path:
            self.poly_points.append(pt)
            p = QPainterPath(self.poly_points[0])
            for q in self.poly_points[1:]:
                p.lineTo(q)
            self.temp_path.setPath(p)
        else:
            super().mouseMoveEvent(ev)

    def mouseReleaseEvent(self, ev):
        if self._pan_last is not None:      # a pan: no shape changed
            if ev.button() == self._pan_button:
                self._pan_last = None
                self._pan_button = None
                if self._space_pan:
                    self.viewport().setCursor(Qt.CursorShape.OpenHandCursor)
                else:
                    self.viewport().unsetCursor()
            ev.accept()
            return
        self._handle_release(ev)
        # A drawn shape ends here, and so does dragging, resizing or
        # rotating one; the dialog's cached shape masks must follow.
        self.shapesChanged.emit()

    def _handle_release(self, ev):
        if self.mode == 'ellipse' and self.temp_ellipse is not None:
            final_rect = self.temp_ellipse.rect().normalized()
            self.scene.removeItem(self.temp_ellipse); self.temp_ellipse = None
            if final_rect.width() > 4 and final_rect.height() > 4:
                local_rect = QRectF(0, 0, final_rect.width(), final_rect.height())
                ell = InteractiveEllipseItem(local_rect)
                ell.setBrush(QBrush(Qt.BrushStyle.NoBrush))
                ell.setZValue(1)
                ell.setPos(final_rect.topLeft())
                self.scene.addItem(ell); self.shapes.append(ell)
            return

        if self.mode == 'polygon' and self.temp_path:
            # A click (one point) or a hairline stroke encloses nothing. Kept
            # as a shape it made the whole mask empty (shapes exist, so the
            # base starts at 0, and nothing rasterises): discard it, like a
            # tiny ellipse.
            pts = [(p.x(), p.y()) for p in self.poly_points]
            area = 0.0
            if len(pts) >= 3:
                area = 0.5 * abs(sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1)
                                     in zip(pts, pts[1:] + pts[:1])))
            if area < 4.0:
                self.scene.removeItem(self.temp_path); self.temp_path = None
                self.poly_points = []
                return
            poly = QGraphicsPolygonItem(QPolygonF(self.poly_points))
            poly.setBrush(QColor(0, 255, 0, 50))
            pen = QPen(QColor(0, 255, 0), 2)
            pen.setCosmetic(True)
            poly.setPen(pen)
            poly.setFlags(QGraphicsItem.GraphicsItemFlag.ItemIsSelectable |
                        QGraphicsItem.GraphicsItemFlag.ItemIsMovable)
            poly.setZValue(1)           # above the mask overlay
            self.scene.removeItem(self.temp_path); self.temp_path = None
            self.scene.addItem(poly); self.shapes.append(poly)
            return

        super().mouseReleaseEvent(ev)

    def create_mask(self) -> np.ndarray:
        if cv2 is None:
            raise RuntimeError("OpenCV (cv2) is required for mask creation.")
        h = self.bg_item.pixmap().height()
        w = self.bg_item.pixmap().width()
        mask = np.zeros((h, w), dtype=np.uint8)

        for s in self.shapes:
            if isinstance(s, QGraphicsPolygonItem):
                pts = s.polygon()
                arr = np.array([[p.x(), p.y()] for p in pts], np.int32)
                cv2.fillPoly(mask, [arr], 1)
            elif isinstance(s, InteractiveEllipseItem):
                r = s.rect()
                scenep = s.mapToScene(r.center())
                cx, cy = int(scenep.x()), int(scenep.y())
                rx = int(max(1, r.width() / 2))
                ry = int(max(1, r.height() / 2))
                angle = float(s.rotation())
                cv2.ellipse(mask, (cx, cy), (rx, ry), angle, 0, 360, 1, -1)

        return (mask > 0).astype(np.float32)

    # Fit once on first show (nice UX)
    def showEvent(self, ev):
        super().showEvent(ev)
        QTimer.singleShot(0, self.fit_to_view)

# ---------- Preview (push-as-doc) ----------

class MaskPreviewDialog(QDialog):
    """Full-resolution mask preview with zoom/pan + push-as-document."""

    def __init__(self, mask01: np.ndarray, parent=None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Mask Preview"))
        self.mask = np.clip(mask01, 0, 1).astype(np.float32, copy=False)

        self._view = _ZoomableImageView(self)
        self._view.set_pixmap(self._make_pixmap(self.mask))

        # toolbar
        tb = QHBoxLayout()
        b_push = QPushButton(self.tr("Push as New Document…"))
        b_push.setToolTip(self.tr(
            "Open this mask as a new image window, to save it or to use it as a mask "
            "on other images."))

        b_push.clicked.connect(self.push_as_new_document)

        tb.addWidget(b_push)
        tb.addStretch()

        self._zoom_lbl = QLabel("")
        tb.addWidget(self._zoom_lbl)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.setSpacing(2)
        lay.addLayout(tb)
        lay.addWidget(self._view, 1)

        self.setMinimumSize(640, 480)

        self.zoom_bar = PreviewZoomBar.under(
            self,
            self._view.viewport(),
            actual=lambda: self._view.set_zoom(1.0),
            zoom_out=self._view.zoom_out,
            zoom_in=self._view.zoom_in,
            fit=self._view.fit_to_view,
            scale=lambda: self._view._zoom,
            pinch_zoom=lambda f: self._view.set_zoom(self._view._zoom * f),
            native_middle=True,
        )

    def _make_pixmap(self, mask01: np.ndarray) -> QPixmap:
        m8 = _u8_rows(mask01)
        h, w = m8.shape
        qimg = QImage(m8.data, w, h, w, QImage.Format.Format_Grayscale8)
        return QPixmap.fromImage(qimg)

    def push_as_new_document(self):
        if self.mask is None:
            QMessageBox.warning(self, self.tr("No Mask"), self.tr("No mask to push."))
            return
        host = self.parent()
        while host is not None and not hasattr(host, "docman"):
            host = host.parent()
        if host is None or not hasattr(host, "docman"):
            QMessageBox.warning(self, self.tr("No DocManager"),
                                self.tr("Could not find the document manager."))
            return
        name, ok = QInputDialog.getText(
            self, self.tr("New Document Name"), self.tr("Name:"), text="Mask"
        )
        if not ok:
            return
        img = self.mask.astype(np.float32, copy=False)
        meta = {
            "bit_depth": "32-bit floating point",
            "is_mono": True,
            "original_format": "fits",
        }
        new_doc = host.docman.create_document(img, metadata=meta, name=(name or "Mask"))
        try:
            sw = host._find_subwindow_for_doc(new_doc)
            if sw:
                host.mdi.setActiveSubWindow(sw)
        except Exception:
            pass
        self.accept()


# ---------- Mask dialog ----------

class MaskCreationDialog(QDialog):
    """Mask creation UI for SASpro documents (returns a np mask on OK)."""
    def __init__(self, image01: np.ndarray, parent=None,
                 auto_push_on_ok: bool = True, wcs=None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Mask Creation"))
        # Optional WCS enables the Gaia Local DB star-mask augment. Silently
        # unavailable (checkbox greyed) if None or not celestial.
        self.wcs = wcs if (wcs is not None and getattr(wcs, "has_celestial", False)) else None
        self.setWindowFlag(Qt.WindowType.Window, True)
        import platform
        if platform.system() == "Darwin":
            self.setWindowFlag(Qt.WindowType.Tool, True)  
        self.setWindowModality(Qt.WindowModality.NonModal)
        self.setModal(False)
        try:
            self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        except Exception:
            pass  # older PyQt6 versions        
        self.image = np.asarray(image01, dtype=np.float32).copy()
        self.preview_image, self._preview_scale_factor = _downsample_for_preview(self.image, max_dim=1000)

        self.mask: np.ndarray | None = None
        self.live_preview = LivePreviewDialog(self.preview_image, parent=self)
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(120)   # 80-150 ms usually feels good
        self._preview_timer.timeout.connect(self._update_live_preview)
        self._cached_base_mask_full = None
        self._cached_base_mask_full_dirty = True

        self._cached_base_mask_preview = None
        self._cached_base_mask_preview_dirty = True
        # Shapes revision + the last full-resolution mask and its key, so
        # OK right after Preview Mask (same settings) does not rebuild it.
        self._shapes_rev = 0
        self._full_mask_cache = None
        self.mask_type = "Binary"
        self.blur_amount = 0

        # <- this was missing
        self.auto_push_on_ok = auto_push_on_ok

        self._build_ui()
        # Factory settings, before a preset seeds them (seed_from_preset).
        # Left alone: the drawing mode and the shapes (the user's selection),
        # the display stretch, and the Gaia augment box (it loads its saved
        # value while it is built, so _reset_to_factory sets it explicitly).
        self._factory = snapshot_controls(self, exclude=(
            self.free_btn, self.ellipse_btn, self.select_btn,
            self.btn_disp_stretch, self._chk_gaia_augment,
            self.cb_overlay))           # a view preference, like the stretch

    def _reset_to_factory(self):
        restore_controls(self._factory)
        self._chk_gaia_augment.setChecked(False)        # its QSettings default
        # also when the box is greyed out here (already off, so no toggle):
        # the saved preference is what the next solved image opens with
        self._persist_gaia_augment(False)
        self._star_thresh = float(self._spin_star_thresh.value())

    def _persist_gaia_augment(self, on):
        try:
            from PyQt6.QtCore import QSettings
            QSettings("SetiAstro", "SASpro").setValue(
                "mask/gaia_augment", bool(on))
        except Exception:
            pass

    def _build_ui(self):
        # Two columns over a full-width button row: every control on the left
        # (scrolls when a group is tall), the drawing tools and the canvas on
        # the right, taking the extra width; the window is wider than tall.
        outer = QVBoxLayout(self)
        cols = QHBoxLayout()
        outer.addLayout(cols, 1)
        left_w = QWidget()
        layout = QVBoxLayout(left_w)          # the control builders below add here
        layout.setContentsMargins(0, 0, 6, 0)
        self._left_scroll = QScrollArea()
        self._left_scroll.setWidgetResizable(True)
        self._left_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self._left_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._left_scroll.setWidget(left_w)
        right = QVBoxLayout()
        cols.addWidget(self._left_scroll, 0)
        cols.addLayout(right, 1)

        # Mode toolbar
        mode_bar = QHBoxLayout()
        self.free_btn = QPushButton(self.tr("Freehand")); self.free_btn.setCheckable(True)
        self.ellipse_btn = QPushButton(self.tr("Ellipse")); self.ellipse_btn.setCheckable(True)
        self.select_btn = QPushButton(self.tr("Select Entire Image")); self.select_btn.setCheckable(True)
        group = QButtonGroup(self); group.setExclusive(True)
        for b in (self.free_btn, self.ellipse_btn, self.select_btn):
            b.setAutoExclusive(True); group.addButton(b)
            b.setStyleSheet("""
                QPushButton { padding:6px; border:1px solid #888; border-radius:4px; background:transparent; }
                QPushButton:checked { background-color:#0078d4; color:white; border-color:#005a9e; }
            """)
        for btn, mode in ((self.free_btn,'polygon'), (self.ellipse_btn,'ellipse'), (self.select_btn,'select')):
            btn.clicked.connect(lambda _=False, m=mode: self._set_mode(m))
            mode_bar.addWidget(btn)
        self.free_btn.setChecked(True)
        self.free_btn.setToolTip(self.tr(
            "Draw freehand: hold the left mouse button and drag round an area on the image."))
        self.ellipse_btn.setToolTip(self.tr(
            "Draw ellipses: drag on the image, then drag the red handles to resize or "
            "rotate them."))
        self.select_btn.setToolTip(self.tr(
            "Use the whole image as the area (replaces any drawn shapes). The mask "
            "type then decides what is masked."))
        # shape actions next to the shape tools
        mode_bar.addSpacing(12)
        b_undo = QPushButton(self.tr("Undo Shape")); b_undo.clicked.connect(self._undo_shape)
        b_clear = QPushButton(self.tr("Clear Shapes")); b_clear.clicked.connect(self._clear_shapes)
        b_undo.setToolTip(self.tr("Remove the last shape drawn (Ctrl+Z)."))
        b_clear.setToolTip(self.tr(
            "Remove every shape. With no shapes, the whole image is used."))
        mode_bar.addWidget(b_undo)
        mode_bar.addWidget(b_clear)
        right.addLayout(mode_bar)
        # what to do on the image for the current shape tool (see _shape_hint)
        self.lbl_shape_hint = QLabel(self._shape_hint('polygon'))
        self.lbl_shape_hint.setWordWrap(True)
        soft_text(self.lbl_shape_hint)
        right.addWidget(self.lbl_shape_hint)

        display_row = QHBoxLayout()
        right.addLayout(display_row)

        # Display stretch toggle (display-only; never modifies image data)
        self.btn_disp_stretch = QPushButton(self.tr("Toggle Display Stretch"))
        self.btn_disp_stretch.setCheckable(True)
        self.btn_disp_stretch.setToolTip(
            self.tr("Display-only stretch for easier masking on linear images.\n"
            "This does NOT change the image data or the generated mask.")
        )
        self.btn_disp_stretch.toggled.connect(self._toggle_display_stretch)
        self.btn_disp_stretch.setChecked(False)
        self.btn_disp_stretch.setText(self.tr("Enable Display Stretch"))
        display_row.addWidget(self.btn_disp_stretch)

        # Live mask on the canvas itself (a view preference, remembered).
        # Off: the separate Live Mask Preview window, as before.
        self.cb_overlay = QCheckBox(self.tr("Show mask on image"))
        self.cb_overlay.setToolTip(self.tr(
            "Tint the image red where the mask selects it, updated as you change "
            "settings or shapes.\nOff: show the mask in a separate Live Mask "
            "Preview window instead."
        ))
        try:
            from PyQt6.QtCore import QSettings
            self.cb_overlay.setChecked(QSettings("SetiAstro", "SASpro").value(
                "mask/overlay_on_canvas", True, type=bool))
        except Exception:
            self.cb_overlay.setChecked(True)
        self.cb_overlay.toggled.connect(self._on_overlay_toggled)
        display_row.addWidget(self.cb_overlay)
        display_row.addStretch(1)

        # Canvas
        self.canvas = MaskCanvas(self.image)
        self.canvas.shapesChanged.connect(self._on_shapes_changed)
        right.addWidget(self.canvas, 1)

        # Mask type, blur, invert (left column)
        controls = QGridLayout()
        controls.addWidget(QLabel(self.tr("Mask Type:")), 0, 0)
        self.type_dd = QComboBox()
        self.type_dd.addItems([
            "Binary","Range Selection","Diffuse Structure",
            "Lightness","Chrominance","Star Mask",
            "Color: Red","Color: Orange","Color: Yellow",
            "Color: Green","Color: Cyan","Color: Blue","Color: Magenta"
        ])
        self.type_dd.currentTextChanged.connect(lambda t: setattr(self, 'mask_type', t))
        self.type_dd.setToolTip(self.tr(
            "What decides the mask inside your shapes. Binary uses the shapes as they "
            "are; the other types pick pixels by brightness, structure, color or stars."))
        controls.addWidget(self.type_dd, 0, 1, 1, 2)

        # Sliders with a typed value box beside them, kept in step both ways
        # (seed_from_preset re-syncs them after setting sliders silently).
        self._slider_boxes = []

        controls.addWidget(QLabel(self.tr("Edge Blur (px):")), 1, 0)
        self.blur_slider = QSlider(Qt.Orientation.Horizontal); self.blur_slider.setRange(0, EDGE_BLUR_MAX)
        self.blur_slider.valueChanged.connect(lambda v: setattr(self, 'blur_amount', int(v)))
        self.blur_slider.valueChanged.connect(self._schedule_live_preview)
        controls.addWidget(self.blur_slider, 1, 1)
        self.blur_spin = QSpinBox()
        self.blur_spin.setRange(0, EDGE_BLUR_MAX)
        self._pair_slider_box(self.blur_slider, self.blur_spin, 1.0)
        controls.addWidget(self.blur_spin, 1, 2)
        controls.setColumnStretch(1, 1)
        self.blur_slider.setToolTip(self.tr(
            "Softens the edges of the finished mask, in pixels. 0 = hard edges; "
            "higher = a wider, smoother transition."))
        self.blur_spin.setToolTip(self.blur_slider.toolTip())
        # the row labels (column 0) show their control's tooltip
        for _r, _f in ((0, self.type_dd), (1, self.blur_slider)):
            _it = controls.itemAtPosition(_r, 0)
            if _it is not None and _it.widget() is not None:
                _it.widget().setToolTip(_f.toolTip())

        # Invert for the types without their own (Range Selection and
        # Diffuse Structure have one in their groups)
        self.invert_mask_cb = QCheckBox(self.tr("Invert"))
        self.invert_mask_cb.setToolTip(self.tr(
            "Invert the mask: what it selects becomes unselected. With shapes "
            "drawn, it inverts inside them; for Binary it selects everything "
            "outside them."
        ))
        self.invert_mask_cb.toggled.connect(self._schedule_live_preview)
        controls.addWidget(self.invert_mask_cb, 2, 0, 1, 3)
        layout.addLayout(controls)

        # Range Selection
        self.range_box = QGroupBox(self.tr("Range Selection")); g = QGridLayout(self.range_box)
        def add_slider(row: int, name: str, maxv: int, label: str):
            g.addWidget(QLabel(label), row, 0)
            s = QSlider(Qt.Orientation.Horizontal); s.setRange(0, maxv)
            s.setValue(maxv if name == "Upper" else 0)
            box = QDoubleSpinBox()
            box.setRange(0.0, 1.0); box.setDecimals(2); box.setSingleStep(0.01)
            self._pair_slider_box(s, box, 1.0 / maxv)
            s.valueChanged.connect(self._schedule_live_preview)
            g.addWidget(s, row, 1); g.addWidget(box, row, 2)
            return s, box
        self.lower_sl, _ = add_slider(0, "Lower", 100, self.tr("Lower:"))
        self.upper_sl, _ = add_slider(1, "Upper", 100, self.tr("Upper:"))
        self.fuzz_sl,  _ = add_slider(2, "Transition", 100, self.tr("Transition:"))
        g.addWidget(QLabel(self.tr("Blur:")), 3, 0)
        self.smooth_sl = QSlider(Qt.Orientation.Horizontal)
        self.smooth_sl.setRange(1, 200)           # σ in pixels
        self.smooth_sl.setValue(3)                 # a sensible default
        g.addWidget(self.smooth_sl, 3, 1)

        self.smooth_spin = QSpinBox()
        self.smooth_spin.setRange(1, 200)
        self.smooth_spin.setPrefix("σ = ")
        self.smooth_spin.setSuffix(" px")
        self._pair_slider_box(self.smooth_sl, self.smooth_spin, 1.0)
        g.addWidget(self.smooth_spin, 3, 2)
        self.smooth_sl.valueChanged.connect(self._schedule_live_preview)
        self.link_cb   = QCheckBox(self.tr("Link limits")); g.addWidget(self.link_cb, 0, 3, 2, 1)
        self.screen_cb = QCheckBox(self.tr("Screening"));   g.addWidget(self.screen_cb, 4, 0, 1, 4)
        self.light_cb  = QCheckBox(self.tr("Lightness"));   g.addWidget(self.light_cb, 5, 0, 1, 4)
        self.invert_cb = QCheckBox(self.tr("Invert"));      g.addWidget(self.invert_cb, 6, 0, 1, 4)
        self.light_cb.setToolTip(self.tr(
            "Select on CIE lightness (L*) instead of luminance. Saturated colour, "
            "such as red Ha nebulosity, then counts as bright as it looks."
        ))
        self.link_cb.setToolTip(self.tr(
            "Upper follows Lower, so one slider sweeps a narrow brightness band "
            "(widened by Transition)."))
        self.screen_cb.setToolTip(self.tr(
            "Weight the mask by pixel brightness, so brighter pixels get stronger mask "
            "values even inside the range."))
        self.invert_cb.setToolTip(self.tr(
            "Select everything outside the Lower-Upper range instead of inside it."))
        # one tooltip per row: the label (column 0), the slider and its value box
        for _r, _tip in (
            (0, self.tr("Lowest brightness included in the mask, from 0 (black) to 1 (white).")),
            (1, self.tr("Highest brightness included in the mask, from 0 (black) to 1 (white).")),
            (2, self.tr("Width of the soft ramp outside Lower and Upper. 0 = a hard "
                        "cut-off; higher = a smoother fade.")),
            (3, self.tr("Smooths the range mask (Gaussian sigma in pixels). Higher = "
                        "softer and less speckled.")),
        ):
            for _c in (0, 1, 2):
                _it = g.itemAtPosition(_r, _c)
                if _it is not None and _it.widget() is not None:
                    _it.widget().setToolTip(_tip)
        for _cb in (self.screen_cb, self.light_cb, self.invert_cb):
            _cb.toggled.connect(self._schedule_live_preview)
        self.lower_sl.valueChanged.connect(self._on_linked)
        self.link_cb.toggled.connect(self._on_link_switch)
        layout.addWidget(self.range_box); self.range_box.hide()

        # Diffuse Structure Mask
        self.diffuse_box = QGroupBox(self.tr("Diffuse Structure Mask"))
        dg = QGridLayout(self.diffuse_box)
        diffuse_help = QLabel(self.tr(
            "Finds coherent galaxy and nebula structure, including faint emission "
            "and nearby dark dust. Higher sensitivity includes subtler detail."
        ))
        diffuse_help.setWordWrap(True)
        dg.addWidget(diffuse_help, 0, 0, 1, 3)

        self.diffuse_profile = QComboBox()
        self.diffuse_profile.addItem(self.tr("Extended structure"), "extended")
        self.diffuse_profile.addItem(
            self.tr("Brightness weighted"), "brightness_weighted"
        )
        self.diffuse_profile.setToolTip(self.tr(
            "Extended structure protects the whole detected object. Brightness "
            "weighted protects bright cores, arms, and clumps more strongly so "
            "nearby halo and inter-arm regions can darken."
        ))
        dg.addWidget(QLabel(self.tr("Profile:")), 1, 0)
        dg.addWidget(self.diffuse_profile, 1, 1)
        self.diffuse_auto = QPushButton(self.tr("Auto"))
        self.diffuse_auto.setToolTip(self.tr(
            "Analyze this image and choose editable diffuse-mask settings."
        ))
        dg.addWidget(self.diffuse_auto, 1, 2)

        self.diffuse_sensitivity = QSlider(Qt.Orientation.Horizontal)
        self.diffuse_sensitivity.setRange(50, 2000)  # value / 100
        self.diffuse_sensitivity.setSingleStep(5)
        self.diffuse_sensitivity.setPageStep(10)
        self.diffuse_sensitivity.setValue(100)
        self.diffuse_sensitivity.setToolTip(
            self.tr("Higher values retain fainter connected nebulosity; lower values are more selective.")
        )
        self.diffuse_sensitivity_label = QLabel("1.00")
        dg.addWidget(QLabel(self.tr("Sensitivity:")), 2, 0)
        dg.addWidget(self.diffuse_sensitivity, 2, 1)
        dg.addWidget(self.diffuse_sensitivity_label, 2, 2)

        self.diffuse_feather = QSlider(Qt.Orientation.Horizontal)
        self.diffuse_feather.setRange(0, 40)  # value * 0.25 percent
        self.diffuse_feather.setSingleStep(1)
        self.diffuse_feather.setPageStep(4)
        self.diffuse_feather.setValue(3)
        self.diffuse_feather.setToolTip(
            self.tr("Soft-edge sigma as a percentage of the image's shorter side.")
        )
        self.diffuse_feather_label = QLabel("0.75 %")
        dg.addWidget(QLabel(self.tr("Feather:")), 3, 0)
        dg.addWidget(self.diffuse_feather, 3, 1)
        dg.addWidget(self.diffuse_feather_label, 3, 2)

        self.diffuse_min_area = QSlider(Qt.Orientation.Horizontal)
        self.diffuse_min_area.setRange(1, 500)  # value / 100 percent
        self.diffuse_min_area.setSingleStep(1)
        self.diffuse_min_area.setPageStep(10)
        self.diffuse_min_area.setValue(10)
        self.diffuse_min_area.setToolTip(
            self.tr(
                "Reject disconnected objects smaller than this percentage of "
                "the image. This is a discrete keep/reject filter, so each "
                "connected object changes as a whole."
            )
        )
        self.diffuse_min_area_label = QLabel("0.10 %")
        dg.addWidget(QLabel(self.tr("Minimum object area:")), 4, 0)
        dg.addWidget(self.diffuse_min_area, 4, 1)
        dg.addWidget(self.diffuse_min_area_label, 4, 2)

        self.diffuse_envelope = QSlider(Qt.Orientation.Horizontal)
        self.diffuse_envelope.setRange(0, 100)  # value * 0.25 percent
        self.diffuse_envelope.setSingleStep(1)
        self.diffuse_envelope.setPageStep(4)
        self.diffuse_envelope.setValue(0)
        self.diffuse_envelope.setToolTip(self.tr(
            "Reach into nearby faint or dark structure and fill inward gaps up "
            "to this fraction of the image. High values may bridge nearby structures."
        ))
        self.diffuse_envelope_label = QLabel("0.00 %")
        dg.addWidget(QLabel(self.tr("Envelope fill:")), 5, 0)
        dg.addWidget(self.diffuse_envelope, 5, 1)
        dg.addWidget(self.diffuse_envelope_label, 5, 2)

        self.diffuse_reject_stars = QCheckBox(self.tr("Suppress compact stars"))
        self.diffuse_reject_stars.setChecked(False)
        self.diffuse_reject_stars.setToolTip(self.tr(
            "Ignore star-sized bright points while finding the structure, so stars "
            "are left out of the mask. Leave it off for starless images or when "
            "stars should stay protected."
        ))
        dg.addWidget(self.diffuse_reject_stars, 6, 0, 1, 3)

        self.diffuse_quality = QComboBox()
        self.diffuse_quality.addItem(self.tr("Low"), 700)
        self.diffuse_quality.addItem(self.tr("Medium"), 1400)
        self.diffuse_quality.addItem(self.tr("Ultra"), 0)
        self.diffuse_quality.setCurrentIndex(1)
        self.diffuse_quality.setToolTip(self.tr(
            "Low is fastest, Medium balances detail and speed, and Ultra "
            "keeps the final structure outline at the document's native "
            "pixel resolution."
        ))
        dg.addWidget(QLabel(self.tr("Quality:")), 7, 0)
        dg.addWidget(self.diffuse_quality, 7, 1, 1, 2)

        self.diffuse_invert = QCheckBox(self.tr("Invert"))
        self.diffuse_invert.setToolTip(
            self.tr("Protect the background instead of the detected diffuse structure.")
        )
        dg.addWidget(self.diffuse_invert, 8, 0, 1, 3)
        dg.setColumnStretch(2, 1)
        # the row labels (column 0) and value readouts show their control's tooltip
        for _r, _f in ((1, self.diffuse_profile), (2, self.diffuse_sensitivity),
                       (3, self.diffuse_feather), (4, self.diffuse_min_area),
                       (5, self.diffuse_envelope), (7, self.diffuse_quality)):
            for _c in (0, 2):
                _it = dg.itemAtPosition(_r, _c)
                _w = _it.widget() if _it is not None else None
                if _w is not None and _w is not _f and isinstance(_w, QLabel):
                    _w.setToolTip(_f.toolTip())

        def update_diffuse_sensitivity(value):
            self.diffuse_sensitivity_label.setText(f"{value / 100.0:.2f}")
            self._schedule_live_preview()

        def update_diffuse_feather(value):
            self.diffuse_feather_label.setText(f"{value * 0.25:.2f} %")
            self._schedule_live_preview()

        def update_diffuse_min_area(value):
            self.diffuse_min_area_label.setText(f"{value / 100.0:.2f} %")
            self._schedule_live_preview()

        def update_diffuse_envelope(value):
            self.diffuse_envelope_label.setText(f"{value * 0.25:.2f} %")
            self._schedule_live_preview()

        def auto_tune_diffuse():
            self.diffuse_auto.setEnabled(False)
            self.diffuse_auto.setText(self.tr("Analyzing…"))
            QApplication.processEvents()
            try:
                settings = suggest_diffuse_structure_settings(self.image)
                profile_index = self.diffuse_profile.findData(settings["profile"])
                if profile_index >= 0:
                    self.diffuse_profile.setCurrentIndex(profile_index)
                self.diffuse_sensitivity.setValue(
                    round(float(settings["sensitivity"]) * 100.0)
                )
                self.diffuse_feather.setValue(
                    round(float(settings["feather_fraction"]) * 400.0)
                )
                self.diffuse_min_area.setValue(
                    round(float(settings["min_area_fraction"]) * 10000.0)
                )
                self.diffuse_envelope.setValue(
                    round(float(settings["envelope_fraction"]) * 400.0)
                )
            except Exception as exc:
                QMessageBox.warning(
                    self,
                    self.tr("Auto mask analysis failed"),
                    str(exc),
                )
            finally:
                self.diffuse_auto.setText(self.tr("Auto"))
                self.diffuse_auto.setEnabled(True)
            self._schedule_live_preview()

        self.diffuse_sensitivity.valueChanged.connect(update_diffuse_sensitivity)
        self.diffuse_feather.valueChanged.connect(update_diffuse_feather)
        self.diffuse_min_area.valueChanged.connect(update_diffuse_min_area)
        self.diffuse_envelope.valueChanged.connect(update_diffuse_envelope)
        self.diffuse_auto.clicked.connect(auto_tune_diffuse)
        self.diffuse_profile.currentIndexChanged.connect(self._schedule_live_preview)
        self.diffuse_reject_stars.toggled.connect(self._schedule_live_preview)
        self.diffuse_quality.currentIndexChanged.connect(self._schedule_live_preview)
        self.diffuse_invert.toggled.connect(self._schedule_live_preview)
        layout.addWidget(self.diffuse_box)
        self.diffuse_box.hide()

        # Color masks: Soft (proportional), as in Selective Color
        self.color_box = QGroupBox(self.tr("Color Mask"))
        cl = QHBoxLayout(self.color_box)
        self.color_soft_cb = QCheckBox(self.tr("Soft (proportional)"))
        self.color_soft_cb.setChecked(False)
        self.color_soft_cb.setToolTip(self.tr(
            "Weight the mask by how strongly each pixel shows the colour instead "
            "of a hard in/out selection. The edges of the hue range fade over "
            "10°, and grey pixels drop out. Softens blobby, speckled colour masks."
        ))
        self.color_soft_by = QComboBox()
        # read by index, never by text
        self.color_soft_by.addItems([self.tr("Chromaticity"), self.tr("Lightness")])
        self.color_soft_by.setToolTip(self.tr(
            "Chromaticity: the more vivid a pixel's colour, the higher its mask value.\n"
            "Lightness: the brighter the pixel, the higher its mask value; pixels "
            "with almost no colour are left out."
        ))
        self.color_soft_by_lbl = QLabel(self.tr("by"))
        self.color_soft_by_lbl.setToolTip(self.color_soft_by.toolTip())
        for _w in (self.color_soft_by, self.color_soft_by_lbl):
            _w.setEnabled(False)
            self.color_soft_cb.toggled.connect(_w.setEnabled)
        self.color_soft_cb.toggled.connect(self._schedule_live_preview)
        self.color_soft_by.currentIndexChanged.connect(self._schedule_live_preview)
        cl.addWidget(self.color_soft_cb)
        cl.addWidget(self.color_soft_by_lbl)
        cl.addWidget(self.color_soft_by)
        cl.addStretch(1)
        layout.addWidget(self.color_box)
        self.color_box.hide()

        self._build_star_thresh_controls(layout)
        self.type_dd.currentTextChanged.connect(self._on_type_changed)


        # Preview (Undo / Clear Shapes sit with the shape tools, right column)
        rowb = QHBoxLayout()
        b_preview = QPushButton(self.tr("Preview Mask")); b_preview.clicked.connect(self._preview_mask)
        b_preview.setToolTip(self.tr(
            "Build the mask at full resolution and show it in a window, where it can "
            "also be opened as a new image."))
        rowb.addWidget(b_preview)
        rowb.addStretch(1)
        layout.addLayout(rowb)

        self.status_label = QLabel("")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)
        layout.addStretch(1)            # the groups stay at the top of the column

        # ── Bottom row: drag-to-canvas grip (lower-left) + OK/Cancel (right)
        # The grip is a PI-style "new instance" handle. Dragging it onto an
        # image applies the mask with the live UI settings headlessly;
        # dragging onto empty canvas creates a shortcut carrying them.
        # Shapes drawn on the canvas are deliberately NOT included in the
        # preset — a dropped mask shortcut defaults to the full image
        # (same rule as _create_mask_from_shapes_at_size's empty-shapes
        # fallback). If the user wants a region-restricted mask, that's
        # a UI session, not a draggable preset.
        bottom_row = QHBoxLayout()

        try:
            from setiastro.saspro.shortcuts import PresetDragHandle
            # Prefer the Create Mask toolbar icon so the grip reads as the
            # same tool at a glance; fall back to no icon (the handle's own
            # braille glyph) if the resource import fails in some builds.
            grip_icon = None
            try:
                from setiastro.saspro.resources import maskcreate_path
                _ic = QIcon(maskcreate_path)
                if not _ic.isNull():
                    grip_icon = _ic
            except Exception:
                grip_icon = None

            # command_id MUST match the id the main window's toolbar_mixin
            # registered the QAction under — "create_mask", not
            # "mask_creation". The ShortcutManager's grip/drop dispatch
            # checks self.registry[command_id]; an unknown id makes
            # add_shortcut return None (hence the "no-entry" cursor the
            # user saw when dragging onto the canvas).
            self.preset_drag_handle = PresetDragHandle(
                "create_mask",
                self._mask_params,
                icon=grip_icon,
                tooltip=self.tr(
                    "Drag to the canvas to create a Mask Creation shortcut\n"
                    "with these exact settings.\n"
                    "Drop directly on an image to generate the mask headlessly."
                ),
                parent=self,
            )
            bottom_row.addWidget(self.preset_drag_handle)
        except Exception:
            # shortcuts module not available in this build; grip simply isn't
            # shown. Dialog, Preview, OK, etc. all keep working.
            self.preset_drag_handle = None

        bottom_row.addStretch(1)

        # OK / Cancel
        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, parent=self)
        btns.accepted.connect(self._accept_apply); btns.rejected.connect(self.reject)
        self.btn_reset = make_reset_button(self)
        self.btn_reset.clicked.connect(self._reset_to_factory)
        btns.addButton(self.btn_reset, QDialogButtonBox.ButtonRole.ActionRole)
        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        btn_row.addWidget(btns)
        outer.addLayout(btn_row)
        # Grip + help: their own row at the bottom (grip left, help right)
        bottom_row.addWidget(make_help_button("mask_creation", self))
        outer.addLayout(bottom_row)

        self._undo_shortcut = QShortcut(QKeySequence("Ctrl+Z"), self)
        self._undo_shortcut.activated.connect(self._undo_shape)


        self.canvas.installEventFilter(self)

        # Space + left-drag pans the canvas (as in Blemish Blaster / Clone
        # Stamp). Filtered at the application level because a focused button
        # (Freehand, Undo Shape...) takes Space as a click. Removed when the
        # dialog finishes (OK, Cancel, Esc or closing the window).
        try:
            QApplication.instance().installEventFilter(self)
        except Exception:
            pass
        self.finished.connect(self._remove_space_filter)

        # Left column: as wide as its widest control needs (word-wrapped help
        # texts excepted), plus room for its scroll bar.
        # Hidden groups do not count in a layout's hint, so measure each one.
        left_w.updateGeometry()
        widest = left_w.minimumSizeHint().width()
        for w in (self.range_box, self.diffuse_box, self.color_box,
                  self._star_thresh_row, self._gaia_augment_row):
            try:
                w.updateGeometry()
                widest = max(widest, w.minimumSizeHint().width())
            except Exception:
                pass
        col_w = max(360, min(480, widest))
        self._left_scroll.setFixedWidth(
            col_w + self._left_scroll.verticalScrollBar().sizeHint().width() + 8)

        self.resize(1320, 780)

        self.zoom_bar = PreviewZoomBar.under(
            self,
            self.canvas.viewport(),
            actual=lambda: self.canvas.set_zoom(1.0),
            zoom_out=lambda: self._zoom_canvas(1 / 1.25),
            zoom_in=lambda: self._zoom_canvas(1.25),
            fit=self._fit_canvas,
            scale=lambda: abs(self.canvas.transform().m11()),
            pinch_zoom=lambda f: self.canvas.set_zoom(self.canvas._zoom * f),
            native_middle=True,
        )

    def _on_mask_type_changed(self, mask_type: str):
        is_star = (mask_type == "Star Mask")  # match your exact string
        self._star_thresh_row.setVisible(is_star)
        self._btn_trial_detect.setVisible(is_star)
        if hasattr(self, "_gaia_augment_row"):
            self._gaia_augment_row.setVisible(is_star)

    def _build_star_thresh_controls(self, parent_layout):
        """Call this during __init__ to build the hidden threshold row."""
        from PyQt6.QtWidgets import QHBoxLayout, QLabel, QDoubleSpinBox, QPushButton

        # Threshold row (and the large-star box under it: the left column is
        # narrow)
        self._star_thresh_row = QWidget()
        _rows = QVBoxLayout(self._star_thresh_row)
        _rows.setContentsMargins(0, 0, 0, 0)
        row_layout = QHBoxLayout()
        _rows.addLayout(row_layout)

        lbl = QLabel(self.tr("Detection Threshold (σ):"))
        lbl.setStyleSheet("font-size:11px;")      # palette colour: readable in both themes

        self._spin_star_thresh = QDoubleSpinBox()
        self._spin_star_thresh.setRange(0.5, 50.0)
        self._spin_star_thresh.setSingleStep(0.5)
        self._spin_star_thresh.setValue(3.0)
        self._spin_star_thresh.setFixedWidth(70)
        self._spin_star_thresh.setToolTip(
            self.tr("Lower = detect more/fainter stars (may over-detect).\n"
            "Higher = only bright stars detected.\n"
            "Use Trial Detect to test before generating the mask.")
        )
        lbl.setToolTip(self._spin_star_thresh.toolTip())
        self._spin_star_thresh.valueChanged.connect(
            lambda v: setattr(self, "_star_thresh", float(v))
        )
        # a new threshold needs a new detection: clears the preview until then
        self._spin_star_thresh.valueChanged.connect(self._schedule_live_preview)

        # Large detections: stars, or galaxy cores / nebula knots? Judged per
        # detection (_mc_big_is_star); off = the old rule, none of them drawn.
        self._chk_big_stars = QCheckBox(self.tr("Include large stars"))
        self._chk_big_stars.setChecked(True)
        self._chk_big_stars.setToolTip(self.tr(
            "Also mask detections larger than 10 px that look like stars: bright, "
            "round, standing clear of their surroundings, with a steep edge.\n"
            "Galaxy cores and nebula knots are left out. Off: no detection larger "
            "than 10 px is masked (the old behaviour)."
        ))
        self._chk_big_stars.toggled.connect(self._schedule_live_preview)

        row_layout.addWidget(lbl)
        row_layout.addWidget(self._spin_star_thresh)
        row_layout.addStretch()
        _rows.addWidget(self._chk_big_stars)
        parent_layout.addWidget(self._star_thresh_row)

        # Gaia augment: SEP finds what it can, Gaia fills in the catalogued
        # stars SEP missed (saturated cores, dim ones below threshold).
        # Requires plate-solved WCS and the astrometric library installed.
        self._gaia_augment_row = QWidget()
        gar_layout = QHBoxLayout(self._gaia_augment_row)
        gar_layout.setContentsMargins(0, 0, 0, 0)

        self._chk_gaia_augment = QCheckBox(self.tr("Augment with Gaia Local DB"))
        self._chk_gaia_augment.setStyleSheet("font-size:11px;")
        try:
            from PyQt6.QtCore import QSettings
            self._chk_gaia_augment.setChecked(
                QSettings("SetiAstro", "SASpro").value(
                    "mask/gaia_augment", False, type=bool))
        except Exception:
            pass

        self._chk_gaia_augment.toggled.connect(self._persist_gaia_augment)

        # Availability gate — grey out with an explanatory tooltip when it
        # can't work, rather than failing silently or throwing at generate.
        gaia_ok, gaia_reason = self._check_gaia_augment_available()
        self._chk_gaia_augment.setEnabled(gaia_ok)
        if not gaia_ok:
            # Off for this image only: quietly, so the toggle handler does not
            # save False over the user's preference.
            self._chk_gaia_augment.blockSignals(True)
            self._chk_gaia_augment.setChecked(False)
            self._chk_gaia_augment.blockSignals(False)
            self._chk_gaia_augment.setToolTip(gaia_reason)
        else:
            self._chk_gaia_augment.setToolTip(
                self.tr("Add Gaia Local DB catalogued stars to the mask, sized to match\n"
                "the SEP-detected stars. Handles saturated cores SEP misses.\n"
                "Requires a plate-solved image and an installed astrometric band.")
            )

        # Max-G limit so wide-field frames don't spend a minute masking
        # 10,000 faint stars nobody cares about.
        lbl_g = QLabel(self.tr("Max G:"))
        lbl_g.setStyleSheet("font-size:11px;")
        self._spin_gaia_maxg = QDoubleSpinBox()
        self._spin_gaia_maxg.setRange(6.0, 20.0)
        self._spin_gaia_maxg.setSingleStep(0.5)
        self._spin_gaia_maxg.setDecimals(1)
        self._spin_gaia_maxg.setValue(17.0)
        self._spin_gaia_maxg.setFixedWidth(60)
        self._spin_gaia_maxg.setToolTip(
            self.tr("Skip Gaia stars fainter than this G magnitude.\n"
            "17 is a good default; raise for very deep/narrowband data.")
        )
        lbl_g.setToolTip(self._spin_gaia_maxg.toolTip())

        gar_layout.addWidget(self._chk_gaia_augment)
        gar_layout.addSpacing(12)
        gar_layout.addWidget(lbl_g)
        gar_layout.addWidget(self._spin_gaia_maxg)
        gar_layout.addStretch()
        parent_layout.addWidget(self._gaia_augment_row)
        self._chk_gaia_augment.toggled.connect(self._schedule_live_preview)
        self._spin_gaia_maxg.valueChanged.connect(self._schedule_live_preview)

        # Trial Detect button
        self._btn_trial_detect = QPushButton(self.tr("🔍 Trial Detect"))
        self._btn_trial_detect.setFixedHeight(26)
        self._btn_trial_detect.setStyleSheet(
            "QPushButton{background:#0f3460;color:#eaeaea;border-radius:4px;font-size:11px;}"
            "QPushButton:hover{background:#e94560;color:#fff;}"
        )
        self._btn_trial_detect.setToolTip(
            self.tr("Detect stars with the current threshold, report how many were "
            "found and show the mask on the image.\nPreview Mask and OK reuse "
            "this detection until the threshold changes.")
        )
        self._btn_trial_detect.clicked.connect(self._run_trial_detect)
        parent_layout.addWidget(self._btn_trial_detect)

        # Result label
        self._lbl_trial_result = QLabel("")
        self._lbl_trial_result.setStyleSheet("color:#888;font-size:10px;")
        self._lbl_trial_result.setWordWrap(True)
        parent_layout.addWidget(self._lbl_trial_result)

        # Hide by default
        self._star_thresh_row.setVisible(False)
        self._btn_trial_detect.setVisible(False)
        self._lbl_trial_result.setVisible(False)
        if hasattr(self, "_gaia_augment_row"):
            self._gaia_augment_row.setVisible(False)

    def _run_trial_detect(self):
        img = getattr(self, "image", None)
        if img is None:
            self._lbl_trial_result.setText(self.tr("⚠  No image loaded."))
            self._lbl_trial_result.setVisible(True)
            return

        thresh = self._star_threshold()

        self._btn_trial_detect.setEnabled(False)
        self._lbl_trial_result.setText(self.tr("Detecting…"))
        self._lbl_trial_result.setVisible(True)
        QApplication.processEvents()

        try:
            if not self._detect_stars():
                self._lbl_trial_result.setText("")
                self._lbl_trial_result.setVisible(False)
                return
            det = self._star_det
            n = len(det["objs"])

            if n == 0:
                msg = self.tr("⚠  No stars detected at σ={0:.1f} — try lowering the threshold.").format(thresh)
                color = "#ffc107"
            elif n > 100000:
                msg = (self.tr("⚠  {0:,} objects detected at σ={1:.1f} — "
                       "threshold is probably too low. Try raising it.").format(n, thresh))
                color = "#ff9800"
            elif n > 20000:
                msg = (self.tr("⚠  {0:,} stars detected at σ={1:.1f} — "
                       "quite high, consider raising the threshold.").format(n, thresh))
                color = "#ffc107"
            else:
                msg = self.tr("✓  {0:,} stars detected at σ={1:.1f}").format(n, thresh)
                color = "#4caf50"
            if det.get("n_big"):
                msg += "\n" + self.tr(
                    "{0:,} larger than 10 px: {1:,} look like stars, {2:,} like "
                    "galaxy cores or nebula (left out)."
                ).format(det["n_big"], det["n_big_kept"], det["n_big"] - det["n_big_kept"])

            self._lbl_trial_result.setText(msg)
            self._lbl_trial_result.setStyleSheet(
                f"color:{color};font-size:10px;"
            )
            self._schedule_live_preview()       # the mask on the image

        except Exception as e:
            err = str(e)
            if "pixel buffer full" in err or "pixstack" in err.lower():
                msg = (self.tr("⚠  Too many active pixels at σ={0:.1f}. "
                       "Raise the threshold significantly.").format(thresh))
                color = "#e94560"
            else:
                msg = self.tr("⚠  Detection error: {0}").format(err)
                color = "#e94560"
            self._lbl_trial_result.setText(msg)
            self._lbl_trial_result.setStyleSheet(f"color:{color};font-size:10px;")

        finally:
            self._btn_trial_detect.setEnabled(True)

    def _set_status(self, text: str):
        self.status_label.setText(text)
        QApplication.processEvents()

    # ---- typed value boxes beside sliders
    def _pair_slider_box(self, slider, box, scale: float):
        """Keep box == slider * scale both ways. Typing moves the slider (and
        everything the slider drives); moving the slider updates the box."""
        def _from_slider(v):
            box.blockSignals(True)
            box.setValue(v * scale if isinstance(box, QDoubleSpinBox) else int(v))
            box.blockSignals(False)

        def _from_box(v):
            slider.setValue(int(round(float(v) / scale)))

        slider.valueChanged.connect(_from_slider)
        box.valueChanged.connect(_from_box)
        _from_slider(slider.value())
        self._slider_boxes.append(_from_slider)
        _from_slider.slider = slider

    def _sync_slider_boxes(self):
        """After sliders were set with their signals blocked (presets)."""
        for f in getattr(self, "_slider_boxes", []):
            f(f.slider.value())

    # ---- live mask preview (on the canvas, or the floating window)
    def _live_supported(self, t: str | None = None) -> bool:
        t = self.mask_type if t is None else t
        if t == "Star Mask":
            # needs a detection; it is never run just to refresh a preview
            return self._star_detection_ready()
        return (t in ("Binary", "Range Selection", "Diffuse Structure",
                      "Lightness", "Chrominance") or t.startswith("Color:"))

    def _on_overlay_toggled(self, on: bool):
        try:
            from PyQt6.QtCore import QSettings
            QSettings("SetiAstro", "SASpro").setValue("mask/overlay_on_canvas", bool(on))
        except Exception:
            pass
        if on:
            if self.live_preview.isVisible():
                self.live_preview.close()
        else:
            self.canvas.set_mask_overlay(None)
            if self._live_supported() and not self.live_preview.isVisible():
                self.live_preview.show()
        self._schedule_live_preview()

    def _invalidate_base_mask(self):
        self._cached_base_mask_full_dirty = True
        self._cached_base_mask_preview_dirty = True
        self._shapes_rev += 1          # part of the full-mask cache key

    def _on_shapes_changed(self):
        self._invalidate_base_mask()
        self._schedule_live_preview()

    def _get_base_mask_full(self) -> np.ndarray | None:
        if self._cached_base_mask_full is None or self._cached_base_mask_full_dirty:
            try:
                h, w = self.image.shape[:2]
                self._cached_base_mask_full = self._create_mask_from_shapes_at_size(h, w)
                self._cached_base_mask_full_dirty = False
            except RuntimeError as e:
                QMessageBox.warning(self, self.tr("Mask creation failed"), str(e))
                return None
        return self._cached_base_mask_full


    def _get_base_mask_preview(self) -> np.ndarray | None:
        if self._cached_base_mask_preview is None or self._cached_base_mask_preview_dirty:
            try:
                h, w = self.preview_image.shape[:2]
                self._cached_base_mask_preview = self._create_mask_from_shapes_at_size(h, w)
                self._cached_base_mask_preview_dirty = False
            except RuntimeError as e:
                QMessageBox.warning(self, self.tr("Mask creation failed"), str(e))
                return None
        return self._cached_base_mask_preview

    def _create_mask_from_shapes_at_size(self, out_h: int, out_w: int) -> np.ndarray:
        # No shapes drawn and the user didn't click "Select Entire Image"
        # (that action adds a full-frame polygon, which lands in this list).
        # Default to the whole frame so a plain "Green" / "Range Selection"
        # / "Star Mask" workflow produces a usable mask instead of all-black
        # — the usual confused-black-mask bug: user picks a type, hits
        # Preview or OK, gets nothing, has no idea why. No cv2 needed on
        # this branch, so we return before the cv2 guard too.
        if not self.canvas.shapes:
            return np.ones((out_h, out_w), dtype=np.float32)

        if cv2 is None:
            raise RuntimeError("OpenCV (cv2) is required for mask creation.")

        full_h, full_w = self.image.shape[:2]
        sx = float(out_w) / float(full_w)
        sy = float(out_h) / float(full_h)

        mask = np.zeros((out_h, out_w), dtype=np.uint8)

        for s in self.canvas.shapes:
            if isinstance(s, QGraphicsPolygonItem):
                # scene coordinates: a dragged polygon keeps its drawn
                # polygon() and only changes pos()
                pts = s.mapToScene(s.polygon())
                arr = np.array(
                    [[int(round(p.x() * sx)), int(round(p.y() * sy))] for p in pts],
                    dtype=np.int32
                )
                if len(arr) >= 3:
                    cv2.fillPoly(mask, [arr], 1)

            elif isinstance(s, InteractiveEllipseItem):
                r = s.rect()
                scenep = s.mapToScene(r.center())

                cx = int(round(scenep.x() * sx))
                cy = int(round(scenep.y() * sy))
                rx = max(1, int(round((r.width() * 0.5) * sx)))
                ry = max(1, int(round((r.height() * 0.5) * sy)))
                angle = float(s.rotation())

                cv2.ellipse(mask, (cx, cy), (rx, ry), angle, 0, 360, 1, -1)

        return (mask > 0).astype(np.float32)

    def _schedule_live_preview(self, *_):
        if not hasattr(self, "cb_overlay"):
            return                      # still building the UI
        if self._live_supported():
            self._preview_timer.start()
        else:
            self.canvas.set_mask_overlay(None)

    def _undo_shape(self):
        if not self.canvas.undo_last_shape():
            return
        self._invalidate_base_mask()
        self._schedule_live_preview()


    def _shape_hint(self, mode: str) -> str:
        """The line under the shape tools: what to do on the image."""
        if mode == 'ellipse':
            return self.tr(
                "Ellipse: drag on the image to draw one. Drag it to move it; drag its "
                "red side handles to resize it and the handle above it to rotate it. "
                "Ctrl+Z removes the last shape. The mouse wheel zooms; drag with the "
                "middle button, or hold Space and drag, to pan.")
        if mode == 'select':
            return self.tr(
                "The whole image is selected (green). To draw your own shapes instead, "
                "click Clear Shapes, then Freehand or Ellipse.")
        return self.tr(
            "Freehand: on the image, hold the left mouse button and drag round the area "
            "to mask; release to close the shape. With no shape, the whole image is "
            "used. Ctrl+Z removes the last shape. The mouse wheel zooms; drag with the "
            "middle button, or hold Space and drag, to pan.")

    # ---- callbacks
    def _set_mode(self, mode: str):
        self.canvas.set_mode(mode)
        try:
            self.lbl_shape_hint.setText(self._shape_hint(mode))
        except Exception:
            pass
        if mode == 'select':
            self.canvas.select_entire_image()
            self._invalidate_base_mask()
            self._schedule_live_preview()

    def _clear_shapes(self):
        self.canvas.clear_shapes()
        self._invalidate_base_mask()
        self._schedule_live_preview()

    def _on_type_changed(self, txt: str):
        show_range = (txt == "Range Selection")
        show_diffuse = (txt == "Diffuse Structure")
        show_color = txt.startswith("Color:")
        self.range_box.setVisible(show_range)
        self.diffuse_box.setVisible(show_diffuse)
        self.color_box.setVisible(show_color)
        # Range Selection and Diffuse Structure have their own Invert
        self.invert_mask_cb.setVisible(not (show_range or show_diffuse))
        if self._live_supported(txt):
            if not self.cb_overlay.isChecked() and not self.live_preview.isVisible():
                self.live_preview.show()
            self._schedule_live_preview()
        else:
            if self.live_preview.isVisible():
                self.live_preview.close()
            self.canvas.set_mask_overlay(None)

        is_star = (txt == "Star Mask")
        self._star_thresh_row.setVisible(is_star)
        self._btn_trial_detect.setVisible(is_star)
        self._lbl_trial_result.setVisible(is_star and self._lbl_trial_result.text() != "")
        if hasattr(self, "_gaia_augment_row"):
            self._gaia_augment_row.setVisible(is_star)

    def _on_link_switch(self, checked: bool):
        if checked:
            self.upper_sl.setValue(self.lower_sl.value())

    def _on_linked(self, v: int):
        if self.link_cb.isChecked():
            self.upper_sl.setValue(v)

    def _toggle_display_stretch(self, enabled: bool):
        try:
            self.canvas.set_display_stretch_enabled(bool(enabled))

            # keep button label in sync
            self.btn_disp_stretch.setText(
                self.tr("Disable Display Stretch") if enabled else self.tr("Enable Display Stretch")
            )

            # Keep the live preview background in sync, at the preview's own
            # size (the full-resolution stretched frame made every live update
            # re-convert all of it)
            if hasattr(self, "live_preview") and self.live_preview is not None:
                self.live_preview.set_base_image(
                    _display_stretch(self.preview_image) if enabled else self.preview_image)
                if self.live_preview.isVisible():
                    self._update_live_preview()
        except Exception:
            pass


    # ---- generators
    def _component_lightness(self, image: np.ndarray | None = None) -> np.ndarray:
        # Rec.601 luma, threaded; the same values as the old inline expression
        return _mc_range_component(self.image if image is None else image, False)

    def _range_selection_mask(self, comp01: np.ndarray, L, U, fuzz, smooth, screening, invert):
        return _mc_range_mask(comp01, L, U, fuzz, smooth, screening, invert)

    def _generate_color_mask(self, color: str, image: np.ndarray | None = None) -> np.ndarray:
        img = self.image if image is None else image
        if cv2 is None:
            QMessageBox.warning(self, self.tr("Missing OpenCV"), self.tr("Color masks require OpenCV (cv2)."))
            return np.zeros(img.shape[:2], dtype=np.float32)
        return _mc_color_mask(
            img, color,
            soft=self.color_soft_cb.isChecked(),
            soft_by=("lightness" if self.color_soft_by.currentIndex() == 1 else "chroma"),
        )

    def _generate_chrominance(self, image: np.ndarray | None = None) -> np.ndarray:
        img = self.image if image is None else image
        if cv2 is None or img.ndim != 3:
            if image is None:            # not for every live-preview refresh
                QMessageBox.warning(self, self.tr("Needs RGB + OpenCV"), self.tr("Chrominance mask requires an RGB image and OpenCV."))
            return np.zeros(img.shape[:2], dtype=np.float32)
        return _mc_chrominance(img)

    def _check_gaia_augment_available(self) -> tuple[bool, str]:
        """Availability + reason string for the Gaia augment checkbox."""
        if getattr(self, "wcs", None) is None:
            return (False,
                    self.tr("Gaia augment requires a plate-solved image.\n"
                    "Run Plate Solve on the image first."))
        try:
            from setiastro.saspro.gaia_database import get_astro_library
            if not get_astro_library().installed_bands():
                return (False,
                        self.tr("No Gaia Local DB astrometric bands installed.\n"
                        "Open Settings → Gaia Local DB Library → Astrometry to install."))
        except Exception as e:
            return (False, self.tr("Gaia astrometric library unavailable:\n{0}").format(e))
        return (True, "")

    def _augment_star_mask_with_gaia(self, out: np.ndarray, sep_objs) -> np.ndarray:
        """
        Add Gaia Local DB catalogued stars to a SEP-derived star mask. Radius
        per Gaia star is derived from a fit of SEP radius vs. G-mag on
        stars that appear in both — so the drawn circles visually match
        what SEP produced.
        """
        if not getattr(self, "_chk_gaia_augment", None) \
                or not self._chk_gaia_augment.isChecked():
            return out
        if getattr(self, "wcs", None) is None or cv2 is None:
            return out

        import numpy as np
        try:
            from setiastro.saspro.gaia_database import get_astro_library
            astro_lib = get_astro_library()
            if not astro_lib.installed_bands():
                return out
        except Exception as e:
            print(f"[MaskGaia] library open failed: {e}")
            return out

        h, w = out.shape[:2]
        wcs = self.wcs

        # Frame extent in sky coords via the four corners.
        try:
            corners_px = np.array([[0, 0], [w - 1, 0],
                                   [w - 1, h - 1], [0, h - 1]], dtype=np.float64)
            sky = wcs.pixel_to_world(corners_px[:, 0], corners_px[:, 1])
            ra_arr  = np.asarray(sky.ra.deg,  dtype=np.float64)
            dec_arr = np.asarray(sky.dec.deg, dtype=np.float64)
        except Exception as e:
            print(f"[MaskGaia] WCS corner mapping failed: {e}")
            return out

        dec_lo, dec_hi = float(dec_arr.min()), float(dec_arr.max())
        # Wraparound-aware RA range: if the span > 180° we've straddled 0/360.
        ra_min, ra_max = float(ra_arr.min()), float(ra_arr.max())
        if ra_max - ra_min > 180.0:
            ra_lo, ra_hi = ra_max, ra_min       # find_stars_in_box handles wrap
        else:
            ra_lo, ra_hi = ra_min, ra_max

        try:
            max_g = float(self._spin_gaia_maxg.value())
        except Exception:
            max_g = 17.0

        try:
            stars = astro_lib.find_stars_in_box(
                ra_lo, ra_hi, dec_lo, dec_hi, max_mag=max_g)
        except Exception as e:
            print(f"[MaskGaia] catalog query failed: {e}")
            return out
        if not stars:
            print("[MaskGaia] no catalog stars in frame")
            return out

        # Sky → pixel for all Gaia stars in one call.
        try:
            g_ra  = np.array([s.ra  for s in stars], dtype=np.float64)
            g_dec = np.array([s.dec for s in stars], dtype=np.float64)
            xs, ys = wcs.world_to_pixel_values(g_ra, g_dec)
            xs = np.asarray(xs, dtype=np.float64)
            ys = np.asarray(ys, dtype=np.float64)
        except Exception as e:
            print(f"[MaskGaia] world_to_pixel failed: {e}")
            return out

        in_frame = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
        xs, ys = xs[in_frame], ys[in_frame]
        gmags = np.array([s.gmag for s in stars], dtype=np.float64)[in_frame]

        # Build the radius vs. G-mag mapping from SEP results if we have
        # enough coverage; otherwise fall back to a mag-based formula.
        radius_fn = self._fit_gaia_radius_model(sep_objs, gmags)

        MAX_RADIUS = 10   # matches _generate_star_mask's cap
        drawn = 0
        skipped_duplicate = 0
        # 3-px duplicate skip: if SEP already put a mask disc where this
        # Gaia star is, skip (avoids double-drawing bright stars that both
        # found — Gaia's job is filling gaps, not painting over SEP).
        for x, y, g in zip(xs, ys, gmags):
            ix, iy = int(round(x)), int(round(y))
            if 0 <= iy < h and 0 <= ix < w and out[iy, ix] > 0:
                skipped_duplicate += 1
                continue
            r = int(max(1, min(MAX_RADIUS, round(radius_fn(g)))))
            cv2.circle(out, (ix, iy), r, 1.0, -1)
            drawn += 1

        print(f"[MaskGaia] added {drawn} Gaia stars "
              f"({skipped_duplicate} already SEP-masked, "
              f"{len(stars) - int(in_frame.sum())} out of frame, "
              f"G<={max_g})")
        return out

    def _fit_gaia_radius_model(self, sep_objs, gmags_reference):
        """
        Returns a callable f(gmag) -> pixel_radius that matches how SEP
        drew radii for stars in this same image. Fits from SEP objects
        when there are enough to be meaningful; falls back to a static
        model otherwise so the augment still works on very sparse frames.
        """
        import numpy as np

        # Fallback: cheap monotone map — bright stars bigger, faint ~2px.
        def fallback(g):
            g = float(g)
            if g <= 6.0:  return 10.0
            if g >= 15.0: return 2.0
            return 10.0 - (g - 6.0) * (8.0 / 9.0)

        if sep_objs is None or len(sep_objs) < 15:
            return fallback

        try:
            sep_r = np.array([float(max(o["a"], o["b"])) * 1.5
                              for o in sep_objs], dtype=np.float64)
            # Rank both by size and use as a rank-to-mag pseudo-fit. We
            # don't know the SEP objects' magnitudes without re-measuring,
            # so anchor by percentile: brightest SEP radius ~= brightest
            # Gaia G in frame, faintest to faintest.
            r_bright = float(np.percentile(sep_r, 95))
            r_faint  = float(np.percentile(sep_r,  5))
            g_bright = float(np.percentile(gmags_reference,  5))
            g_faint  = float(np.percentile(gmags_reference, 95))
            if g_faint - g_bright < 0.5 or r_bright <= r_faint:
                return fallback

            slope = (r_faint - r_bright) / (g_faint - g_bright)
            intercept = r_bright - slope * g_bright

            def fitted(g):
                r = slope * float(g) + intercept
                return max(1.0, min(15.0, r))
            return fitted
        except Exception:
            return fallback

    # ---- star detection: one run per threshold, shared by Trial Detect,
    # the live preview, Preview Mask and OK
    def _star_threshold(self) -> float:
        return float(self._spin_star_thresh.value())

    def _star_detection_ready(self) -> bool:
        d = getattr(self, "_star_det", None)
        return d is not None and d["thresh"] == self._star_threshold()

    def _detect_stars(self) -> bool:
        """Run the star detection for the current threshold, unless it has
        already run. A progress window keeps the dialog painted between strips
        and can cancel. False if cancelled or failed (status says which)."""
        if self._star_detection_ready():
            return True
        if getattr(self, "_star_busy", False):
            return False
        from PyQt6.QtWidgets import QProgressDialog
        thresh = self._star_threshold()
        prog = QProgressDialog(self.tr("Detecting stars…"), self.tr("Cancel"), 0, 100, self)
        prog.setWindowTitle(self.tr("Star Mask"))
        prog.setWindowModality(Qt.WindowModality.WindowModal)
        prog.setMinimumDuration(0)
        prog.setAutoClose(False)
        prog.setValue(0)
        prog.show()
        QApplication.processEvents()

        def _progress(done, total):
            prog.setValue(int(100 * done / max(1, total)))
            QApplication.processEvents()
            if prog.wasCanceled():
                raise _DetectCancelled()

        self._star_busy = True
        try:
            # large detections are always judged; the checkbox only decides
            # whether the ones judged stars are drawn (no re-detection)
            det = _mc_detect_stars(self.image, thresh, progress=_progress, keep_big=True)
        except _DetectCancelled:
            self._set_status(self.tr("Star detection cancelled."))
            return False
        except Exception as e:
            QMessageBox.warning(self, self.tr("Star Mask"),
                                self.tr("Star detection failed:\n{0}").format(e))
            return False
        finally:
            self._star_busy = False
            prog.close()
            prog.deleteLater()
        if det is None:
            return False
        det["thresh"] = thresh
        self._star_det = det
        self._star_render = None
        return True

    def _star_mask_full(self) -> np.ndarray:
        """The full-resolution star mask from the cached detection, plus the
        Gaia augment, cached for the current Gaia settings."""
        det = self._star_det
        opts = (bool(self._chk_big_stars.isChecked()),
                bool(self._chk_gaia_augment.isChecked()),
                float(self._spin_gaia_maxg.value()))
        r = getattr(self, "_star_render", None)
        if r is not None and r[0] is det and r[1] == opts:
            return r[2]
        out = _mc_draw_stars(self.image.shape, det, keep_big=opts[0])
        out = self._augment_star_mask_with_gaia(out, det["objs"])
        out = np.clip(out, 0, 1)
        self._star_render = (det, opts, out, None)
        return out

    def _star_mask_preview(self) -> np.ndarray | None:
        """The star mask at preview size (area-averaged from full resolution,
        so small stars stay visible as a tint). None until stars are detected;
        a preview never starts a detection."""
        if not self._star_detection_ready():
            return None
        full = self._star_mask_full()
        r = self._star_render
        if r[3] is not None:
            return r[3]
        ph, pw = self.preview_image.shape[:2]
        small = cv2.resize(full, (pw, ph), interpolation=cv2.INTER_AREA)
        self._star_render = (r[0], r[1], r[2], small)
        return small

    def _generate_star_mask(self):
        if self.image is None or not self._detect_stars():
            return None
        return self._star_mask_full()

    def generate_preview_mask(self) -> np.ndarray | None:
        base = self._get_base_mask_preview()
        if base is None:
            return None

        t = self.mask_type
        img = self.preview_image
        inv = self.invert_mask_cb.isChecked()

        if t == "Binary":
            m = (1.0 - base) if inv else base

        elif t == "Range Selection":
            comp = _mc_range_component(img, self.light_cb.isChecked())
            L = self.lower_sl.value() / self.lower_sl.maximum()
            U = self.upper_sl.value() / self.upper_sl.maximum()
            fuzz = self.fuzz_sl.value() / self.fuzz_sl.maximum()
            preview_smooth = max(0.5, float(self.smooth_sl.value()) * self._preview_scale_factor)

            rs = self._range_selection_mask(
                comp, L, U, fuzz, preview_smooth,
                self.screen_cb.isChecked(), self.invert_cb.isChecked()
            )
            m = base * rs

        elif t == "Diffuse Structure":
            # The live preview is at most 1000 px wide, so Ultra (native
            # resolution: 65 s per slider move on a 96 MP frame) runs at
            # Medium's 1400 px here; Preview Mask and OK keep real Ultra.
            processing_limit = int(self.diffuse_quality.currentData()) or 1400
            structure = diffuse_structure_mask(
                self.image,
                sensitivity=float(self.diffuse_sensitivity.value()) / 100.0,
                feather_fraction=float(self.diffuse_feather.value()) / 400.0,
                min_area_fraction=float(self.diffuse_min_area.value()) / 10000.0,
                envelope_fraction=float(self.diffuse_envelope.value()) / 400.0,
                profile=str(self.diffuse_profile.currentData()),
                reject_stars=self.diffuse_reject_stars.isChecked(),
                _processing_limit=processing_limit,
            )
            if structure.shape != img.shape[:2]:
                structure = cv2.resize(
                    structure,
                    (img.shape[1], img.shape[0]),
                    interpolation=cv2.INTER_AREA,
                )
            if self.diffuse_invert.isChecked():
                structure = 1.0 - structure
            m = base * structure

        elif t in ("Lightness", "Chrominance", "Star Mask") or t.startswith("Color:"):
            content = self._content_mask(t, img, preview=True)
            if content is None:
                return None
            if inv:
                content = 1.0 - content
            m = np.where(base > 0, content, 0.0)

        else:
            return self.generate_mask()

        if self.blur_amount > 0 and cv2 is not None:
            m = _mc_preview_edge_blur(m, self.blur_amount, self._preview_scale_factor)

        return np.clip(m, 0.0, 1.0)

    def _content_mask(self, t: str, img: np.ndarray, preview: bool) -> np.ndarray | None:
        """The content-driven mask of the simple types (before shapes, invert
        and blur), on img: the full image, or the preview copy."""
        if t == "Lightness":
            return self._component_lightness(img)
        if t == "Chrominance":
            return self._generate_chrominance(img)
        if t == "Star Mask":
            return self._star_mask_preview() if preview else self._generate_star_mask()
        if t.startswith("Color:"):
            return self._generate_color_mask(t.split(":", 1)[1].strip(), img)
        return None

    def _full_mask_key(self):
        """Everything the full-resolution mask depends on besides the image:
        the shapes revision and every setting (the preset dict)."""
        p = self._mask_params()
        return (self._shapes_rev, tuple(sorted((k, repr(v)) for k, v in p.items())))

    def generate_mask(self) -> np.ndarray | None:
        """The full-resolution mask. While nothing that shapes it has changed
        it returns the same array again, so OK right after Preview Mask is
        instant. Callers copy before modifying (they clip into new arrays)."""
        key = self._full_mask_key()
        c = self._full_mask_cache
        if c is not None and c[0] == key:
            return c[1]
        self._full_mask_cache = None          # free the old one first (384 MB at 96 MP)
        m = self._build_full_mask()
        if m is not None:
            self._full_mask_cache = (key, m)
        return m

    def _build_full_mask(self) -> np.ndarray | None:
        try:
            base = self._get_base_mask_full()
            if base is None:
                return None
        except RuntimeError as e:
            QMessageBox.warning(self, self.tr("Mask creation failed"), str(e)); return None

        t = self.mask_type
        inv = self.invert_mask_cb.isChecked()
        if t == "Binary":
            m = (1.0 - base) if inv else base
        elif t == "Range Selection":
            comp = _mc_range_component(self.image, self.light_cb.isChecked())
            L = self.lower_sl.value() / self.lower_sl.maximum()
            U = self.upper_sl.value() / self.upper_sl.maximum()
            fuzz = self.fuzz_sl.value() / self.fuzz_sl.maximum()
            smooth = float(self.smooth_sl.value())
            rs = self._range_selection_mask(comp, L, U, fuzz, smooth,
                                            self.screen_cb.isChecked(), self.invert_cb.isChecked())
            m = base * rs
        elif t == "Diffuse Structure":
            processing_limit = int(self.diffuse_quality.currentData()) or None
            structure = diffuse_structure_mask(
                self.image,
                sensitivity=float(self.diffuse_sensitivity.value()) / 100.0,
                feather_fraction=float(self.diffuse_feather.value()) / 400.0,
                min_area_fraction=float(self.diffuse_min_area.value()) / 10000.0,
                envelope_fraction=float(self.diffuse_envelope.value()) / 400.0,
                profile=str(self.diffuse_profile.currentData()),
                reject_stars=self.diffuse_reject_stars.isChecked(),
                _processing_limit=processing_limit,
            )
            if self.diffuse_invert.isChecked():
                structure = 1.0 - structure
            m = base * structure
        elif t in ("Lightness", "Chrominance", "Star Mask") or t.startswith("Color:"):
            content = self._content_mask(t, self.image, preview=False)
            if content is None:
                return None
            if inv:
                content = 1.0 - content
            m = np.where(base > 0, content, 0.0)
        else:
            m = base

        if self.blur_amount > 0 and cv2 is not None:
            m = _mc_edge_blur(m, self.blur_amount)
        return np.clip(m, 0.0, 1.0)

    def _update_live_preview(self, *_):
        if not self._live_supported():
            self.canvas.set_mask_overlay(None)
            return
        if self.mask_type == "Binary" and not self.canvas.shapes:
            # no shapes = the whole frame; a solid red canvas tells nothing
            self.canvas.set_mask_overlay(None)
            return
        m = self.generate_preview_mask()
        if m is None:
            return
        if self.cb_overlay.isChecked():
            self.canvas.set_mask_overlay(m)
            return
        if not self.live_preview.isVisible():
            self.live_preview.show()
        self.live_preview.update_mask(m)

    def _preview_mask(self):
        self._set_status(self.tr("Building full-resolution mask preview..."))
        try:
            m = self.generate_mask()
            if m is None:
                return
            MaskPreviewDialog(m, self).exec()
        finally:
            self._set_status("")

    def _mask_params(self) -> dict:
        """Collect current UI state as a shortcut-ready preset dict.

        This is the single source of truth consumed by:
          • the PresetDragHandle grip  → embedded in a MIME_CMD drag
          • the right-click "Edit Preset..." dialog (shortcuts._MaskCreationPresetDialog)
          • headless replay           → apply_mask_creation_via_preset()
          • double-clicked shortcut   → open_mask_creation_with_preset()

        Canvas shapes are intentionally NOT serialized here — a draggable
        preset describes "what kind of mask, with what parameters"; it
        does not teach the headless path to draw polygons on an image it
        has never seen. The empty-shapes default (whole-frame base) in
        _create_mask_from_shapes_at_size covers the headless path cleanly.
        """
        p = {
            "mask_type":    str(self.mask_type),
            "blur_amount":  int(self.blur_amount),
            # Invert for the types without their own (not Range Selection /
            # Diffuse Structure, whose "invert" / "diffuse_invert" stay)
            "invert_mask":  bool(self.invert_mask_cb.isChecked()),

            # Range Selection
            "lower":        float(self.lower_sl.value()) / float(self.lower_sl.maximum() or 1),
            "upper":        float(self.upper_sl.value()) / float(self.upper_sl.maximum() or 1),
            "fuzz":         float(self.fuzz_sl.value()) / float(self.fuzz_sl.maximum() or 1),
            "smooth":       float(self.smooth_sl.value()),   # sigma in px
            "screen":       bool(self.screen_cb.isChecked()),
            "lightness":    bool(self.light_cb.isChecked()),
            "invert":       bool(self.invert_cb.isChecked()),
            "link":         bool(self.link_cb.isChecked()),

            # Diffuse Structure
            "diffuse_profile":        str(self.diffuse_profile.currentData() or "extended"),
            "diffuse_sensitivity":    float(self.diffuse_sensitivity.value()) / 100.0,
            "diffuse_feather_frac":   float(self.diffuse_feather.value()) / 400.0,
            "diffuse_min_area_frac":  float(self.diffuse_min_area.value()) / 10000.0,
            "diffuse_envelope_frac":  float(self.diffuse_envelope.value()) / 400.0,
            "diffuse_reject_stars":   bool(self.diffuse_reject_stars.isChecked()),
            # Quality is a QComboBox userData int (0, 700, 1400); store the int.
            "diffuse_quality":        int(self.diffuse_quality.currentData() or 0),
            "diffuse_invert":         bool(self.diffuse_invert.isChecked()),

            # Color masks. Presets without these keys replay as the hard mask.
            "color_soft":     bool(self.color_soft_cb.isChecked()),
            "color_soft_by":  ("lightness" if self.color_soft_by.currentIndex() == 1
                               else "chroma"),

            # Star Mask
            "star_threshold":  float(getattr(self, "_star_thresh",
                                             self._spin_star_thresh.value())),
            "star_include_large": bool(self._chk_big_stars.isChecked()),
            "gaia_augment":    bool(getattr(self, "_chk_gaia_augment", None)
                                    and self._chk_gaia_augment.isChecked()),
            "gaia_max_g":      float(self._spin_gaia_maxg.value()
                                     if hasattr(self, "_spin_gaia_maxg") else 17.0),

            # Headless apply behavior — see apply_mask_creation_via_preset().
            # Default is "push_only": a dropped mask produces a NEW document
            # in the MDI (same behavior as clicking the toolbar Create Mask
            # button), rather than silently attaching to the dropped-on
            # image's mask list. Users who want the layer attached can
            # still pick that mode in the Edit Preset dialog.
            # Default name derived from the current mask type so a dropped
            # Color-Green shortcut lands as "ColorMaskGreen" in the doc list,
            # not just "Mask". The preset editor overrides this when the
            # user has typed a custom name (see _MaskCreationPresetDialog).
            "mask_name":   _derive_mask_name(self.mask_type),
            # Default is push_only — a dropped shortcut just creates a
            # new mask document. attach_only / both ask for the mask to
            # also be applied to the dropped-on view via the same
            # _handle_mask_drop path shift+click+drag uses. See
            # apply_mask_creation_via_preset() for the apply-side wiring.
            "apply_mode":    "push_only",
            # Apply-path knobs forwarded to _handle_mask_drop. Keys are
            # "apply_*" to avoid shadowing the Range Selection group's
            # own "invert" / the generic "feather" naming — Range Selection
            # has its own invert for the mask build itself, which is a
            # distinct concept from inverting the mask at apply time.
            "apply_mode_compose": "replace",  # replace | union | intersect | diff
            "apply_invert":  False,
            "apply_feather": 0.0,             # px
        }
        return p

    def seed_from_preset(self, p: dict | None) -> None:
        """Public: load a preset dict (same schema as _mask_params) into the
        live controls. Mirrors stat_stretch's seed_from_preset shape — guard
        the widgets with blockSignals, apply, then re-fire dependent state.

        Called by open_mask_creation_with_preset() after construction so a
        double-clicked shortcut opens the dialog seeded with its settings.
        Values a preset omits keep the dialog's current defaults.
        """
        if not p:
            return

        widgets = [
            self.type_dd, self.blur_slider,
            self.lower_sl, self.upper_sl, self.fuzz_sl, self.smooth_sl,
            self.screen_cb, self.light_cb, self.invert_cb, self.link_cb,
            self.diffuse_profile, self.diffuse_sensitivity, self.diffuse_feather,
            self.diffuse_min_area, self.diffuse_envelope, self.diffuse_reject_stars,
            self.diffuse_quality, self.diffuse_invert,
            self.color_soft_cb, self.color_soft_by, self.invert_mask_cb,
            self._chk_big_stars,
        ]
        if hasattr(self, "_spin_star_thresh"):
            widgets.append(self._spin_star_thresh)
        if hasattr(self, "_chk_gaia_augment"):
            widgets.append(self._chk_gaia_augment)
        if hasattr(self, "_spin_gaia_maxg"):
            widgets.append(self._spin_gaia_maxg)

        for w in widgets:
            try: w.blockSignals(True)
            except Exception: pass

        try:
            if "mask_type" in p:
                idx = self.type_dd.findText(str(p["mask_type"]))
                if idx >= 0:
                    self.type_dd.setCurrentIndex(idx)
                    self.mask_type = str(p["mask_type"])

            if "blur_amount" in p:
                self.blur_amount = int(p["blur_amount"])
                self.blur_slider.setValue(self.blur_amount)
            if "invert_mask" in p:
                self.invert_mask_cb.setChecked(bool(p["invert_mask"]))

            # Range Selection — preset stores normalized 0..1, slider is 0..max
            if "lower" in p:
                self.lower_sl.setValue(int(round(float(p["lower"]) * self.lower_sl.maximum())))
            if "upper" in p:
                self.upper_sl.setValue(int(round(float(p["upper"]) * self.upper_sl.maximum())))
            if "fuzz" in p:
                self.fuzz_sl.setValue(int(round(float(p["fuzz"]) * self.fuzz_sl.maximum())))
            if "smooth" in p:
                self.smooth_sl.setValue(int(round(float(p["smooth"]))))
            if "screen" in p:    self.screen_cb.setChecked(bool(p["screen"]))
            if "lightness" in p: self.light_cb.setChecked(bool(p["lightness"]))
            if "invert" in p:    self.invert_cb.setChecked(bool(p["invert"]))
            if "link" in p:      self.link_cb.setChecked(bool(p["link"]))

            # Diffuse Structure — preset uses fractions; sliders use scaled ints
            if "diffuse_profile" in p:
                i = self.diffuse_profile.findData(str(p["diffuse_profile"]))
                if i >= 0: self.diffuse_profile.setCurrentIndex(i)
            if "diffuse_sensitivity" in p:
                self.diffuse_sensitivity.setValue(
                    int(round(float(p["diffuse_sensitivity"]) * 100.0)))
                self.diffuse_sensitivity_label.setText(
                    f"{float(p['diffuse_sensitivity']):.2f}")
            if "diffuse_feather_frac" in p:
                self.diffuse_feather.setValue(
                    int(round(float(p["diffuse_feather_frac"]) * 400.0)))
                self.diffuse_feather_label.setText(
                    f"{float(p['diffuse_feather_frac']) * 100.0:.2f} %")
            if "diffuse_min_area_frac" in p:
                self.diffuse_min_area.setValue(
                    int(round(float(p["diffuse_min_area_frac"]) * 10000.0)))
                self.diffuse_min_area_label.setText(
                    f"{float(p['diffuse_min_area_frac']) * 100.0:.2f} %")
            if "diffuse_envelope_frac" in p:
                self.diffuse_envelope.setValue(
                    int(round(float(p["diffuse_envelope_frac"]) * 400.0)))
                self.diffuse_envelope_label.setText(
                    f"{float(p['diffuse_envelope_frac']) * 100.0:.2f} %")
            if "diffuse_reject_stars" in p:
                self.diffuse_reject_stars.setChecked(bool(p["diffuse_reject_stars"]))
            if "diffuse_quality" in p:
                # Match by userData; findData returns -1 if the value isn't in
                # the combo, in which case we leave the current choice alone.
                q = self.diffuse_quality.findData(int(p["diffuse_quality"]))
                if q >= 0: self.diffuse_quality.setCurrentIndex(q)
            if "diffuse_invert" in p:
                self.diffuse_invert.setChecked(bool(p["diffuse_invert"]))

            # Color masks (signals are blocked, so set the "by" enable state too)
            if "color_soft" in p:
                self.color_soft_cb.setChecked(bool(p["color_soft"]))
            if "color_soft_by" in p:
                self.color_soft_by.setCurrentIndex(
                    1 if str(p["color_soft_by"]).lower().startswith("light") else 0)
            _soft_on = self.color_soft_cb.isChecked()
            self.color_soft_by.setEnabled(_soft_on)
            self.color_soft_by_lbl.setEnabled(_soft_on)

            # Star Mask
            if "star_threshold" in p and hasattr(self, "_spin_star_thresh"):
                self._spin_star_thresh.setValue(float(p["star_threshold"]))
                self._star_thresh = float(p["star_threshold"])
            if "star_include_large" in p:
                self._chk_big_stars.setChecked(bool(p["star_include_large"]))
            if "gaia_augment" in p and hasattr(self, "_chk_gaia_augment"):
                # Respect the availability gate — don't flip it on if the
                # user doesn't actually have Gaia installed on this build.
                if self._chk_gaia_augment.isEnabled():
                    self._chk_gaia_augment.setChecked(bool(p["gaia_augment"]))
            if "gaia_max_g" in p and hasattr(self, "_spin_gaia_maxg"):
                self._spin_gaia_maxg.setValue(float(p["gaia_max_g"]))

        finally:
            for w in widgets:
                try: w.blockSignals(False)
                except Exception: pass

        # the typed boxes beside the sliders (set silently above)
        self._sync_slider_boxes()

        # Re-apply dependent visibility (the type combo controls which group
        # of sliders is shown and which base image the live preview uses)
        try:
            self._on_type_changed(self.type_dd.currentText())
        except Exception:
            pass

        # Freshen caches and live preview to reflect the seeded state
        try:
            self._invalidate_base_mask()
            self._schedule_live_preview()
        except Exception:
            pass

    def _accept_apply(self):
        self._set_status(self.tr("Creating full-resolution mask document..."))
        try:
            m = self.generate_mask()
            if m is None:
                return

            # always store it on the dialog for callers
            self.mask = m

            # if this dialog was opened in "tool" mode, push it as a new doc
            if self.auto_push_on_ok:
                self._set_status(self.tr("Calculating full mask and creating document..."))
                _push_numpy_as_new_document(
                    self, m,
                    # Prime the "Name:" field with a type-aware default so
                    # the user usually just hits Enter: "ColorMaskGreen",
                    # "DiffuseMask", "RangeSelectionMask", etc.
                    default_name=_derive_mask_name(self.mask_type),
                )

            self.accept()
        finally:
            self._set_status("")

    def closeEvent(self, ev):
        self._remove_space_filter()
        if self.live_preview and self.live_preview.isVisible():
            self.live_preview.close()
        super().closeEvent(ev)

    # --- Space + left-drag pan ------------------------------------------------
    def _remove_space_filter(self, *_):
        """Drop the app-level Space filter (on OK, Cancel, Esc or close)."""
        self._end_space_pan()
        try:
            QApplication.instance().removeEventFilter(self)
        except Exception:
            pass

    def _handle_space_key(self, ev) -> bool:
        """Space pressed/released over this window: start/stop the canvas's
        Space-pan. Returns True if the key was taken."""
        try:
            if ev.key() != Qt.Key.Key_Space or not self.isActiveWindow():
                return False
            # Never steal Space from a field the user is typing into, or from
            # another window (macOS tool windows share activation).
            from PyQt6.QtWidgets import QAbstractSpinBox, QLineEdit
            fw = QApplication.focusWidget()
            if isinstance(fw, (QAbstractSpinBox, QLineEdit)):
                return False
            if fw is not None and fw.window() is not self:
                return False
            if ev.isAutoRepeat():
                # swallow a held Space's repeats (a focused combo box opens on them)
                return bool(self.canvas._space_pan)
            self.canvas.set_space_pan(ev.type() == QEvent.Type.KeyPress)
            return True
        except Exception:
            return False

    def _end_space_pan(self):
        try:
            self.canvas.set_space_pan(False)
        except Exception:
            pass

    # --- NEW: generic zoom helpers -----------------------------------------
    def _zoom_canvas(self, factor: float):
        """
        Try several zoom APIs so we work with different MaskCanvas versions.
        """
        c = self.canvas
        try:
            if hasattr(c, "zoom_in") and factor > 1.0:
                c.zoom_in()
                return
            if hasattr(c, "zoom_out") and factor < 1.0:
                c.zoom_out()
                return
            if hasattr(c, "set_zoom"):
                z = getattr(c, "_zoom", 1.0)
                c.set_zoom(zoom_step(z, float(factor), 0.05, 8.0))
                return
            # If it's a QGraphicsView or similar, scale its view transform
            if isinstance(c, QGraphicsView):
                c.scale(float(factor), float(factor))
                return
        except Exception:
            pass  # fall through to friendly message
        QMessageBox.information(self, self.tr("Zoom"), self.tr("Zoom is not supported by this canvas build."))

    def _fit_canvas(self):
        c = self.canvas
        try:
            if hasattr(c, "fit_to_view"):
                c.fit_to_view()
                return
            if isinstance(c, QGraphicsView):
                # Fit the full scene rect (keep aspect)
                r = c.sceneRect() if hasattr(c, "sceneRect") else None
                if r and r.isValid():
                    c.fitInView(r, Qt.AspectRatioMode.KeepAspectRatio)
                    return
        except Exception:
            pass
        QMessageBox.information(self, self.tr("Fit"), self.tr("Fit-to-preview is not supported by this canvas build."))

    # --- NEW: Ctrl+Wheel zoom passthrough -----------------------------------
    def eventFilter(self, obj, ev):
        # Space + left-drag pan: app-wide key events land here too
        et = ev.type()
        if et == QEvent.Type.KeyPress or et == QEvent.Type.KeyRelease:
            if self._handle_space_key(ev):
                return True
        elif et == QEvent.Type.WindowDeactivate or et == QEvent.Type.ApplicationDeactivate:
            # Alt-tabbing away swallows the KeyRelease; don't get stuck panning.
            self._end_space_pan()

        # Let the canvas keep its own interactions;
        # only intercept wheel to trigger our zoom.
        if obj is self.canvas and ev.type() == QEvent.Type.Wheel:
            if isinstance(ev, QWheelEvent):
                dy = ev.pixelDelta().y()

                if dy != 0:
                    abs_dy = abs(dy)
                    ctrl_down = bool(ev.modifiers() & Qt.KeyboardModifier.ControlModifier)

                    if abs_dy <= 3:
                        base_factor = 1.012 if ctrl_down else 1.010
                    elif abs_dy <= 10:
                        base_factor = 1.025 if ctrl_down else 1.020
                    else:
                        base_factor = 1.040 if ctrl_down else 1.030

                    factor = base_factor if dy > 0 else 1.0 / base_factor
                else:
                    dy = ev.angleDelta().y()
                    if dy == 0:
                        ev.accept()
                        return True

                    ctrl_down = bool(ev.modifiers() & Qt.KeyboardModifier.ControlModifier)
                    step = 1.25 if ctrl_down else 1.15
                    factor = step if dy > 0 else 1.0 / step

                self._zoom_canvas(factor)
                ev.accept()
                return True

        return super().eventFilter(obj, ev)

# ---------- Integration helper ----------

# Module-level fallback keep-alive set for mask-creation dialogs when parent
# can't hold the reference itself. Each dialog removes itself on finished.
_OPEN_MASK_DIALOGS: set = set()


def create_mask_and_attach(parent, document, *, make_active: bool = False) -> bool:
    """
    Open the mask-creation dialog NON-MODALLY (via .show()) and wire the
    post-OK attach/push on the dialog's `accepted` signal.

    Why non-modal: the PresetDragHandle grip starts a QDrag whose data lives
    in the main window's drag/drop event system. A modal exec() loop
    monopolises event delivery, so the grip's drag never reaches the canvas
    — the user sees a "no" cursor as soon as they move it out of the dialog.
    Statistical Stretch's open_*_with_preset path has the same shape and
    this matches it exactly.

    GC guard: a non-modal dialog launched from a function returns control
    immediately. With WA_DeleteOnClose set on MaskCreationDialog, the only
    thing keeping the dialog alive once this function returns is the
    reference we're about to stash — either on `parent._open_dialogs` or
    in the module-level fallback set — released by the finished handler.

    make_active (default False): whether the newly added mask becomes the
    document's ACTIVE mask. This defaults to False so that merely *creating* a
    mask does not silently cause every subsequent operation (Multiscale, Stat
    Stretch, ABE, ...) to run masked. The user creates the mask, then activates
    it deliberately when they actually want it. Pass make_active=True only from
    a workflow that explicitly means "create this mask and start using it now."

    Returns True once the dialog has launched (the caller's toast/log fires
    on launch, not completion — the actual attach is logged by the accepted
    handler via parent._log). Returns False only if the launch itself was
    refused (no image, construction failure).
    """
    if document is None or getattr(document, "image", None) is None:
        from setiastro.saspro.widgets.action_prompt import offer_open_image
        offer_open_image(parent, _tr("No image"))
        return False

    # Pull WCS from the doc for the Gaia augment. _extract_wcs_from_document
    # (defined below) matches WIMI's extraction order and strips the stub
    # 3rd axis on RGB cubes.
    wcs = _extract_wcs_from_document(document)
    try:
        meta = getattr(document, "metadata", {}) or {}
        print(f"[MaskGaia] WCS available for augment: "
              f"{wcs is not None} (keys present: "
              f"wcs_header={'wcs_header' in meta}, "
              f"original_header={'original_header' in meta})")
    except Exception:
        pass

    try:
        dlg = MaskCreationDialog(document.image, parent=parent,
                                 auto_push_on_ok=True, wcs=wcs)
    except Exception as e:
        QMessageBox.warning(parent, _tr("Mask Creation"),
                            _tr("Failed to open mask dialog:\n{0}").format(e))
        return False

    # Keep-alive. Prefer a set on `parent` so dialogs land next to the
    # window that spawned them; fall back to the module-level set if the
    # parent won't accept the attribute (unusual, but defensive).
    tracker = None
    try:
        tracker = getattr(parent, "_open_dialogs", None)
        if tracker is None:
            tracker = set()
            setattr(parent, "_open_dialogs", tracker)
    except Exception:
        tracker = None
    if tracker is None:
        tracker = _OPEN_MASK_DIALOGS
    tracker.add(dlg)

    def _on_accepted():
        """auto_push_on_ok=True made the dialog push a standalone Mask doc in
        its own _accept_apply. We also attach to the source doc here, which
        is the second half of the original behavior."""
        mask = getattr(dlg, "mask", None)
        if mask is None:
            return
        try:
            layer = MaskLayer(
                id=uuid.uuid4().hex,
                name="Mask",                 # matches preview default
                data=np.clip(mask.astype(np.float32, copy=False), 0.0, 1.0),
                invert=False,
                opacity=1.0,
                mode="affect",
                visible=True,
            )
            document.add_mask(layer, make_active=bool(make_active))
        except Exception as e:
            print(f"[MaskCreation] attach to source doc failed: {e}")
            return

        try:
            if hasattr(parent, "_log"):
                _state = "set active" if make_active else "inactive (create-only)"
                parent._log(
                    f"Added mask '{layer.name}' — {_state} "
                    "(and pushed as document)."
                )
        except Exception:
            pass

    def _on_finished(_result):
        """Drop the keep-alive reference. WA_DeleteOnClose will then eat the
        dialog on its own; nothing else needs doing."""
        try:
            tracker.discard(dlg)
        except Exception:
            pass

    try:
        dlg.accepted.connect(_on_accepted)
        dlg.finished.connect(_on_finished)
    except Exception as e:
        tracker.discard(dlg)
        QMessageBox.warning(parent, _tr("Mask Creation"),
                            _tr("Failed to connect dialog signals:\n{0}").format(e))
        try:
            dlg.deleteLater()
        except Exception:
            pass
        return False

    dlg.show()
    dlg.raise_()
    dlg.activateWindow()
    return True


# ─────────────────────────────────────────────────────────────────────────────
# Shortcut entry points — grip/drop/double-click/edit-preset
# ─────────────────────────────────────────────────────────────────────────────

def _resolve_active_document(main_window):
    """Shared doc lookup for the preset entry points. Mirrors the lookup that
    open_stat_stretch_with_preset uses, so dropping a shortcut on an image
    picks the same document the toolbar action would have."""
    doc = None
    try:
        sw = main_window.mdi.activeSubWindow()
        if sw is not None:
            w = sw.widget()
            doc = getattr(w, "document", None)
    except Exception:
        doc = None
    if doc is None:
        dm = getattr(main_window, "doc_manager",
                     getattr(main_window, "docman", None))
        if dm is not None:
            doc = (dm.get_active_document() if hasattr(dm, "get_active_document")
                   else getattr(dm, "active_document", None))
    return doc


def _extract_wcs_from_document(document):
    """Pull a celestial WCS from a document's metadata, following WIMI's
    extraction order (wcs_header first, then original_header), with the
    naxis=2 + .celestial stripping that handles RGB cubes."""
    wcs = None
    try:
        meta = getattr(document, "metadata", {}) or {}
        from astropy.wcs import WCS
        hdr = meta.get("wcs_header") or meta.get("original_header")
        if hdr is not None:
            w = WCS(hdr, naxis=2, relax=True)
            if w.naxis > 2:
                w = w.celestial
            if w.naxis == 2 and getattr(w, "has_celestial", False):
                wcs = w
    except Exception as e:
        print(f"[MaskGaia] WCS extraction failed: {e}")
        wcs = None
    return wcs


# ─────────────────────────────────────────────────────────────────────────────
# Standalone headless mask builder
# ─────────────────────────────────────────────────────────────────────────────
#
# These helpers reimplement the dialog's generate_mask() logic *without* any
# widget / scene / timer dependencies. The previous version built a full
# MaskCreationDialog in memory and called generate_mask() on it — which worked
# in isolation but swallowed errors wherever the dialog's live-preview, canvas,
# or UI construction threw. Keeping the headless path dialog-free makes
# failures loud and testable from a plain python shell.

def _mc_component_lightness(image: np.ndarray) -> np.ndarray:
    """RGB → luminance, matching MaskCreationDialog._component_lightness."""
    if image.ndim == 3:
        return (image[..., 0] * 0.2989
                + image[..., 1] * 0.5870
                + image[..., 2] * 0.1140).astype(np.float32)
    return image.astype(np.float32)


def _mc_cie_lightness(image: np.ndarray) -> np.ndarray:
    """CIE L*/100 in [0, 1], the "Lightness" option of Range Selection.

    Values are treated as sRGB-encoded (as PixInsight's RangeSelection does
    with its default RGB working space): linearize, take Rec.709 Y, then L*.
    Unlike the plain luma weighting, saturated colour (e.g. red Ha nebulosity)
    reads as bright as it looks instead of being down-weighted.
    """
    def _lin(c):
        c = np.clip(c, 0.0, 1.0).astype(np.float32, copy=False)
        return np.where(c <= 0.04045, c / 12.92,
                        np.power((c + 0.055) / 1.055, 2.4)).astype(np.float32)

    if image.ndim == 3 and image.shape[2] >= 3:
        y = (0.2126 * _lin(image[..., 0])
             + 0.7152 * _lin(image[..., 1])
             + 0.0722 * _lin(image[..., 2]))
    else:
        y = _lin(image[..., 0] if image.ndim == 3 else image)
    eps = (6.0 / 29.0) ** 3
    f = np.where(y > eps, np.cbrt(y), y / (3.0 * (6.0 / 29.0) ** 2) + 4.0 / 29.0)
    return np.clip((116.0 * f - 16.0) / 100.0, 0.0, 1.0).astype(np.float32)


def _mc_range_component(image: np.ndarray, use_lightness: bool) -> np.ndarray:
    """Range Selection input: CIE lightness when the Lightness box is checked,
    otherwise the luma weighting Range Selection has always used. Per pixel,
    so it runs in row blocks on threads (same values)."""
    if image.ndim == 3 and image.shape[2] == 1:
        image = image[..., 0]
    fn = _mc_cie_lightness if use_lightness else _mc_component_lightness
    out = np.empty(image.shape[:2], dtype=np.float32)

    def _rows(r0, r1):
        out[r0:r1] = fn(image[r0:r1])

    run_row_blocks(image.shape[0], _rows)
    return out


def _mc_range_mask(comp01: np.ndarray, L: float, U: float, fuzz: float,
                   smooth: float, screening: bool, invert: bool) -> np.ndarray:
    """Range Selection: the in/out band with fuzzy edges, optional screening,
    the sigma blur, invert. Row blocks on threads, the same values as the
    whole-image expressions (the blur through _gaussian_rows; a wide one
    through _gaussian_wide)."""
    m = np.empty(comp01.shape, dtype=np.float32)

    def _band(r0, r1):
        c = comp01[r0:r1]
        mb = np.zeros_like(c, dtype=np.float32)
        inside = (c >= L) & (c <= U)
        mb[inside] = 1.0
        if fuzz > 0:
            ramp = (c - (L - fuzz)) / max(fuzz, 1e-12)
            mb += np.clip(ramp, 0, 1)
            ramp2 = ((U + fuzz) - c) / max(fuzz, 1e-12)
            mb *= np.clip(ramp2, 0, 1)
        if screening:
            mb *= c
        m[r0:r1] = mb

    run_row_blocks(comp01.shape[0], _band)
    if smooth > 0 and cv2 is not None:
        sigma = float(smooth)
        if sigma >= _WIDE_SIGMA:
            m = _gaussian_wide(m, sigma, 4.0 * sigma)
        else:
            m = _gaussian_rows(m, 0, sigma)

    def _finish(r0, r1):
        mb = m[r0:r1]
        if invert:
            mb = 1.0 - mb
        m[r0:r1] = np.clip(mb, 0, 1)

    run_row_blocks(comp01.shape[0], _finish)
    return m


# Hue ranges (degrees) of the Color: mask types.
_COLOR_RANGES = {
    "Red":     [(0, 10), (350, 360)],
    "Orange":  [(10, 40)],
    "Yellow":  [(40, 70)],
    "Green":   [(70, 170)],
    "Cyan":    [(170, 200)],
    "Blue":    [(200, 270)],
    "Magenta": [(270, 350)],
}

# Soft colour masks are Selective Color's soft mask at its default settings:
# the hue range feathered over 10 degrees on each side, min chroma 0.05
# (chroma = max(RGB) - min(RGB)), lightness window 0..1.
_SOFT_HUE_FEATHER_DEG = 10.0
_SOFT_MIN_CHROMA = 0.05


def _mc_color_mask(image: np.ndarray, color: str, soft: bool = False,
                   soft_by: str = "chroma") -> np.ndarray:
    """The Color: masks, for the dialog and the headless path.

    Hard (soft=False): 1 where the pixel's 8-bit HLS hue is in the colour's
    range, else 0. Unchanged output, bit for bit, now in row blocks on
    threads (2.3 s -> 0.7 s on 96 MP).

    Soft: Selective Color's proportional mask (selective_color._hue_mask) on
    the float data, no 8-bit step. soft_by "chroma": the more vivid the
    colour, the higher the value. "lightness": the brighter the pixel, the
    higher the value; chroma below 0.05 is a cut-off. Greys drop out either
    way, where the hard mask gives grey noise a random hue (and exact greys
    hue 0, i.e. Red).
    """
    if cv2 is None or image.ndim != 3:
        return np.zeros(image.shape[:2], dtype=np.float32)
    ranges = _COLOR_RANGES.get(color)
    if ranges is None:
        return np.zeros(image.shape[:2], dtype=np.float32)
    out = np.empty(image.shape[:2], dtype=np.float32)

    if not soft:
        def _rows(r0, r1):
            rgb8 = (np.clip(image[r0:r1], 0, 1) * 255).astype(np.uint8)
            hls = cv2.cvtColor(rgb8, cv2.COLOR_RGB2HLS)
            hue = (hls[..., 0].astype(np.float32) / 180.0) * 360.0
            m = np.zeros(hue.shape, dtype=np.float32)
            for lo, hi in ranges:
                if lo < hi:
                    m = np.maximum(m, ((hue >= lo) & (hue <= hi)).astype(np.float32))
                else:
                    m = np.maximum(m, ((hue >= lo) | (hue <= hi)).astype(np.float32))
            out[r0:r1] = m
    else:
        from setiastro.saspro.selective_color import _hue_mask
        by = "lightness" if str(soft_by).lower().startswith("light") else "chroma"
        # Both soft modes are exactly 0 at chroma <= 0.7 * min chroma (the
        # lower edge of the smoothstep gate), so only pixels above a gate
        # below that go through _hue_mask: per pixel the same value, at
        # about a sixth of the work on an astro frame, whose background is
        # nearly grey.
        gate = np.float32(0.6 * _SOFT_MIN_CHROMA)

        def _rows(r0, r1):
            a = np.clip(image[r0:r1], 0.0, 1.0).astype(np.float32, copy=False)
            np.nan_to_num(a, copy=False)
            hsv = cv2.cvtColor(a, cv2.COLOR_RGB2HSV)       # H in degrees
            hsv[..., 0] *= np.float32(1.0 / 360.0)         # _hue_mask wants 0..1
            ob = out[r0:r1]
            ob[...] = 0.0
            idx = np.flatnonzero(hsv[..., 1] * hsv[..., 2] > gate)
            if idx.size:
                ob.reshape(-1)[idx] = _hue_mask(
                    None, ranges,
                    min_chroma=_SOFT_MIN_CHROMA, min_light=0.0, max_light=1.0,
                    smooth_deg=_SOFT_HUE_FEATHER_DEG,
                    soft=True, soft_by=by, hsv01=hsv.reshape(-1, 3)[idx],
                )

    # ~256K-pixel blocks: the dozens of per-pixel passes stay in cache
    # (256-row blocks of a 8000-px-wide frame ran 2.4x slower).
    _run_cv2_rows(image.shape[0], _rows,
                  block=max(8, (1 << 18) // max(1, image.shape[1])))
    return out


def _gaussian_rows(m: np.ndarray, ksize: int, sigma: float) -> np.ndarray:
    """``cv2.GaussianBlur(m, (ksize, ksize), sigma)`` (ksize 0: cv2 derives it
    from sigma) in row blocks on threads, each block reading a halo of at
    least the kernel radius above and below. Every kept row then sees the
    same input rows as in one whole-image call (a block edge is either the
    image edge or a radius of real rows away), so the result is the same,
    about 4.5x faster on 96 MP."""
    m = np.ascontiguousarray(m)
    h = m.shape[0]
    if ksize > 0:
        r = int(ksize) // 2
        ks = (int(ksize), int(ksize))
    else:
        # cv2 for float data: ksize = round(8 * sigma + 1) | 1, radius <= 4 sigma + 1.25
        r = int(np.ceil(4.0 * float(sigma))) + 2
        ks = (0, 0)
    out = np.empty_like(m)
    import os
    workers = min(8, os.cpu_count() or 1)
    block = max(256, -(-h // (2 * workers)))

    def _rows(r0, r1):
        a0, a1 = max(0, r0 - r), min(h, r1 + r)
        b = cv2.GaussianBlur(m[a0:a1], ks, float(sigma))
        out[r0:r1] = b[r0 - a0:r1 - a0]

    _run_cv2_rows(h, _rows, block=block)
    return out


# From this sigma on (Edge Blur 199, Range Selection Blur 60) a mask is blurred
# on a shrunken copy; below it the exact full-size blur is kept.
_WIDE_SIGMA = 60.0
# The sigma left on the shrunken copy: enough pixels that enlarging it again
# does not show.
_WIDE_SMALL_SIGMA = 12.0


def _gaussian_wide(m: np.ndarray, sigma: float, reach: float) -> np.ndarray:
    """A wide Gaussian, cut off ``reach`` px from its centre: shrink the mask,
    blur it by a proportionally smaller sigma, enlarge it again. The full-size
    blur takes time in proportion to its width (70 s at Edge Blur 1000 on
    26 MP); this one 0.1 s, within about 0.004 of it. What the shrinking (a
    box average) and the enlarging (bilinear) blur themselves, 1/12 + 1/6
    px^2 on the small copy, comes off its sigma."""
    h, w = m.shape[:2]
    f = min(int(sigma / _WIDE_SMALL_SIGMA), min(h, w) // 64)
    if f < 2:
        return _gaussian_rows(m, 2 * int(round(reach)) + 1, float(sigma))
    sw, sh = int(round(w / f)), int(round(h / f))
    sx, sy = sw / w, sh / h
    small = cv2.resize(np.ascontiguousarray(m, dtype=np.float32), (sw, sh),
                       interpolation=cv2.INTER_AREA)
    ks = (2 * int(round(reach * sx)) + 1, 2 * int(round(reach * sy)) + 1)
    small = cv2.GaussianBlur(
        small, ks,
        sigmaX=max(0.3, (sigma * sx) ** 2 - 0.25) ** 0.5,
        sigmaY=max(0.3, (sigma * sy) ** 2 - 0.25) ** 0.5,
        borderType=cv2.BORDER_REFLECT)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def _edge_blur_sigma(blur_amount: int) -> float:
    """The sigma cv2 derives from Edge Blur's kernel, k = 2 * blur + 1."""
    return 0.3 * (max(0, int(blur_amount)) - 1.0) + 0.8


def _mc_edge_blur(m: np.ndarray, blur_amount: int) -> np.ndarray:
    """Edge Blur: ``cv2.GaussianBlur(m, (k, k), 0)`` with k = 2 * blur + 1,
    threaded (_gaussian_rows): 3.3 s -> 0.7 s at blur 50 on 96 MP. A wide one
    runs on a shrunken copy (_gaussian_wide)."""
    sigma = _edge_blur_sigma(blur_amount)
    if sigma >= _WIDE_SIGMA:
        return _gaussian_wide(m, sigma, int(blur_amount))
    return _gaussian_rows(m, max(1, int(blur_amount) * 2 + 1), 0.0)


def _mc_preview_edge_blur(m: np.ndarray, blur_amount: int, scale: float) -> np.ndarray:
    """Edge Blur on a downsampled preview: the full-resolution kernel's sigma
    (what cv2 derives from k = 2 * blur + 1) times the preview scale, so the
    live preview is as soft as the mask OK makes. The k-pixel kernel itself
    on the small image blurred it ~10x too much on a 96 MP frame."""
    sigma = max(0.3, _edge_blur_sigma(blur_amount) * float(scale))
    if sigma >= 2.0 * _WIDE_SMALL_SIGMA:      # keeps dragging the slider smooth
        return _gaussian_wide(m, sigma, int(blur_amount) * float(scale))
    return cv2.GaussianBlur(m, (0, 0), sigma)


def _mc_chrominance(image: np.ndarray) -> np.ndarray:
    """Chrominance mask: each pixel's distance from the frame's mean (Cr, Cb),
    scaled to [0, 1] between the smallest distance and the 99.99th
    percentile, clipped above.

    Float YCrCb (no 8-bit step), row blocks on threads. It used the largest
    distance as 1, so a single hot or saturated pixel set the scale for the
    whole mask; now the top 0.01 % of pixels share full strength. The
    percentile is read from a ~4 MP strided sample, so the preview-size
    mask matches the full one."""
    if cv2 is None or image.ndim != 3 or image.shape[2] < 3:
        return np.zeros(image.shape[:2], dtype=np.float32)
    h, w = image.shape[:2]
    cr = np.empty((h, w), dtype=np.float32)
    cb = np.empty((h, w), dtype=np.float32)

    def _conv(r0, r1):
        a = np.clip(image[r0:r1, :, :3], 0.0, 1.0).astype(np.float32, copy=False)
        np.nan_to_num(a, copy=False)
        ycc = cv2.cvtColor(a, cv2.COLOR_RGB2YCrCb)
        cr[r0:r1] = ycc[..., 1]
        cb[r0:r1] = ycc[..., 2]

    _run_cv2_rows(h, _conv)
    mcr = np.float32(cr.mean(dtype=np.float64))
    mcb = np.float32(cb.mean(dtype=np.float64))
    out = np.empty((h, w), dtype=np.float32)

    def _dist(r0, r1):
        out[r0:r1] = np.sqrt((cr[r0:r1] - mcr) ** 2 + (cb[r0:r1] - mcb) ** 2)

    run_row_blocks(h, _dist)
    cr = cb = None                  # free them before the normalisation pass
    step = max(1, int((h * w / 4.0e6) ** 0.5))
    sample = out[::step, ::step]
    lo = float(sample.min())
    hi = float(np.percentile(sample, 99.99))
    if not hi > lo:
        hi = float(out.max())
    scale = np.float32(1.0 / max(hi - lo, 1e-12))
    lo32 = np.float32(lo)

    def _norm(r0, r1):
        out[r0:r1] = np.clip((out[r0:r1] - lo32) * scale, 0.0, 1.0)

    run_row_blocks(h, _norm)
    return out


# ---------- Star mask ----------
# A detection's disc radius is 1.5 x its larger SEP axis. Detections above
# this radius used to be dropped outright, because SEP also finds galaxy
# cores and bright nebula knots -- which dropped every big star with them.
# _mc_big_is_star now tells the stars among them apart.
_STAR_SMALL_R = 10


class _DetectCancelled(Exception):
    """Raised from a detection progress callback to stop it."""


def _radial_median_profile(img: np.ndarray, x: float, y: float, R: int) -> np.ndarray:
    """Median of img in 1-px rings around (x, y), rings 0..R (NaN if empty)."""
    H, W = img.shape
    x0, x1 = max(0, int(x - R)), min(W, int(x + R) + 1)
    y0, y1 = max(0, int(y - R)), min(H, int(y + R) + 1)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    ri = np.hypot(xx - x, yy - y).astype(np.int64).ravel()
    order = np.argsort(ri, kind="stable")
    ri_s = ri[order]
    v_s = img[y0:y1, x0:x1].ravel()[order]
    cuts = np.searchsorted(ri_s, np.arange(R + 2))
    prof = np.full(R + 1, np.nan, dtype=np.float32)
    for r in range(R + 1):
        a0, a1 = cuts[r], cuts[r + 1]
        if a1 > a0:
            prof[r] = np.median(v_s[a0:a1])
    return prof


def _first_below(q: np.ndarray, t: float) -> float:
    idx = np.nonzero(q < t)[0]
    return float(idx[0]) if idx.size else float(len(q))


def _mc_big_is_star(mono: np.ndarray, objs, idx: np.ndarray, fwhm: float, tick=None):
    """Which detections larger than _STAR_SMALL_R are stars, and their disc
    radius. SEP also finds galaxy cores, small galaxies and bright nebula
    knots; this tells them apart on the channel mean (3x3 median), around
    each centroid, with lengths in units of the frame's star FWHM:

      peak  P: within max(2, r/4) px;  local level B: the 2r..3r ring
      contrast (P - B) / P; profile q = (ring median - B) / (P - B)
      drop: from q = 0.8 to q = 0.2;  flat: radius while >= 0.97 P
      roundness h = 1 - sqrt(minor / major) of the half-maximum core
      (the region above B + (P - B) / 2 connected to the centre)

    A star is bright (P >= 0.9 of the brightest core among these), stands
    clear of its surroundings (contrast >= 0.5), has a round half-max core
    (h <= 0.25 on dark sky, <= 0.08 on bright surroundings, contrast < 0.9),
    and falls off steeply for its flat core (drop <= 6 and <= 3 x flat): a
    saturated star's plateau and fall-off grow together, a galaxy's light
    trails off far beyond its small core. Below 0.95 P it also needs a flat
    core of 0.4 FWHM.

    Measured on ten real stretched frames (2026-12-01): no detection kept on
    starless M31 / M78 / Triangulum (4800 large detections: galaxy structure,
    nebula, HII knots); on NGC 4151, Horsehead, Flaming Star, NGC 1267
    galaxy chain, NGC 1514, M94 and M31 with stars, 1050 kept, all stars
    on inspection; galaxies (cores of M94, M31, NGC 4151, the chain's
    ellipticals) left out. Misses: touching pairs of saturated stars
    (elongated core) and some unsaturated compact stars, which the old rule
    dropped too.

    A star fused with something bigger (a planetary nebula's central star,
    a star sunk in nebulosity) gets its disc capped at 3 half-max radii
    instead of SEP's whole footprint. Returns (is_star bool array, radius).
    ``tick()``, if given, is called every 16 profiles (a GUI caller's chance
    to repaint and cancel)."""
    n = len(idx)
    ok = np.zeros(n, dtype=bool)
    rad = np.zeros(n, dtype=np.int64)
    if n == 0 or cv2 is None:
        return ok, rad
    med = cv2.medianBlur(np.ascontiguousarray(mono, dtype=np.float32), 3)
    H, W = med.shape
    fwhm = max(float(fwhm), 1.0)
    xs = np.asarray(objs["x"])[idx]
    ys = np.asarray(objs["y"])[idx]
    r_sep = 1.5 * np.maximum(np.asarray(objs["a"])[idx], np.asarray(objs["b"])[idx])
    # cheap pass: the centre value; anything well below the brightest centre
    # cannot reach 0.9 P(max) and is not profiled at all
    cy = np.clip(np.round(ys).astype(np.int64), 0, H - 1)
    cx = np.clip(np.round(xs).astype(np.int64), 0, W - 1)
    centre = med[cy, cx]
    pmax = float(np.max(centre)) if n else 0.0
    if not pmax > 0:
        return ok, rad
    peaks = np.zeros(n, dtype=np.float64)
    feats = {}
    for j, k in enumerate(np.nonzero(centre >= 0.8 * pmax)[0]):
        if tick is not None and j % 16 == 15:
            tick()
        x, y, rr = float(xs[k]), float(ys[k]), float(r_sep[k])
        R = int(min(400, max(25, 3.2 * rr)))
        p = _radial_median_profile(med, x, y, R)
        ring = p[int(2.0 * rr): int(3.0 * rr) + 1]
        ring = ring[np.isfinite(ring)]
        B = float(np.median(ring)) if ring.size else float(np.nanmedian(p[-5:]))
        P = float(np.nanmax(p[: max(2, int(0.25 * rr)) + 1]))
        if not np.isfinite(P) or P - B <= 0:
            continue
        peaks[k] = P
        feats[k] = (p, B, P, rr, x, y)
    pmax = max(pmax, float(peaks.max()))
    for k, (p, B, P, rr, x, y) in feats.items():
        if P < 0.9 * pmax:
            continue
        cf = (P - B) / P
        if cf < 0.5:
            continue
        q = (p - B) / (P - B)
        r80, r50, r20 = _first_below(q, 0.8), _first_below(q, 0.5), _first_below(q, 0.2)
        drop = (r20 - r80) / fwhm
        flat = _first_below(p / P, 0.97) / fwhm
        if drop > 6.0 or drop > 3.0 * max(flat, 0.3):
            continue
        if flat < 0.4 and P < 0.95 * pmax:
            continue
        rc = int(max(3, 2 * r50 + 2))
        xi, yi = int(round(x)), int(round(y))
        wy0, wy1 = max(0, yi - rc), min(H, yi + rc + 1)
        wx0, wx1 = max(0, xi - rc), min(W, xi + rc + 1)
        core = (med[wy0:wy1, wx0:wx1] >= B + 0.5 * (P - B)).astype(np.uint8)
        _n, lab = cv2.connectedComponents(core, connectivity=8)
        cl = lab[min(yi - wy0, lab.shape[0] - 1), min(xi - wx0, lab.shape[1] - 1)]
        if cl <= 0:
            continue
        py, px = np.nonzero(lab == cl)
        if py.size < 5:
            continue
        ev = np.linalg.eigvalsh(np.cov(np.vstack([px, py]).astype(np.float64)))
        h = 1.0 - float(np.sqrt(max(ev[0], 1e-9) / max(ev[1], 1e-9)))
        if h > (0.25 if cf >= 0.9 else 0.08):
            continue
        ok[k] = True
        rad[k] = int(min(rr, 3.0 * max(r50, 1.0)))
    return ok, rad


def _mc_star_mono(image: np.ndarray) -> np.ndarray:
    """The detection image: the mean of the channels (threaded, the same
    values as image.mean(axis=2).astype(float32))."""
    if image.ndim == 3 and image.shape[2] > 1:
        from setiastro.saspro.widgets.image_utils import rgb_mean_f32
        return np.ascontiguousarray(rgb_mean_f32(image))
    if image.ndim == 3:
        image = image[..., 0]
    return np.ascontiguousarray(image, dtype=np.float32)


def _star_pool(n_px: int):
    """A spawn process pool for tiled star detection on a big frame, or None
    (small frame, or no pool possible: the tiles then run here)."""
    if n_px < 4_000_000:
        return None
    try:
        import os
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        n = max(1, min(8, (os.cpu_count() or 2) - 1))
        if n < 2:
            return None
        return ProcessPoolExecutor(max_workers=n, mp_context=mp.get_context("spawn"))
    except Exception:
        return None


def _mc_detect_stars(image: np.ndarray, threshold: float, progress=None,
                     keep_big: bool = True) -> dict | None:
    """Star detection for the star mask. SEP on the background-subtracted
    channel mean, in overlapping 1024 px tiles (sep_tiled.extract_tiles) run
    on a process pool for big frames. One SEP call over a whole stretched
    frame held the GUI for 90 s at 7000x3937 and 17 min at 14000x7874; the
    tiles took 6.7 s on 8 processes for the first, with the same catalogue
    (5511 objects against 5482, SEP's own scatter). ``progress(done, total)``
    lets a GUI caller repaint and cancel (by raising) while tiles run.

    Returns {"objs": catalogue, "radii": disc radius per object for the
    detections up to _STAR_SMALL_R (0 for the rest), "radii_big": radius of
    each larger detection judged a star (0 otherwise), "n_big", "n_big_kept"},
    or None without SEP. keep_big=False skips judging the large ones."""
    if sep is None:
        print("[MaskCreation] sep not installed — star mask skipped.")
        return None
    from setiastro.saspro import sep_tiled
    data = _mc_star_mono(image)
    bkg = sep.Background(data)
    sub = np.ascontiguousarray(data - bkg.back())
    pool = _star_pool(sub.size)
    try:
        objs = sep_tiled.extract_tiles(sep, sub, float(threshold), err=bkg.globalrms,
                                       progress=progress, executor=pool)
    finally:
        if pool is not None:
            pool.shutdown(wait=False, cancel_futures=True)
    sub = None
    r = (np.maximum(objs["a"], objs["b"]) * 1.5).astype(np.int64)
    radii = np.where(r <= _STAR_SMALL_R, np.maximum(1, r), 0)
    radii_big = np.zeros_like(radii)
    big = np.nonzero(r > _STAR_SMALL_R)[0]
    n_kept = 0
    if keep_big and big.size:
        # the frame's star FWHM, from mid-bright small detections (SEP's a, b
        # are 1-sigma axes)
        rf = 1.5 * np.maximum(np.asarray(objs["a"]), np.asarray(objs["b"]))
        small = np.nonzero((rf > 3) & (rf <= _STAR_SMALL_R))[0]
        small = small[np.argsort(-np.asarray(objs["flux"])[small])]
        small = small[len(small) // 10: max(len(small) // 2, len(small) // 10 + 1)]
        if small.size:
            fwhm = 2.3548 * float(np.median(np.sqrt(
                0.5 * (np.asarray(objs["a"])[small] ** 2 + np.asarray(objs["b"])[small] ** 2))))
        else:
            fwhm = 3.0
        ok, rad = _mc_big_is_star(data, objs, big, fwhm,
                                  tick=(lambda: progress(1, 1)) if progress else None)
        radii_big[big[ok]] = rad[ok]
        n_kept = int(np.count_nonzero(ok))
    return {"objs": objs, "radii": radii, "radii_big": radii_big,
            "n_big": int(big.size), "n_big_kept": n_kept, "judged_big": bool(keep_big)}


def _mc_draw_stars(shape, det: dict | None, keep_big: bool = True) -> np.ndarray:
    """Filled discs at the detections' integer centres: the small ones, plus
    the large ones judged stars when keep_big."""
    out = np.zeros(shape[:2], dtype=np.float32)
    if det is None or cv2 is None:
        return out
    objs = det["objs"]
    radii = np.maximum(det["radii"], det["radii_big"]) if keep_big else det["radii"]
    for i in np.nonzero(radii > 0)[0]:
        cv2.circle(out, (int(objs["x"][i]), int(objs["y"][i])), int(radii[i]), 1.0, -1)
    return out


def _mc_star_mask(image: np.ndarray, threshold: float, keep_big: bool = True):
    """Returns (mask, sep_objs). sep_objs is None if sep isn't installed."""
    det = _mc_detect_stars(image, threshold, keep_big=keep_big)
    if det is None:
        return np.zeros(image.shape[:2], dtype=np.float32), None
    return np.clip(_mc_draw_stars(image.shape, det, keep_big), 0, 1), det["objs"]


def generate_mask_from_preset(image: np.ndarray, preset: dict | None,
                              wcs=None, main_window=None) -> np.ndarray | None:
    """
    Standalone headless mask generation. No MaskCreationDialog, no scene,
    no timers — pure numpy + cv2 + sep + the shared diffuse_structure_mask
    helper. Returns a float32 mask in [0, 1] shaped like `image`'s first
    two dims, or None on fatal failure (with a loud print).

    Shapes are intentionally not supported here — the headless path's
    whole premise is "no canvas drawn", so the base is always the full
    frame. For region-restricted masks, use the interactive dialog.
    """
    preset = dict(preset or {})
    try:
        img = np.asarray(image, dtype=np.float32)
    except Exception as e:
        print(f"[MaskCreation] bad image input: {e}")
        return None
    if img.ndim == 3 and img.shape[2] == 1:
        img = img[..., 0]

    h, w = img.shape[:2]
    base = np.ones((h, w), dtype=np.float32)

    mask_type = str(preset.get("mask_type", "Binary"))
    blur_amount = int(preset.get("blur_amount", 0) or 0)

    try:
        if mask_type == "Binary":
            m = base

        elif mask_type == "Range Selection":
            comp = _mc_range_component(img, bool(preset.get("lightness", False)))
            m = base * _mc_range_mask(
                comp,
                L=float(preset.get("lower", 0.0)),
                U=float(preset.get("upper", 1.0)),
                fuzz=float(preset.get("fuzz", 0.0)),
                smooth=float(preset.get("smooth", 3.0)),
                screening=bool(preset.get("screen", False)),
                invert=bool(preset.get("invert", False)),
            )

        elif mask_type == "Diffuse Structure":
            processing_limit = int(preset.get("diffuse_quality", 1400)) or None
            structure = diffuse_structure_mask(
                img,
                sensitivity=float(preset.get("diffuse_sensitivity", 1.0)),
                feather_fraction=float(preset.get("diffuse_feather_frac", 0.0075)),
                min_area_fraction=float(preset.get("diffuse_min_area_frac", 0.001)),
                envelope_fraction=float(preset.get("diffuse_envelope_frac", 0.0)),
                profile=str(preset.get("diffuse_profile", "extended")),
                reject_stars=bool(preset.get("diffuse_reject_stars", False)),
                _processing_limit=processing_limit,
            )
            if structure.shape != img.shape[:2] and cv2 is not None:
                structure = cv2.resize(structure, (w, h), interpolation=cv2.INTER_AREA)
            if preset.get("diffuse_invert"):
                structure = 1.0 - structure
            m = base * structure

        elif mask_type == "Lightness":
            m = np.where(base > 0, _mc_component_lightness(img), 0.0)

        elif mask_type == "Chrominance":
            m = np.where(base > 0, _mc_chrominance(img), 0.0)

        elif mask_type == "Star Mask":
            star_mask, _objs = _mc_star_mask(
                img, float(preset.get("star_threshold", 3.0)),
                keep_big=bool(preset.get("star_include_large", True)),
            )
            m = np.where(base > 0, star_mask, 0.0)
            # Gaia augment: skipped in headless unless we have WCS AND
            # the user opted in. The dialog's _augment_star_mask_with_gaia
            # expects a MaskCreationDialog instance (self.wcs, self.sp_*),
            # so headless just logs and moves on.
            if preset.get("gaia_augment"):
                if wcs is None:
                    print("[MaskCreation] gaia_augment requested but no WCS — skipping.")
                else:
                    print("[MaskCreation] gaia_augment requested — "
                          "headless path doesn't support it yet; "
                          "use the interactive dialog for Gaia-augmented star masks.")

        elif mask_type.startswith("Color:"):
            color = mask_type.split(":", 1)[1].strip()
            m = np.where(base > 0, _mc_color_mask(
                img, color,
                soft=bool(preset.get("color_soft", False)),
                soft_by=str(preset.get("color_soft_by", "chroma")),
            ), 0.0)

        else:
            print(f"[MaskCreation] unknown mask_type {mask_type!r}; falling back to Binary.")
            m = base

        # Invert for the types without their own. No shapes here, so the
        # dialog's "invert inside the shapes" is the whole frame.
        if preset.get("invert_mask") and mask_type not in ("Range Selection",
                                                            "Diffuse Structure"):
            m = 1.0 - m

        if blur_amount > 0 and cv2 is not None:
            m = _mc_edge_blur(m.astype(np.float32), blur_amount)

        m = np.clip(m.astype(np.float32), 0.0, 1.0)
        return m

    except Exception as e:
        import traceback
        print(f"[MaskCreation] generate_mask_from_preset FAILED: "
              f"{type(e).__name__}: {e}")
        traceback.print_exc()
        return None


def apply_mask_creation_via_preset(main_window, preset: dict | None = None,
                                   target_doc=None, target_sw=None) -> bool:
    """Headless mask generation + push (and optionally apply) for a dropped
    shortcut / bundle step.

    Flow:
      1. Resolve a document to read pixels from.
      2. Build the full-resolution mask from the preset.
      3. ALWAYS push the mask into docman as a new document.
      4. If apply_mode asks for it AND the HCD caller passed target_sw,
         call main_window._handle_mask_drop with a MIME_MASK-shaped payload
         pointing at the new mask document. Same code path shift+click+drag
         uses in ImageSubWindow.

    target_sw is REQUIRED for the apply path. We no longer try to recover
    it with _find_subwindow_for_doc — that lookup fails for _DocProxy-
    wrapped docs (identity check mismatch), which is exactly how a drop
    silently stopped applying. Block 2 of _handle_command_drop MUST pass
    target_sw=target_sw for the apply modes to do anything.

    preset["apply_mode"]:
      - "push_only" (default) — create a new mask document only
      - "attach_only"         — create a new mask document AND apply it
                                to target_sw (same as shift+click+drag)
      - "both"                — synonym for "attach_only"
    """
    preset = dict(preset or {})


    doc = target_doc if target_doc is not None else _resolve_active_document(main_window)
    if doc is None or getattr(doc, "image", None) is None:
        msg = "no active image to build a mask from."
        try:
            if hasattr(main_window, "_log"):
                main_window._log(f"Mask Creation: {msg}")
        except Exception:
            pass
        return False

    wcs = _extract_wcs_from_document(doc)

    mask = generate_mask_from_preset(doc.image, preset, wcs=wcs,
                                     main_window=main_window)
    if mask is None:
        print("[MaskCreation] mask generation returned None — bailing.")
        try:
            if hasattr(main_window, "_log"):
                main_window._log("Mask Creation (headless): mask generation failed.")
        except Exception:
            pass
        return False

    # Pick a name: explicit > derived from mask type > plain "Mask".
    _derived_default = _derive_mask_name(preset.get("mask_type", "Binary"))
    _raw_name = str(preset.get("mask_name") or "").strip()
    mask_name = _derived_default if _raw_name in ("", "Mask") else _raw_name

    apply_mode = str(preset.get("apply_mode", "push_only")).lower()

    # ── 1) Push as new document ────────────────────────────────────────────
    pushed = False
    new_doc = None
    try:
        dm = getattr(main_window, "docman", None) \
            or getattr(main_window, "doc_manager", None)
        if dm is not None and hasattr(dm, "open_array"):
            img = np.clip(mask.astype(np.float32, copy=False), 0.0, 1.0)
            new_doc = dm.open_array(img, title=mask_name)
            pushed = (new_doc is not None)

        else:
            print("[MaskCreation] docman has no open_array — cannot push mask doc.")
    except Exception as e:
        import traceback
        print(f"[MaskCreation] push-as-doc failed: {type(e).__name__}: {e}")
        traceback.print_exc()

    if not pushed:
        return False

    # ── 2) Optionally apply to the target view ──────────────────────────────
    # IMPORTANT: target_sw MUST come from the HCD caller. We don't fall
    # back to _find_subwindow_for_doc anymore — that lookup fails on
    # _DocProxy wrappers, which is how the apply silently became a no-op
    # on the first attempt.
    attached = False
    if apply_mode in ("attach_only", "both") and target_doc is not None \
            and hasattr(main_window, "_attach_mask_to_document"):
        # Attach straight to the document the mask was built from: works for
        # a real view and for a View Bundle's stand-in alike (the drop path
        # below needs a real ImageSubWindow and silently skipped those).
        real_target = getattr(target_doc, "base_document", None) or target_doc
        try:
            attached = bool(main_window._attach_mask_to_document(
                real_target, new_doc, name=mask_name,
                mode=str(preset.get("apply_mode_compose", "replace")),
                invert=bool(preset.get("apply_invert", False)),
                feather=float(preset.get("apply_feather", 0.0))))
        except Exception as e:
            print(f"[MaskCreation] attach failed: {type(e).__name__}: {e}")
        if attached:
            try:
                main_window._refresh_mask_action_states()
            except Exception:
                pass
    elif apply_mode in ("attach_only", "both"):
        if target_sw is None:
            print("[MaskCreation] apply requested but Block 2 didn't pass "
                  "target_sw. Pass it from _handle_command_drop:\n"
                  "    apply_mask_creation_via_preset(self, preset or {}, "
                  "target_doc=doc, target_sw=target_sw)")
        elif not hasattr(main_window, "_handle_mask_drop"):
            print("[MaskCreation] main window has no _handle_mask_drop — "
                  "mask was pushed but can't be applied in this build.")
        else:
            # Two things have to be true BEFORE _handle_mask_drop can
            # resolve the mask document:
            #   (a) the push must have finished registering the new doc
            #       with every subsystem that tracks it (docman registry,
            #       subwindow list, title bar, etc.). open_array can
            #       schedule part of that work asynchronously, so draining
            #       the event queue here forces it to complete first.
            #   (b) the pointer in the payload must match what the main
            #       window's _find_doc_by_id compares against — the id
            #       of the UNDERLYING doc, not whatever proxy open_array
            #       happens to hand back. We walk the subwindow list and
            #       pick the actual doc the newly-created mask lives on,
            #       which is what shift+click+drag also implicitly uses
            #       (ImageSubWindow._start_mask_drag passes id(self.document),
            #       and self.document is the real doc the subwindow holds).
            try:
                from PyQt6.QtWidgets import QApplication
                QApplication.processEvents()
                QApplication.processEvents()
            except Exception:
                pass

            authoritative_doc = new_doc
            auth_source = "open_array return value"
            try:
                for sw in main_window.mdi.subWindowList():
                    try:
                        w = sw.widget()
                        sw_doc = getattr(w, "document", None)
                        if sw_doc is None:
                            continue
                        if sw_doc is new_doc:
                            authoritative_doc = sw_doc
                            auth_source = "mdi subwindow (identity match)"
                            break
                        disp = getattr(sw_doc, "display_name", None)
                        if callable(disp) and disp() == mask_name:
                            authoritative_doc = sw_doc
                            auth_source = "mdi subwindow (title match)"
                            break
                    except Exception:
                        continue
            except Exception as e:
                print(f"[MaskCreation] subwindow scan raised: {e}")

            mask_doc_ptr = id(authoritative_doc)

            payload = {
                # Shape ImageSubWindow._start_mask_drag emits. "apply_*"
                # preset keys avoid clobbering Range Selection's own
                # "invert" / "feather" meanings.
                "mask_doc_ptr": mask_doc_ptr,
                "doc_ptr":      mask_doc_ptr,
                "mode":         str(preset.get("apply_mode_compose", "replace")),
                "invert":       bool(preset.get("apply_invert", False)),
                "feather":      float(preset.get("apply_feather", 0.0)),
                "name":         mask_name,
            }
            try:
                main_window._handle_mask_drop(payload, target_sw)
                attached = True
            except Exception as e:
                import traceback
                print(f"[MaskCreation] _handle_mask_drop failed: "
                      f"{type(e).__name__}: {e}")
                traceback.print_exc()

    try:
        if hasattr(main_window, "_log"):
            parts = ["pushed as document"]
            if attached: parts.append("applied to target view")
            tag = ", ".join(parts)
            main_window._log(
                f"Mask Creation (headless): '{mask_name}' — "
                f"type={preset.get('mask_type', 'Binary')}, blur="
                f"{int(preset.get('blur_amount', 0))} — {tag}."
            )
    except Exception:
        pass

    return pushed


def open_mask_creation_with_preset(main_window, preset: dict | None = None):
    """Open the Mask Creation dialog, seeded from `preset`. Routed to from the
    shortcuts module's _preset_opener_for_command so a double-clicked shortcut
    opens the dialog pre-filled with its stored settings. Mirrors
    open_stat_stretch_with_preset so the two tools behave identically."""
    doc = _resolve_active_document(main_window)
    if doc is None or getattr(doc, "image", None) is None:
        try:
            if hasattr(main_window, "_log"):
                main_window._log("Mask Creation: no active image to open against.")
        except Exception:
            pass
        return

    wcs = _extract_wcs_from_document(doc)
    dlg = MaskCreationDialog(doc.image, parent=main_window,
                             auto_push_on_ok=True, wcs=wcs)
    try:
        dlg.seed_from_preset(preset or {})
    except Exception as e:
        print(f"[MaskCreation] seed_from_preset failed: {e}")
    dlg.show(); dlg.raise_(); dlg.activateWindow()