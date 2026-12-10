# src/setiastro/saspro/halo_blaster.py
"""Halo Blaster - interactive, measured removal of star halos.

Mark an ellipse around a halo on the preview; the halo is measured in rings
around it and the measured model is subtracted (or a midtones blend applied),
with a live preview before anything is committed. See docs/halo_blaster.html.
The algorithm lives in halo_blaster_core.py (no Qt).
"""
from __future__ import annotations

import json
import math
from typing import Optional

import numpy as np
from PyQt6.QtCore import (QObject, QPointF, QRectF, QRunnable, QSettings, QThreadPool, QTimer, Qt,
                          pyqtSignal, QByteArray)
from PyQt6.QtGui import (QBrush, QColor, QCursor, QImage, QPainter, QPainterPath, QPen, QPixmap)
from PyQt6.QtWidgets import (
    QAbstractSpinBox, QCheckBox, QDialog, QDoubleSpinBox, QFormLayout, QFrame, QGraphicsEllipseItem,
    QGraphicsPathItem, QGraphicsPixmapItem, QGraphicsRectItem, QGraphicsScene, QGraphicsView,
    QGridLayout, QGroupBox, QHBoxLayout, QLabel, QMessageBox, QPlainTextEdit, QPushButton,
    QScrollArea, QSizePolicy, QSlider, QSpinBox, QSplitter, QToolButton, QVBoxLayout, QWidget,
)

from setiastro.saspro import halo_blaster_core as hb

_SETTINGS_KEY = "halo_blaster/settings"
_GEOM_KEY = "halo_blaster/window_geometry"
_PROFILE_DEBOUNCE_MS = 250
_PROFILE_DRAG_DEBOUNCE_MS = 600
_PREVIEW_DEBOUNCE_MS = 80
_HANDLE_PX = 4            # half size of an axis handle, screen pixels
_GRAB_PX = 9

_COL_ELLIPSE = QColor(40, 200, 120)
_COL_STAR = QColor(255, 196, 64)
_COL_CENTER = QColor(40, 200, 120, 160)
_COL_PLOT_BACK = QColor(20, 24, 28)
_COL_PLOT_GRID = QColor(60, 66, 72)
_COL_PLOT_RIM = QColor(130, 136, 140)
_COL_PLOT_HALO = QColor(235, 235, 235)
_COL_PLOT_MASK = QColor(40, 200, 120)
_COL_PLOT_MASK_DIM = QColor(26, 90, 60)


# ──────────────────────────────────────────────────────────────────────────────
# Background jobs
# ──────────────────────────────────────────────────────────────────────────────
class _JobSignals(QObject):
    done = pyqtSignal(str, int, object, object)     # kind, serial, result, error


class _Job(QRunnable):
    def __init__(self, kind: str, serial: int, fn, *args):
        super().__init__()
        self.kind, self.serial, self.fn, self.args = kind, serial, fn, args
        self.signals = _JobSignals()
        self.setAutoDelete(True)

    def run(self):
        try:
            res = self.fn(*self.args)
            err = None
        except Exception as e:     # reported in the message panel
            res, err = None, e
        try:
            self.signals.done.emit(self.kind, self.serial, res, err)
        except RuntimeError:
            pass                   # dialog already gone


# ──────────────────────────────────────────────────────────────────────────────
# Widgets
# ──────────────────────────────────────────────────────────────────────────────
class _ValueControl(QWidget):
    """Slider + spin box for a real value (PixInsight NumericControl look-alike)."""
    valueChanged = pyqtSignal(float)

    def __init__(self, label: str, lo: float, hi: float, step: float, decimals: int,
                 tip: str = "", parent=None, slider_steps: int = 1000):
        super().__init__(parent)
        self._lo, self._hi = lo, hi
        self._steps = slider_steps
        self._busy = False
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.label = QLabel(label)
        self.label.setMinimumWidth(130)
        self.spin = QDoubleSpinBox()
        self.spin.setRange(lo, hi)
        self.spin.setDecimals(decimals)
        self.spin.setSingleStep(step)
        self.spin.setKeyboardTracking(False)
        self.spin.setAccelerated(True)
        self.spin.setMinimumWidth(90)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, slider_steps)
        lay.addWidget(self.label)
        lay.addWidget(self.spin)
        lay.addWidget(self.slider, 1)
        for w in (self.label, self.spin, self.slider):
            w.setToolTip(tip)
        self.spin.valueChanged.connect(self._from_spin)
        self.slider.valueChanged.connect(self._from_slider)

    def _from_spin(self, v):
        if self._busy:
            return
        self._busy = True
        self.slider.setValue(int(round((v - self._lo) / (self._hi - self._lo) * self._steps)))
        self._busy = False
        self.valueChanged.emit(float(v))

    def _from_slider(self, k):
        if self._busy:
            return
        v = self._lo + (self._hi - self._lo) * k / self._steps
        self._busy = True
        self.spin.setValue(v)
        self._busy = False
        self.valueChanged.emit(float(self.spin.value()))

    def value(self) -> float:
        return float(self.spin.value())

    def setValue(self, v: float):
        self._busy = True
        self.spin.setValue(float(v))
        self.slider.setValue(int(round((self.spin.value() - self._lo) / (self._hi - self._lo) * self._steps)))
        self._busy = False


class _ProfilePlot(QWidget):
    """Measured radial excess (white) and what will be subtracted / the mask (green)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(130)
        self.setMinimumWidth(260)
        self.profile: Optional[hb.HaloProfile] = None
        self.table: Optional[hb.HaloTable] = None
        self.semi = 0.0
        self.sigma = 0.0
        self.star_r = 0.0
        self.star_s = 0.0
        self.rho_max = hb.RHO_MAX

    def set_data(self, profile, table, semi, sigma, star_r, star_s):
        self.profile, self.table = profile, table
        self.semi, self.sigma, self.star_r, self.star_s = semi, sigma, star_r, star_s
        if table is not None:
            self.rho_max = table.rho_max
        elif profile is not None:
            self.rho_max = profile.rho_max
        self.update()

    def _mask_curve(self, rho, sector=None):
        tb = self.table
        if tb is not None:
            if sector is not None:
                v = hb.interp_radial(tb.m_sect[sector], tb.bin_width, rho)
            else:
                v = hb.interp_radial(tb.m, tb.bin_width, rho)
            v = hb.tail_of(tb, rho, v)
            if tb.model:
                pk = self.profile.peak if (self.profile is not None and self.profile.peak > 0) else (
                    tb.peak if tb.peak > 0 else 1.0)
                v = v / pk
            if self.star_r > 0:
                v = v * hb.star_hole_at(rho * self.semi, self.star_r, self.star_s)
            return v
        s = max(self.sigma, 1e-6) * math.sqrt(2)
        v = 0.5 * hb._erfc((rho * self.semi - self.semi) / s)
        if self.star_r > 0:
            v = v * hb.star_hole_at(rho * self.semi, self.star_r, self.star_s)
        return v

    def paintEvent(self, ev):
        p = QPainter(self)
        try:
            w, h, m = self.width(), self.height(), 4
            p.fillRect(0, 0, w, h, _COL_PLOT_BACK)
            pw, ph = w - 2 * m, h - 2 * m

            def X(r):
                return m + pw * r / self.rho_max

            def Y(v):
                return m + ph - ph * max(0.0, min(1.0, float(v)))

            p.setPen(QPen(_COL_PLOT_GRID, 1))
            p.drawLine(m, int(Y(0)), w - m, int(Y(0)))
            r = 0.5
            while r < self.rho_max + 0.01:
                if abs(r - 1) > 0.01:
                    p.drawLine(int(X(r)), int(Y(1)), int(X(r)), int(Y(0)))
                r += 0.5
            p.setPen(QPen(_COL_PLOT_RIM, 1))
            p.drawLine(int(X(1)), int(Y(1)), int(X(1)), int(Y(0)))
            p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            if self.semi > 0:
                rho = self.rho_max * np.arange(97) / 96.0
                if self.table is not None and self.table.m_sect is not None:
                    p.setPen(QPen(_COL_PLOT_MASK_DIM, 1))
                    for k in range(self.table.m_sect.shape[0]):
                        self._poly(p, X, Y, rho, self._mask_curve(rho, k))
                p.setPen(QPen(_COL_PLOT_MASK, 1.4))
                self._poly(p, X, Y, rho, self._mask_curve(rho))
            pr = self.profile
            if pr is not None and pr.peak > 0:
                p.setPen(QPen(_COL_PLOT_HALO, 1.2))
                prev = None
                for k in range(pr.rho.size):
                    if not pr.valid[k]:
                        prev = None
                        continue
                    pt = QPointF(X(pr.rho[k]), Y(pr.excess[k] / pr.peak))
                    if prev is not None:
                        p.drawLine(prev, pt)
                    prev = pt
        finally:
            p.end()

    @staticmethod
    def _poly(p, X, Y, rho, vals):
        path = QPainterPath()
        for k in range(rho.size):
            pt = QPointF(X(rho[k]), Y(vals[k]))
            if k == 0:
                path.moveTo(pt)
            else:
                path.lineTo(pt)
        p.drawPath(path)


class _HaloView(QGraphicsView):
    """Zoom with the wheel, pan with the middle button or Space+drag; the left
    button is handed to the dialog's marking tool."""

    def __init__(self, scene, dialog):
        super().__init__(scene)
        self._dlg = dialog
        self._zoom = 1.0
        self._panning = False
        self._pan_last = None
        self._space = False
        self.setMouseTracking(True)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.NoAnchor)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        self.setBackgroundBrush(QBrush(QColor(12, 12, 12)))

    def zoom(self) -> float:
        return self._zoom

    def set_zoom(self, z: float, anchor=None):
        z = max(0.02, min(16.0, z))
        if anchor is None:
            anchor = self.viewport().rect().center()
        before = self.mapToScene(anchor)
        self.resetTransform()
        self.scale(z, z)
        self._zoom = z
        after = self.mapToScene(anchor)
        d = after - before
        self.translate(d.x(), d.y())
        self._dlg._overlay_changed()

    def fit(self):
        r = self.sceneRect()
        if r.width() <= 0 or r.height() <= 0:
            return
        vw, vh = self.viewport().width(), self.viewport().height()
        z = min(vw / r.width(), vh / r.height()) * 0.98
        self.resetTransform()
        self.scale(z, z)
        self._zoom = z
        self.centerOn(r.center())
        self._dlg._overlay_changed()

    def wheelEvent(self, ev):
        dy = ev.angleDelta().y() or ev.pixelDelta().y()
        if dy == 0:
            return
        f = 1.25 ** (dy / 120.0)
        self.set_zoom(self._zoom * f, ev.position().toPoint())

    def keyPressEvent(self, ev):
        if ev.key() == Qt.Key.Key_Space and not ev.isAutoRepeat():
            self._space = True
            self.viewport().setCursor(Qt.CursorShape.OpenHandCursor)
            return
        super().keyPressEvent(ev)

    def keyReleaseEvent(self, ev):
        if ev.key() == Qt.Key.Key_Space and not ev.isAutoRepeat():
            self._space = False
            self.viewport().unsetCursor()
            return
        super().keyReleaseEvent(ev)

    def mousePressEvent(self, ev):
        if ev.button() == Qt.MouseButton.MiddleButton or (ev.button() == Qt.MouseButton.LeftButton and self._space):
            self._panning = True
            self._pan_last = ev.position()
            self.viewport().setCursor(Qt.CursorShape.ClosedHandCursor)
            return
        if ev.button() == Qt.MouseButton.LeftButton:
            self._dlg._mouse_press(self.mapToScene(ev.position().toPoint()), ev.modifiers())
            return
        super().mousePressEvent(ev)

    def mouseMoveEvent(self, ev):
        if self._panning:
            d = ev.position() - self._pan_last
            self._pan_last = ev.position()
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - int(d.x()))
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - int(d.y()))
            return
        self._dlg._mouse_move(self.mapToScene(ev.position().toPoint()), ev.modifiers(),
                              bool(ev.buttons() & Qt.MouseButton.LeftButton))

    def mouseReleaseEvent(self, ev):
        if self._panning and ev.button() in (Qt.MouseButton.MiddleButton, Qt.MouseButton.LeftButton):
            self._panning = False
            self.viewport().setCursor(Qt.CursorShape.OpenHandCursor if self._space else Qt.CursorShape.ArrowCursor)
            return
        if ev.button() == Qt.MouseButton.LeftButton:
            self._dlg._mouse_release()
            return
        super().mouseReleaseEvent(ev)


def _to_qpixmap(img3: np.ndarray) -> QPixmap:
    a = np.ascontiguousarray((np.clip(img3, 0, 1) * 255.0 + 0.5).astype(np.uint8))
    h, w = a.shape[:2]
    qimg = QImage(a.data, w, h, 3 * w, QImage.Format.Format_RGB888)
    return QPixmap.fromImage(qimg.copy())


# ──────────────────────────────────────────────────────────────────────────────
# Dialog
# ──────────────────────────────────────────────────────────────────────────────
class HaloBlasterDialog(QDialog):
    """Interactive star halo removal on the given document."""

    def __init__(self, parent, doc):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Halo Blaster"))
        self.setWindowFlag(Qt.WindowType.Window, True)
        import platform
        if platform.system() == "Darwin":
            self.setWindowFlag(Qt.WindowType.Tool, True)
        self.setModal(False)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self.setMinimumSize(1000, 720)

        self._doc = doc
        if getattr(doc, "image", None) is None:
            raise RuntimeError("Document has no image.")
        self._img = None             # working (linear) image, original layout
        self._img3 = None            # (H, W, C) view of it
        self._stretch = None
        self._display = None
        self._busy = False
        self._updating = False
        self._applied = 0
        self._redoable = 0
        self._self_change = False

        self.sel = hb.HaloSelection()
        self.st = self._load_settings()
        self.profile: Optional[hb.HaloProfile] = None
        self._profile_serial = 0
        self._profile_pending = False
        self._preview_serial = 0
        self._texture: Optional[hb.TextureField] = None
        self._texture_key = None
        self._texture_serial = 0
        self._auto_strength = None
        self.live_preview = False
        self.show_mask = False
        self.hide_marking = False

        # drag state
        self._drag = None
        self._drag_anchor = (0.0, 0.0)
        self._drag_grab = (0.0, 0.0)

        self._pool = QThreadPool.globalInstance()
        self._jobs = []

        self._build_ui()
        self._read_target(first=True)

        self._startup = (self.st.to_dict(), self.sel.to_dict())
        self._update_all_controls()

        self._profile_timer = QTimer(self)
        self._profile_timer.setSingleShot(True)
        self._profile_timer.timeout.connect(self._measure_profile)
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.timeout.connect(self._update_preview_now)

        try:
            doc.changed.connect(self._on_doc_changed)
        except Exception:
            pass
        self._restore_geometry()
        QTimer.singleShot(0, self.view.fit)

    # ── settings persistence
    def _load_settings(self) -> hb.HaloSettings:
        try:
            raw = QSettings().value(_SETTINGS_KEY, "", type=str)
            if raw:
                return hb.HaloSettings.from_dict(json.loads(raw))
        except Exception:
            pass
        return hb.HaloSettings()

    def _save_settings(self):
        try:
            QSettings().setValue(_SETTINGS_KEY, json.dumps(self.st.to_dict()))
        except Exception:
            pass

    def _restore_geometry(self):
        try:
            g = QSettings().value(_GEOM_KEY)
            if isinstance(g, QByteArray) and not g.isEmpty():
                self.restoreGeometry(g)
        except Exception:
            pass

    # ── UI
    def _build_ui(self):
        root = QHBoxLayout(self)
        split = QSplitter(Qt.Orientation.Horizontal)
        root.addWidget(split)

        # --- left: preview
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        self.scene = QGraphicsScene(self)
        self.view = _HaloView(self.scene, self)
        self.pix = QGraphicsPixmapItem()
        self.pix.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
        self.scene.addItem(self.pix)
        self.patch = QGraphicsPixmapItem()
        # same filtering as the image under it, or the patch shows as a square
        # when the view is zoomed out (nearest-neighbour vs smooth scaling)
        self.patch.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
        self.patch.setZValue(1)
        self.scene.addItem(self.patch)
        self._ell_item = QGraphicsPathItem()
        pen = QPen(_COL_ELLIPSE, 1.2)
        pen.setCosmetic(True)
        self._ell_item.setPen(pen)
        self._ell_item.setZValue(5)
        self.scene.addItem(self._ell_item)
        self._center_item = QGraphicsPathItem()
        pc = QPen(_COL_CENTER, 1)
        pc.setCosmetic(True)
        self._center_item.setPen(pc)
        self._center_item.setZValue(5)
        self.scene.addItem(self._center_item)
        self._handles = {}
        for name in ("left", "right", "top", "bottom"):
            it = QGraphicsRectItem(-_HANDLE_PX, -_HANDLE_PX, 2 * _HANDLE_PX, 2 * _HANDLE_PX)
            it.setBrush(QBrush(_COL_ELLIPSE))
            it.setPen(QPen(Qt.PenStyle.NoPen))
            it.setFlag(it.GraphicsItemFlag.ItemIgnoresTransformations, True)
            it.setZValue(6)
            self.scene.addItem(it)
            self._handles[name] = it
        self._star_item = QGraphicsPathItem()
        ps = QPen(_COL_STAR, 1.2)
        ps.setCosmetic(True)
        self._star_item.setPen(ps)
        self._star_item.setZValue(5)
        self.scene.addItem(self._star_item)
        self._star_handle = QGraphicsRectItem(-_HANDLE_PX, -_HANDLE_PX, 2 * _HANDLE_PX, 2 * _HANDLE_PX)
        self._star_handle.setBrush(QBrush(_COL_STAR))
        self._star_handle.setPen(QPen(Qt.PenStyle.NoPen))
        self._star_handle.setFlag(self._star_handle.GraphicsItemFlag.ItemIgnoresTransformations, True)
        self._star_handle.setZValue(6)
        self.scene.addItem(self._star_handle)
        lv.addWidget(self.view, 1)

        tb = QHBoxLayout()
        try:
            from setiastro.saspro.widgets.themed_buttons import themed_toolbtn
            self.btn_zoom_out = themed_toolbtn("zoom-out", self.tr("Zoom Out"))
            self.btn_zoom_in = themed_toolbtn("zoom-in", self.tr("Zoom In"))
            self.btn_zoom_fit = themed_toolbtn("zoom-fit-best", self.tr("Fit to Preview"))
        except Exception:
            self.btn_zoom_out = QToolButton(text="−")
            self.btn_zoom_in = QToolButton(text="+")
            self.btn_zoom_fit = QToolButton(text=self.tr("Fit"))
        self.btn_zoom_out.clicked.connect(lambda: self.view.set_zoom(self.view.zoom() / 1.25))
        self.btn_zoom_in.clicked.connect(lambda: self.view.set_zoom(self.view.zoom() * 1.25))
        self.btn_zoom_fit.clicked.connect(self.view.fit)
        self.btn_live = QToolButton(text=self.tr("Live preview"))
        self.btn_live.setCheckable(True)
        self.btn_live.setToolTip(self.tr("Show the correction in the preview."))
        self.btn_live.toggled.connect(self._on_live_toggled)
        self.btn_hide = QToolButton(text=self.tr("Hide ellipse"))
        self.btn_hide.setCheckable(True)
        self.btn_hide.setToolTip(self.tr("Hide the ellipse and its handles to see the result unobstructed."))
        self.btn_hide.toggled.connect(self._on_hide_toggled)
        self.btn_clear = QToolButton(text=self.tr("Clear marking"))
        self.btn_clear.setToolTip(self.tr("Remove the ellipse so a new halo can be marked."))
        self.btn_clear.clicked.connect(self._clear_marking)
        for w in (self.btn_zoom_out, self.btn_zoom_in, self.btn_zoom_fit):
            tb.addWidget(w)
        tb.addSpacing(12)
        tb.addWidget(self.btn_live)
        tb.addWidget(self.btn_hide)
        tb.addWidget(self.btn_clear)
        tb.addStretch(1)
        self.status_label = QLabel("")
        tb.addWidget(self.status_label)
        lv.addLayout(tb)
        hint = QLabel(self.tr("Drag on the image to mark a halo. Drag the square handles to size and rotate "
                              "(Shift keeps the angle), the amber marker to move the star, inside to move. "
                              "Wheel: zoom · Middle button or Space+drag: pan."))
        hint.setWordWrap(True)
        try:
            from setiastro.saspro.widgets.theme_colors import soft_text
            soft_text(hint, "font-size: 11px;")
        except Exception:
            pass
        lv.addWidget(hint)
        split.addWidget(left)

        # --- right: controls
        right = QWidget()
        rv = QVBoxLayout(right)
        rv.setContentsMargins(4, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        inner = QWidget()
        iv = QVBoxLayout(inner)
        iv.setContentsMargins(0, 0, 6, 0)
        scroll.setWidget(inner)
        rv.addWidget(scroll, 1)

        # Halo group
        g_halo = QGroupBox(self.tr("Halo"))
        gl = QGridLayout(g_halo)
        self.ed = {}

        def coord(name, label, tip, lo=-10_000_000, hi=10_000_000):
            sp = QSpinBox()
            sp.setRange(lo, hi)
            sp.setAccelerated(True)
            sp.setKeyboardTracking(False)
            sp.setToolTip(tip)
            sp.valueChanged.connect(lambda v, n=name: self._on_coord(n, v))
            self.ed[name] = sp
            return QLabel(label), sp

        rows = [
            ("left", self.tr("Left:"), self.tr("Left edge of the halo box, in image pixels. It may sit outside the "
                                              "image: a halo at the frame edge is clipped, not squashed.")),
            ("right", self.tr("Right:"), self.tr("Right edge of the halo bounding box, in image pixels.")),
            ("top", self.tr("Top:"), self.tr("Top edge of the halo bounding box, in image pixels, measured downward "
                                            "from the top of the image.")),
            ("bottom", self.tr("Bottom:"), self.tr("Bottom edge of the halo bounding box, in image pixels, measured "
                                                  "downward from the top of the image.")),
        ]
        for i, (n, lab, tip) in enumerate(rows):
            l, sp = coord(n, lab, tip)
            gl.addWidget(l, i // 2, (i % 2) * 2)
            gl.addWidget(sp, i // 2, (i % 2) * 2 + 1)
        l, sp = coord("angle", self.tr("Angle:"), self.tr("Rotation of the ellipse, in degrees, clockwise on screen."),
                      -90, 90)
        gl.addWidget(l, 2, 0)
        gl.addWidget(sp, 2, 1)
        self.cb_circle = QCheckBox(self.tr("Circle"))
        self.cb_circle.setToolTip(self.tr("Keep the selection circular."))
        self.cb_circle.toggled.connect(self._on_circle)
        gl.addWidget(self.cb_circle, 2, 2)
        self.btn_autofit = QPushButton(self.tr("Auto fit"))
        self.btn_autofit.setToolTip(self.tr(
            "Measure the halo under a rough selection and set the rest: ellipse, star position and size, "
            "feathering, strength and midtones. Nearby stars and nebulosity are rejected rather than fitted. "
            "Anything that cannot be measured confidently is left alone and explained in the messages."))
        self.btn_autofit.clicked.connect(self._auto_fit)
        gl.addWidget(self.btn_autofit, 2, 3)
        self.sel_label = QLabel("")
        self.sel_label.setWordWrap(True)
        gl.addWidget(self.sel_label, 3, 0, 1, 4)
        iv.addWidget(g_halo)

        # Radial profile group
        g_prof = QGroupBox(self.tr("Radial profile"))
        pv = QVBoxLayout(g_prof)
        self.plot = _ProfilePlot()
        pv.addWidget(self.plot)
        self.plot_legend = QLabel("")
        try:
            from setiastro.saspro.widgets.theme_colors import soft_text
            soft_text(self.plot_legend, "font-size: 11px;")
        except Exception:
            pass
        pv.addWidget(self.plot_legend)
        self.profile_box = QLabel(self.tr("Mark a halo on the preview to measure it."))
        self.profile_box.setWordWrap(True)
        self.profile_box.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.profile_box.setMinimumHeight(60)
        pv.addWidget(self.profile_box)
        self.c_extent = _ValueControl(
            self.tr("Measure to (x ellipse):"), hb.MIN_EXTENT, hb.MAX_EXTENT, 0.1, 1,
            self.tr("How far out the halo is measured, as a multiple of the ellipse - and how far the correction "
                    "can reach. The background comes from the outer band, so raise it when a corrected halo keeps "
                    "a faint outer ring: that ring is halo tail being counted as background."),
            slider_steps=int(round((hb.MAX_EXTENT - hb.MIN_EXTENT) / 0.1)))
        self.c_extent.valueChanged.connect(lambda v: self._set("extent", v, profile=True))
        pv.addWidget(self.c_extent)
        row = QHBoxLayout()
        self.cb_fit = QCheckBox(self.tr("Fit model"))
        self.cb_fit.setToolTip(self.tr(
            "Fit a smooth curve to the measurement instead of subtracting it point by point. It cannot leave an "
            "edge, it repairs a halo marked too tightly for its own tail, and it passes under a star spike rather "
            "than following it.\n\nOn the plot, white is measured and green is what will be subtracted."))
        self.cb_fit.toggled.connect(lambda v: self._set("ring_fit", v, profile=True))
        self.cb_sharp = QCheckBox(self.tr("Sharp rim"))
        self.cb_sharp.setToolTip(self.tr(
            "Let the fitted curve follow a hard outer edge instead of rounding it off. Tick it when a corrected "
            "halo keeps a thin dark ring at its own boundary, with a faint bright rim just inside - the pair no "
            "Strength setting removes.\n\nThe edge has to be measurably sharper than the curve can already draw, "
            "or this changes nothing at all. The caption under the plot says which.\n\nNeeds Fit model."))
        self.cb_sharp.toggled.connect(lambda v: self._set("sharp_rim", v, profile=True))
        self.cb_azi = QCheckBox(self.tr("Follow rim (azimuthal)"))
        self.cb_azi.setToolTip(self.tr(
            "Let the correction vary around the halo as well as outward. Use it when a corrected ring comes out "
            "uneven - brighter arcs on one side, or a polygonal outline from the optics. On an even halo it only "
            "adds noise, which is why it is off by default."))
        self.cb_azi.toggled.connect(lambda v: self._set("azimuthal", v))
        row.addWidget(self.cb_fit)
        row.addWidget(self.cb_sharp)
        row.addWidget(self.cb_azi)
        row.addStretch(1)
        pv.addLayout(row)
        iv.addWidget(g_prof)

        # Mask group
        g_mask = QGroupBox(self.tr("Mask"))
        mv = QVBoxLayout(g_mask)
        self.c_sigma = _ValueControl(
            self.tr("Feathering (sigma):"), 0.0, hb.MAX_SIGMA, 0.5, 2,
            self.tr("How softly the mask edge fades, in pixels. A halo has no hard edge, so the mask should not "
                    "either - a few percent of the halo radius usually disappears into the background."))
        self.c_sigma.valueChanged.connect(lambda v: self._set("sigma", v))
        mv.addWidget(self.c_sigma)
        row = QHBoxLayout()
        self.cb_showmask = QCheckBox(self.tr("Show mask"))
        self.cb_showmask.setToolTip(self.tr(
            "Block the image where the mask is solid and fade it back in through the feathered edge, so the "
            "falloff can be judged against the halo underneath."))
        self.cb_showmask.toggled.connect(self._on_show_mask)
        self.cb_profmask = QCheckBox(self.tr("Profile mask"))
        self.cb_profmask.setToolTip(self.tr(
            "Shape the mask from the measured profile instead of the ellipse, so an annular or wavy halo is "
            "blended the way it really falls off.\n\nThe midtones balance then sets headroom rather than "
            "strength: raise it until the green curve stops flattening against the top of the plot."))
        self.cb_profmask.toggled.connect(lambda v: self._set("profile_mask", v))
        row.addWidget(self.cb_showmask)
        row.addWidget(self.cb_profmask)
        row.addStretch(1)
        mv.addLayout(row)
        iv.addWidget(g_mask)

        # Star group
        g_star = QGroupBox(self.tr("Star protection"))
        sv = QVBoxLayout(g_star)
        row = QHBoxLayout()
        self.cb_starmodel = QCheckBox(self.tr("Model the star"))
        self.cb_starmodel.setToolTip(self.tr("Fit the star at the marker and take it out of the measurement."))
        self.cb_starmodel.toggled.connect(lambda v: self._set("star_model", v, profile=True))
        self.cb_protect = QCheckBox(self.tr("Protect the star"))
        self.cb_protect.setToolTip(self.tr(
            "Leave a circular hole at the star marker, so the star is not darkened along with its halo."))
        self.cb_protect.toggled.connect(lambda v: self._set("star_protection", v))
        row.addWidget(self.cb_starmodel)
        row.addWidget(self.cb_protect)
        row.addStretch(1)
        sv.addLayout(row)
        self.c_star_r = _ValueControl(
            self.tr("Radius:"), 0.0, hb.MAX_STAR_RADIUS, 1.0, 1,
            self.tr("How much of the star to keep, in pixels - the amber circle. With Model the star on, the star's "
                    "own glow is mostly kept inside it and mostly removed outside it, rolled off smoothly so the star "
                    "keeps its shape - a smaller radius leaves a smaller star. It is also the smallest reach of the "
                    "fitted star model. With Protect the star on, nothing is subtracted inside it at all.\n\n"
                    "Auto fit sets it from the star's footprint."), slider_steps=2000)
        self.c_star_r.valueChanged.connect(lambda v: self._set("star_radius", v, profile=self.st.star_model))
        sv.addWidget(self.c_star_r)
        self.c_star_s = _ValueControl(
            self.tr("Feathering:"), 0.0, hb.MAX_STAR_SIGMA, 0.5, 2,
            self.tr("How softly the protected circle fades in, in pixels. 0 gives a hard circle."))
        self.c_star_s.valueChanged.connect(lambda v: self._set("star_sigma", v))
        sv.addWidget(self.c_star_s)
        row = QHBoxLayout()
        self.sp_starx = QDoubleSpinBox()
        self.sp_stary = QDoubleSpinBox()
        for sp, tip in ((self.sp_starx, self.tr("Star position along the ellipse's x axis, as a fraction of the "
                                                "semi-axis: 0 is the centre, 1 the rim. It rotates with the ellipse.")),
                        (self.sp_stary, self.tr("Star position along the ellipse's y axis, as a fraction of the "
                                                "semi-axis: 0 is the centre, 1 the rim. It rotates with the ellipse."))):
            sp.setRange(-1, 1)
            sp.setDecimals(3)
            sp.setSingleStep(0.02)
            sp.setKeyboardTracking(False)
            sp.setAccelerated(True)
            sp.setToolTip(tip)
        self.sp_starx.valueChanged.connect(lambda v: self._on_star_offset())
        self.sp_stary.valueChanged.connect(lambda v: self._on_star_offset())
        self.btn_center = QPushButton(self.tr("Center"))
        self.btn_center.setToolTip(self.tr("Put the star back at the center of the ellipse."))
        self.btn_center.clicked.connect(self._center_star)
        row.addWidget(QLabel(self.tr("Star X:")))
        row.addWidget(self.sp_starx)
        row.addWidget(QLabel(self.tr("Star Y:")))
        row.addWidget(self.sp_stary)
        row.addWidget(self.btn_center)
        row.addStretch(1)
        sv.addLayout(row)
        iv.addWidget(g_star)

        # Correction group
        g_cor = QGroupBox(self.tr("Correction"))
        cv = QVBoxLayout(g_cor)
        self.cb_subtract = QCheckBox(self.tr("Subtract model"))
        self.cb_subtract.setToolTip(self.tr(
            "Take away the halo's own brightness instead of darkening through a mask. Nebulosity inside keeps its "
            "brightness, the star keeps its flux, and sky beyond the model is untouched, so it cannot ring.\n\n"
            "Unticked, the midtones blend is used."))
        self.cb_subtract.toggled.connect(lambda v: self._set("method", "subtract" if v else "midtones"))
        cv.addWidget(self.cb_subtract)
        self.c_strength = _ValueControl(
            self.tr("Strength:"), 0.0, hb.MAX_STRENGTH, 0.01, 3,
            self.tr("Fraction of the measured halo to subtract; 1.0 removes all of it. If 1.0 looks wrong the "
                    "measurement is wrong, and the plot will show it. Back it off on an overconfident model; push "
                    "a little past 1 when a faint outer ring is left."), slider_steps=1200)
        self.c_strength.valueChanged.connect(lambda v: self._set("strength", v))
        cv.addWidget(self.c_strength)
        self.c_tail = _ValueControl(
            self.tr("Tail:"), 0.0, 1.0, 0.05, 2,
            self.tr("How much of the halo's faint outer tail to remove. 1 removes the whole measured model; lower "
                    "values leave the soft glow the halo sits in - outside the ellipse and, at the same level, under "
                    "it - while the halo's body still comes off.\n\nLower it when the correction darkens a wide "
                    "circle around the halo, or leaves a dark band just outside it."))
        self.c_tail.valueChanged.connect(lambda v: self._set("tail", v))
        cv.addWidget(self.c_tail)
        row = QHBoxLayout()
        self.cb_texture = QCheckBox(self.tr("Reduce texture"))
        self.cb_texture.setToolTip(self.tr(
            "After the model is subtracted, smooth the mottled structure left inside the halo - the ghost's own rim "
            "and blotches, which a smooth model cannot remove - down to the texture of the background annulus.\n\n"
            "Details of 4 to 32 pixels are reduced; the pixel-scale noise grain and every star are left as they "
            "are. Real nebulosity of that size inside the halo is reduced with it, so leave this off where the halo "
            "sits on structure you want to keep."))
        self.cb_texture.toggled.connect(lambda v: self._set("texture", v))
        self.texture_label = QLabel("")
        row.addWidget(self.cb_texture)
        row.addWidget(self.texture_label, 1)
        cv.addLayout(row)
        self.c_texture = _ValueControl(
            self.tr("Texture:"), 0.0, 1.0, 0.05, 2,
            self.tr("How far to bring the halo's texture toward the background annulus's. 1 matches it; 0 leaves the "
                    "texture as the subtraction left it. The step never goes below the annulus's own texture."))
        self.c_texture.valueChanged.connect(lambda v: self._set("texture_amount", v))
        cv.addWidget(self.c_texture)
        self.c_mid = _ValueControl(
            self.tr("Midtones:"), 0.0, 1.0, 0.001, 4,
            self.tr("How hard the halo is darkened through the mask. 0.5 changes nothing, higher darkens."))
        self.c_mid.valueChanged.connect(self._on_midtones)
        cv.addWidget(self.c_mid)
        iv.addWidget(g_cor)

        # Messages (the PixInsight console equivalent)
        g_msg = QGroupBox(self.tr("Messages"))
        mlay = QVBoxLayout(g_msg)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(500)
        self.log.setFixedHeight(110)
        mlay.addWidget(self.log)
        iv.addWidget(g_msg)
        iv.addStretch(1)

        # Buttons
        bl = QHBoxLayout()
        try:
            from setiastro.saspro.shortcuts import ShortcutGrip
            bl.addWidget(ShortcutGrip("halo_blaster", self))
        except Exception:
            pass
        try:
            from setiastro.saspro.help_support import make_help_button
            bl.addWidget(make_help_button("halo_blaster", self))
        except Exception:
            pass
        self.btn_reset = QPushButton(self.tr("Reset"))
        self.btn_reset.setToolTip(self.tr("Back to the settings the dialog opened with. Your zoom and pan stay where "
                                          "they are, and anything already applied stays applied."))
        self.btn_reset.clicked.connect(self._reset)
        self.btn_defaults = QPushButton(self.tr("Defaults"))
        self.btn_defaults.setToolTip(self.tr("Put every setting back to its factory value. The marking, zoom and pan "
                                             "stay as they are, and anything already applied stays applied. The "
                                             "settings are remembered between sessions; this is the way back."))
        self.btn_defaults.clicked.connect(self._defaults)
        self.btn_undo = QPushButton(self.tr("Undo"))
        self.btn_undo.setToolTip(self.tr("Take back the last Apply made since this dialog opened. What was done to "
                                         "the image before it opened is not touched."))
        self.btn_undo.clicked.connect(self._undo)
        self.btn_redo = QPushButton(self.tr("Redo"))
        self.btn_redo.setToolTip(self.tr("Put back the last Apply that Undo took back."))
        self.btn_redo.clicked.connect(self._redo)
        self.btn_apply = QPushButton(self.tr("Apply"))
        self.btn_apply.setDefault(True)
        self.btn_apply.setToolTip(self.tr("Apply to the image and stay open for the next one: settings are kept, "
                                          "the marking is cleared."))
        self.btn_apply.clicked.connect(self._apply)
        self.btn_close = QPushButton(self.tr("Close"))
        self.btn_close.setToolTip(self.tr("Close the dialog. Anything applied stays applied; the history undoes it."))
        self.btn_close.clicked.connect(self.close)
        bl.addWidget(self.btn_reset)
        bl.addWidget(self.btn_defaults)
        bl.addStretch(1)
        bl.addWidget(self.btn_undo)
        bl.addWidget(self.btn_redo)
        bl.addWidget(self.btn_apply)
        bl.addWidget(self.btn_close)
        rv.addLayout(bl)

        right.setMinimumWidth(430)
        split.addWidget(right)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)

    # ── messages
    def _note(self, text: str):
        self.log.appendPlainText(text)

    # ── target image
    def _read_target(self, first=False, region=None):
        img = np.asarray(self._doc.image)
        if img.dtype.kind in "ui":
            img = img.astype(np.float32) / float(np.iinfo(img.dtype).max)
        img = np.asarray(img, dtype=np.float32)
        self._img = img
        self._img3 = hb.as3d(img)
        if first or self._stretch is None:
            try:
                from setiastro.saspro.widgets.before_after import display_stretch_params
                self._stretch = display_stretch_params(img, 0.25, True)
            except Exception:
                self._stretch = None
        if region is not None and self._display is not None and self._display.shape[:2] == self._img3.shape[:2]:
            x0, y0, w, h = region
            self._display[y0:y0 + h, x0:x0 + w] = self._stretched(self._img3[y0:y0 + h, x0:x0 + w])
        else:
            self._display = self._stretched(self._img3)
        self.pix.setPixmap(_to_qpixmap(self._display))
        H, W = self._img3.shape[:2]
        self.scene.setSceneRect(QRectF(-W * 0.05, -H * 0.05, W * 1.1, H * 1.1))
        for n in ("left", "right"):
            self.ed[n].setRange(int(-hb.OVERSHOOT * W), int((1 + hb.OVERSHOOT) * W))
        for n in ("top", "bottom"):
            self.ed[n].setRange(int(-hb.OVERSHOOT * H), int((1 + hb.OVERSHOOT) * H))
        self.patch.setPixmap(QPixmap())
        name = ""
        try:
            name = self._doc.display_name()
        except Exception:
            name = getattr(self._doc, "name", "") or ""
        kind = "RGB" if self._img3.shape[2] >= 3 else "mono"
        self.status_label.setText(f"{name}  {W}×{H} {kind}")

    def _stretched(self, a3: np.ndarray) -> np.ndarray:
        a = a3
        if self._stretch is not None:
            try:
                from setiastro.saspro.widgets.before_after import apply_display_stretch
                a = apply_display_stretch(a3 if a3.shape[2] != 1 else a3[..., 0], self._stretch)
            except Exception:
                a = a3
        a = np.asarray(a, np.float32)
        if a.ndim == 2:
            a = a[..., None]
        if a.shape[2] == 1:
            a = np.repeat(a, 3, axis=2)
        return a[..., :3]

    def _on_doc_changed(self):
        if self._self_change:
            return
        try:
            if self._doc.image is not None and self._doc.image is not self._img:
                self._read_target()
                self._invalidate()
                self._request_profile()
        except Exception:
            pass

    # ── state <-> controls
    def _update_all_controls(self):
        self._updating = True
        try:
            st = self.st
            self.c_sigma.setValue(st.sigma)
            self.c_extent.setValue(st.extent)
            self.cb_fit.setChecked(st.ring_fit)
            self.cb_sharp.setChecked(st.sharp_rim)
            self.cb_azi.setChecked(st.azimuthal)
            self.cb_profmask.setChecked(st.profile_mask)
            self.cb_showmask.setChecked(self.show_mask)
            self.cb_starmodel.setChecked(st.star_model)
            self.cb_protect.setChecked(st.star_protection)
            self.c_star_r.setValue(st.star_radius)
            self.c_star_s.setValue(st.star_sigma)
            self.cb_subtract.setChecked(st.subtracts)
            self.c_strength.setValue(st.strength)
            self.c_tail.setValue(st.tail)
            self.cb_texture.setChecked(st.texture)
            self.c_texture.setValue(st.texture_amount)
            self.c_mid.setValue(st.midtones[0])
            self.cb_circle.setChecked(self.sel.circular)
        finally:
            self._updating = False
        self._refresh_enabled()
        self._update_selection_controls(False)

    def _refresh_enabled(self):
        st = self.st
        sub = st.subtracts
        for w in (self.c_strength, self.c_tail):
            w.setEnabled(sub)
        self.cb_texture.setEnabled(sub)
        self.c_texture.setEnabled(sub and st.texture)
        if not (sub and st.texture):
            self.texture_label.setText("")
        self.c_mid.setEnabled(not sub)
        self.cb_profmask.setEnabled(not sub)
        self.cb_azi.setEnabled(sub or st.profile_mask)
        self.c_sigma.setEnabled(not sub and not st.profile_mask)
        self.cb_sharp.setEnabled(st.ring_fit)
        defined = self.sel.is_defined()
        self.btn_autofit.setEnabled(defined and not self._busy)
        self.btn_apply.setEnabled(defined and not self._busy)
        self.btn_undo.setEnabled(self._applied > 0 and not self._busy)
        self.btn_redo.setEnabled(self._redoable > 0 and not self._busy)
        self.btn_center.setEnabled(defined)
        if sub:
            self.plot_legend.setText(self.tr("white: measured excess · green: what will be subtracted"))
        elif st.profile_mask:
            self.plot_legend.setText(self.tr("white: measured excess · green: profile mask"))
        else:
            self.plot_legend.setText(self.tr("white: measured excess · green: feathered ellipse mask"))

    def _update_selection_controls(self, changed: bool):
        s = self.sel
        self._updating = True
        try:
            self.ed["left"].setValue(int(s.L))
            self.ed["right"].setValue(int(s.R))
            self.ed["top"].setValue(int(s.T))
            self.ed["bottom"].setValue(int(s.B))
            self.ed["angle"].setValue(int(round(s.angle_degrees())))
            self.ed["angle"].setEnabled(not s.circular)
            self.sp_starx.setValue(s.star_off_x)
            self.sp_stary.setValue(s.star_off_y)
            self.cb_circle.setChecked(s.circular)
        finally:
            self._updating = False
        self.sel_label.setText(s.describe() or self.tr("No halo marked."))
        self._overlay_changed()
        self._refresh_enabled()
        if changed:
            self._request_profile(_PROFILE_DRAG_DEBOUNCE_MS if self._drag else _PROFILE_DEBOUNCE_MS)

    def _set(self, name, value, profile=False):
        if self._updating:
            return
        setattr(self.st, name, value)
        if name == "star_radius":
            self._overlay_changed()
        if name == "method" and value == "subtract":
            pass
        self._refresh_enabled()
        self._save_settings()
        if profile:
            self._request_profile()
        else:
            self._refresh_plot()
            self._request_preview()

    def _on_midtones(self, v):
        if self._updating:
            return
        self.st.midtones = [float(v)]
        self._save_settings()
        self._refresh_plot()
        self._request_preview()

    def _on_coord(self, name, v):
        if self._updating:
            return
        s = self.sel
        if name == "left":
            s.set_left(v)
        elif name == "right":
            s.set_right(v)
        elif name == "top":
            s.set_top(v)
        elif name == "bottom":
            s.set_bottom(v)
        elif name == "angle":
            s.set_angle_degrees(v)
        self._update_selection_controls(True)

    def _on_circle(self, on):
        if self._updating:
            return
        self.sel.set_circular(on)
        self._update_selection_controls(True)

    def _on_star_offset(self):
        if self._updating:
            return
        self.sel.set_star_offset(self.sp_starx.value(), self.sp_stary.value())
        self._update_selection_controls(True)

    def _center_star(self):
        self.sel.set_star_offset(0, 0)
        self._update_selection_controls(True)

    def _on_live_toggled(self, on):
        self.live_preview = bool(on)
        self._request_preview()

    def _on_hide_toggled(self, on):
        self.hide_marking = bool(on)
        self._overlay_changed()

    def _on_show_mask(self, on):
        if self._updating:
            return
        self.show_mask = bool(on)
        self._request_preview()

    def _clear_marking(self):
        self.sel.clear()
        self._invalidate()
        self._update_selection_controls(False)
        self._refresh_plot()
        self.profile_box.setText(self.tr("Mark a halo on the preview to measure it."))
        self._request_preview()

    # ── overlay
    def _overlay_changed(self):
        s = self.sel
        show = s.is_defined() and not self.hide_marking
        for it in (self._ell_item, self._center_item, *self._handles.values()):
            it.setVisible(show)
        star_show = show and self.st.star_radius > 0
        self._star_item.setVisible(star_show)
        self._star_handle.setVisible(star_show)
        if not show:
            return
        cx, cy, a, b = s.center_x(), s.center_y(), s.semi_x(), s.semi_y()
        c, sn = math.cos(s.phi), math.sin(s.phi)
        path = QPainterPath()
        for k in range(97):
            t = 2 * math.pi * k / 96
            u, v = a * math.cos(t), b * math.sin(t)
            pt = QPointF(cx + u * c - v * sn, cy + u * sn + v * c)
            if k == 0:
                path.moveTo(pt)
            else:
                path.lineTo(pt)
        self._ell_item.setPath(path)
        arm = 4.0 / max(self.view.zoom(), 1e-6)
        cp = QPainterPath()
        cp.moveTo(cx - arm, cy)
        cp.lineTo(cx + arm, cy)
        cp.moveTo(cx, cy - arm)
        cp.lineTo(cx, cy + arm)
        self._center_item.setPath(cp)
        for name, x, y in s.axis_points():
            self._handles[name].setPos(x, y)
        sx, sy = s.star_x(), s.star_y()
        r = self.st.star_radius
        sp = QPainterPath()
        sp.addEllipse(QPointF(sx, sy), r, r)
        self._star_item.setPath(sp)
        self._star_handle.setPos(sx, sy)

    def _hit(self, p: QPointF):
        s = self.sel
        if not s.is_defined():
            return None
        z = max(self.view.zoom(), 1e-6)
        best, bd = None, None

        def consider(name, x, y, grab_scene):
            nonlocal best, bd
            if abs(p.x() - x) > grab_scene or abs(p.y() - y) > grab_scene:
                return
            d = (p.x() - x) ** 2 + (p.y() - y) ** 2
            if best is None or d < bd:
                best, bd = name, d

        def grab(semi):
            px = max(_HANDLE_PX, min(_GRAB_PX, 0.5 * semi * z))
            return px / z

        if self.st.star_radius > 0 and not self.hide_marking:
            consider("star", s.star_x(), s.star_y(), grab(min(s.semi_x(), s.semi_y())))
        for name, x, y in s.axis_points():
            semi = s.semi_x() if name in ("left", "right") else s.semi_y()
            consider(name, x, y, grab(semi))
        if best is not None:
            return best
        return "move" if s.contains(p.x(), p.y()) else None

    def _cursor_for(self, what):
        if what is None:
            return Qt.CursorShape.CrossCursor if not self.sel.is_defined() else Qt.CursorShape.ArrowCursor
        if what == "move":
            return Qt.CursorShape.SizeAllCursor
        if what == "star":
            return Qt.CursorShape.PointingHandCursor
        cx, cy = self.sel.center_x(), self.sel.center_y()
        for name, x, y in self.sel.axis_points():
            if name == what:
                ang = math.degrees(math.atan2(y - cy, x - cx)) % 180
                if ang < 22.5 or ang >= 157.5:
                    return Qt.CursorShape.SizeHorCursor
                if ang < 67.5:
                    return Qt.CursorShape.SizeFDiagCursor
                if ang < 112.5:
                    return Qt.CursorShape.SizeVerCursor
                return Qt.CursorShape.SizeBDiagCursor
        return Qt.CursorShape.ArrowCursor

    def _mouse_press(self, p: QPointF, mods):
        if self._busy:
            return
        s = self.sel
        what = self._hit(p)
        if what is None and not s.is_defined():
            self._drag = "create"
            self._drag_anchor = (p.x(), p.y())
            s.set_bounds(p.x(), p.x(), p.y(), p.y())
            return
        if what == "move":
            self._drag_grab = (p.x() - s.L, p.y() - s.T)
        self._drag = what

    def _mouse_move(self, p: QPointF, mods, pressed: bool):
        if not pressed or self._drag is None:
            self.view.viewport().setCursor(self._cursor_for(self._hit(p)))
            return
        s = self.sel
        d = self._drag
        if d == "star":
            s.set_star_position(p.x(), p.y())
        elif d == "move":
            s.move_to(p.x() - self._drag_grab[0], p.y() - self._drag_grab[1])
        elif d == "create":
            s.set_bounds_from_anchor(self._drag_anchor[0], self._drag_anchor[1], p.x(), p.y())
        elif d in ("left", "right", "top", "bottom"):
            keep = bool(mods & Qt.KeyboardModifier.ShiftModifier)
            self._drag = s.set_axis_from_point(d, p.x(), p.y(), keep)
        self._update_selection_controls(True)

    def _mouse_release(self):
        if self._drag is not None:
            self._drag = None
            if self.sel.is_defined():
                self._request_profile(_PROFILE_DEBOUNCE_MS)

    # ── measurement
    def _invalidate(self):
        self.profile = None
        self._texture = None
        self._texture_key = None
        self._auto_strength = None
        self._profile_serial += 1
        self.patch.setPixmap(QPixmap())

    def _request_profile(self, delay_ms=_PROFILE_DEBOUNCE_MS):
        self._refresh_plot()
        self._profile_timer.stop()
        if self.sel.is_defined():
            self._profile_pending = True
            self._profile_timer.start(int(delay_ms))
        else:
            self._profile_pending = False
            self.profile = None
            self._refresh_plot()

    def _run(self, kind, serial, fn, *args):
        job = _Job(kind, serial, fn, *args)
        job.signals.done.connect(self._job_done)
        self._jobs.append(job.signals)
        self._pool.start(job)

    def _measure_profile(self):
        if not self.sel.is_defined():
            return
        self._profile_serial += 1
        st = self.st
        self._run("profile", self._profile_serial, hb.measure, self._img3, self.sel.clone(), st.extent,
                  st.ring_fit, st.star_model, st.star_radius, st.sharp_rim)

    def _job_done(self, kind, serial, res, err):
        sig = self.sender()
        if sig in self._jobs:
            self._jobs.remove(sig)
        if kind == "profile":
            if serial != self._profile_serial:
                return
            self._profile_pending = False
            if err is not None:
                self._note(self.tr("Could not measure the radial profile: {0}").format(err))
                res = None
            self.profile = res
            self._texture = None
            self._texture_key = None
            self.profile_box.setText("\n".join(hb.describe_profile(res, self.st)))
            self._refresh_plot()
            self._request_preview()
        elif kind == "preview":
            if serial != self._preview_serial:
                return
            if err is not None:
                self._note(self.tr("Preview failed: {0}").format(err))
                self.patch.setPixmap(QPixmap())
                return
            self._show_patch(res)
        elif kind == "texture":
            if serial != self._texture_serial:
                return
            tex, reason, key = res if res is not None else (None, str(err), None)
            self._texture = tex
            self._texture_key = key
            if tex is None:
                self.texture_label.setText(self.tr("not reduced"))
                if reason:
                    self._note(self.tr("Texture not reduced - {0}.").format(reason))
            else:
                self.texture_label.setText(self.tr("from {0:.1f}x the background").format(tex.ratio[0]))
            self._request_preview()

    def _table(self) -> Optional[hb.HaloTable]:
        return hb.current_table(self.profile, self.st)

    def _refresh_plot(self):
        tb = self._table() if self.profile is not None else None
        semi = self.sel.semi_x() if self.sel.is_defined() else 0.0
        if tb is None and self.st.subtracts:
            semi = 0.0
        self.plot.set_data(self.profile, tb, semi, self.st.sigma,
                           hb.star_radius_for(self.st, tb), hb.star_sigma_for(self.st, tb))
        if self.profile is not None:
            self.profile_box.setText("\n".join(hb.describe_profile(self.profile, self.st)))

    # ── preview
    def _needs_composite(self) -> bool:
        if not self.sel.is_defined():
            return False
        sub = self.st.subtracts
        if sub and self.profile is None:
            return False
        if self.show_mask:
            return True
        if not self.live_preview:
            return False
        return (self.st.strength > 0 or self.st.texturing) if sub else abs(self.st.midtones[0] - 0.5) > 1e-9

    def _request_preview(self):
        self._preview_timer.stop()
        self._preview_timer.start(_PREVIEW_DEBOUNCE_MS)

    def _texture_wanted_key(self):
        s = self.sel
        st = self.st
        return (self._profile_serial, s.L, s.R, s.T, s.B, round(s.phi, 5), round(s.star_off_x, 4),
                round(s.star_off_y, 4), st.star_radius, st.star_model, st.star_protection, st.star_sigma,
                st.azimuthal, st.tail, st.strength, st.texture_amount)

    def _update_preview_now(self):
        self._preview_serial += 1
        if not self._needs_composite() or self._profile_pending:
            self.patch.setPixmap(QPixmap())
            return
        tb = self._table()
        st = hb.HaloSettings.from_dict(self.st.to_dict())
        tex = None
        if st.texturing and self.live_preview and not self.show_mask and tb is not None:
            key = self._texture_wanted_key()
            if key != self._texture_key:
                self._texture_serial += 1
                self.texture_label.setText(self.tr("computing…"))
                self._run("texture", self._texture_serial, _texture_job, self._img3, self.sel.clone(), st, tb, key)
            else:
                tex = self._texture
        self._run("preview", self._preview_serial, _preview_job, self._img3, self.sel.clone(), st, tb, tex,
                  self.show_mask, self._stretch)

    def _show_patch(self, res):
        if res is None:
            self.patch.setPixmap(QPixmap())
            return
        x0, y0, rgb = res
        self.patch.setPixmap(_to_qpixmap(rgb))
        self.patch.setPos(x0, y0)

    # ── auto fit
    def _auto_fit(self):
        if not self.sel.is_defined():
            return
        self.btn_autofit.setEnabled(False)
        try:
            res = hb.auto_fit(self._img3, self.sel.clone(), self.st.method)
        except Exception as e:
            self._note(self.tr("*** Auto fit failed: {0}").format(e))
            self.btn_autofit.setEnabled(True)
            return
        self.btn_autofit.setEnabled(True)
        for n in res["notes"]:
            self._note("* " + n)
        if not res["ok"]:
            return
        s = self.sel
        s.set_bounds(res["L"], res["R"], res["T"], res["B"])
        if res["angle_deg"] is not None and not s.circular:
            s.set_angle_degrees(res["angle_deg"])
        if res["sigma"] is not None:
            self.st.sigma = float(res["sigma"])
        if res["midtone_linked"] is not None:
            self.st.midtones = [float(res["midtone_linked"])]
        if res["strength"] is not None:
            prior = self.st.strength
            if self._auto_strength is not None and self.st.strength == self._auto_strength[0]:
                prior = self._auto_strength[1]
            self._auto_strength = (res["strength"], prior)
            if self.st.azimuthal:
                self._note(self.tr('* The sector model already follows each direction\'s own brightness, so '
                                   'Strength was left as it is. Clearing "Follow rim" puts the fitted value in.'))
            else:
                self.st.strength = float(res["strength"])
        else:
            self._auto_strength = None
        if res["star_x"] is not None and res["star_y"] is not None:
            s.set_star_position(res["star_x"], res["star_y"])
            if res["star_radius"] is not None:
                self.st.star_radius = float(min(hb.MAX_STAR_RADIUS, res["star_radius"]))
        self._note(self.tr("Auto fit: {0}").format(s.describe()))
        self._save_settings()
        self._update_all_controls()
        self._update_selection_controls(True)

    # ── apply / undo / redo / reset
    def _set_busy(self, on: bool):
        self._busy = on
        self.setCursor(Qt.CursorShape.WaitCursor if on else Qt.CursorShape.ArrowCursor)
        self._refresh_enabled()

    def _apply(self):
        if self._profile_pending:
            self._profile_timer.stop()
            self._profile_serial += 1
            st = self.st
            try:
                self.profile = hb.measure(self._img3, self.sel, st.extent, st.ring_fit, st.star_model,
                                          st.star_radius, st.sharp_rim)
            except Exception as e:
                self._note(self.tr("Could not measure the radial profile: {0}").format(e))
                self.profile = None
            self._profile_pending = False
            self._refresh_plot()
        tb = self._table()
        st = self.st
        if st.subtracts and tb is None:
            QMessageBox.warning(self, self.tr("Halo Blaster"), self.tr(
                "Subtracting the model needs a measured halo.\n\nMark a halo and let the radial profile settle - "
                "the model is that measurement."))
            return
        if st.profile_mask and not st.subtracts and tb is None:
            QMessageBox.warning(self, self.tr("Halo Blaster"), self.tr(
                "The profile mask needs a measured profile and a midtones balance other than 0.5.\n\nMark a halo, "
                "let the radial profile settle, and move the midtones slider."))
            return
        for w in hb.warnings_for(st, self.profile, tb):
            self._note("** " + w)
        self._set_busy(True)
        try:
            tex = None
            if st.texturing:
                if self._texture is not None and self._texture_key == self._texture_wanted_key():
                    tex = self._texture
                else:
                    tex, reason = hb.compute_texture(self._img3, self.sel, st, tb)
                    if tex is None:
                        self._note(self.tr("** Texture not reduced - {0}.").format(reason))
            blk = hb.correct_block(self._img3, self.sel, st, tb, texture=tex)
            clamped = blk.clamped
            out = self._img.copy()
            bh, bw = blk.data.shape[:2]
            if out.ndim == 2:
                out[blk.y0:blk.y0 + bh, blk.x0:blk.x0 + bw] = blk.data[:, :, 0]
            else:
                out[blk.y0:blk.y0 + bh, blk.x0:blk.x0 + bw, :] = blk.data
            lines = hb.history_lines(self.sel, st, tb, tex)
            meta = {
                "step_name": "Halo Blaster",
                "command_id": "halo_blaster",
                "preset": {"settings": st.to_dict(), "selection": self.sel.to_dict()},
                "halo_blaster_history": lines,
            }
            self._self_change = True
            try:
                self._doc.set_image(out, metadata=meta, step_name="Halo Blaster")
            finally:
                self._self_change = False
        except Exception as e:
            self._set_busy(False)
            QMessageBox.critical(self, self.tr("Halo Blaster"), self.tr("Failed to apply:\n{0}").format(e))
            return
        if st.subtracts:
            msg = self.tr("Model subtracted at strength {0:.3f}").format(st.strength)
            if tex is not None:
                msg += self.tr(", texture brought from {0:.1f}x the background annulus toward it").format(tex.ratio[0])
        else:
            msg = self.tr("Midtones {0:.4f} applied").format(st.midtones[0])
        self._note(msg + ".")
        if clamped > 0:
            self._note(self.tr("** {0} pixels would have gone below zero and were clamped. The model is stronger "
                               "than the data under it - lower the strength, or check the background.").format(clamped))
        self._applied += 1
        self._redoable = 0
        self._refresh_main()
        self._read_target(region=(blk.x0, blk.y0, bw, bh))
        self.sel.clear()
        self._invalidate()
        self.profile_box.setText(self.tr("Mark a halo on the preview to measure it."))
        self._set_busy(False)
        self._update_selection_controls(False)
        self._refresh_plot()

    def _refresh_main(self):
        mw = self.parent()
        if hasattr(mw, "_refresh_active_view"):
            try:
                mw._refresh_active_view()
            except Exception:
                pass

    def _undo(self):
        if self._applied <= 0:
            return
        self._self_change = True
        try:
            self._doc.undo()
        except Exception as e:
            self._note(self.tr("Undo failed: {0}").format(e))
            return
        finally:
            self._self_change = False
        self._applied -= 1
        self._redoable += 1
        self._after_history()

    def _redo(self):
        if self._redoable <= 0:
            return
        self._self_change = True
        try:
            self._doc.redo()
        except Exception as e:
            self._note(self.tr("Redo failed: {0}").format(e))
            return
        finally:
            self._self_change = False
        self._redoable -= 1
        self._applied += 1
        self._after_history()

    def _after_history(self):
        self._refresh_main()
        self._read_target()
        self._invalidate()
        self._refresh_enabled()
        if self.sel.is_defined():
            self._request_profile()

    def _reset(self):
        st, sel = self._startup
        self.st = hb.HaloSettings.from_dict(st)
        self.sel = hb.HaloSelection.from_dict(sel)
        self._invalidate()
        self._save_settings()
        self._update_all_controls()
        if self.sel.is_defined():
            self._request_profile()
        else:
            self._refresh_plot()
            self.profile_box.setText(self.tr("Mark a halo on the preview to measure it."))

    def _defaults(self):
        self.st = hb.HaloSettings()
        self._auto_strength = None
        self._texture = None
        self._texture_key = None
        self._save_settings()
        self._update_all_controls()
        if self.sel.is_defined():
            self._request_profile()
        else:
            self._refresh_plot()
        self._note(self.tr("Settings back to their factory values."))

    # ── lifecycle
    def keyPressEvent(self, ev):
        # keep Enter from closing/applying by accident while editing a spin box
        if ev.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            return
        super().keyPressEvent(ev)

    def closeEvent(self, ev):
        try:
            QSettings().setValue(_GEOM_KEY, self.saveGeometry())
        except Exception:
            pass
        self._save_settings()
        for t in (getattr(self, "_profile_timer", None), getattr(self, "_preview_timer", None)):
            if t is not None:
                t.stop()
        try:
            self._doc.changed.disconnect(self._on_doc_changed)
        except Exception:
            pass
        self._profile_serial += 1
        self._preview_serial += 1
        self._texture_serial += 1
        self.scene.clear()
        self._img = self._img3 = self._display = None
        super().closeEvent(ev)


# ──────────────────────────────────────────────────────────────────────────────
# Worker functions (run off the GUI thread)
# ──────────────────────────────────────────────────────────────────────────────
def _texture_job(img3, sel, st, tb, key):
    tex, reason = hb.compute_texture(img3, sel, st, tb)
    return tex, reason, key


def _preview_job(img3, sel, st, tb, tex, show_mask, stretch):
    raster = hb.correction_raster(img3.shape, sel, st, tb)
    if raster is None:
        return None
    if show_mask:
        x0, y0 = raster.x0, raster.y0
        h, w = raster.height, raster.width
        crop = img3[y0:y0 + h, x0:x0 + w, :]
        disp = _stretch_block(crop, stretch)
        scale = 1.0
        if st.subtracts and tb is not None and tb.peak > 0:
            scale = 1.0 / tb.peak
        k = 1.0 - np.minimum(1.0, np.maximum(0.0, raster.data) * scale)
        return x0, y0, disp * k[..., None]
    blk = hb.correct_block(img3, sel, st, tb, texture=tex, raster=raster)
    return blk.x0, blk.y0, _stretch_block(blk.data, stretch)


def _stretch_block(a3, stretch):
    a = a3
    if stretch is not None:
        try:
            from setiastro.saspro.widgets.before_after import apply_display_stretch
            a = apply_display_stretch(a3 if a3.shape[2] != 1 else a3[..., 0], stretch)
        except Exception:
            a = a3
    a = np.asarray(a, np.float32)
    if a.ndim == 2:
        a = a[..., None]
    if a.shape[2] == 1:
        a = np.repeat(a, 3, axis=2)
    return np.ascontiguousarray(a[..., :3])


def open_halo_blaster(main_window, doc):
    dlg = HaloBlasterDialog(main_window, doc)
    dlg.show()
    return dlg
