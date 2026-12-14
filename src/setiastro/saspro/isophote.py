#saspro.isophote.py
from __future__ import annotations

# --- Stdlib ---
import time
import inspect
from types import SimpleNamespace
from typing import Optional

# --- Third-party ---
import numpy as np
from astropy.io import fits

# photutils is optional; we degrade gracefully if missing
try:
    from photutils.isophote import Ellipse, EllipseGeometry, build_ellipse_model
except Exception:  # pragma: no cover
    Ellipse = None
    EllipseGeometry = None
    build_ellipse_model = None

# --- Qt (PyQt6) ---
from PyQt6.QtCore import (
    pyqtSignal, QObject, Qt, QSize, QEvent, QThread, QPointF, QRectF
)
from PyQt6.QtGui import (
    QIcon, QPixmap, QImage, QPen, QBrush, QPainterPath, QCursor, QFontMetrics, QAction, QTransform
)
from PyQt6.QtWidgets import (
    QApplication, QWidget, QDialog, QGraphicsView, QGraphicsScene, QGraphicsPixmapItem,
    QGraphicsEllipseItem, QGraphicsPathItem, QFormLayout, QHBoxLayout, QVBoxLayout,
    QLabel, QSlider, QPushButton, QCheckBox, QDoubleSpinBox, QSizePolicy, QSplitter,
    QToolButton, QMenu, QMessageBox, QStyle, QProgressDialog, QGraphicsItem, QFileDialog
)

from setiastro.saspro.imageops.stretch import stretch_mono_image, stretch_color_image
from setiastro.saspro.widgets.themed_buttons import themed_toolbtn
from setiastro.saspro.help_support import make_help_button
from setiastro.saspro.widgets.factory_reset import (
    make_reset_button, snapshot_controls, restore_controls)
from setiastro.saspro.widgets.guide_hint import point_at
from setiastro.saspro.widgets.theme_colors import soft_text

# ===========================
#  UI Helpers / Components
# ===========================
def _safe_int(v, default=0) -> int:
    try:
        if v is None:
            return int(default)
        f = float(v)
        if not np.isfinite(f):
            return int(default)
        return int(round(f))
    except Exception:
        return int(default)

def _estimate_ring_count(sma0, minsma, maxsma, step, ds=1) -> int:
    """How many isophotes a fit tries.  photutils grows geometrically: each
    ring is (1 + step) times the last, outwards from sma0 to maxsma, then
    inwards to max(minsma, 0.5), plus the central pixel when minsma is 0.
    The sizes (not the step, a ratio) are scaled for `ds` as _FitWorker.run
    does.  Rings that fail early end the outward pass sooner, so this is an
    upper estimate."""
    ds = int(max(1, ds))
    a0, lo, hi = float(sma0) / ds, float(minsma) / ds, float(maxsma) / ds
    st = float(step)
    g = 1.0 + max(st, 1e-3)
    n, a = 0, max(a0, 1e-6)
    while n < 100000:                    # outwards: sma0, sma0*g, ...
        n += 1
        a *= g
        if hi <= 0 or a >= hi:
            break
    a, floor = a0 / g, max(lo, 0.5)
    while n < 200000:                    # inwards: sma0/g, sma0/g^2, ...
        n += 1
        a /= g
        if a <= floor:
            break
    return n + (1 if lo == 0.0 else 0)

class _SyncedView(QGraphicsView):
    """Zoom/pan-enabled view that mirrors BOTH transform and scrollbars to a peer.
       Shift+LeftClick emits image coords for 'pick center'."""
    viewChanged = pyqtSignal(QTransform, int, int)
    mousePosClicked = pyqtSignal(float, float)

    def __init__(self):
        super().__init__()
        from setiastro.saspro.widgets.preview_gestures import MiddleButtonPan
        self._middle_pan = MiddleButtonPan(self.viewport())
        self.setRenderHints(self.renderHints())
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self._sync_block = False
        self._img_item: Optional[QGraphicsPixmapItem] = None
        self._img_shape = None
        self.image_tip = ""   # hover tooltip for the image (set by the owner)
        self.horizontalScrollBar().valueChanged.connect(self._emit_view_changed)
        self.verticalScrollBar().valueChanged.connect(self._emit_view_changed)

    def setSceneImage(self, qpix: QPixmap, img_shape):
        old = self.scene()
        scene = QGraphicsScene(self)
        self._img_item = QGraphicsPixmapItem(qpix)
        if self.image_tip:
            self._img_item.setToolTip(self.image_tip)
        scene.addItem(self._img_item)
        self.setScene(scene)
        if old is not None and old.parent() is self:
            # Each scene holds a full-size pixmap; deferred, so the caller can
            # still move overlay items out of it into the new scene first.
            old.deleteLater()
        self._img_shape = img_shape
        self.fitInView(self._img_item, Qt.AspectRatioMode.KeepAspectRatio)
        self._emit_view_changed()

    def wheelEvent(self, e):
        from setiastro.saspro.widgets.preview_gestures import pan_touchpad
        if pan_touchpad(self, e):
            return
        if e.angleDelta().y() == 0:
            return super().wheelEvent(e)
        factor = 1.25 if e.angleDelta().y() > 0 else 0.8
        self.zoom_by(factor)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._emit_view_changed()

    def _emit_view_changed(self, *_):
        if self._sync_block:
            return
        self.viewChanged.emit(
            self.transform(),
            self.horizontalScrollBar().value(),
            self.verticalScrollBar().value()
        )

    def setPeerView(self, tr: QTransform, hval: int, vval: int):
        if self._sync_block:
            return
        self._sync_block = True
        try:
            self.setTransform(tr)
            self.horizontalScrollBar().setValue(hval)
            self.verticalScrollBar().setValue(vval)
        finally:
            self._sync_block = False

    def mousePressEvent(self, ev):
        if (ev.button() == Qt.MouseButton.LeftButton and
            (ev.modifiers() & Qt.KeyboardModifier.ShiftModifier) and
            self._img_item is not None):
            p = self.mapToScene(ev.position().toPoint())
            self.mousePosClicked.emit(p.x(), p.y())
            ev.accept()
            return
        super().mousePressEvent(ev)

    def event(self, event):
        from setiastro.saspro.widgets.preview_gestures import view_native_gesture
        if view_native_gesture(event, self.zoom_by):
            return True
        return super().event(event)

    def zoom_by(self, factor):
        self.scale(factor, factor)
        self._emit_view_changed()




class FloatSlider(QWidget):
    """Labeled horizontal slider that emits/accepts float values, with fixed-width value label."""
    valueChanged = pyqtSignal(float)

    def __init__(self, minimum: float, maximum: float, value: float,
                 decimals: int = 2, unit: str = "", tick: Optional[float] = None,
                 parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._scale = 10 ** decimals
        self._decimals = decimals
        self._unit = unit

        self._slider = QSlider(Qt.Orientation.Horizontal, self)
        self._label = QLabel(self)

        self._slider.setRange(int(round(minimum * self._scale)),
                              int(round(maximum * self._scale)))
        if tick:
            self._slider.setSingleStep(int(max(1, round(tick * self._scale))))

        fm = QFontMetrics(self._label.font())
        max_abs = max(abs(minimum), abs(maximum))
        sample_text = f"-{max_abs:.{self._decimals}f}{self._unit}"
        self._label.setMinimumWidth(fm.horizontalAdvance(sample_text) + 8)
        self._label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self._label.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

        lay = QHBoxLayout(self); lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self._slider, 1); lay.addWidget(self._label, 0)

        self._slider.valueChanged.connect(self._on_slider)
        self.setValue(value)

    def _on_slider(self, iv):
        val = iv / self._scale
        self._label.setText(f"{val:.{self._decimals}f}{self._unit}")
        self.valueChanged.emit(val)

    def value(self) -> float:
        return self._slider.value() / self._scale

    def setValue(self, v: float):
        self._slider.blockSignals(True)
        self._slider.setValue(int(round(v * self._scale)))
        self._slider.blockSignals(False)
        self._label.setText(f"{self.value():.{self._decimals}f}{self._unit}")


class DraggableEllipse(QGraphicsEllipseItem):
    """Seed ellipse: movable only while holding Ctrl."""
    def __init__(self, rect: QRectF, on_center_moved=None):
        super().__init__(rect)
        self.setFlags(
            QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges |
            QGraphicsItem.GraphicsItemFlag.ItemIsSelectable
        )
        self.setAcceptHoverEvents(True)
        self.setZValue(10)
        pen = QPen(Qt.GlobalColor.cyan); pen.setWidthF(1.5)
        self.setPen(pen)
        self.setBrush(QBrush(Qt.BrushStyle.NoBrush))
        self._drag_active = False
        self._drag_offset = QPointF(0, 0)
        self._on_center_moved = on_center_moved

    def center_scene(self) -> QPointF:
        return self.mapToScene(self.rect().center())

    def set_center_scene(self, p: QPointF):
        d = p - self.center_scene()
        self.moveBy(d.x(), d.y())

    def hoverMoveEvent(self, ev):
        if ev.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.setCursor(QCursor(Qt.CursorShape.SizeAllCursor))
        else:
            self.setCursor(QCursor(Qt.CursorShape.ArrowCursor))
        super().hoverMoveEvent(ev)

    def mousePressEvent(self, ev):
        if (ev.button() == Qt.MouseButton.LeftButton and
            (ev.modifiers() & Qt.KeyboardModifier.ControlModifier)):
            self._drag_active = True
            self._drag_offset = self.mapToScene(ev.pos()) - self.center_scene()
            ev.accept()
        else:
            self._drag_active = False
            ev.ignore()

    def mouseMoveEvent(self, ev):
        if self._drag_active:
            new_center = self.mapToScene(ev.pos()) - self._drag_offset
            self.set_center_scene(new_center)
            ev.accept()
        else:
            ev.ignore()

    def mouseReleaseEvent(self, ev):
        if self._drag_active:
            self._drag_active = False
            if self._on_center_moved:
                c = self.center_scene()
                self._on_center_moved(c.x(), c.y())
            ev.accept()
        else:
            ev.ignore()


# ===========================
#  Fitting Worker (threaded)
# ===========================

class _FitWorker(QObject):
    finished = pyqtSignal(object, object, object)  # model, resid, isolist_or_scaled
    error    = pyqtSignal(str)
    progress = pyqtSignal(int, str)

    def __init__(self, img, params, parent=None):
        super().__init__(parent)
        self.img = img
        self.p   = params

    @staticmethod
    def _downsample_mean(img, ds):
        ds = int(max(1, ds))
        H, W = img.shape
        if ds == 1:
            return img, (H, W)
        Hc, Wc = (H // ds) * ds, (W // ds) * ds
        if Hc == 0 or Wc == 0:
            return img, (H, W)
        crop = img[:Hc, :Wc]
        small = crop.reshape(Hc // ds, ds, Wc // ds, ds).mean(axis=(1, 3))
        return small.astype(img.dtype, copy=False), (H, W)

    @staticmethod
    def _upsample_nn(arr, ds, out_shape, pad_mode="edge"):
        ds = int(max(1, ds))
        if ds == 1:
            up = arr
        else:
            up = arr.repeat(ds, axis=0).repeat(ds, axis=1)
        H, W = out_shape
        uh, uw = up.shape
        if uh < H or uw < W:
            up = np.pad(up, ((0, max(0, H - uh)), (0, max(0, W - uw))), mode=pad_mode)
        return up[:H, :W].astype(arr.dtype, copy=False)

    def run(self):
        try:
            if Ellipse is None or EllipseGeometry is None or build_ellipse_model is None:
                raise RuntimeError("photutils.isophote not available")

            self.progress.emit(5, self.tr("Preparing…"))
            ds = int(max(1, self.p.get("downsample", 1)))

            # --- geometry at full-res ---
            pa_rad = np.deg2rad(self.p["pa_deg"])
            try:
                geom_full = EllipseGeometry(
                    x0=self.p["cx"], y0=self.p["cy"],
                    sma=self.p["sma0"], eps=self.p["eps"], pa=pa_rad
                )
            except TypeError:
                geom_full = EllipseGeometry(
                    x0=self.p["cx"], y0=self.p["cy"],
                    sma=self.p["sma0"], eps=self.p["eps"],
                    position_angle=pa_rad
                )

            # --- build (possibly) downsampled image & geometry ---
            img_for_fit = self.img
            geom_for_fit = geom_full
            minsma = float(self.p["minsma"])
            maxsma = float(self.p["maxsma"])
            step   = float(self.p["step"])

            if ds > 1:
                small, full_shape = self._downsample_mean(self.img, ds)
                img_for_fit = small

                # scale geometry/ranges (OLD behavior)
                geom_for_fit = EllipseGeometry(
                    x0=geom_full.x0 / ds,
                    y0=geom_full.y0 / ds,
                    sma=geom_full.sma / ds,
                    eps=geom_full.eps,
                    pa=getattr(geom_full, "pa", getattr(geom_full, "position_angle", pa_rad))
                )
                minsma = minsma / ds
                maxsma = maxsma / ds
                # step stays as is: it is photutils' geometric growth factor
                # (each ring (1 + step) x the last), a ratio, not pixels, so
                # the preview fits the same ring ladder as the full fit.
            else:
                full_shape = (self.img.shape[0], self.img.shape[1])

            self.progress.emit(20, self.tr("Building mask…"))

            # --- wedge mask on the fit grid ---
            h, w = img_for_fit.shape
            if bool(self.p.get("use_wedge", False)):
                yy, xx = np.mgrid[0:h, 0:w]
                cx_fit, cy_fit = float(geom_for_fit.x0), float(geom_for_fit.y0)
                ang  = np.arctan2(yy - cy_fit, xx - cx_fit)
                pa   = np.deg2rad(float(self.p["wedge_pa"]))
                half = np.deg2rad(float(self.p["wedge_width"]) / 2.0)
                d = np.arctan2(np.sin(ang - pa), np.cos(ang - pa))
                wedge_mask = (np.abs(d) <= half)
            else:
                wedge_mask = np.zeros((h, w), dtype=bool)

            img_ma = np.ma.masked_array(img_for_fit, mask=wedge_mask)
            ell = Ellipse(img_ma, geometry=geom_for_fit)

            # --- fit kwargs (version-safe) ---
            fit_kwargs = dict(
                sma0=float(geom_for_fit.sma),
                minsma=float(minsma),
                maxsma=float(maxsma),
                step=float(step),
                sclip=float(self.p["sclip"]),
                nclip=int(self.p["nclip"]),
                fix_center=bool(self.p["fix_center"]),
                fix_pa=bool(self.p["fix_pa"]),
                fix_eps=bool(self.p["fix_eps"]),
            )
            sig = inspect.signature(ell.fit_image).parameters
            mode_key = "integrmode" if "integrmode" in sig else ("integr_mode" if "integr_mode" in sig else None)
            if mode_key:
                fit_kwargs[mode_key] = "bilinear"

            self.progress.emit(40, self.tr("Fitting isophotes…"))
            isolist = ell.fit_image(**fit_kwargs)
            if hasattr(isolist, "__len__") and len(isolist) == 0:
                raise ValueError("isolist must not be empty")

            self.progress.emit(60, self.tr("Building model…"))
            model_fit = build_ellipse_model(
                img_for_fit.shape,
                isolist,
                high_harmonics=bool(self.p["high_harm"])
            )
            resid_fit = img_for_fit - model_fit

            self.progress.emit(95, self.tr("Upsampling / finalizing…"))

            # --- send full-size arrays to the UI ---
            if ds > 1:
                model_full = self._upsample_nn(model_fit, ds, full_shape)
                resid_full = np.asarray(self.img, dtype=np.float32) - np.asarray(model_full, dtype=np.float32)

                # scale isolist params to full-res so your preview boundary is correct
                scaled = []
                for iso in isolist:
                    x0  = float(getattr(iso, "x0",  getattr(iso, "x0_center", geom_for_fit.x0))) * ds
                    y0  = float(getattr(iso, "y0",  getattr(iso, "y0_center", geom_for_fit.y0))) * ds
                    sma = float(getattr(iso, "sma", getattr(iso, "sma0",  geom_for_fit.sma))) * ds
                    eps = float(getattr(iso, "eps", getattr(iso, "ellipticity", geom_for_fit.eps)))
                    pa  = float(getattr(iso, "pa",  getattr(iso, "position_angle", getattr(geom_for_fit, "pa", pa_rad))))
                    scaled.append(SimpleNamespace(x0=x0, y0=y0, sma=sma, eps=eps, pa=pa))

                self.finished.emit(
                    np.asarray(model_full, dtype=np.float32),
                    np.asarray(resid_full, dtype=np.float32),
                    scaled
                )
            else:
                self.finished.emit(
                    np.asarray(model_fit, dtype=np.float32),
                    np.asarray(resid_fit, dtype=np.float32),
                    isolist
                )

        except Exception as e:
            self.error.emit(str(e))


# ===========================
#  Main Dialog
# ===========================

class IsophoteModelerDialog(QDialog):
    pushRequested = pyqtSignal(str, int, object)  # kept for legacy, not used with doc_manager

    def __init__(self, mono_image: np.ndarray, parent: Optional[QWidget] = None,
                 title_hint: Optional[str] = None, image_manager=None, doc_manager=None):
        super().__init__(parent)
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
        self.image_manager = image_manager
        self.doc_manager   = doc_manager

        self._ellipse_item = None
        self._max_item = None
        self._min_item = None
        self._isolist = None
        self._last_fit_params = None
        self._preview_right01 = None

        # Seconds per ring (as _estimate_ring_count counts them), learned per
        # fit; seeded from a 1200 px synthetic galaxy: ~4 s full, ~1 s at 4x.
        self._perf = {1: 4.0, 4: 1.0}
        self._last_run_timer = None

        if Ellipse is None:
            QMessageBox.critical(self, self.tr("Photutils Missing"),
                                 self.tr("GLIMR needs the photutils package, which could "
                                         "not be loaded. It comes with every SASpro "
                                         "install, so reinstalling or updating SASpro "
                                         "restores it."))
            self.close(); return

        self.setWindowTitle(title_hint or self.tr("GLIMR — GaLaxy Isophote Modeler & Residual Revealer"))
        self.setMinimumSize(1100, 700)
        self.setWindowFlags(self.windowFlags()
                            | Qt.WindowType.WindowMaximizeButtonHint
                            | Qt.WindowType.WindowMinimizeButtonHint)
        self.setSizeGripEnabled(True)

        self._img = mono_image.astype(np.float32, copy=False)
        self._model = None
        self._resid = None

        # ---- Views ----
        self.left = _SyncedView()
        self.right = _SyncedView()
        self.left.viewChanged.connect(self.right.setPeerView)
        self.right.viewChanged.connect(self.left.setPeerView)
        self.left.mousePosClicked.connect(self._on_left_click)
        self.left.image_tip = self.tr(
            "Shift+click to set the galaxy center. Ctrl+drag the cyan ellipse to move it. "
            "Drag to pan, mouse wheel to zoom; the right pane follows.")
        self.right.image_tip = self.tr(
            "Shows the input until you run Fit Model, then the residual (image minus model); "
            "mid-gray means the model matches. Drag to pan, mouse wheel to zoom; the left pane follows.")

        self._in01 = self._compute_input01()
        lpix = self._np_to_qpix_linear01(self._in01)
        self.left.setSceneImage(lpix, self._in01.shape)
        self.right.setSceneImage(lpix, self._in01.shape)
        self.right.setPeerView(
            self.left.transform(),
            self.left.horizontalScrollBar().value(),
            self.left.verticalScrollBar().value()
        )

        # overlays
        self._wedge_item = None

        # ---- Controls ----
        ctl = QWidget(); form = QFormLayout(ctl)

        self.fix_center = QCheckBox(self.tr("Fix Center"))
        self.fix_pa = QCheckBox(self.tr("Fix PA"))
        self.fix_eps = QCheckBox(self.tr("Fix Ellipticity"))
        self.high_harm = QCheckBox(self.tr("Add a3/b3/a4/b4 in model"))

        h, w = self._img.shape
        max_rad = min(h, w) / 1.2

        self.sma0      = FloatSlider(1.0, max_rad, 20.0, decimals=1, unit=" px")
        self.minsma    = FloatSlider(0.0, max_rad, 0.0,  decimals=1, unit=" px")
        self.maxsma    = FloatSlider(1.0, max_rad, max_rad, decimals=1, unit=" px")
        self.step      = FloatSlider(0.01, 3.00, 1.00, decimals=2)
        self.sclip     = FloatSlider(1.0, 10.0, 3.0, decimals=2)
        self.nclip     = FloatSlider(0.0, 20.0, 1.0, decimals=0)

        self.eps       = FloatSlider(0.0, 0.95, 0.20, decimals=3)
        self.pa_deg    = FloatSlider(-180.0, 180.0, 90.0, decimals=1, unit="°")

        self.use_wedge   = QCheckBox(self.tr("Exclude wedge (deg)"))
        self.wedge_pa    = FloatSlider(-180.0, 180.0, 0.0, decimals=1, unit="°")
        self.wedge_width = FloatSlider(0.0, 180.0, 30.0, decimals=1, unit="°")

        self._cx, self._cy = w/2.0, h/2.0
        self.center_label = QLabel(self.tr("Center: ({0:.1f}, {1:.1f})").format(self._cx, self._cy))
        pick_center_btn = QPushButton(self.tr("Pick Center (Shift+click)  •  Move (Ctrl+drag ellipse)"))

        self.hq_interp = QCheckBox(self.tr("High-quality interpolation (slower)"))
        self.hq_interp.setChecked(False)
        self.quick_preview = QCheckBox(self.tr("Quick preview (4× downsample)"))
        self.quick_preview.setChecked(True)

        run_btn = QPushButton(self.tr("Fit Model")); run_btn.clicked.connect(self._run_fit)
        self._run_btn = run_btn
        self.preview_blend = QCheckBox(self.tr("Show original outside max ellipse"))
        self.preview_blend.setChecked(True)

        self.normalize_input = QCheckBox(self.tr("Normalize before fitting (Linear Data)"))
        self.normalize_input.setToolTip(self.tr(
            "Stretches the image to a median of 0.25 before fitting and in the preview, which helps "
            "the fit on linear (unstretched) data. Leave off for an image that is already stretched."
        ))
        self.normalize_input.setChecked(False)

        form.addRow(self.normalize_input)
        form.addRow(QLabel(self.tr("<b>Geometry & Start</b>")))
        form.addRow("sma0", self.sma0)
        form.addRow(self.tr("min sma"), self.minsma)
        form.addRow(self.tr("max sma"), self.maxsma)
        form.addRow(self.tr("step"), self.step)
        self.ring_est_label = QLabel(self.tr("≈ 0 rings")); form.addRow(self.ring_est_label)
        form.addRow(self.tr("σ-clip (sclip)"), self.sclip)
        form.addRow(self.tr("σ-clip iters"), self.nclip)
        form.addRow(self._help_row(self.fix_center, self.tr(
            "Keeps every ring centered on your picked center instead of letting the fit move it. "
            "Useful when the galaxy has a clear bright nucleus.")))
        form.addRow(self._help_row(self.fix_pa, self.tr(
            "Keeps every ring at the PA (deg) tilt instead of letting it twist with radius.")))
        form.addRow(self._help_row(self.fix_eps, self.tr(
            "Keeps every ring at the ellipticity ε flattening. Only when you are sure of it.")))
        form.addRow(self._help_row(self.high_harm, self.tr(
            "Adds the boxy and disky shape terms (a3, b3, a4, b4) to the model, so they drop out "
            "of the residual. Leave off to see them in the residual.")))
        form.addRow(pick_center_btn)
        pick_center_btn.setToolTip(self.tr(
            "Shows where to click: Shift+click the galaxy center in the left image."))
        center_hint = QLabel(self.tr(
            "Left image: Shift+click the galaxy center. The cyan ellipse then shows the starting "
            "shape; hold Ctrl and drag it to move it. Drag to pan, mouse wheel to zoom (both panes follow)."))
        center_hint.setWordWrap(True)
        soft_text(center_hint)
        form.addRow(center_hint)

        form.addRow(QLabel(self.tr("<b>Center / Shape</b>")))
        form.addRow(self.center_label)
        form.addRow(self.tr("ellipticity ε"), self.eps)
        form.addRow(self.tr("PA (deg)"), self.pa_deg)

        form.addRow(QLabel(self.tr("<b>Wedge Mask</b>")))
        wr = QWidget(); wr_l = QHBoxLayout(wr); wr_l.setContentsMargins(0,0,0,0)
        lbl_wpa = QLabel("PA0"); lbl_wwid = QLabel(self.tr("±width/2"))
        wr_l.addWidget(self.use_wedge); wr_l.addWidget(lbl_wpa); wr_l.addWidget(self.wedge_pa)
        wr_l.addWidget(lbl_wwid); wr_l.addWidget(self.wedge_width)
        form.addRow(wr)
        form.addRow(self.hq_interp)
        form.addRow(self.preview_blend)
        form.addRow(self.quick_preview)
        run_row = QWidget(self); _rl = QHBoxLayout(run_row); _rl.setContentsMargins(0, 0, 0, 0)
        _rl.addWidget(run_btn, 1)
        reset_btn = make_reset_button(self)
        reset_btn.clicked.connect(self._reset_to_factory)
        _rl.addWidget(reset_btn)
        form.addRow(run_row)

        self.save_resid_shifted = QCheckBox(self.tr("Shift residuals to ≥ 0 on save"))
        self.save_resid_shifted.setChecked(True)
        form.addRow(self.save_resid_shifted)

        # Export rows: push to NEW documents via doc_manager
        model_row, self._model_lowres_hint = self._make_export_row("model")
        resid_row, self._resid_lowres_hint = self._make_export_row("resid")
        form.addRow(model_row); form.addRow(resid_row)

        # tooltips (the form's own row labels get the same text)
        for w_, tip in (
            (self.sma0, self.tr("Size (semi-major axis, in pixels) of the first ellipse fitted; the fit "
                                "grows and shrinks from it. Set it near the galaxy's half-light radius (cyan ellipse).")),
            (self.minsma, self.tr("Smallest ellipse fitted, in pixels (magenta dotted ellipse). Raise it a few "
                                  "pixels when seeing blurs the core.")),
            (self.maxsma, self.tr("Largest ellipse fitted, in pixels (yellow dashed ellipse). Set it just inside "
                                  "the galaxy's visible edge; bigger fits sky noise and takes longer.")),
            (self.step, self.tr("Growth from one ring to the next: each ellipse is (1 + step) times the previous "
                                "one. Smaller = more rings, finer model, slower fit.")),
            (self.sclip, self.tr("Samples more than this many sigma from a ring's mean are ignored, so stars on "
                                 "the ring don't pull the fit. Lower = stricter. Typical 3.")),
            (self.nclip, self.tr("How many rounds of sigma clipping each ring gets; 0 turns clipping off. "
                                 "Raise to 2 or 3 if a bright star still distorts the fit.")),
            (self.eps, self.tr("Starting flattening: 0 = circle, 0.5 = twice as long as wide. "
                               "Match the cyan ellipse to the galaxy's shape.")),
            (self.pa_deg, self.tr("Starting tilt of the ellipse's long axis, in degrees (0 = horizontal). "
                                  "Match the cyan ellipse to the galaxy's tilt.")),
        ):
            w_.setToolTip(tip)
            lab_ = form.labelForField(w_)
            if lab_ is not None:
                lab_.setToolTip(tip)
        self.use_wedge.setToolTip(self.tr(
            "Leaves a pie-slice out of the fit, for a star, jet or companion galaxy on one side. "
            "The shaded area on the left image shows what is left out."))
        tip = self.tr("Direction of the left-out wedge's center line, in degrees around the fit center.")
        self.wedge_pa.setToolTip(tip); lbl_wpa.setToolTip(tip)
        tip = self.tr("Full width of the left-out wedge, in degrees; it spans half this on each side of PA0.")
        self.wedge_width.setToolTip(tip); lbl_wwid.setToolTip(tip)
        self.quick_preview.setToolTip(self.tr(
            "Fits on a 4× smaller copy of the image (about 4× faster, same ring spacing as the full fit), "
            "then scales the model back up. Use while adjusting; turn off for the final fit."))
        self.preview_blend.setToolTip(self.tr(
            "Right pane shows the residual inside the outer fit ellipse and the original image outside "
            "it. Also applies to New Doc: Residual (visible)."))
        self.save_resid_shifted.setToolTip(self.tr(
            "Adds a constant so the lowest residual value is 0 when saving FITS. The amount is "
            "written to the PEDESTAL header keyword."))
        run_btn.setToolTip(self.tr(
            "Fits ellipses to the galaxy and shows the residual (image minus model) in the right pane."))

        split = QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(self.left); split.addWidget(self.right)
        split.setSizes([700, 700])

        body = QHBoxLayout(); body.addWidget(split, 4); body.addWidget(ctl, 0)
        root = QVBoxLayout(self)
        root.addLayout(body, 1)
        # Grip + help: their own row along the bottom (grip at the lower left)
        from setiastro.saspro.shortcuts import ShortcutGrip
        grip_row = QHBoxLayout()
        grip_row.setContentsMargins(0, 0, 0, 0)
        grip_row.addWidget(ShortcutGrip("isophote", self))
        grip_row.addStretch(1)
        grip_row.addWidget(make_help_button("glimr", self))
        root.addLayout(grip_row)

        # connections
        pick_center_btn.clicked.connect(lambda: point_at(
            self.left,
            self.tr("Hold Shift and left-click the galaxy center in this image. "
                    "Then hold Ctrl and drag the cyan ellipse to fine-tune it.")
        ))
        for s in (self.sma0, self.maxsma, self.eps, self.pa_deg, self.minsma):
            s.valueChanged.connect(lambda _=None: self._create_or_update_overlay())
        self.preview_blend.stateChanged.connect(lambda _=None: self._rebuild_right_preview())
        for s in (self.minsma, self.sma0, self.maxsma):
            s.valueChanged.connect(lambda _=None: self._enforce_sma_order())
        for s in (self.wedge_pa, self.wedge_width):
            s.valueChanged.connect(lambda _=None: self._update_wedge_overlay())
        self.use_wedge.stateChanged.connect(self._update_wedge_overlay)

        def _update_ring_estimate():
            mn = float(self.minsma.value()); mx = float(self.maxsma.value())
            st = max(1e-6, float(self.step.value()))
            n  = int(max(0, (mx - mn) / st))
            ds = 4 if self.quick_preview.isChecked() else 1
            spr = self._perf.get(ds)
            if spr is None:
                other = 4 if ds == 1 else 1
                other_spr = self._perf.get(other)
                if other_spr is not None:
                    spr = other_spr * (other / ds)   # per-ring cost ~ perimeter ~ d
            if spr is not None and n > 0:
                eta_sec = spr * n
                s = max(0.0, float(eta_sec))
                if s < 1.0: eta = f"{s:.1f}s"
                else:
                    m, s = divmod(int(round(s)), 60)
                    if m < 1: eta = f"{s:d}s"
                    else:
                        h, m = divmod(m, 60)
                        eta = f"{m:d}m {s:d}s" if h < 1 else f"{h:d}h {m:d}m"
                tag = self.tr("quick") if ds > 1 else self.tr("full")
                self.ring_est_label.setText(self.tr("≈ {0:,} rings • est: {1} ({2})").format(n, eta, tag))
            else:
                self.ring_est_label.setText(self.tr("≈ {0:,} rings").format(n))
            if n > 10000:
                new_step = max(st, (mx - mn) / 10000.0)
                if abs(new_step - st) > 1e-12:
                    self.step.setValue(new_step)
        for s in (self.sma0, self.minsma, self.maxsma, self.step):
            s.valueChanged.connect(lambda _=None: self._update_ring_estimate())
        self._update_ring_estimate()

        self.quick_preview.stateChanged.connect(lambda _=None: self._update_ring_estimate())
        self._update_lowres_hints()
        self.quick_preview.stateChanged.connect(lambda _=None: self._update_lowres_hints())
        self.normalize_input.stateChanged.connect(lambda _=None: self._recompute_input_view())
        self._create_or_update_overlay()   # seed / min / max ellipses (and wedge) from the start

        # Factory = as built; the fit centre is state too.
        self._factory = snapshot_controls(self)
        self._factory_center = (self._cx, self._cy)

    def _reset_to_factory(self):
        if getattr(self, "_busy", None) is not None:
            return                                   # a fit is running
        restore_controls(self._factory)              # FloatSlider.setValue is silent...
        cx, cy = self._factory_center
        if self._ellipse_item is not None:
            self._ellipse_item.set_center_scene(QPointF(cx, cy))
        self._set_center(cx, cy)                     # ...so redraw ellipses + wedge here
        self._update_ring_estimate()

    # ---------- event/utility ----------
    def _compute_input01(self) -> np.ndarray:
        x = self._img.astype(np.float32, copy=False)
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)

        try:
            if self.normalize_input.isChecked():
                x = stretch_mono_image(
                    x, target_median=0.25, normalize=False, apply_curves=False, curves_boost=0.0
                ).astype(np.float32, copy=False)
                x = np.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0).astype(np.float32, copy=False)
                x = np.clip(x, 0.0, 1.0).astype(np.float32, copy=False)
            else:
                x = np.clip(x, 0.0, 1.0).astype(np.float32, copy=False)
        except Exception:
            x = np.clip(x, 0.0, 1.0).astype(np.float32, copy=False)

        return x


    def _recompute_input_view(self):
        self._in01 = self._compute_input01()
        pix = self._np_to_qpix_linear01(self._in01)
        self.left.setSceneImage(pix, self._in01.shape)
        # That is a new scene: carry the overlays over (addItem takes each
        # out of the old scene, which is deleted later).
        for it in (self._ellipse_item, self._min_item, self._max_item, self._wedge_item):
            if it is not None:
                self.left.scene().addItem(it)
        if self._resid is None:
            self.right.setSceneImage(pix, self._in01.shape)
        else:
            self._rebuild_right_preview()

    def _update_lowres_hints(self):
        on = self.quick_preview.isChecked()
        ds = 4 if on else 1
        text = self.tr("low-res (fit at {0}× downsample)").format(ds) if on else ""
        for lbl in (self._model_lowres_hint, self._resid_lowres_hint):
            lbl.setText(text); lbl.setVisible(on)

    def _make_export_row(self, which: str):
        row = QWidget(self); lay = QHBoxLayout(row); lay.setContentsMargins(0,0,0,0)
        save_btn = QPushButton(self.tr("Save Model FITS…") if which == "model"
                               else self.tr("Save Resid FITS…"), row)
        save_btn.setToolTip(self.tr("Saves the model as a 32-bit FITS file with the fit settings in the header.")
                            if which == "model" else
                            self.tr("Saves the residual (image minus model) as a 32-bit FITS file with the fit "
                                    "settings in the header."))
        save_btn.clicked.connect(lambda: self._save_fits(which=which))
        lay.addWidget(save_btn, 0)

        new_btn = QPushButton(self.tr("New Doc: Model (normalized)") if which == "model"
                              else self.tr("New Doc: Resid (normalized)"), row)
        new_btn.setToolTip(self.tr("Opens the model as a new image, rescaled so its lowest value is 0 and highest is 1.")
                           if which == "model" else
                           self.tr("Opens the residual as a new image, rescaled so its lowest value is 0 and "
                                   "highest is 1."))
        new_btn.clicked.connect(lambda: self._push_product(which=which, variant="normalized"))
        lay.addWidget(new_btn, 0)

        if which == "resid":
            vis_btn = QPushButton(self.tr("New Doc: Residual (visible)"), row)
            vis_btn.setToolTip(self.tr("Opens exactly what the right pane shows as a new image."))
            vis_btn.clicked.connect(lambda: self._push_product(which="resid", variant="visible"))
            lay.addWidget(vis_btn, 0)

            stretch_btn = QPushButton(self.tr("New Doc: Residual (stretched)"), row)
            stretch_btn.setToolTip(self.tr(
                "Opens the residual as a new image with zero at mid-gray over the whole frame: "
                "extra light shows lighter, missing light darker."))
            stretch_btn.clicked.connect(lambda: self._push_product(which="resid", variant="stretched"))
            lay.addWidget(stretch_btn, 0)

        hint = QLabel("", row)
        hint.setStyleSheet("color:#b58900; font-style: italic;"); hint.setVisible(False)
        lay.addWidget(hint, 0, Qt.AlignmentFlag.AlignVCenter); lay.addStretch(1)
        return row, hint

    def _update_ring_estimate(self):
        """Update the '≈ N rings' label (and ETA if we have a profile)."""
        ds = 4 if self.quick_preview.isChecked() else 1
        # Geometric growth keeps this under ~1000 even at step 0.01, so the
        # old 10 000-ring cap (which raised the step) can never apply.
        rings = _estimate_ring_count(self.sma0.value(), self.minsma.value(),
                                     self.maxsma.value(), self.step.value(), ds)
        txt = self.tr("≈ {0:,} rings").format(rings)

        # Seconds-per-ring profile (EMA-learned); scale from the other ds if missing
        spr = self._perf.get(ds)
        if spr is None:
            other = 4 if ds == 1 else 1
            if self._perf.get(other) is not None:
                spr = self._perf[other] * (other / ds)   # per-ring cost ~ perimeter ~ d

        if spr is not None and rings > 0:
            eta = self._humanize_secs(spr * rings)
            txt = (self.tr("≈ {0:,} rings  •  est: {1} (quick preview)") if ds > 1
                   else self.tr("≈ {0:,} rings  •  est: {1}")).format(rings, eta)

        self.ring_est_label.setText(txt)

    def _humanize_secs(self, secs: float) -> str:
        secs = max(0.0, float(secs))
        if secs < 1.0:
            return f"{secs:.2f}s"
        m, s = divmod(int(round(secs)), 60)
        if m == 0:
            return f"{s}s"
        h, m = divmod(m, 60)
        if h == 0:
            return f"{m}m {s}s"
        return f"{h}h {m}m"

    def _apply_geometry_to_overlay(self):
        if self._ellipse_item is None:
            return
        self._create_or_update_overlay()

    def _resid_to_disp01(self, resid, mask, pct=99.5):
        r = np.nan_to_num(resid, 0.0, 0.0, 0.0).astype(np.float32)
        abs_in = np.abs(r[mask])
        S = float(np.percentile(abs_in, pct)) if abs_in.size else 1.0
        if not np.isfinite(S) or S <= 0:
            S = float(np.max(np.abs(r)) or 1.0)
        disp = np.empty_like(self._img, dtype=np.float32)
        disp[mask]  = 0.5 + (r[mask] / (2.0 * S))
        disp[~mask] = np.clip(self._img[~mask], 0.0, 1.0)
        return np.clip(disp, 0.0, 1.0)

    def _auto_estimate_from_moments(self):
        img = np.nan_to_num(self._img, nan=0.0).astype(np.float64)
        h, w = img.shape
        yy, xx = np.mgrid[0:h, 0:w]
        q = np.quantile(img, 0.80)
        mask = img >= q
        if not np.any(mask):
            QMessageBox.information(self, self.tr("Auto-estimate"), self.tr("Could not find bright core pixels."))
            return
        I = img[mask]; x = xx[mask]; y = yy[mask]
        I_sum = I.sum()
        cx = float((I * x).sum() / I_sum)
        cy = float((I * y).sum() / I_sum)
        x0 = x - cx; y0 = y - cy
        cov_xx = float((I * x0 * x0).sum() / I_sum)
        cov_yy = float((I * y0 * y0).sum() / I_sum)
        cov_xy = float((I * x0 * y0).sum() / I_sum)
        cov = np.array([[cov_xx, cov_xy],[cov_xy, cov_yy]])
        evals, evecs = np.linalg.eigh(cov)
        order = np.argsort(evals)[::-1]
        evals = evals[order]; evecs = evecs[:, order]
        sigma_a = np.sqrt(max(evals[0], 1e-6))
        sigma_b = np.sqrt(max(evals[1], 1e-6))
        axis_ratio = float(np.clip(sigma_b / sigma_a, 1e-3, 0.999))
        eps = 1.0 - axis_ratio
        vx, vy = evecs[0,0], evecs[1,0]
        pa_deg = float(np.rad2deg(np.arctan2(vy, vx)))
        sma = float(2.5 * sigma_a)
        self._set_center(cx, cy)
        self.eps.setValue(min(0.95, max(0.0, eps)))
        self.pa_deg.setValue(pa_deg)
        self.sma0.setValue(max(5.0, min(sma, min(h, w)/1.2)))


    def _normalize01_for_push(self, arr: np.ndarray):
        a = np.asarray(arr, dtype=np.float32)
        a = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
        vmin = float(a.min()); vmax = float(a.max())
        if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin + 1e-12:
            return np.zeros_like(a, dtype=np.float32), vmin, vmax
        out = (a - vmin) / (vmax - vmin)
        return out.astype(np.float32, copy=False), vmin, vmax

    def _residual_preview_stretch01(self, resid: np.ndarray, pct: float = 99.5):
        r = np.nan_to_num(resid, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        cx, cy, sma, eps, pa_deg = self._fit_boundary()
        _, m = self._elliptical_alpha(r.shape, cx, cy, sma, eps, pa_deg, feather_frac=0.04)
        inside = (m <= 1.0)
        abs_in = np.abs(r[inside]) if inside.any() else np.abs(r)
        S = float(np.percentile(abs_in, pct)) if abs_in.size else 1.0
        if not np.isfinite(S) or S <= 0:
            S = float(np.max(np.abs(r)) or 1.0)
        out01 = np.clip(0.5 + (r / (2.0 * S)), 0.0, 1.0).astype(np.float32, copy=False)
        return out01, S

    def _pix_from_01(self, img01):
        vals = np.nan_to_num(img01, nan=0.0, posinf=1.0, neginf=0.0)
        u8 = (np.clip(vals, 0.0, 1.0) * 255.0).astype(np.uint8)
        h, w = u8.shape
        qimg = QImage(u8.data, w, h, w, QImage.Format.Format_Grayscale8)
        return QPixmap.fromImage(qimg.copy())

    def _np_to_qpix_linear01(self, img: np.ndarray) -> QPixmap:
        img = np.nan_to_num(img, 0.0, 0.0, 0.0)
        u8 = np.clip(img * 255.0, 0, 255).astype(np.uint8)
        h, w = u8.shape
        qimg = QImage(u8.data, w, h, w, QImage.Format.Format_Grayscale8)
        return QPixmap.fromImage(qimg.copy())

    def _enforce_sma_order(self):
        changed = False
        if self.minsma.value() > self.sma0.value():
            self.minsma.setValue(self.sma0.value()); changed = True
        if self.sma0.value() > self.maxsma.value():
            self.sma0.setValue(self.maxsma.value()); changed = True
        if changed:
            self._create_or_update_overlay()

    def _ellipse_mask(self, shape, cx, cy, sma, eps, pa_deg):
        h, w = shape
        a = float(max(1.0, sma))
        b = float(max(1.0, a * (1.0 - eps)))
        pa = np.deg2rad(pa_deg)
        yy, xx = np.mgrid[0:h, 0:w]
        x0 = xx - cx; y0 = yy - cy
        c, s = np.cos(pa), np.sin(pa)
        xr =  x0 * c + y0 * s
        yr = -x0 * s + y0 * c
        return (xr / a) ** 2 + (yr / b) ** 2 <= 1.0

    def _create_or_update_overlay(self):
        if self.left.scene() is None:
            return
        a0 = max(1.0, float(self.sma0.value()))
        b0 = max(1.0, a0 * (1.0 - float(self.eps.value())))
        rect0 = QRectF(self._cx - a0, self._cy - b0, 2*a0, 2*b0)

        if getattr(self, "_ellipse_item", None) is None:
            self._ellipse_item = DraggableEllipse(rect0, on_center_moved=self._set_center)
            self._ellipse_item.setTransformOriginPoint(self._ellipse_item.rect().center())
            self._ellipse_item.setRotation(self.pa_deg.value())
            self.left.scene().addItem(self._ellipse_item)
        else:
            c = self._ellipse_item.center_scene()
            self._ellipse_item.setRect(rect0)
            self._ellipse_item.setTransformOriginPoint(self._ellipse_item.rect().center())
            self._ellipse_item.setRotation(self.pa_deg.value())
            self._ellipse_item.set_center_scene(c)

        aI = max(1.0, float(self.minsma.value()))
        bI = max(1.0, aI * (1.0 - float(self.eps.value())))
        rectI = QRectF(self._cx - aI, self._cy - bI, 2*aI, 2*bI)
        if self._min_item is None:
            self._min_item = QGraphicsEllipseItem(rectI)
            penI = QPen(Qt.GlobalColor.magenta); penI.setWidthF(1.0); penI.setStyle(Qt.PenStyle.DotLine)
            self._min_item.setPen(penI); self._min_item.setBrush(QBrush(Qt.BrushStyle.NoBrush))
            self._min_item.setZValue(8); self.left.scene().addItem(self._min_item)
        else:
            self._min_item.setRect(rectI)
        self._min_item.setTransformOriginPoint(self._min_item.rect().center())
        self._min_item.setRotation(self.pa_deg.value())

        aM = max(1.0, float(self.maxsma.value()))
        bM = max(1.0, aM * (1.0 - float(self.eps.value())))
        rectM = QRectF(self._cx - aM, self._cy - bM, 2*aM, 2*bM)
        if self._max_item is None:
            self._max_item = QGraphicsEllipseItem(rectM)
            penM = QPen(Qt.GlobalColor.yellow); penM.setWidthF(1.0); penM.setStyle(Qt.PenStyle.DashLine)
            self._max_item.setPen(penM); self._max_item.setBrush(QBrush(Qt.BrushStyle.NoBrush))
            self._max_item.setZValue(9); self.left.scene().addItem(self._max_item)
        else:
            self._max_item.setRect(rectM)
        self._max_item.setTransformOriginPoint(self._max_item.rect().center())
        self._max_item.setRotation(self.pa_deg.value())

        self._update_wedge_overlay()

    def eventFilter(self, obj, ev):
        if obj is self.left.scene() and getattr(self, "_ellipse_item", None) is not None:
            if ev.type() == QEvent.Type.GraphicsSceneMouseRelease:
                c = self._ellipse_item.center_scene()
                self._set_center(c.x(), c.y())
        return super().eventFilter(obj, ev)

    def _update_wedge_overlay(self):
        if getattr(self, "_wedge_item", None) and self.left.scene():
            self.left.scene().removeItem(self._wedge_item); self._wedge_item = None
        if not self.use_wedge.isChecked() or self.left.scene() is None:
            return
        cx, cy = self._cx, self._cy
        pa = np.deg2rad(self.wedge_pa.value())
        half = np.deg2rad(self.wedge_width.value()/2.0)
        h, w = self._img.shape
        R = float(np.hypot(w, h))
        path = QPainterPath(QPointF(cx, cy))
        path.arcTo(cx-R, cy-R, 2*R, 2*R, -np.rad2deg(pa-half), self.wedge_width.value())
        path.lineTo(QPointF(cx, cy))
        item = QGraphicsPathItem(path)
        item.setOpacity(0.2)
        item.setBrush(QBrush(Qt.BrushStyle.Dense4Pattern))
        item.setPen(QPen(Qt.PenStyle.NoPen))
        self.left.scene().addItem(item)
        self._wedge_item = item

    def _make_wedge_mask(self, h, w):
        if not self.use_wedge.isChecked():
            return np.zeros((h, w), dtype=bool)
        cx, cy = self._cx, self._cy
        pa = np.deg2rad(self.wedge_pa.value())
        half = np.deg2rad(self.wedge_width.value()/2.0)
        yy, xx = np.mgrid[0:h, 0:w]
        ang = np.arctan2(yy - cy, xx - cx)
        d = np.arctan2(np.sin(ang - pa), np.cos(ang - pa))
        return np.abs(d) <= half

    def _help_row(self, ctrl: QWidget, help_text: str) -> QWidget:
        row = QWidget(self); lay = QHBoxLayout(row); lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(ctrl, 1)
        btn = QToolButton(row); btn.setAutoRaise(True)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_MessageBoxQuestion))
        btn.setFixedSize(QSize(18, 18)); btn.setIconSize(QSize(14, 14))
        btn.setToolTip(help_text); ctrl.setToolTip(help_text); ctrl.setWhatsThis(help_text)
        title = ctrl.text() if hasattr(ctrl, "text") else self.tr("Help")
        btn.clicked.connect(lambda: QMessageBox.information(self, title, help_text))
        lay.addWidget(btn, 0)
        return row

    def _set_center(self, x: float, y: float):
        h, w = self._img.shape
        self._cx = float(np.clip(x, 0, w-1)); self._cy = float(np.clip(y, 0, h-1))
        self.center_label.setText(self.tr("Center: ({0:.1f}, {1:.1f})").format(self._cx, self._cy))
        self._update_wedge_overlay(); self._create_or_update_overlay()

    def _on_left_click(self, x, y):
        self._set_center(x, y)

    # ---------- fit / preview ----------
    def _run_fit(self):
        p = dict(
            cx=self._cx, cy=self._cy,
            sma0=float(self.sma0.value()),
            minsma=float(self.minsma.value()),
            maxsma=float(self.maxsma.value()),
            step=float(self.step.value()),
            sclip=float(self.sclip.value()),
            nclip=int(round(self.nclip.value())),
            eps=float(self.eps.value()),
            pa_deg=float(self.pa_deg.value()),
            fix_center=self.fix_center.isChecked(),
            fix_pa=self.fix_pa.isChecked(),
            fix_eps=self.fix_eps.isChecked(),
            high_harm=self.high_harm.isChecked(),
            use_wedge=self.use_wedge.isChecked(),
            wedge_pa=float(self.wedge_pa.value()),
            wedge_width=float(self.wedge_width.value()),
            hq_interp=self.hq_interp.isChecked(),
            downsample=4 if self.quick_preview.isChecked() else 1,
        )

        ds    = int(max(1, p["downsample"]))
        n_est = _estimate_ring_count(p["sma0"], p["minsma"], p["maxsma"], p["step"], ds)
        self._last_run_timer = (time.perf_counter(), n_est, ds)

        spr = self._perf.get(ds)
        if spr is None:
            other = 4 if ds == 1 else 1
            other_spr = self._perf.get(other)
            if other_spr is not None:
                spr = other_spr * (other / ds)   # per-ring cost ~ perimeter ~ d
        busy_hint = ""
        if spr is not None and n_est > 0:
            eta_sec = spr * n_est
            s = max(0.0, float(eta_sec))
            if s < 1.0: eta = f"{s:.1f}s"
            else:
                m, s = divmod(int(round(s)), 60)
                if m < 1: eta = f"{s:d}s"
                else:
                    h, m = divmod(m, 60)
                    eta = f"{m:d}m {s:d}s" if h < 1 else f"{h:d}h {m:d}m"
            busy_hint = self.tr(" (~{0:,} rings, est {1})").format(n_est, eta)

        self._last_fit_params = dict(p)
        self._busy = QProgressDialog(self.tr("Fitting…{0}").format(busy_hint), None, 0, 100, self)
        self._busy.setWindowModality(Qt.WindowModality.ApplicationModal)
        self._busy.setAutoClose(False); self._busy.setAutoReset(False)
        self._busy.show()

        fit_img = self._in01
        self._thread = QThread(self)
        self._worker = _FitWorker(fit_img, p)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.progress.connect(lambda pct, msg: (self._busy.setValue(pct), self._busy.setLabelText(msg)))
        self._worker.finished.connect(self._on_fit_finished)
        self._worker.error.connect(self._on_fit_error)
        self._worker.finished.connect(self._thread.quit)
        self._worker.finished.connect(self._worker.deleteLater)
        self._worker.error.connect(self._thread.quit)
        self._worker.error.connect(self._worker.deleteLater)
        self._thread.finished.connect(self._thread.deleteLater)

        self._thread.start()

    def _build_preview_cache_from_fit(self):
        cx, cy, sma, eps, pa_deg = self._fit_boundary()
        alpha, m = self._elliptical_alpha(self._resid.shape, cx, cy, sma, eps, pa_deg, feather_frac=0.04)
        r = np.nan_to_num(self._resid, 0.0, 0.0, 0.0).astype(np.float32, copy=False)
        inside = (m <= 1.0)
        abs_in = np.abs(r[inside]) if inside.any() else np.abs(r)
        S = float(np.percentile(abs_in, 99.5)) if abs_in.size else 1.0
        if not np.isfinite(S) or S <= 0:
            S = float(np.max(np.abs(r)) or 1.0)
        self._alpha_fit   = alpha
        self._resid01_fit = np.clip(0.5 + (r/(2.0*S)), 0.0, 1.0)
        self._S_fit       = S

    def _rebuild_right_preview(self):
        if self._resid is None:
            return
        orig01 = getattr(self, "_orig01", np.clip(self._img, 0.0, 1.0).astype(np.float32))
        if self.preview_blend.isChecked():
            disp01 = self._alpha_fit * self._resid01_fit + (1.0 - self._alpha_fit) * orig01
        else:
            disp01 = self._resid01_fit
        self._preview_right01 = disp01.astype(np.float32, copy=True)
        self.right.setSceneImage(self._pix_from_01(disp01), self._resid.shape)

    def _refresh_preview(self):
        if self._resid is None:
            return
        if getattr(self, "_in01", None) is None:
            self._in01 = self._compute_input01()
        cx, cy, sma, eps, pa_deg = self._fit_boundary()
        alpha, m = self._elliptical_alpha(self._resid.shape, cx, cy, sma, eps, pa_deg, feather_frac=0.04)
        r = np.nan_to_num(self._resid, 0.0, 0.0, 0.0).astype(np.float32)
        inside = (m <= 1.0)
        if self.use_wedge.isChecked():
            inside &= ~self._make_wedge_mask(*self._resid.shape)
        abs_in = np.abs(r[inside]) if inside.any() else np.abs(r)
        S = float(np.percentile(abs_in, 99.5)) if abs_in.size else 1.0
        if not np.isfinite(S) or S <= 0:
            S = float(np.max(np.abs(r)) or 1.0)
        self._last_preview_scale_S = S
        resid01 = np.clip(0.5 + (r / (2.0 * S)), 0.0, 1.0)
        orig01  = self._in01
        disp01 = alpha * resid01 + (1.0 - alpha) * orig01 if self.preview_blend.isChecked() else resid01
        self._preview_right01 = disp01.astype(np.float32, copy=True)
        self.right.setSceneImage(self._pix_from_01(disp01), self._resid.shape)

    def _fit_boundary(self):
        def _safe_float(v, default=np.nan) -> float:
            try:
                if v is None:
                    return float(default)
                return float(v)
            except Exception:
                return float(default)

        if getattr(self, "_isolist", None):
            for iso in reversed(self._isolist):
                cx  = _safe_float(getattr(iso, "x0",  getattr(iso, "x0_center", np.nan)))
                cy  = _safe_float(getattr(iso, "y0",  getattr(iso, "y0_center", np.nan)))
                sma = _safe_float(getattr(iso, "sma", getattr(iso, "sma0", np.nan)))
                eps = _safe_float(getattr(iso, "eps", getattr(iso, "ellipticity", np.nan)))
                pa  = _safe_float(getattr(iso, "pa",  getattr(iso, "position_angle", np.nan)))

                if np.isfinite([cx, cy, sma, eps, pa]).all() and sma > 0.0 and 0.0 <= eps < 1.0:
                    # pa is expected to be radians in photutils objects; your scaled list stores radians too
                    return (
                        float(cx),
                        float(cy),
                        float(sma),
                        float(np.clip(eps, 0.0, 0.95)),
                        float(np.rad2deg(pa))
                    )

        return (
            float(self._cx),
            float(self._cy),
            float(self.maxsma.value()),
            float(self.eps.value()),
            float(self.pa_deg.value())
        )

    def _elliptical_alpha(self, shape, cx, cy, sma, eps, pa_deg, feather_frac=0.04):
        if not np.isfinite(pa_deg):
            pa_deg = float(self.pa_deg.value())
        a = float(max(1.0, sma))
        b = float(max(1.0, a * (1.0 - float(eps))))
        th = np.deg2rad(pa_deg)
        h, w = shape
        yy, xx = np.mgrid[0:h, 0:w]
        x = xx - cx; y = yy - cy
        c, s = np.cos(th), np.sin(th)
        xr =  x*c + y*s
        yr = -x*s + y*c
        m = np.sqrt((xr/a)**2 + (yr/b)**2)
        band = max(1e-3, float(feather_frac))
        alpha = np.clip((1.0 - m) / band, 0.0, 1.0)
        return alpha, m

    def _on_fit_finished(self, model, resid, isolist):
        if self._last_run_timer is not None:
            start_t, rings, ds = self._last_run_timer
            self._last_run_timer = None
            if rings > 0:
                elapsed = max(0.0, time.perf_counter() - start_t)
                spr_meas = elapsed / rings
                prev = self._perf.get(ds)
                alpha = 0.35
                self._perf[ds] = spr_meas if prev is None else (alpha * spr_meas + (1 - alpha) * prev)
        self._update_lowres_hints()
        self._model = model; self._resid = resid; self._isolist = isolist
        if hasattr(self, "_busy") and self._busy is not None:
            self._busy.close(); self._busy = None
        self._build_preview_cache_from_fit(); self._rebuild_right_preview()

    def _on_fit_error(self, msg):
        if hasattr(self, "_busy") and self._busy is not None:
            self._busy.close(); self._busy = None
        self._last_run_timer = None
        QMessageBox.critical(self, self.tr("Isophote Fit Error"), msg)

    # ---------- export (push to doc_manager) ----------
    def _push_product(self, which: str, variant: str):
        if self.doc_manager is None:
            QMessageBox.information(self, "GLIMR", self.tr("No document manager available."))
            return
        arr = self._resid if which == "resid" else self._model
        if arr is None:
            point_at(self._run_btn, self.tr("Click Fit Model first; it makes the residual.")
                     if which == "resid" else self.tr("Click Fit Model first; it makes the model."))
            return

        step_name = f"Isophote {which.capitalize()}"
        ds = int(max(1, (self._last_fit_params or {}).get("downsample", 1)))
        if ds > 1: step_name += " (quick preview)"

        meta_common = {
            "from": "GLIMR",
            "product": which,
            "downsample": ds,
            "isophote_params": (
                {k: self._last_fit_params.get(k) for k in (
                    "cx","cy","sma0","minsma","maxsma","step","sclip","nclip",
                    "eps","pa_deg","fix_center","fix_pa","fix_eps",
                    "high_harm","use_wedge","wedge_pa","wedge_width","hq_interp","downsample"
                )} if self._last_fit_params else None
            )
        }

        title = ""
        if which == "resid" and variant == "visible":
            if self._preview_right01 is None:
                self._refresh_preview()
            data01 = np.clip(np.nan_to_num(self._preview_right01, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0).astype(np.float32)
            meta = {**meta_common, "push_variant": "visible_preview",
                    "preview_blend": bool(self.preview_blend.isChecked()),
                    "feather_frac": 0.04,
                    "note": "Exact right-pane display"}
            title = "GLIMR Residual (visible)"
        elif which == "resid" and variant == "stretched":
            data01, S = self._residual_preview_stretch01(arr, pct=99.5)
            meta = {**meta_common, "push_variant": "preview_stretch",
                    "stretch_pct": 99.5, "stretch_scale_S": float(S),
                    "zero_maps_to_gray_0p5": True}
            title = "GLIMR Residual (stretched)"
        else:
            # normalized (min→0, max→1), optionally shift residuals to ≥0 first
            data = np.asarray(arr, dtype=np.float32)
            if which == "resid" and self.save_resid_shifted.isChecked():
                mn = float(np.nanmin(data))
                if np.isfinite(mn) and mn < 0.0:
                    data = data - mn
            data01, vmin, vmax = self._normalize01_for_push(data)
            meta = {**meta_common, "push_variant": "normalized_01",
                    "source_range_min": float(vmin), "source_range_max": float(vmax)}
            title = f"GLIMR {which.capitalize()}"
            if ds > 1: title += " (quick)"

        ok = self._push_array_to_doc_manager(data01, title, meta)
        if not ok:
            QMessageBox.warning(self, "GLIMR", self.tr("Could not create a new document in doc manager."))

    def _push_array_to_doc_manager(self, arr01: np.ndarray, title: str, meta: dict) -> bool:
        """Create a brand-new document in your DocManager."""
        dm = self.doc_manager
        if dm is None:
            return False

        # ensure float32 [0..1]
        img = np.asarray(arr01, dtype=np.float32)

        # 1) Preferred: open_array(img, metadata=None, title=None)
        fn = getattr(dm, "open_array", None)
        if callable(fn):
            try:
                fn(img, metadata=dict(meta or {}), title=title)
                return True
            except Exception:
                pass

        # 2) Also supported in your manager: create_document(image, metadata=None, name=None)
        fn = getattr(dm, "create_document", None)
        if callable(fn):
            try:
                fn(image=img, metadata=dict(meta or {}), name=title)
                return True
            except Exception:
                pass

        # 3) Alias present: open_numpy == open_array (same signature)
        fn = getattr(dm, "open_numpy", None)
        if callable(fn):
            try:
                fn(img, metadata=dict(meta or {}), title=title)
                return True
            except Exception:
                pass

        # If none of the above worked, report failure
        return False


    # ---------- save ----------
    def _save_fits(self, which="resid"):
        arr = self._resid if which == "resid" else self._model
        if arr is None:
            point_at(self._run_btn, self.tr("Click Fit Model first; it makes the residual.")
                     if which == "resid" else self.tr("Click Fit Model first; it makes the model."))
            return
        fn, _ = QFileDialog.getSaveFileName(self, self.tr("Save resid FITS") if which == "resid"
                                            else self.tr("Save model FITS"),
                                            f"{which}.fits", "FITS files (*.fits *.fit)")
        if not fn:
            return
        try:
            data = np.asarray(arr, dtype=np.float32)
            orig_min = float(np.nanmin(data)); orig_max = float(np.nanmax(data))
            pedestal = 0.0
            if which == "resid" and self.save_resid_shifted.isChecked():
                if np.isfinite(orig_min) and orig_min < 0.0:
                    pedestal = -orig_min; data = data + pedestal
            hdr = fits.Header()
            hdr["CREATOR"]  = ("GLIMR", "SASpro Isophote Modeler")
            hdr["PRODUCT"]  = (which, "model or resid")
            hdr["ORIGMIN"]  = (orig_min, "Min before any pedestal")
            hdr["ORIGMAX"]  = (orig_max, "Max before any pedestal")
            hdr["PEDESTAL"] = (float(pedestal), "Added so min(data)>=0 at save time")
            ds = 1
            if getattr(self, "_last_fit_params", None):
                ds = int(max(1, self._last_fit_params.get("downsample", 1)))
            hdr["DSFACTOR"] = (ds, "Downsample factor used for fit (then upsampled)")
            p = self._last_fit_params or {}
            hdr["ISO_EPS"]   = (float(p.get("eps", np.nan)),       "Seed ellipticity")
            hdr["ISO_PA"]    = (float(p.get("pa_deg", np.nan)),    "Seed PA (deg)")
            hdr["ISO_SMA0"]  = (float(p.get("sma0", np.nan)),      "Initial SMA (px)")
            hdr["ISO_MIN"]   = (float(p.get("minsma", np.nan)),    "Min SMA (px)")
            hdr["ISO_MAX"]   = (float(p.get("maxsma", np.nan)),    "Max SMA (px)")
            hdr["ISO_STEP"]  = (float(p.get("step", np.nan)),      "SMA growth per ring: x(1+step)")
            hdr["ISO_SCLIP"] = (float(p.get("sclip", np.nan)),     "Sigma clip")
            hdr["ISO_NCLIP"] = (_safe_int(p.get("nclip", 0), default=0), "Sigma clip iters")
            hdr["ISO_FXC"]   = (bool(p.get("fix_center", False)),  "Fix center")
            hdr["ISO_FPA"]   = (bool(p.get("fix_pa", False)),      "Fix PA")
            hdr["ISO_FEPS"]  = (bool(p.get("fix_eps", False)),     "Fix ellipticity")
            hdr["ISO_HARM"]  = (bool(p.get("high_harm", False)),   "Use a3/b3/a4/b4")
            hdr["ISO_WEDGE"] = (bool(p.get("use_wedge", False)),   "Exclude wedge")
            if p.get("use_wedge", False):
                hdr["ISO_WPA"]  = (float(p.get("wedge_pa", np.nan)),   "Wedge PA (deg)")
                hdr["ISO_WWID"] = (float(p.get("wedge_width", np.nan)),"Wedge width (deg)")
            fits.PrimaryHDU(data.astype(np.float32), header=hdr).writeto(fn, overwrite=True)
        except Exception as e:
            QMessageBox.critical(self, self.tr("Save Error"), str(e))