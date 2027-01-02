#saspro/continuum_subtract.py
from __future__ import annotations
from setiastro.saspro.widgets.preview_zoom import PreviewZoomBar
from setiastro.saspro.main_helpers import non_blocking_sleep
import os
from concurrent.futures import ThreadPoolExecutor
import numpy as np

# Optional deps used by the processing threads
try:
    import cv2
except Exception:
    cv2 = None

try:
    import pywt
except Exception:
    pywt = None

from PyQt6.QtCore import (
    Qt, QSize, QPoint, QEvent, QThread, pyqtSignal, QTimer,
    QCoreApplication, QSettings
)
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QGroupBox, QScrollArea, QDialog, QInputDialog, QFileDialog,
    QMessageBox, QCheckBox, QApplication, QMainWindow, QCheckBox, QComboBox, QSlider, QSizePolicy, QGraphicsScene,QGraphicsPixmapItem,
    QTabWidget, QSplitter, QGridLayout, QGraphicsView
)
from PyQt6.QtGui import (
    QPixmap, QImage, QCursor, QWheelEvent, QTransform, QFont, QFontMetrics
)

# register QImage for cross-thread signals
#qRegisterMetaType(QImage)

from .doc_manager import ImageDocument  # add this import
from setiastro.saspro.legacy.image_manager import load_image as legacy_load_image, save_image as legacy_save_image  # CHANGED
from setiastro.saspro.imageops.stretch import (
    stretch_mono_image, stretch_color_image, numba_mono_from_img)
from setiastro.saspro.imageops.starbasedwhitebalance import (
    apply_star_based_white_balance,
    # Same MAD-sigma-clipped iteration the WB slope solve uses. Private by
    # name, shared on purpose -- the diagnostic must draw the line the same
    # way the fit would, or it misreports the fit it is diagnosing.
    _robust_slope_fit as wb_robust_slope_fit,
)
from setiastro.saspro.legacy.numba_utils import apply_curves_numba
from setiastro.saspro.imageops import continuum_calibration as _ccal
from setiastro.saspro.help_support import make_help_button
from setiastro.saspro.widgets.graphics_views import ZoomableGraphicsView
from setiastro.saspro.widgets.factory_reset import (
    make_reset_button, snapshot_controls, restore_controls)
from setiastro.saspro.view_drop import install_view_drop
# At the top of continuum_subtract.py, with the other imports:
try:
    from setiastro.saspro.cosmicclarity_headless import run_cosmicclarity_on_array as _cc_denoise
except Exception:
    _cc_denoise = None


def _tr(text: str) -> str:
    return QCoreApplication.translate("ContinuumSubtract", text)

# Star detection for the WB fit is automatic: sep.extract runs at each sigma
# in turn, strictest first, and the first rung that finds at least
# AUTO_STARS_DEFAULT stars wins. One fixed sigma cannot serve both a dense
# Milky Way field and a sparse high-latitude one -- the same number either
# returns tens of thousands of detections or a handful.
AUTO_SIGMA_LADDER = (200.0, 100.0, 50.0, 20.0, 10.0, 5.0, 3.0)
AUTO_STARS_DEFAULT = 500

# Where the Q Preview dialog opens. After a correct star-based white
# balance Q = 1 is the pure value -- stars cancel exactly and line emission
# survives untouched -- so that is where to start from and tune away from,
# rather than from a hedge.
DEFAULT_Q = 1.00

# Every user-facing option in this tool is written here on change and read
# back on open, so the dialog comes up the way it was left.
_SKEY = "continuum_subtract/"

# How the continuum scale is found.
#   photometric: aperture photometry of every star in both frames (PSF
#     matched, aligned to a fraction of a pixel), refereed by Gaia XP spectra
#     when the frame is plate-solved -- see imageops/continuum_calibration.
#   classic: the star-based white balance this tool used before. On the
#     NGC 4151 Ha/R test pair it landed 14% above the stars' real ratio, so
#     Q = 1 dug every star.
CALIB_PHOTOMETRIC = "photometric"
CALIB_CLASSIC = "classic"
# What the diffuse continuum is matched to at Q = 1.
CONT_STARS = "stars"
CONT_GALAXY = "galaxy"
# Narrowband filter FWHM (nm) per line until the user sets their own. Only
# the line-in-broadband correction and the surface-brightness scale use it;
# the continuum scale itself does not depend on it.
NB_FWHM_DEFAULT = 7.0
# The rig's filter curves live under SFCC's keys (SFCC/RFilter ...), so both
# tools stay in step. No sensor curve is used.


def apply_curves_adjustment(image, target_median, curves_boost):
    """
    Original signature unchanged, but now uses a Numba helper
    to do the pixel-by-pixel interpolation.

    'image' can be 2D (H,W) or 3D (H,W,3).
    """
    # Build the curve array as before
    curve = [
        [0.0, 0.0],
        [0.5 * target_median, 0.5 * target_median],
        [target_median, target_median],
        [
            (1/4 * (1 - target_median) + target_median),
            np.power((1/4 * (1 - target_median) + target_median), (1 - curves_boost))
        ],
        [
            (3/4 * (1 - target_median) + target_median),
            np.power(np.power((3/4 * (1 - target_median) + target_median), (1 - curves_boost)), (1 - curves_boost))
        ],
        [1.0, 1.0]
    ]
    # Convert to arrays
    xvals = np.array([p[0] for p in curve], dtype=np.float32)
    yvals = np.array([p[1] for p in curve], dtype=np.float32)

    # Ensure 'image' is float32
    image_32 = image.astype(np.float32, copy=False)

    # Now apply the piecewise linear function in Numba
    adjusted_image = apply_curves_numba(image_32, xvals, yvals)
    return adjusted_image

# ── Q Preview rendering (pure functions: the full-res layer runs them on a
#    worker thread) ───────────────────────────────────────────────────────────
def _q_subtract01(rgb, q, gmed):
    """clip(r - q*(g - gmed), 0, 1), in place: same operations in the same
    order as the expression, so bit-identical, without its temporaries."""
    t = rgb[..., 1] - gmed
    t *= q
    np.subtract(rgb[..., 0], t, out=t)
    np.clip(t, 0.0, 1.0, out=t)
    return t.astype(np.float32, copy=False)


def _q_stretch01(img, params):
    """stretch_mono_image(no_black_clip=True, target 0.25) with its black
    point and median given, not measured: the full-res layer uses the whole
    preview's, since a crop stretched on its own statistics would not match
    the preview around it."""
    bp, med = params
    denom = max(1.0 - bp, 1e-12)
    out = numba_mono_from_img(np.ascontiguousarray(img, dtype=np.float32),
                              bp, denom, (med - bp) / denom, 0.25)
    return np.clip(out, 0.0, 1.0).astype(np.float32, copy=False)


def _q_u8(img01):
    t = img01 * 255.0
    t += 0.5
    return t.astype(np.uint8)


def _render_q_detail(full, rect, out_size, q, gmed, stretch_params):
    """One area of the full-res frame at screen resolution, as uint8."""
    x0, y0, x1, y1 = rect
    crop = full[y0:y1, x0:x1]
    if tuple(out_size) != (x1 - x0, y1 - y0):
        crop = cv2.resize(crop, tuple(out_size), interpolation=cv2.INTER_AREA)
    res = _q_subtract01(crop, q, gmed)
    if stretch_params is not None:
        res = _q_stretch01(res, stretch_params)
    return np.ascontiguousarray(_q_u8(res))


class _QPreviewView(ZoomableGraphicsView):
    """ZoomableGraphicsView that says when the visible area has changed (pan,
    zoom, resize), so the Q preview can redraw it at full resolution."""

    viewChanged = pyqtSignal()

    def scrollContentsBy(self, dx, dy):
        super().scrollContentsBy(dx, dy)
        self.viewChanged.emit()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.viewChanged.emit()

    def _apply_zoom(self, up, anchor=None):
        super()._apply_zoom(up, anchor)
        self.viewChanged.emit()

    def set_zoom(self, level):
        super().set_zoom(level)
        self.viewChanged.emit()

    def fit_to_item(self, item):
        super().fit_to_item(item)
        self.viewChanged.emit()

    def reset_zoom(self):
        super().reset_zoom()
        self.viewChanged.emit()


class QPreviewDialog(QDialog):
    """
    Non-blocking dialog shown after calibration, before final subtraction.
    Lets the user tweak Q per filter with a slider + live autostretch preview.

    Two layers: the downsampled preview (instant while the slider moves) and,
    once the view magnifies it, the visible area redrawn from the
    full-resolution frame at screen resolution. The cost depends on the
    viewport, not the frame: 16-68 ms on a 96 MP frame.
    """

    # How far past 1:1 (one frame pixel per screen pixel) the view may zoom.
    MAX_PIXEL_ZOOM = 8.0
    # Opens beside WB Diagnostics the first time; after that, where it was left.
    GEOMETRY_KEY = _SKEY + "q_preview_geometry"

    # emitted when user accepts: dict of {filter_name: q_value}
    accepted_q = pyqtSignal(dict)
    # full-res layer finished on the worker: (generation, uint8 image, placement)
    _detail_ready = pyqtSignal(int, object, object)

    def __init__(self, calibration_entries: list[dict], parent=None):
        """
        calibration_entries: list of dicts, one per filter, each containing:
            {
                "name":        str,           # "Ha", "OIII", etc.
                "balanced":    np.ndarray,    # full-res float32 HxWx3 balanced RGB
                "green_med":   float,
                "recipe":      dict,          # full recipe for final pass
                "preview":     np.ndarray,    # downsampled balanced RGB for UI
            }
        """
        super().__init__(parent)
        self.setWindowTitle(self.tr("Interactive Q Preview"))
        self.setWindowFlags(
            self.windowFlags() |
            Qt.WindowType.Window |
            Qt.WindowType.WindowMinimizeButtonHint |
            Qt.WindowType.WindowMaximizeButtonHint
        )
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, False)
        self.geometry_restored = self._restore_geometry()
        if not self.geometry_restored:
            self.resize(900, 700)

        self._entries     = {e["name"]: e for e in calibration_entries}
        self._q_values    = {e["name"]: DEFAULT_Q for e in calibration_entries}
        self._current     = calibration_entries[0]["name"] if calibration_entries else ""
        self._autostretch = True
        # (black point, median) of the current preview, so the full-res
        # layer is stretched exactly like the preview under it.
        self._stretch_params = None

        # debounce timer
        self._debounce = QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(150)
        self._debounce.timeout.connect(self._update_preview)

        self._detail_timer = QTimer(self)
        self._detail_timer.setSingleShot(True)
        self._detail_timer.setInterval(120)
        self._detail_timer.timeout.connect(self._update_detail)

        self._detail_pool = ThreadPoolExecutor(max_workers=1,
                                               thread_name_prefix="q-preview")
        self._detail_gen = 0
        self._detail_busy = False
        self._detail_pending = False
        self._detail_ready.connect(self._on_detail_ready)

        self._build_ui()
        self._update_preview()

    # ── geometry ──────────────────────────────────────────────────────────────
    def _restore_geometry(self) -> bool:
        try:
            geom = QSettings().value(self.GEOMETRY_KEY, None)
            return bool(geom is not None and self.restoreGeometry(geom))
        except Exception:
            return False

    def _save_geometry(self):
        try:
            QSettings().setValue(self.GEOMETRY_KEY, self.saveGeometry())
        except Exception:
            pass

    def closeEvent(self, event):
        self._save_geometry()
        super().closeEvent(event)

    def done(self, result):
        self._save_geometry()
        self._debounce.stop()
        self._detail_timer.stop()
        self._detail_gen += 1                   # a render still running is dropped
        self._detail_pool.shutdown(wait=False, cancel_futures=True)
        super().done(result)
        # Never shown again once finished, but the tab keeps the object
        # until the next run: drop the full-resolution frames it points at.
        self._entries = {}
        self._stretch_params = None

    # ── UI construction ───────────────────────────────────────────────────────
    def _build_ui(self):
        outer = QVBoxLayout(self)
        outer.setSpacing(8)
        outer.setContentsMargins(10, 10, 10, 10)

        # ── filter selector header (prominent, centered) ──────────────────────
        filter_header = QHBoxLayout()
        filter_header.addStretch(1)

        filter_title = QLabel(self.tr("Filter:"))
        filter_title.setStyleSheet("font-size:13px; font-weight:600;")
        filter_header.addWidget(filter_title)

        self._filter_combo = QComboBox()
        self._filter_combo.setStyleSheet("font-size:13px; font-weight:600; padding: 3px 10px;")
        self._filter_combo.setMinimumWidth(140)
        for name in self._entries:
            self._filter_combo.addItem(name)
        self._filter_combo.currentTextChanged.connect(self._on_filter_changed)
        self._filter_combo.setToolTip(self.tr("The filter you are tuning. Each filter keeps its own Q."))
        filter_title.setToolTip(self._filter_combo.toolTip())
        filter_header.addWidget(self._filter_combo)

        filter_header.addStretch(1)
        outer.addLayout(filter_header)

        # thin separator under the filter header
        sep = QWidget()
        sep.setFixedHeight(1)
        sep.setStyleSheet("background: palette(mid);")
        outer.addWidget(sep)

        # ── Q slider + autostretch toolbar row ────────────────────────────────
        toolbar = QHBoxLayout()

        q_title = QLabel("Q:")
        toolbar.addWidget(q_title)

        self._q_slider = QSlider(Qt.Orientation.Horizontal)
        self._q_slider.setMinimum(10)
        self._q_slider.setMaximum(200)
        self._q_slider.setValue(int(round(DEFAULT_Q * 100)))
        self._q_slider.setTickInterval(10)
        self._q_slider.setFixedWidth(260)
        self._q_slider.valueChanged.connect(self._on_slider_changed)
        _qtip = self.tr(
            "How much of the Continuum image is subtracted from the NB image; Q = 1 is the calibrated "
            "continuum. Stars should vanish: dark pinholes mean Q is too high, bright stars too low.")
        self._q_slider.setToolTip(_qtip)
        q_title.setToolTip(_qtip)
        toolbar.addWidget(self._q_slider)

        self._q_label = QLabel(f"{DEFAULT_Q:.2f}")
        self._q_label.setFixedWidth(36)
        self._q_label.setToolTip(_qtip)
        toolbar.addWidget(self._q_label)

        toolbar.addSpacing(20)
        self._stretch_check = QCheckBox(self.tr("Autostretch"))
        self._stretch_check.setChecked(True)
        self._stretch_check.setToolTip(self.tr("Stretch the preview so faint residuals show. Display only: "
                                               "the result is not changed."))
        self._stretch_check.toggled.connect(self._on_stretch_toggled)
        toolbar.addWidget(self._stretch_check)

        toolbar.addStretch(1)
        outer.addLayout(toolbar)

        # ── graphics view ─────────────────────────────────────────────────────
        self._scene = QGraphicsScene(self)
        self._view  = _QPreviewView(self._scene)
        self._view.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._view.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._pix_item = QGraphicsPixmapItem()
        # on the item: a QGraphicsView's own tooltip never shows
        self._pix_item.setToolTip(self.tr("Mouse wheel: zoom. Drag: pan."))
        self._scene.addItem(self._pix_item)
        # Full-resolution redraw of the visible area, laid over the preview.
        self._detail_item = QGraphicsPixmapItem()
        self._detail_item.setZValue(1)
        self._detail_item.hide()
        self._scene.addItem(self._detail_item)
        self._view.viewChanged.connect(self._schedule_detail)
        outer.addWidget(self._view, stretch=1)

        # ── status + buttons ──────────────────────────────────────────────────
        self._status = QLabel(self.tr("Adjust Q and click Accept to run final subtraction."))
        self._status.setStyleSheet("font-size:11px; color: palette(placeholderText);")
        outer.addWidget(self._status)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        self._btn_accept = QPushButton(self.tr("Accept — Run Final"))
        self._btn_accept.setDefault(True)
        self._btn_accept.setToolTip(self.tr("Run the subtraction at full resolution for every filter, each "
                                            "with its own Q, and open the results as new images."))
        self._btn_accept.clicked.connect(self._on_accept)
        btn_row.addWidget(self._btn_accept)

        btn_reset = make_reset_button(self)
        btn_reset.setToolTip(self.tr("Set Q back to {0:.2f} for every filter").format(DEFAULT_Q))
        btn_reset.clicked.connect(self._reset_q)
        btn_row.addWidget(btn_reset)

        btn_cancel = QPushButton(self.tr("Cancel"))
        btn_cancel.clicked.connect(self.reject)
        btn_row.addWidget(btn_cancel)
        outer.addLayout(btn_row)

        self.zoom_bar = PreviewZoomBar.under(
            self,
            self._view.viewport(),
            actual=self._zoom_one_to_one,
            zoom_out=self._view.zoom_out,
            zoom_in=self._view.zoom_in,
            fit=self._fit_view,
            scale=lambda: (abs(self._view.transform().m11())
                           / self._frame_ratio()),
        )

    # ── slots ─────────────────────────────────────────────────────────────────

    def _on_filter_changed(self, name: str):
        self._current = name
        self._detail_item.hide()        # the last filter's layer, not this one's
        q = self._q_values.get(name, DEFAULT_Q)
        self._q_slider.blockSignals(True)
        self._q_slider.setValue(int(round(q * 100)))
        self._q_slider.blockSignals(False)
        self._q_label.setText(f"{q:.2f}")
        self._debounce.start()

    def _on_slider_changed(self, value: int):
        q = value / 100.0
        self._q_label.setText(f"{q:.2f}")
        self._q_values[self._current] = q
        self._debounce.start()   # debounced — won't fire until slider rests 150ms

    def _on_stretch_toggled(self, checked: bool):
        self._autostretch = checked
        self._detail_item.hide()        # stretched the other way
        self._debounce.start()

    def _reset_q(self):
        """Reset: every filter's Q back to the default (Autostretch is view-only)."""
        self._q_values = {name: DEFAULT_Q for name in self._q_values}
        self._on_filter_changed(self._current)     # slider, label, preview

    def _on_accept(self):
        self.accepted_q.emit(dict(self._q_values))
        self.accept()

    # ── view ──────────────────────────────────────────────────────────────────
    def showEvent(self, event):
        super().showEvent(event)
        # Fit once the window has its real size: fitting in __init__ fitted
        # to the view's pre-layout default size. Deferred so the tab's
        # first-time tiling has already placed the window.
        if not getattr(self, "_initial_fit_done", False):
            self._initial_fit_done = True
            QTimer.singleShot(0, self._initial_fit)

    def _initial_fit(self):
        try:
            if self.layout() is not None:
                self.layout().activate()
            self._fit_view()
        except RuntimeError:
            pass                                # closed before the timer fired

    def _frame_ratio(self) -> float:
        """Frame pixels per preview pixel (1.0 when not downsampled)."""
        entry = self._entries.get(self._current) or {}
        full, prev = entry.get("balanced"), entry.get("preview")
        if full is None or prev is None:
            return 1.0
        return max(1.0, full.shape[1] / max(1, prev.shape[1]))

    def _fit_view(self):
        self._view.fit_to_item(self._pix_item)
        # The view's zoom cap is relative to the fit; let it reach
        # MAX_PIXEL_ZOOM screen pixels per frame pixel, whatever the fit.
        m = self._view.transform().m11()
        if m > 0:
            self._view._zoom_max = max(
                12.0, self.MAX_PIXEL_ZOOM * self._frame_ratio() / m)

    def _zoom_one_to_one(self):
        """One frame pixel per screen pixel (not per preview pixel)."""
        v = self._view
        m = v.transform().m11()
        if m <= 0:
            return
        old = v.transformationAnchor()
        v.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        v.set_zoom(v.zoom_level * self._frame_ratio() / m)
        v.setTransformationAnchor(old)

    # ── preview rendering ─────────────────────────────────────────────────────
    @staticmethod
    def _pixmap_u8(u8):
        u8 = np.ascontiguousarray(u8)
        h, w = u8.shape[:2]
        qimg = QImage(u8.data, w, h, w, QImage.Format.Format_Grayscale8).copy()
        return QPixmap.fromImage(qimg)

    def _update_preview(self):
        entry = self._entries.get(self._current)
        if entry is None:
            return

        q       = self._q_values.get(self._current, DEFAULT_Q)
        preview = entry["preview"]
        gmed    = entry["green_med"]

        result = _q_subtract01(preview, q, gmed)
        if self._autostretch:
            self._stretch_params = (float(result.min()), float(np.median(result)))
            result = _q_stretch01(result, self._stretch_params)
        else:
            self._stretch_params = None

        self._pix_item.setPixmap(self._pixmap_u8(_q_u8(result)))
        self._scene.setSceneRect(self._pix_item.boundingRect())

        # Now, not on the timer: the slider is already debounced. The old
        # full-res layer stays up until the new one replaces it.
        self._update_detail()

    def _schedule_detail(self):
        self._detail_timer.start()

    def _detail_request(self):
        """What the full-res layer should show now, or None for no layer
        (the preview already has every pixel the screen can show)."""
        entry = self._entries.get(self._current)
        full = entry.get("balanced") if entry else None
        prev = entry.get("preview") if entry else None
        if (full is None or prev is None or cv2 is None
                or (self._autostretch and self._stretch_params is None)):
            return None
        fh, fw = full.shape[:2]
        ph, pw = prev.shape[:2]
        v = self._view
        dpr = float(v.devicePixelRatioF() or 1.0)
        m = v.transform().m11()
        if fw <= pw or m * dpr <= 1.02:
            return None
        sx, sy = pw / fw, ph / fh
        vis = v.mapToScene(v.viewport().rect()).boundingRect()
        x0 = max(0, int(np.floor(vis.left() / sx)) - 2)
        x1 = min(fw, int(np.ceil(vis.right() / sx)) + 2)
        y0 = max(0, int(np.floor(vis.top() / sy)) - 2)
        y1 = min(fh, int(np.ceil(vis.bottom() / sy)) + 2)
        cw, ch = x1 - x0, y1 - y0
        if cw < 2 or ch < 2:
            return None
        # Screen size of that area, never above native.
        ow = max(1, min(cw, int(np.ceil(cw * sx * m * dpr))))
        oh = max(1, min(ch, int(np.ceil(ch * sy * m * dpr))))
        return {
            "args": (full, (x0, y0, x1, y1), (ow, oh),
                     self._q_values.get(self._current, DEFAULT_Q),
                     entry["green_med"],
                     self._stretch_params if self._autostretch else None),
            "pos": (x0 * sx, y0 * sy),
            "scale": (sx * cw / ow, sy * ch / oh),
        }

    def _update_detail(self):
        """Redraw the visible area from the full-resolution frame, at screen
        resolution, once the view magnifies the preview.

        Off the GUI thread: on a 96 MP frame a barely-magnified view covers
        the whole frame, and that resize alone is ~300 ms. One render at a
        time; a request made meanwhile runs when it finishes, against the
        view as it is then.
        """
        self._detail_gen += 1
        try:
            req = self._detail_request()
        except Exception as e:
            print(f"[Continuum Q preview] full-resolution redraw failed: {e}")
            req = None
        if req is None:
            self._detail_item.hide()
            self._refresh_status()
            return
        if self._detail_busy:
            self._detail_pending = True
            return
        gen = self._detail_gen
        try:
            fut = self._detail_pool.submit(_render_q_detail, *req["args"])
        except RuntimeError:
            return                              # pool shut down: dialog finished
        self._detail_busy = True

        def _done(f, gen=gen, req=req, sig=self._detail_ready):
            try:
                u8 = f.result()
            except Exception as e:
                print(f"[Continuum Q preview] full-resolution redraw failed: {e}")
                u8 = None
            try:
                sig.emit(gen, u8, (req["pos"], req["scale"]))
            except RuntimeError:
                pass                    # dialog already deleted

        fut.add_done_callback(_done)

    def _on_detail_ready(self, gen, u8, place):
        self._detail_busy = False
        if gen == self._detail_gen and u8 is not None:
            (px, py), (kx, ky) = place
            item = self._detail_item
            item.setPixmap(self._pixmap_u8(u8))
            item.setTransform(QTransform.fromScale(kx, ky))
            item.setPos(px, py)
            item.show()
            self._refresh_status()
        if self._detail_pending:
            self._detail_pending = False
            self._update_detail()

    def _refresh_status(self):
        entry = self._entries.get(self._current)
        if not entry:
            return
        q = self._q_values.get(self._current, DEFAULT_Q)
        stars = entry.get("star_count", 0)
        full, prev = entry.get("balanced"), entry.get("preview")
        full_res = self._detail_item.isVisible() or (
            full is not None and prev is not None and full.shape[1] <= prev.shape[1])
        note = entry.get("status_note")
        if note:
            # Photometric calibration: say what Q = 1 means instead of a WB count.
            where = (self.tr("shown at full resolution") if full_res else
                     self.tr("downsampled preview; zoom in for full resolution"))
            self._status.setText(self.tr("Filter: {0}   Q: {1:.2f}   {2}   ({3})").format(
                self._current, q, note, where))
            return
        if full_res:
            text = self.tr("Filter: {0}   Q: {1:.2f}   Stars used for WB: {2}   "
                           "(shown at full resolution)")
        else:
            text = self.tr("Filter: {0}   Q: {1:.2f}   Stars used for WB: {2}   "
                           "(downsampled preview; zoom in for full resolution)")
        self._status.setText(text.format(self._current, q, stars))


class _CalibrationRunner(QThread):
    """Thin wrapper: calls thread.run_calibration_only(name) off the UI thread."""
    def __init__(self, thread: ContinuumProcessingThread, name: str, parent=None):
        super().__init__(parent=None)
        self._t    = thread
        self._name = name

    def run(self):
        self._t.run_calibration_only(self._name)


class _StarlessMaker(QThread):
    """Dark Star on the loaded star-filled images, one channel at a time, for the
    +starless rows. jobs: [(slot, [channel, ...], headers)]; a composite's channels
    come back as one H x W x C image. Cosmic Clarity 5's Dark Star when it can run
    here; if it fails partway the free AI4 one takes over. Stop: requestInterruption()
    (an AI4 channel is finished first)."""
    step = pyqtSignal(str, str, int, int, int)   # slot, models, image number, images, percent
    made = pyqtSignal(str, object, str)          # slot, starless image, models
    ended = pyqtSignal(str)                      # "" = all made, "stopped", else what went wrong

    def __init__(self, jobs, models: str, parent=None):
        super().__init__(parent=None)
        self._jobs, self._models = list(jobs), str(models)

    def run(self):
        from setiastro.saspro.remove_stars import darkstar_starless_plane, _darkstar_ai4_installed
        try:
            for n, (slot, planes, headers) in enumerate(self._jobs, 1):
                out = []
                for c, plane in enumerate(planes):
                    def prog(done, total, c=c):
                        part = (c + min(1.0, done / max(1, total))) / len(planes)
                        self.step.emit(slot, self._models, n, len(self._jobs), int(100 * part))

                    def say(text):
                        print(f"[ContSub] Dark Star {self._models}, {slot}: {text}")

                    self.step.emit(slot, self._models, n, len(self._jobs), int(100 * c / len(planes)))
                    try:
                        out.append(darkstar_starless_plane(plane, self._models, headers=headers, progress=prog,
                                                           status=say, cancelled=self.isInterruptionRequested))
                    except Exception as e:
                        if (self.isInterruptionRequested() or self._models != "AI5"
                                or not _darkstar_ai4_installed()):
                            raise
                        print(f"[ContSub] Dark Star AI5 failed on {slot}, using AI4: {type(e).__name__}: {e}")
                        self._models = "AI4"
                        out.append(darkstar_starless_plane(plane, "AI4", headers=headers, progress=prog,
                                                           status=say, cancelled=self.isInterruptionRequested))
                self.made.emit(slot, out[0] if len(out) == 1 else np.stack(out, axis=-1), self._models)
            self.ended.emit("")
        except Exception as e:
            if self.isInterruptionRequested():
                self.ended.emit("stopped")
                return
            import traceback
            traceback.print_exc()
            self.ended.emit(f"{type(e).__name__}: {e}")


def starless_scale_mismatch(starry, starless):
    """None when a starless frame sits on its starry frame's scale, else
    (starry median, starless median).

    The starless pass runs a starless frame through the starry frame's
    calibration (k, alignment, floor, continuum level), so the two must be
    the same data with and without stars. A starless image made from a
    stretched copy is not. On a Siril StarNet pair (2026-12-13) the
    starless OSC had a median of 0.27 against the starry frame's 0.0087,
    and 99.96% of the starless Ha result clipped to 0.

    Lenient on purpose: removing stars only takes star light out, which
    moves the median far less than the starry frame's p10-p90 spread, even
    in a crowded field. So a pair is flagged only when the medians differ
    by more than twice that spread AND by more than a factor of 2."""
    def sample(a):
        a = np.asarray(a)
        if a.ndim == 3:
            a = a[..., 0]                    # the plane the run uses (_mono_float)
        step = max(1, int(np.sqrt(a.size / 250_000)))
        s = a[::step, ::step].astype(np.float32)
        if a.dtype.kind in "ui":
            s /= np.float32(255.0 if a.dtype == np.uint8 else 65535.0)
        return s[np.isfinite(s)]
    st, sl = sample(starry), sample(starless)
    if st.size == 0 or sl.size == 0:
        return None
    p10, med_st, p90 = (float(v) for v in np.percentile(st, [10, 50, 90]))
    med_sl = float(np.median(sl))
    if abs(med_sl - med_st) <= 2.0 * max(p90 - p10, 1e-6):
        return None
    lo, hi = sorted((max(med_st, 0.0), max(med_sl, 0.0)))
    if lo > 0.0 and hi / lo <= 2.0:
        return None
    return med_st, med_sl


# Photometric clip bounds, shared by the fit and the plot. A star
# saturated in either axis has lost its photometry; one at the noise floor
# never had any.
FIT_CLIP_HI = 0.95

# Absolute fallback floor, used only when the caller cannot supply a
# measured one. It is deliberately tiny: a FIXED floor in [0,1] units is
# meaningless on linear data, where the entire frame may sit below 0.02.
# The real floor is background + FIT_FLOOR_K sigma, measured per frame --
# see ContinuumProcessingThread._axis_floor.
FIT_CLIP_LO = 1e-5

# How much signal a star needs before its flux ratio means anything,
# expressed in per-pixel background sigma.
#
# The quantity being tested is not a pixel: it is the circular MEDIAN over
# an r=3 aperture, about 28 pixels, whose noise is ~1.2533*sigma/sqrt(N)
# ~= 0.24 sigma. So an aperture SNR of 5 is 5 * 0.24 = 1.2 per-pixel
# sigma. Quoting the threshold in per-pixel sigma and setting it to 5 --
# as the first cut of this did -- actually demands an aperture SNR of ~21
# and throws away most of a normal field.
FIT_FLOOR_SNR = 5.0
FIT_FLOOR_APERTURE_PX = 28.0
FIT_FLOOR_K = FIT_FLOOR_SNR * 1.2533 / (FIT_FLOOR_APERTURE_PX ** 0.5)
FIT_SIGMA = 2.5

# Spatial stratification of the fit sample. The frame is divided into
# FIT_GRID x FIT_GRID cells and no cell may contribute more than
# FIT_CELL_SHARE times its fair share of the fit, so a crowded corner --
# or the one region with nebulosity in it -- cannot quietly become the
# whole fit.
FIT_GRID = 4
FIT_CELL_SHARE = 2.0


def _stratify(keep: np.ndarray, xy, shape, flux, *,
              grid: int = FIT_GRID,
              max_share: float = FIT_CELL_SHARE) -> tuple[np.ndarray, dict]:
    """Thin over-represented cells out of `keep`, and describe the spread.

    Within a cell the survivors are taken evenly across the flux range
    rather than brightest-first: a cell reduced to its brightest stars
    would hand the fit exactly the non-linear tail the sigma clip is
    there to remove.

    Returns (keep, coverage) where coverage describes the FINAL sample.
    """
    # cells == 0 means "not measured": without centroids there is nothing
    # to say about coverage, which is different from covering none of it.
    cov = {"grid": int(grid), "cells": 0,
           "cells_used": 0, "max_share": float("nan"),
           "thinned": 0}
    idx = np.where(keep)[0]
    if idx.size == 0 or xy is None or shape is None:
        return keep, cov

    xy = np.asarray(xy, dtype=np.float64)
    if xy.ndim != 2 or xy.shape[0] != keep.size or xy.shape[1] < 2:
        return keep, cov

    h, w = float(shape[0]), float(shape[1])
    if not (h > 0 and w > 0):
        return keep, cov

    cx = np.clip((xy[idx, 0] / w * grid).astype(int), 0, grid - 1)
    cy = np.clip((xy[idx, 1] / h * grid).astype(int), 0, grid - 1)
    cell = cy * grid + cx

    occupied, counts = np.unique(cell, return_counts=True)
    # Cap against the TYPICAL cell, not the mean: one crowded cell drags
    # the mean up toward itself, so a mean-based cap lets it keep most of
    # what made it an outlier in the first place. A floor of 10 keeps the
    # rule from biting on genuinely sparse fields.
    cap = max(10, int(np.ceil(max_share * float(np.median(counts)))))

    out = np.zeros_like(keep)
    thinned = 0
    for c in occupied:
        members = idx[cell == c]
        if members.size > cap:
            order = members[np.argsort(np.asarray(flux)[members])]
            pick = order[np.linspace(0, order.size - 1, cap).astype(int)]
            thinned += members.size - pick.size
            members = pick
        out[members] = True

    final = np.where(out)[0]
    fcx = np.clip((xy[final, 0] / w * grid).astype(int), 0, grid - 1)
    fcy = np.clip((xy[final, 1] / h * grid).astype(int), 0, grid - 1)
    fcell = fcy * grid + fcx
    counts = np.bincount(fcell, minlength=grid * grid)
    cov["cells"] = int(grid * grid)
    cov["cells_used"] = int(np.count_nonzero(counts))
    cov["max_share"] = (float(counts.max()) / float(final.size)
                        if final.size else float("nan"))
    cov["thinned"] = int(thinned)
    return out, cov


def fit_star_flux(nb_flux, cont_flux, *, sigma: float = FIT_SIGMA,
                  clip_lo=FIT_CLIP_LO, xy=None, shape=None) -> dict:
    """Fit NB star flux against broadband star flux, robustly.

    Stage 1 is a hard clip: drop anything saturated (> FIT_CLIP_HI) or at
    the noise floor in EITHER axis. `clip_lo` is the floor -- a scalar, or
    (nb_floor, bb_floor) measured from the frame itself, which is what the
    caller should pass: a fixed number in [0,1] units cuts most of a linear
    frame's stars for no photometric reason.

    Stage 1b is spatial: `xy` (star centroids) and `shape` (image H, W)
    stratify the survivors so no part of the frame dominates the fit.

    Stage 2 is an iterative MAD-sigma clip in slope space -- fit, measure
    the robust scatter of residual/flux, drop what falls outside
    y = (m +/- sigma*scale)x, refit, repeat until nothing more drops. It
    is stage 2 that removes the bright non-linear tail: those stars pass
    the hard clip, and one unweighted least-squares pass follows them up.

    Returns a dict of the fit and its quality. `keep` and `hard` are
    boolean masks over the full input, so a caller can draw what was
    rejected and why.
    """
    nb = np.asarray(nb_flux, dtype=np.float64).reshape(-1)
    bb = np.asarray(cont_flux, dtype=np.float64).reshape(-1)
    n_total = int(nb.size)
    out = {
        "ok": False, "slope": float("nan"), "intercept": float("nan"),
        "n_total": n_total, "n_hard": 0, "n_fit": 0,
        "n_saturated": 0, "n_floor": 0,
        "scatter": float("nan"), "r2": float("nan"),
        "x_lo": float("nan"), "x_hi": float("nan"),
        "keep": np.zeros(n_total, bool), "hard": np.zeros(n_total, bool),
        "band": None, "coverage": {}, "floor": None,
    }
    if n_total < 3:
        return out

    try:
        lo_nb, lo_bb = (float(clip_lo[0]), float(clip_lo[1]))
    except (TypeError, IndexError):
        lo_nb = lo_bb = float(clip_lo)
    out["floor"] = (lo_nb, lo_bb)

    finite = np.isfinite(nb) & np.isfinite(bb)
    sat = finite & ((nb >= FIT_CLIP_HI) | (bb >= FIT_CLIP_HI))
    floor = finite & ~sat & ((nb <= lo_nb) | (bb <= lo_bb))
    hard = finite & ~sat & ~floor
    out["hard"] = hard
    out["n_hard"] = int(hard.sum())
    out["n_saturated"] = int(sat.sum())
    out["n_floor"] = int(floor.sum())

    # Thin over-represented regions BEFORE fitting, so the line is not
    # decided by whichever corner happens to be crowded.
    hard, cov = _stratify(hard, xy, shape, bb)
    out["hard"] = hard
    out["n_hard"] = int(hard.sum())

    try:
        if int(hard.sum()) >= 3:
            m, c, inlier = wb_robust_slope_fit(
                bb[hard], nb[hard], sigma=sigma, max_iter=8,
                min_points=10, relative=True)
            keep = np.zeros(n_total, bool)
            keep[np.where(hard)[0][np.asarray(inlier, bool)]] = True
        else:
            m, c = np.polyfit(bb[finite], nb[finite], 1)
            keep = finite.copy()
    except Exception:
        return out

    out.update({"ok": True, "slope": float(m), "intercept": float(c),
                "keep": keep, "n_fit": int(keep.sum())})

    xk, yk = bb[keep], nb[keep]
    if xk.size >= 3:
        out["x_lo"] = float(xk.min())
        out["x_hi"] = float(xk.max())
        resid = yk - (m * xk + c)
        # Scatter is quoted RELATIVE, because that is the criterion the
        # clip uses and because "stars sit within x% of the line" is the
        # readable form.
        xref = max(float(np.median(np.abs(xk))), 1e-9)
        rel = resid / np.maximum(np.abs(xk), xref)
        mad = float(np.median(np.abs(rel - np.median(rel))))
        scale = 1.4826 * mad if mad > 0 else float(np.std(rel))
        out["scatter"] = float(scale)
        if scale > 1e-9:
            out["band"] = (sigma * scale, xref)
        ss_res = float(np.sum(resid ** 2))
        ss_tot = float(np.sum((yk - np.mean(yk)) ** 2))
        out["r2"] = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")

    # Coverage is reported for the stars that ended up IN the fit, which is
    # what the question "where did this line come from" is really asking.
    _, cov_final = _stratify(keep, xy, shape, bb, max_share=1e9)
    cov_final["thinned"] = cov.get("thinned", 0)
    out["coverage"] = cov_final
    return out


def star_residual_at_unit_q(stats: dict) -> float:
    """Fraction of its own flux an average star keeps at Q = 1.

    Positive: stars are left bright. Negative: they are dug dark.

    This is NOT a recommendation to move Q. Q scales the continuum across
    the whole image, so buying a cleaner star by raising it costs the same
    fraction of continuum everywhere else, line emission included. With a
    correct star-based white balance Q = 1 is right by construction; a
    residual here means the white balance did not fully land, and that is
    where to look.

    It is also only the bright-star limit: the residual after subtraction
    is (m - Q)*C + c + Q*median(C), so the exact cancelling Q is
    m + c/(C - median) -- flux-dependent unless the intercept is zero.
    """
    if not stats or not stats.get("ok"):
        return float("nan")
    m = float(stats.get("slope", float("nan")))
    if not np.isfinite(m):
        return float("nan")
    return float(m - 1.0)


def wb_fit_verdict(stats: dict) -> tuple[str, str]:
    """A plain-language read on a post-WB fit: (verdict, why).

    Two terms, because they fail differently:

      * how far the balanced slope sits from 1.0 -- how much of itself an
        average star keeps at Q = 1, i.e. how well the white balance
        landed;
      * the scatter about that line -- the spread no single Q can fix.

    Sample size and spatial spread qualify the result rather than grade
    it. The thresholds are a judgement call, not a standard -- they are
    stated here so the number on screen can be argued with. They are
    deliberately not tight: a few percent of residual on a real frame is
    ordinary, and was being called "Marginal" by an earlier cut of this.
    """
    if not stats or not stats.get("ok") or stats.get("n_fit", 0) < 10:
        return (_tr("Not enough stars"),
                _tr("Fewer than 10 stars survived clipping; the fit is not "
                    "worth reading."))

    sct = float(stats.get("scatter", float("nan")))
    m = float(stats.get("slope", float("nan")))
    if not np.isfinite(sct) or not np.isfinite(m):
        return (_tr("Unknown"), _tr("The fit did not converge to usable numbers."))

    res = abs(m - 1.0)

    if m < 0.5 or m > 1.6:
        return (_tr("Check the pairing"),
                _tr("The balanced stars sit on a slope of {0:.2f}. At that "
                    "distance from 1.0 the white balance has not landed at "
                    "all -- usually a narrowband frame matched to the wrong "
                    "continuum channel, or a heavy uncorrected gradient.").format(m))

    cov = stats.get("coverage") or {}
    notes = []
    if stats["n_fit"] < 50:
        notes.append(_tr("only {0} stars").format(stats['n_fit']))
    share = cov.get("max_share", float("nan"))
    cells, used = cov.get("cells", 0), cov.get("cells_used", 0)
    if cells and used and used <= max(1, cells // 3):
        notes.append(_tr("all from {0} of {1} regions").format(used, cells))
    elif np.isfinite(share) and share > 0.35:
        notes.append(_tr("{0:.0f}% from one region").format(share * 100))
    qual = ("" if not notes
            else " " + _tr("Treat it with care: {0}.").format(", ".join(notes)))

    if res <= 0.03 and sct <= 0.05:
        grade, why = (_tr("Excellent"),
                      _tr("The white balance landed: stars sit on one tight "
                          "line through y = x, and cancel at Q = 1."))
    elif res <= 0.08 and sct <= 0.12:
        grade, why = (_tr("Good"),
                      _tr("The white balance landed close enough that stars "
                          "very nearly cancel at Q = 1."))
    elif res <= 0.15 and sct <= 0.25:
        grade, why = (_tr("Fair"),
                      _tr("Stars will leave a visible residual at Q = 1, and "
                          "the spread means no single Q removes all of them."))
    else:
        grade, why = (_tr("Loose"),
                      _tr("The balanced stars neither sit on y = x nor follow "
                          "one line. Check for a gradient, a mismatched "
                          "continuum, or heavy emission-line contamination in "
                          "the star sample."))
    _r = star_residual_at_unit_q(stats)
    if np.isfinite(_r) and abs(_r) >= 0.01:
        why += " " + _tr("At Q = 1 an average star keeps {0:+.1f}% of "
                         "itself.").format(_r * 100)
    return (grade, why + qual)


class _FitPixmapLabel(QLabel):
    """A label that always draws its pixmap as large as it will fit.

    The WB diagnostics used to be 256 px thumbnails in a fixed grid, which
    is far too small to judge a scatter plot. This label owns the source
    pixmap and rescales on every resize, so the plot grows with the dialog
    instead of the dialog growing around it.
    """

    clicked = pyqtSignal()

    def __init__(self, pix, parent=None):
        super().__init__(parent)
        self._src = pix
        self.setMinimumSize(1, 1)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setSizePolicy(QSizePolicy.Policy.Ignored,
                           QSizePolicy.Policy.Ignored)
        self.setStyleSheet(
            "background: palette(base); border: 1px solid palette(mid);")
        if pix is None or pix.isNull():
            self.setText(self.tr("n/a"))
        else:
            self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._rescale()

    def _rescale(self):
        if self._src is None or self._src.isNull():
            return
        avail = self.size() - QSize(6, 6)      # stay inside the border
        if avail.width() < 16 or avail.height() < 16:
            return
        super().setPixmap(self._src.scaled(
            avail,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._rescale()

    def mouseReleaseEvent(self, event):
        if self._src is not None and not self._src.isNull():
            self.clicked.emit()
        super().mouseReleaseEvent(event)


class _WBDiagnosticsDialog(QDialog):
    """White balance diagnostics, one tab per filter: the star flux fit,
    and the numbers that say whether it landed.

    Only starry frames get an entry -- a starless frame is handed the
    starry frame's recipe and has no fit of its own to show.

    There used to be a second panel here showing the detected stars marked
    on the frame. It existed to troubleshoot star detection back when that
    was the weak link; with the auto-sigma waterfall and a clipped fit it
    told you nothing the statistics do not, and it cost more than half of
    every white-balance call to produce.
    """

    # Working copy cap for anything displayed in a tab. The entry keeps the
    # original pixmap for the detail viewer.
    DISPLAY_MAX = 1800

    def __init__(self, entries, tab):
        super().__init__(tab)
        self._tab = tab
        self.setWindowTitle(self.tr("WB Diagnostics"))
        self.setSizeGripEnabled(True)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(8, 8, 8, 8)
        outer.setSpacing(6)

        self._tabs = QTabWidget(self)
        self._shown = []
        for entry in entries:
            self.add_entry(entry)
        outer.addWidget(self._tabs, 1)

        foot = QHBoxLayout()
        hint = QLabel(self.tr("Click the plot to open it in the detail viewer."))
        hint.setStyleSheet("font-size:10px; color: palette(placeholderText);")
        foot.addWidget(hint)
        foot.addStretch(1)
        btn_close = QPushButton(self.tr("Close"))
        btn_close.clicked.connect(self.accept)
        foot.addWidget(btn_close)
        outer.addLayout(foot)

        self._restore_geometry()

    def add_entry(self, entry):
        """Add a filter's card, unless it is already on screen.

        Called both at construction and later, as the remaining filters
        finish -- the window is modeless, so it can be open while the rest
        of the run is still going.
        """
        name = str(entry.get("filter", ""))
        if name in self._shown:
            return
        self._shown.append(name)
        if entry.get("kind") == "photometric":
            self.setWindowTitle(self.tr("Calibration Diagnostics"))
        self._tabs.addTab(self._build_page(entry), name)

    # -- geometry ---------------------------------------------------------
    def _restore_geometry(self):
        geom = None
        try:
            geom = QSettings().value(_SKEY + "wb_diag_geometry", None)
        except Exception:
            geom = None
        if geom is not None:
            try:
                if self.restoreGeometry(geom):
                    return
            except Exception:
                pass
        try:
            avail = QApplication.primaryScreen().availableGeometry()
            self.resize(min(1400, int(avail.width() * 0.85)),
                        min(900, int(avail.height() * 0.85)))
        except Exception:
            self.resize(1200, 800)

    def closeEvent(self, event):
        try:
            QSettings().setValue(_SKEY + "wb_diag_geometry",
                                 self.saveGeometry())
        except Exception:
            pass
        super().closeEvent(event)

    def done(self, result):
        try:
            QSettings().setValue(_SKEY + "wb_diag_geometry",
                                 self.saveGeometry())
        except Exception:
            pass
        super().done(result)

    # -- one filter -------------------------------------------------------
    def _display_copy(self, pix):
        if pix is None or pix.isNull():
            return None
        if max(pix.width(), pix.height()) <= self.DISPLAY_MAX:
            return pix
        return pix.scaled(self.DISPLAY_MAX, self.DISPLAY_MAX,
                          Qt.AspectRatioMode.KeepAspectRatio,
                          Qt.TransformationMode.SmoothTransformation)

    def _build_photometric_page(self, entry):
        """A spectrophotometric calibration: the star plot on the left, the
        measured quantities on the right. The rows arrive translated from the
        tab, as (text,) for a section or (name, value, tooltip)."""
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(6)
        sub = QLabel(str(entry.get("subtitle", "")))
        sub.setWordWrap(True)
        sub.setStyleSheet("font-size:11px; color: palette(placeholderText);")
        lay.addWidget(sub)

        split = QSplitter(Qt.Orientation.Horizontal)
        split.setChildrenCollapsible(False)
        full = entry.get("scatter_pix")
        col = QWidget()
        col_l = QVBoxLayout(col)
        col_l.setContentsMargins(0, 0, 0, 0)
        col_l.setSpacing(4)
        head = QLabel(str(entry.get("plot_title", "")))
        head.setStyleSheet("font-size:11px; font-weight:500;")
        col_l.addWidget(head)
        img = _FitPixmapLabel(self._display_copy(full), col)
        if full is not None and not full.isNull():
            img.clicked.connect(lambda _=False, p=full: self._enlarge(p))
        col_l.addWidget(img, 1)
        cap = QLabel(str(entry.get("plot_caption", "")))
        cap.setWordWrap(True)
        cap.setStyleSheet("font-size:10px; color: palette(placeholderText);")
        col_l.addWidget(cap)
        split.addWidget(col)

        panel = QWidget()
        outer = QVBoxLayout(panel)
        outer.setContentsMargins(4, 0, 0, 0)
        outer.setSpacing(6)
        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(3)
        grid.setColumnStretch(1, 1)
        r = 0
        for row in entry.get("rows", []):
            if len(row) == 1:
                lbl = QLabel(str(row[0]))
                lbl.setStyleSheet("font-size:10px; font-weight:600; color: "
                                  "palette(placeholderText); padding-top:6px;")
                grid.addWidget(lbl, r, 0, 1, 2)
            else:
                k = QLabel(str(row[0]))
                k.setStyleSheet("font-size:11px;")
                v = QLabel(str(row[1]))
                v.setStyleSheet("font-size:11px; font-weight:600;")
                v.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
                if len(row) > 2 and row[2]:
                    k.setToolTip(str(row[2]))
                    v.setToolTip(str(row[2]))
                grid.addWidget(k, r, 0)
                grid.addWidget(v, r, 1, Qt.AlignmentFlag.AlignRight)
            r += 1
        outer.addLayout(grid)
        outer.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(panel)
        split.addWidget(scroll)
        split.setSizes([1100, 700])
        lay.addWidget(split, 1)
        return page

    def _build_page(self, entry):
        if entry.get("kind") == "photometric":
            return self._build_photometric_page(entry)
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(6)

        sub = QLabel(str(entry.get("subtitle", "")))
        sub.setStyleSheet("font-size:11px; color: palette(placeholderText);")
        lay.addWidget(sub)

        split = QSplitter(Qt.Orientation.Horizontal)
        split.setChildrenCollapsible(False)

        # left: the plot
        full = entry.get("scatter_pix")
        col = QWidget()
        col_l = QVBoxLayout(col)
        col_l.setContentsMargins(0, 0, 0, 0)
        col_l.setSpacing(4)
        head = QLabel(self.tr("Star flux fit"))
        head.setStyleSheet("font-size:11px; font-weight:500;")
        col_l.addWidget(head)
        img = _FitPixmapLabel(self._display_copy(full), col)
        if full is not None and not full.isNull():
            img.clicked.connect(lambda _=False, p=full: self._enlarge(p))
        col_l.addWidget(img, 1)
        cap = QLabel(self.tr(
            "Measured NB flux against broadband flux, one point per star, "
            "before white balance. The red line is the fit; the pale wedge "
            "is the ±σ boundary it converged on; grey rings sit outside "
            "it, or were clipped high or at the noise floor."))
        cap.setWordWrap(True)
        cap.setStyleSheet("font-size:10px; color: palette(placeholderText);")
        col_l.addWidget(cap)
        split.addWidget(col)

        # right: the numbers
        split.addWidget(self._build_stats(entry))
        split.setSizes([1100, 700])
        lay.addWidget(split, 1)
        return page

    # -- the statistics panel ---------------------------------------------
    @staticmethod
    def _pct(x, digits=1):
        return "—" if not np.isfinite(x) else f"{x * 100:.{digits}f}%"

    @staticmethod
    def _num(x, digits=4):
        return "—" if not np.isfinite(x) else f"{x:.{digits}f}"

    def _build_stats(self, entry):
        """Everything the removed star-overlay panel was supposed to tell
        you, as numbers that can actually be read: did the white balance
        land, how tight is the star population, and how much of it was
        usable."""
        raw = entry.get("fit") or {}
        wb = entry.get("wb_fit") or {}

        panel = QWidget()
        outer = QVBoxLayout(panel)
        outer.setContentsMargins(4, 0, 0, 0)
        outer.setSpacing(6)

        head = QLabel(self.tr("Fit quality"))
        head.setStyleSheet("font-size:11px; font-weight:500;")
        outer.addWidget(head)

        verdict, why = (wb_fit_verdict(wb) if wb
                        else (self.tr("No balanced samples"), ""))
        vb = QLabel(verdict)
        vb.setWordWrap(True)
        vb.setStyleSheet(
            "font-size:13px; font-weight:600; padding:4px 0px;")
        vb.setToolTip(why)
        outer.addWidget(vb)
        if why:
            wl = QLabel(why)
            wl.setWordWrap(True)
            wl.setStyleSheet(
                "font-size:10px; color: palette(placeholderText);")
            outer.addWidget(wl)

        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(3)
        grid.setColumnStretch(1, 1)
        row = [0]

        def section(text):
            lbl = QLabel(text)
            lbl.setStyleSheet(
                "font-size:10px; font-weight:600; color: "
                "palette(placeholderText); padding-top:6px;")
            grid.addWidget(lbl, row[0], 0, 1, 2)
            row[0] += 1

        def item(name, value, tip=""):
            k = QLabel(name)
            k.setStyleSheet("font-size:11px;")
            v = QLabel(str(value))
            v.setStyleSheet("font-size:11px; font-weight:600;")
            v.setTextInteractionFlags(
                Qt.TextInteractionFlag.TextSelectableByMouse)
            if tip:
                k.setToolTip(tip)
                v.setToolTip(tip)
            grid.addWidget(k, row[0], 0)
            grid.addWidget(v, row[0], 1, Qt.AlignmentFlag.AlignRight)
            row[0] += 1

        section(self.tr("AFTER WHITE BALANCE"))
        item(self.tr("Slope"), self._num(wb.get("slope", float("nan")), 4),
             self.tr("Balanced NB flux against balanced broadband flux. 1.0000 "
                     "means the white balance landed exactly, and stars then "
                     "cancel at Q = 1 by construction."))
        _r = star_residual_at_unit_q(wb) if wb else float("nan")
        item(self.tr("Star residual at Q = 1"),
             "\u2014" if not np.isfinite(_r) else f"{_r * 100:+.1f}%",
             self.tr("What an average star keeps of itself after subtraction at "
                     "Q = 1 \u2014 positive means stars are left bright, negative "
                     "means they are dug dark.\n\n"
                     "This is a consequence, not an instruction to move Q. Q "
                     "scales the continuum across the WHOLE image, so buying a "
                     "cleaner star by raising it costs the same fraction of "
                     "continuum everywhere else, line emission included. A "
                     "residual here means the white balance did not fully land, "
                     "and that is where to look."))
        item(self.tr("Offset"), self._num(wb.get("intercept", float("nan")), 5),
             self.tr("Intercept of the balanced fit. Should be ~0; a real offset "
                     "means the two backgrounds did not neutralise to the same "
                     "level."))
        item(self.tr("Scatter"), self._pct(wb.get("scatter", float("nan")), 2),
             self.tr("Robust (MAD) spread of the balanced stars about the line, "
                     "as a fraction of flux. This is the floor on how cleanly "
                     "stars can cancel: at 3% scatter, no single Q cancels every "
                     "star."))
        item("R²", self._num(wb.get("r2", float("nan")), 4),
             self.tr("Coefficient of determination on the surviving stars. Reads "
                     "high on any tight line -- use it to catch a fit that has "
                     "gone loose, not as proof that it is right."))

        section(self.tr("AS MEASURED (BEFORE WB)"))
        item(self.tr("Slope"), self._num(raw.get("slope", float("nan")), 4),
             self.tr("The field's raw NB/BB star flux ratio -- how much dimmer "
                     "your narrowband frame is than the continuum for an ordinary "
                     "star. This is what the plot shows, and it is NOT expected "
                     "to be 1."))
        item(self.tr("Scatter"), self._pct(raw.get("scatter", float("nan")), 2),
             self.tr("Robust spread about the raw line. Much larger than the "
                     "balanced scatter usually means a colour term the WB has "
                     "since taken out."))
        _lo = raw.get("x_lo", float("nan"))
        _hi = raw.get("x_hi", float("nan"))
        item(self.tr("Flux span"),
             "—" if not (np.isfinite(_lo) and np.isfinite(_hi))
             else f"{_lo:.3f} – {_hi:.3f}",
             self.tr("Broadband flux range the surviving stars cover. A fit "
                     "anchored over a decade of flux is worth far more than one "
                     "anchored over the faintest 5%."))

        section(self.tr("STAR SAMPLE"))
        n_tot = int(raw.get("n_total", entry.get("detected", 0)) or 0)
        n_fit = int(raw.get("n_fit", 0) or 0)
        item(self.tr("Detected"), f"{entry.get('detected', n_tot)}",
             self.tr("Stars SEP found and that survived the shape and spatial "
                     "sampling filters."))
        sig = entry.get("sigma")
        item(self.tr("Detection σ"), "—" if not sig else f"{float(sig):g}",
             self.tr("The rung of the auto-σ ladder that produced them. A low "
                     "value means the field was sparse enough to need a sensitive "
                     "threshold."))
        item(self.tr("Saturated"), f"{int(raw.get('n_saturated', 0) or 0)}",
             self.tr("Clipped at or above {0:g} in either axis -- no "
                     "colour information left.").format(FIT_CLIP_HI))
        _fl = raw.get("floor")
        item(self.tr("At noise floor"), f"{int(raw.get('n_floor', 0) or 0)}",
             self.tr("Below this frame's own measured floor in either axis -- "
                     "background + {0:g}-sigma on the sampled "
                     "aperture, which works out at {1}"
                     ". Below it the flux ratio is noise. The floor is measured "
                     "rather than fixed: a constant threshold in [0,1] units "
                     "cuts almost every star on linear narrowband data and "
                     "almost none on stretched data.").format(
                 FIT_FLOOR_SNR,
                 self.tr("not measured") if not _fl else
                 self.tr("{0:.5f} (NB) and {1:.5f} (broadband)").format(_fl[0], _fl[1])))
        _rej = max(0, int(raw.get("n_hard", 0) or 0) - n_fit)
        item(self.tr("σ-clipped outliers"), f"{_rej}",
             self.tr("Stars with usable photometry that still fell outside the "
                     "wedge: non-linear bright stars, blends, or genuine "
                     "emission-line objects. A large number here is the "
                     "interesting case."))
        item(self.tr("In the fit"),
             f"{n_fit}" + ("  " + self.tr("({0:.0f}% of detected)").format(n_fit / n_tot * 100)
                           if n_tot else ""),
             self.tr("What the line was actually fitted to."))

        cov = raw.get("coverage") or {}
        _cells = int(cov.get("cells", 0) or 0)
        _used = int(cov.get("cells_used", 0) or 0)
        item(self.tr("Regions covered"),
             self.tr("not recorded") if not _cells else self.tr("{0} of {1}").format(_used, _cells),
             self.tr("The frame is divided into a {0}x"
                     "{0} grid. This is how many of those "
                     "cells the fitted stars actually came from. A fit drawn from "
                     "a corner of the frame can be perfectly tight and still not "
                     "describe the rest of it.").format(cov.get('grid', FIT_GRID)))
        _share = cov.get("max_share", float("nan"))
        item(self.tr("Busiest region"), self._pct(_share, 0),
             self.tr("Share of the fitted stars contributed by the single most "
                     "crowded cell. Even coverage of a "
                     "{0}x{0} "
                     "grid would be about {1:.0f}%.").format(cov.get('grid', FIT_GRID), 100.0 / max(_cells, 1)))
        _thin = int(cov.get("thinned", 0) or 0)
        if _thin:
            item(self.tr("Thinned for balance"), f"{_thin}",
                 self.tr("Stars dropped from over-represented cells before "
                         "fitting, so no one region could decide the line. Within "
                         "a cell the ones kept are spread across the flux range."))

        outer.addLayout(grid)
        outer.addStretch(1)
        return panel

    def _enlarge(self, pix):
        try:
            self._tab._showEnlarged(pix)
        except Exception:
            pass


class _StatusLabel(QLabel):
    """The status line under the buttons. It wraps in the room it has and never
    sets the window's width: an unwrapped label's minimum width is its whole
    text, and a long message once stretched the window past the screen. It
    stops at three lines (a failure's exception text can run long); the whole
    message is in the tooltip."""

    _MAX_LINES = 3

    def __init__(self, text: str = "", parent=None):
        super().__init__(text, parent)
        self.setWordWrap(True)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.setMinimumHeight(self.fontMetrics().lineSpacing() + 4)   # no jump when a message comes
        self.setMaximumHeight(self.fontMetrics().lineSpacing() * self._MAX_LINES + 4)

    def setText(self, text):
        super().setText(text)
        self.setToolTip(text or "")


class ContinuumSubtractTab(QWidget):
    def __init__(self, doc_manager, document=None, parent=None):
        super().__init__(parent)
        self.parent_window = parent
        self.doc_manager = doc_manager
        self._loading_settings = False
        self.initUI()
        # Factory defaults for Reset, before the saved options load
        self._factory = snapshot_controls(self)
        self._factory_values = (self.denoise_strength, self.target_stars)
        self._load_settings()
        self._threads = []
        # — initialize every loadable image to None —
        self.ha_image    = None
        self.sii_image   = None
        self.oiii_image  = None
        self.red_image   = None
        self.green_image = None
        self.blue_image  = None
        self.osc_image   = None
        # Each slot's header, so the plate solution comes from the frames
        # actually being subtracted rather than whichever loaded last.
        self._headers = {}
        # Where each slot was loaded from (channel -> the open document, or
        # the file path), so Execute can plate-solve that image for Gaia XP.
        self._sources = {}
        # Gaia XP gaps the user chose to run without ("no_library",
        # "no_wcs"): asked once per window, not on every Execute.
        self._gaia_waived = set()
        # The line slots that HaO3 / S2O3 filled, not an image of their own.
        self._from_composite = set()
        # Slots holding an image that looks stars-only and was loaded anyway.
        self._stars_only_waived = set()
        self._starless_maker = None     # the running Dark Star worker
        # NEW: composite HaO3 / S2O3 "source" images (optional)
        self.hao3_image          = None
        self.s2o3_image          = None
        self.hao3_starless_image = None
        self.s2o3_starless_image = None

        # NEW: OIII components extracted from composites (for averaging)
        self._o3_from_hao3          = None
        self._o3_from_s2o3          = None
        self._o3_from_hao3_starless = None
        self._o3_from_s2o3_starless = None
        self.filename = None
        self.is_mono = True
        self.combined_image = None
        self.processing_thread = None
        self.original_header = None
        self._clickable_images = {}
        self._wb_diag_entries = []   # list of dicts built in _onOneResult
        # Run-scoped state, reset by startContinuumSubtraction. Defined
        # here too so a result arriving outside a run (or a caller poking
        # _onOneResult directly) finds the attributes it expects.
        self._calib_entries = {}
        self._calib_threads = {}
        self._calib_sigma = {}
        self._results = []
        self._final_threads = []
        self._expected_results = 0
        self._wb_diag_dlg = None
        # Pre-fill the slots from what is already open (quietly: a status
        # line only when something was loaded).
        QTimer.singleShot(0, self._autofill_on_open)

    def _autofill_on_open(self):
        try:
            self.autofill_from_open_docs(announce=False)
        except RuntimeError:
            pass                        # closed before the timer fired
        except Exception as e:
            print(f"[ContSub] fill from open images failed: {e}")

    def initUI(self):
        self.spinnerLabel = QLabel("")
        self.spinnerLabel.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.spinnerLabel.setStyleSheet("color:#999; font-style:italic;")
        self.spinnerLabel.hide()

        # starless image slots
        self.ha_starless_image    = None
        self.sii_starless_image   = None
        self.oiii_starless_image  = None
        self.red_starless_image   = None
        self.green_starless_image = None
        self.blue_starless_image  = None
        self.osc_starless_image   = None

        self.statusLabel = _StatusLabel("")

        from PyQt6.QtWidgets import QGridLayout, QSizePolicy

        main_layout = QVBoxLayout()
        top_cols = QHBoxLayout()
        top_cols.setSpacing(8)

        # Widths from the 10 px text the rows use: translated "+starless",
        # "View" and "File" outgrow the English 56 / 36 px (pt
        # "Visualização", sw "+isiyo na nyota").
        _f10 = QFont(self.font())
        _f10.setPixelSize(10)
        _fm10 = QFontMetrics(_f10)
        _tag_w = max(56, _fm10.horizontalAdvance(self.tr("+starless")) + 4)
        _btn_w = {t: max(36, _fm10.horizontalAdvance(t) + 14)
                  for t in (self.tr("View"), self.tr("File"))}

        # what each row takes, on its name label (keys are the untranslated tags)
        _row_tips = {
            "Ha": self.tr("Hα NB image (mono). Its Continuum image is Red, or the R channel of OSC."),
            "SII": self.tr("SII NB image (mono). Its Continuum image is Red, or the R channel of OSC."),
            "OIII": self.tr("OIII NB image (mono). Its Continuum image is Green (with Blue blended in by "
                            "the Spectrophotometric method), or OSC."),
            "HaO3": self.tr("Dual-band color image (R = Hα, G = OIII): split into the Ha and OIII NB images."),
            "S2O3": self.tr("Dual-band color image (R = SII, G = OIII): split into the SII and OIII NB images."),
            "Red": self.tr("Red broadband Continuum image (mono), for Ha and SII."),
            "Green": self.tr("Green broadband Continuum image (mono), for OIII."),
            "Blue": self.tr("Optional blue broadband Continuum image (mono). The Spectrophotometric method "
                            "blends it with Green for OIII."),
            "OSC": self.tr("One-shot color Continuum image: R for Ha and SII, G (and B) for OIII. A mono "
                           "Red, Green or Blue image takes precedence."),
        }
        _starless_tip = self.tr(
            "Optional: a starless version of the image above, made with a star-removal tool. With the "
            "starry image loaded too, it gets the same calibration and a starless result is made as well.")
        _view_tip = self.tr("Use an image that is already open in SASpro (you pick which one when "
                            "several are open).")
        _file_tip = self.tr("Load the image from a file on disk (FITS, XISF, TIFF or PNG).")

        # ── helper: build one filter block (starry + starless rows) ──────────
        def _filter_block(tag, attr, parent_layout, is_composite=False):
            """
            Adds two rows to parent_layout (a QVBoxLayout):
            row 1: [tag lbl] [filename lbl] [View btn] [File btn]   ← starry
            row 2: [+sl lbl] [filename lbl] [View btn] [File btn]   ← starless
            Wires View/File buttons to loadImage().
            Stores refs as self.<attr>Label, self.<attr>StarlessLabel etc.
            """
            for starless in (False, True):
                row = QHBoxLayout()
                row.setSpacing(4)
                row.setContentsMargins(0, 0, 0, 0)

                tag_lbl = QLabel(self.tr("+starless") if starless else tag)
                tag_lbl.setFixedWidth(_tag_w)
                tag_lbl.setStyleSheet(
                    "font-size:10px; color: palette(placeholderText);" if starless
                    else "font-size:11px; font-weight:500;"
                )
                tag_lbl.setToolTip(_starless_tip if starless else _row_tips.get(tag, ""))
                row.addWidget(tag_lbl)

                fname_lbl = QLabel(self.tr("no file"))
                fname_lbl.setStyleSheet("font-size:11px; font-style:italic; color: palette(placeholderText);")
                fname_lbl.setSizePolicy(
                    QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred
                )
                fname_lbl.setMinimumWidth(0)
                row.addWidget(fname_lbl, 1)

                suffix = " (Starless)" if starless else ""
                channel = f"{tag}{suffix}"

                btn_view = QPushButton(self.tr("View"))
                btn_file = QPushButton(self.tr("File"))
                for b in (btn_view, btn_file):
                    b.setFixedWidth(_btn_w[b.text()])
                    b.setStyleSheet("font-size:10px; padding: 1px 4px;")
                btn_view.setToolTip(_view_tip)
                btn_file.setToolTip(_file_tip)
                btn_view.clicked.connect(lambda _, c=channel: self._load_from_view(c))
                btn_file.clicked.connect(lambda _, c=channel: self._load_from_file(c))
                row.addWidget(btn_view)
                row.addWidget(btn_file)
                # a view's ⧉ tab dropped on the row loads it as View would
                for w in (tag_lbl, fname_lbl, btn_view):
                    install_view_drop(w, lambda dv, c=channel: self._load_from_view(c, dv.proxy))

                parent_layout.addLayout(row)

                # store refs
                attr_name = f"{attr}{'Starless' if starless else ''}Label"
                setattr(self, attr_name, fname_lbl)

            # thin divider after each block (caller adds it)

        # ── Narrowband group ─────────────────────────────────────────────────
        nb_group = QGroupBox(self.tr("Narrowband Filters"))
        nb_l = QVBoxLayout()
        nb_l.setSpacing(3)
        nb_l.setContentsMargins(8, 8, 8, 8)

        for tag, attr in [("Ha","ha"),("SII","sii"),("OIII","oiii"),("HaO3","hao3"),("S2O3","s2o3")]:
            _filter_block(tag, attr, nb_l)
            sep = QWidget(); sep.setFixedHeight(1)
            sep.setStyleSheet("background: palette(dark);")
            nb_l.addWidget(sep)

        nb_l.addStretch(1)
        nb_group.setLayout(nb_l)

        # ── Middle column: Continuum + Processing Options ─────────────────────
        mid_col = QVBoxLayout()
        mid_col.setSpacing(8)

        cont_group = QGroupBox(self.tr("Continuum Sources"))
        cont_l = QVBoxLayout()
        cont_l.setSpacing(3)
        cont_l.setContentsMargins(8, 8, 8, 8)

        for tag, attr in [("Red","red"),("Green","green"),("Blue","blue"),("OSC","osc")]:
            _filter_block(tag, attr, cont_l)
            sep = QWidget(); sep.setFixedHeight(1)
            sep.setStyleSheet("background: palette(mid);")
            cont_l.addWidget(sep)

        cont_l.addStretch(1)
        cont_group.setLayout(cont_l)
        mid_col.addWidget(cont_group)

        # ── Calibration ───────────────────────────────────────────────────────
        cal_group = QGroupBox(self.tr("Calibration"))
        cal_l = QVBoxLayout()
        cal_l.setSpacing(3)
        cal_l.setContentsMargins(8, 8, 8, 8)

        def _row(label_text, widget):
            row = QHBoxLayout()
            row.setSpacing(6)
            row.setContentsMargins(0, 0, 0, 0)
            lbl = QLabel(label_text)
            lbl.setStyleSheet("font-size:11px;")
            row.addWidget(lbl)
            row.addWidget(widget, 1)
            cal_l.addLayout(row)
            return lbl

        self.calib_method_combo = QComboBox()
        self.calib_method_combo.addItem(self.tr("Spectrophotometric (Gaia XP)"), CALIB_PHOTOMETRIC)
        self.calib_method_combo.addItem(self.tr("Star white balance (classic)"), CALIB_CLASSIC)
        _mtip = self.tr(
            "Spectrophotometric: every star is measured in both frames with "
            "aperture photometry, after the frames are aligned to a fraction of "
            "a pixel and matched in sharpness. When the image is plate-solved and "
            "the Gaia XP library is installed, each star's Gaia spectrum predicts "
            "its own narrowband/broadband ratio, which tells continuum from line "
            "emission. Q = 1 is the measured continuum.\n\n"
            "Classic: the star-based white balance this tool used before.")
        self.calib_method_combo.setToolTip(_mtip)
        _row(self.tr("Method"), self.calib_method_combo).setToolTip(_mtip)

        self.continuum_type_combo = QComboBox()
        self.continuum_type_combo.addItem(self.tr("Field stars"), CONT_STARS)
        self.continuum_type_combo.addItem(self.tr("Galaxy"), CONT_GALAXY)
        _ctip = self.tr(
            "What Q = 1 removes from the diffuse light.\n\n"
            "Field stars: the continuum of an average star in this field.\n"
            "Galaxy: the continuum of galaxy light, from galaxy spectra run "
            "through the same Gaia-calibrated fit (needs Gaia XP). Galaxy light "
            "is redder than most field stars, so for Ha this is a few percent "
            "higher.\n\n"
            "Whatever is still bright after this is line emission, not continuum.")
        self.continuum_type_combo.setToolTip(_ctip)
        _row(self.tr("Q = 1 matches"), self.continuum_type_combo).setToolTip(_ctip)

        self.per_star_checkbox = QCheckBox(self.tr("Cancel each star at its own colour"))
        self.per_star_checkbox.setChecked(True)
        self.per_star_checkbox.setToolTip(self.tr(
            "Red and blue stars differ by up to 40% in narrowband/broadband "
            "ratio, so no single Q removes them all. With this on, every "
            "measurable star is removed at its own measured ratio -- unless that "
            "ratio is higher than its continuum allows (from its Gaia spectrum, or "
            "beyond the reddest real star), in which case the excess is line "
            "emission and is kept."))
        cal_l.addWidget(self.per_star_checkbox)

        f_row = QHBoxLayout()
        f_row.setSpacing(6)
        f_row.setContentsMargins(0, 0, 0, 0)
        self.filters_btn = QPushButton(self.tr("Filters…"))
        self.filters_btn.setStyleSheet("font-size:11px; padding:1px 6px;")
        self.filters_btn.setToolTip(self.tr(
            "Your broadband filter curves (shared with SFCC) and narrowband filter widths, for the Gaia XP "
            "prediction. No sensor curve is used: the fit measures your system's own response."))
        self.filters_btn.clicked.connect(self._edit_filters)
        f_row.addWidget(self.filters_btn)
        self.filters_summary = QLabel("")
        self.filters_summary.setWordWrap(True)
        self.filters_summary.setStyleSheet("font-size:10px; color: palette(placeholderText);")
        f_row.addWidget(self.filters_summary, 1)
        cal_l.addLayout(f_row)

        cal_group.setLayout(cal_l)
        mid_col.addWidget(cal_group)

        # ── Processing Options ────────────────────────────────────────────────
        opts_group = QGroupBox(self.tr("Processing Options"))
        opts_l = QVBoxLayout()
        opts_l.setSpacing(2)
        opts_l.setContentsMargins(8, 8, 8, 8)

        self.linear_output_checkbox = QCheckBox(self.tr("Output linear only"))
        self.linear_output_checkbox.setToolTip(self.tr(
            "Skip the stretch: the result is the subtracted linear data, clipped to 0–1. Use it when you "
            "will stretch the result yourself."))
        opts_l.addWidget(self.linear_output_checkbox)

        self.denoise_checkbox = QCheckBox(self.tr("Denoise with Cosmic Clarity"))
        self.denoise_checkbox.setChecked(True)
        self.denoise_checkbox.setToolTip(self.tr(
            "Runs Cosmic Clarity denoise on the linear continuum-subtracted image "
            "before any non-linear stretch."
        ))
        opts_l.addWidget(self.denoise_checkbox)

        # strength row (indented)
        str_row = QHBoxLayout()
        str_row.setContentsMargins(19, 0, 0, 0)
        str_row.setSpacing(6)
        self.denoise_strength_label = QLabel(self.tr("Strength"))
        self.denoise_strength_label.setStyleSheet("font-size:11px;")
        self.denoise_strength_btn = QPushButton("0.90")
        self.denoise_strength_btn.setFixedWidth(46)
        self.denoise_strength_btn.setStyleSheet("font-size:11px; padding:1px 4px;")
        self.denoise_strength_btn.clicked.connect(self._change_denoise_strength)
        _dtip = self.tr("Cosmic Clarity denoise strength, 0 to 1 (default 0.90); click to change it. "
                        "Higher = smoother. Sets the luminance and color strength together.")
        self.denoise_strength_btn.setToolTip(_dtip)
        self.denoise_strength_label.setToolTip(_dtip)
        self.denoise_strength = 0.90
        str_row.addWidget(self.denoise_strength_label)
        str_row.addWidget(self.denoise_strength_btn)
        str_row.addStretch(1)
        opts_l.addLayout(str_row)

        gpu_row = QHBoxLayout()
        gpu_row.setContentsMargins(19, 0, 0, 0)
        self.denoise_gpu_checkbox = QCheckBox(self.tr("Use GPU"))
        self.denoise_gpu_checkbox.setChecked(True)
        self.denoise_gpu_checkbox.setStyleSheet("font-size:11px;")
        self.denoise_gpu_checkbox.setToolTip(self.tr("Uncheck to force CPU denoising (slower but avoids GPU memory issues)"))
        gpu_row.addWidget(self.denoise_gpu_checkbox)
        gpu_row.addStretch(1)
        opts_l.addLayout(gpu_row)

        # wire enable/disable
        def _sync_denoise(checked):
            self.denoise_strength_btn.setEnabled(checked)
            self.denoise_strength_label.setEnabled(checked)
            self.denoise_gpu_checkbox.setEnabled(checked)
        self.denoise_checkbox.toggled.connect(_sync_denoise)
        _sync_denoise(True)

        # separator
        sep2 = QWidget(); sep2.setFixedHeight(1)
        sep2.setStyleSheet("background: palette(mid);")
        opts_l.addWidget(sep2)
        opts_l.addSpacing(2)

        self.stretch_checkbox = QCheckBox(self.tr("Auto-stretch"))
        self.stretch_checkbox.setChecked(True)
        self.stretch_checkbox.setToolTip(self.tr(
            "Stretch the linear result to non-linear. "
            "When unchecked, always outputs linear regardless of the output linear checkbox."
        ))
        opts_l.addWidget(self.stretch_checkbox)

        # stretch sub-options widget (indented, disabled when stretch off)
        self.stretch_subopts = QWidget()
        sub_l = QVBoxLayout(self.stretch_subopts)
        sub_l.setContentsMargins(19, 0, 0, 0)
        sub_l.setSpacing(2)

        self.median_sub_checkbox = QCheckBox(self.tr("Median background subtract"))
        self.median_sub_checkbox.setChecked(True)
        self.median_sub_checkbox.setToolTip(self.tr(
            "Subtracts 0.7× the median after the stretch, for a darker, cleaner background. "
            "Uncheck to keep more faint signal."
        ))
        sub_l.addWidget(self.median_sub_checkbox)

        self.curves_checkbox = QCheckBox(self.tr("Curves boost"))
        self.curves_checkbox.setChecked(False)
        self.curves_checkbox.setToolTip(self.tr("Applies a gentle S-curve boost after stretching."))
        sub_l.addWidget(self.curves_checkbox)

        self.no_black_clip_checkbox = QCheckBox(self.tr("No black clip"))
        self.no_black_clip_checkbox.setChecked(True)
        self.no_black_clip_checkbox.setToolTip(self.tr(
            "Uses image minimum as black point instead of median − σ. "
            "Preserves faint background signal."
        ))
        sub_l.addWidget(self.no_black_clip_checkbox)
        sub_l.addStretch(1)

        opts_l.addWidget(self.stretch_subopts)

        def _sync_stretch(checked):
            self.stretch_subopts.setEnabled(checked)
        self.stretch_checkbox.toggled.connect(_sync_stretch)
        _sync_stretch(True)

        # separator
        sep3 = QWidget(); sep3.setFixedHeight(1)
        sep3.setStyleSheet("background: palette(mid);")
        opts_l.addWidget(sep3)
        opts_l.addSpacing(2)

        self.target_stars = AUTO_STARS_DEFAULT

        # Star detection target. Q used to sit beside this behind an
        # "Advanced" disclosure; it is set in the Q Preview dialog now, and
        # one control does not need hiding.
        thr_row = QHBoxLayout()
        thr_row.setContentsMargins(0, 0, 0, 0)
        thr_row.setSpacing(6)
        self.threshold_label = QLabel(self.tr("WB star target"))
        self.threshold_label.setStyleSheet("font-size:11px;")
        self.threshold_btn = QPushButton(str(self.target_stars))
        self.threshold_btn.setFixedWidth(52)
        self.threshold_btn.setStyleSheet("font-size:11px; padding:1px 4px;")
        self.threshold_btn.clicked.connect(self._change_target_stars)
        _ladder = " → ".join(f"{v:g}" for v in AUTO_SIGMA_LADDER)
        _tip = self.tr(
            "How many stars the white-balance fit aims to work from.\n\n"
            "Detection sigma is not fixed: SEP is run down the ladder\n"
            "σ = {0} and the first rung that finds at least this\n"
            "many stars is the one used. If no rung reaches it, the most\n"
            "sensitive one is used.\n\n"
            "Raise it for a tighter fit on rich fields; lower it if a\n"
            "sparse field is driving detection down into the noise."
        ).format(_ladder)
        self.threshold_label.setToolTip(_tip)
        self.threshold_btn.setToolTip(_tip)
        thr_row.addWidget(self.threshold_label)
        thr_row.addWidget(self.threshold_btn)
        thr_row.addStretch(1)
        opts_l.addLayout(thr_row)
        opts_l.addStretch(1)

        opts_group.setLayout(opts_l)
        mid_col.addWidget(opts_group, 1)

        # ── WB Diagnostics (right column) ────────────────────────────────────


        # ── Assemble top columns ──────────────────────────────────────────────
        top_cols.addWidget(nb_group, 2)

        mid_widget = QWidget()
        mid_widget.setLayout(mid_col)
        top_cols.addWidget(mid_widget, 2)

        # ── Bottom row ────────────────────────────────────────────────────────
        bottom_row = QHBoxLayout()
        self.execute_button = QPushButton(self.tr("Execute"))
        self.execute_button.setToolTip(self.tr(
            "Calibrate each loaded NB image against its Continuum image, then open the Q Preview, where "
            "you tune the subtraction and accept it. Needs an NB image plus its matching Continuum image."))
        # Only a click asks about Gaia XP; programmatic runs never prompt.
        self.execute_button.clicked.connect(lambda _=False: self.startContinuumSubtraction(ask_gaia=True))
        self.clear_button = QPushButton(self.tr("Clear Images"))
        self.clear_button.setToolTip(self.tr("Empty every slot. The open images themselves are not changed."))
        self.clear_button.clicked.connect(self.clear_loaded_images)

        self.btn_reset = make_reset_button(self)
        self.btn_reset.clicked.connect(self._reset_to_factory)

        self.fill_button = QPushButton(self.tr("Fill from Open Images"))
        self.fill_button.setToolTip(self.tr(
            "Load open images into the empty slots their metadata points at: "
            "the filter keyword says Ha, SII, OIII, R, G or B (a colour image "
            "goes to OSC, a dual-band one to HaO3/S2O3); the file name is read "
            "only when there is no filter keyword. Images whose stars were "
            "removed in SASpro (StarNet, Dark Star, SyQon, StarXTerminator) "
            "go into the starless rows. Only one image per slot and one image "
            "size; anything ambiguous is left for you. Stars-only images are left out."))
        self.fill_button.clicked.connect(lambda: self.autofill_from_open_docs(announce=True))

        self.starless_button = QPushButton(self.tr("Make Starless Images"))
        self.starless_button.setToolTip(self.tr(
            "Runs Dark Star on every loaded star-filled image that has no starless one yet, and puts the "
            "results in the +starless rows, on the same linear scale. It uses the Cosmic Clarity 5 models "
            "when they are installed, else the free AI4 ones. The images you loaded are not changed, and "
            "no new windows open."))
        self.starless_button.clicked.connect(lambda _=False: self._make_starless_clicked())

        bottom_row.addWidget(self.execute_button)
        bottom_row.addWidget(self.btn_reset)
        bottom_row.addWidget(self.clear_button)
        bottom_row.addWidget(self.fill_button)
        bottom_row.addWidget(self.starless_button)
        bottom_row.addWidget(self.spinnerLabel)
        bottom_row.addStretch(1)
        # In bottom_row, after clear_button:
        self.wb_diag_button = QPushButton(self.tr("WB Diagnostics…"))
        self.wb_diag_button.clicked.connect(self._show_wb_diagnostics)
        self.wb_diag_button.setEnabled(False)  # enabled after first result
        self.wb_diag_button.setToolTip(self.tr(
            "Show the calibration plots and fit numbers for each filter. They open by themselves beside "
            "the Q Preview; this brings them back once a calibration has run."))
        bottom_row.addWidget(self.wb_diag_button)
        main_layout.addLayout(top_cols)
        main_layout.addLayout(bottom_row)
        # its own row, the window's whole width: between the buttons a message was cut off
        main_layout.addWidget(self.statusLabel)
        self._slot_boxes = (nb_group, cont_group)      # locked while Dark Star runs

        # Grip + help: their own row at the bottom
        from setiastro.saspro.shortcuts import ShortcutGrip
        self.btn_help = make_help_button("continuum_subtract", self)
        grip_row = QHBoxLayout()
        grip_row.setContentsMargins(0, 0, 0, 0)
        grip_row.addWidget(ShortcutGrip("contsub", self))
        grip_row.addStretch(1)
        grip_row.addWidget(self.btn_help)
        main_layout.addLayout(grip_row)
        self.setLayout(main_layout)
        self.installEventFilter(self)

        for _cb in (self.linear_output_checkbox, self.denoise_checkbox,
                    self.denoise_gpu_checkbox, self.stretch_checkbox,
                    self.median_sub_checkbox, self.curves_checkbox,
                    self.no_black_clip_checkbox, self.per_star_checkbox):
            _cb.toggled.connect(lambda _=False: self._save_settings())
        for _cmb in (self.calib_method_combo, self.continuum_type_combo):
            _cmb.currentIndexChanged.connect(self._on_calib_changed)
        self._sync_calib_controls()
        self._refresh_filters_summary()

    # ── calibration controls ─────────────────────────────────────────────
    def _calib_method(self) -> str:
        return self.calib_method_combo.currentData() or CALIB_PHOTOMETRIC

    def _sync_calib_controls(self):
        """The classic white balance has its own star target; the
        photometric controls mean nothing to it, and vice versa."""
        photometric = self._calib_method() == CALIB_PHOTOMETRIC
        for w in (self.continuum_type_combo, self.per_star_checkbox,
                  self.filters_btn, self.filters_summary):
            w.setEnabled(photometric)
        for w in (self.threshold_label, self.threshold_btn):
            w.setEnabled(not photometric)
        self.wb_diag_button.setText(self.tr("Diagnostics…") if photometric
                                    else self.tr("WB Diagnostics…"))

    def _on_calib_changed(self, *_):
        self._sync_calib_controls()
        self._save_settings()

    @staticmethod
    def _nb_fwhm(line: str) -> float:
        try:
            v = float(QSettings().value(_SKEY + f"nb_fwhm_{line}", NB_FWHM_DEFAULT, type=float))
            return v if 0.5 <= v <= 50.0 else NB_FWHM_DEFAULT
        except Exception:
            return NB_FWHM_DEFAULT

    @staticmethod
    def _curve_names() -> dict:
        """The rig's filter curves from SFCC's keys: {"R", "G", "B", "lp": [...]}.
        No sensor curve: manufacturer QE curves are not trustworthy, and
        across one filter's passband the fit's colour term measures the
        system's own response instead (see continuum_calibration.load_curves)."""
        s = QSettings()
        def v(k):
            x = s.value(k, "(None)")
            return str(x) if x else "(None)"
        return {"R": v("SFCC/RFilter"), "G": v("SFCC/GFilter"), "B": v("SFCC/BFilter"),
                "lp": [v("SFCC/LPFilter"), v("SFCC/LPFilter2")]}

    @staticmethod
    def _curve_paths() -> list:
        """User curves first, then the shipped library -- SFCC's order."""
        paths = []
        try:
            from PyQt6.QtCore import QStandardPaths
            app_data = QStandardPaths.writableLocation(
                QStandardPaths.StandardLocation.AppDataLocation)
            p = os.path.join(app_data, "usercustomcurves.fits")
            if os.path.exists(p):
                paths.append(p)
        except Exception:
            pass
        try:
            from setiastro.saspro.resources import get_resources
            p = get_resources().SASP_DATA
            if p and os.path.exists(p):
                paths.append(p)
        except Exception:
            pass
        return paths

    def _header_for(self, line: str):
        """The header to take a plate solution from for one NB line: its own
        frame first, then the composite it came from, then its continuum.
        The frames are registered, so any solved one describes them all."""
        order = {"Ha":   ("Ha", "HaO3", "Red", "OSC"),
                 "SII":  ("SII", "S2O3", "Red", "OSC"),
                 "OIII": ("OIII", "HaO3", "S2O3", "Green", "Blue", "OSC")}.get(line, (line,))
        hs = getattr(self, "_headers", {}) or {}
        for key in order:
            if _ccal.wcs_from_header(hs.get(key)) is not None:
                return hs[key]
        for h in hs.values():
            if _ccal.wcs_from_header(h) is not None:
                return h
        return self.original_header

    def _result_header(self, filt: str):
        """The header for one result document ("Ha", "OIII (starless)", ...):
        a copy of its own NB image's, the starless one for a starless result.
        Results used to share the header of whichever image was loaded last,
        so a starless continuum loaded after the NB image put its cards
        (Siril's FILTER = Starless, no plate solution) on every result.
        FILTER names the line unless it already did; STARLESS is set on the
        starless results and taken off the others."""
        line = filt.replace(" (starless)", "")
        starless = filt != line
        keys = {"Ha": ("Ha", "HaO3"), "SII": ("SII", "S2O3"),
                "OIII": ("OIII", "HaO3", "S2O3")}.get(line, (line,))
        hs = getattr(self, "_headers", {}) or {}
        order = ([k + " (Starless)" for k in keys] if starless else []) + list(keys)
        h = next((hs[k] for k in order if hs.get(k) is not None), None)
        if h is None:
            h = self._header_for(line)
        try:
            from astropy.io import fits
            if not isinstance(h, fits.Header):
                return h
            from setiastro.saspro.nb_filter_names import classify_filter_name
            h = h.copy()
            if self._CLASS_SLOT.get(classify_filter_name(str(h.get("FILTER", "")))) != line:
                h["FILTER"] = line
            if starless:
                h["STARLESS"] = (True, "starless Continuum Subtraction result")
            elif "STARLESS" in h:
                del h["STARLESS"]
        except Exception as e:
            print(f"[ContSub] result header for {filt} left as loaded: {e}")
        return h

    def _refresh_filters_summary(self):
        c = self._curve_names()
        def short(n):
            return "—" if not n or n == "(None)" else n.replace("_", " ")
        nb = " · ".join(f"{ln} {self._nb_fwhm(ln):g} nm" for ln in ("Ha", "SII", "OIII"))
        self.filters_summary.setText(
            f"R {short(c['R'])} · G {short(c['G'])} · B {short(c['B'])}\n{nb}")

    def _edit_filters(self):
        """Broadband filter curves (SFCC's keys, so both tools agree) and the
        narrowband filter widths. No sensor curve: see _curve_names."""
        from PyQt6.QtWidgets import QDoubleSpinBox, QFormLayout, QDialogButtonBox
        filters = []
        try:
            from setiastro.saspro.sfcc import _sasp_tables
            for p in self._curve_paths():
                for key, t in _sasp_tables(p).items():
                    name = str(t.get("extname") or key)
                    if t.get("ctype") == "FILTER" and name not in filters:
                        filters.append(name)
        except Exception as e:
            QMessageBox.warning(self, self.tr("Filters"),
                                self.tr("Could not read the curve library:\n{0}").format(e))
            return
        cur = self._curve_names()
        dlg = QDialog(self)
        dlg.setWindowTitle(self.tr("Filters for Gaia XP calibration"))
        form = QFormLayout(dlg)
        note = QLabel(self.tr(
            "Filter curves are shared with SFCC. No sensor curve is used: the "
            "Gaia fit measures your system's own response across each filter. "
            "Only the Gaia XP prediction uses the filter curves; one that does "
            "not match your filter shows up as a large colour term in "
            "Diagnostics. Without a curve, a typical passband is assumed."))
        note.setWordWrap(True)
        note.setStyleSheet("font-size:10px; color: palette(placeholderText);")
        form.addRow(note)

        def combo(items, current):
            cb = QComboBox()
            cb.addItem("(None)")
            cb.addItems(sorted(items, key=str.upper))
            i = cb.findText(current)
            cb.setCurrentIndex(i if i >= 0 else 0)
            return cb
        r_cb, g_cb, b_cb = (combo(filters, cur[k]) for k in ("R", "G", "B"))
        lp_cb = combo(filters, cur["lp"][0])
        form.addRow(self.tr("Red filter"), r_cb)
        form.addRow(self.tr("Green filter"), g_cb)
        form.addRow(self.tr("Blue filter"), b_cb)
        form.addRow(self.tr("LP / UV-IR filter"), lp_cb)
        lp_cb.setToolTip(self.tr("A light-pollution or UV/IR-cut filter used with the broadband filters, if any."))
        spins = {}
        for ln in ("Ha", "SII", "OIII"):
            sp = QDoubleSpinBox()
            sp.setRange(0.5, 50.0)
            sp.setDecimals(1)
            sp.setSingleStep(0.5)
            sp.setSuffix(" nm")
            sp.setValue(self._nb_fwhm(ln))
            sp.setToolTip(self.tr(
                "Bandwidth (FWHM) of your {0} filter in nm, from its spec sheet, for the Gaia XP "
                "prediction.").format(ln))
            spins[ln] = sp
            form.addRow(self.tr("{0} filter width (FWHM)").format(ln), sp)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                              | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        form.addRow(bb)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            dlg.deleteLater()
            return
        s = QSettings()
        s.setValue("SFCC/RFilter", r_cb.currentText())
        s.setValue("SFCC/GFilter", g_cb.currentText())
        s.setValue("SFCC/BFilter", b_cb.currentText())
        s.setValue("SFCC/LPFilter", lp_cb.currentText())
        for ln, sp in spins.items():
            s.setValue(_SKEY + f"nb_fwhm_{ln}", float(sp.value()))
        dlg.deleteLater()
        self._refresh_filters_summary()

    # ── settings persistence ─────────────────────────────────────────────
    #
    # Every option in this panel is a per-user preference, not a per-image
    # one, so the tool comes back up the way it was left rather than at the
    # defaults. The checkboxes save on toggle; the three value controls save
    # in their own handlers; geometry and the Advanced disclosure save on
    # close.
    _OPT_CHECKS = (
        ("linear_output", "linear_output_checkbox"),
        ("denoise",       "denoise_checkbox"),
        ("denoise_gpu",   "denoise_gpu_checkbox"),
        ("stretch",       "stretch_checkbox"),
        ("median_sub",    "median_sub_checkbox"),
        ("curves",        "curves_checkbox"),
        ("no_black_clip", "no_black_clip_checkbox"),
        ("per_star",      "per_star_checkbox"),
    )
    _OPT_COMBOS = (
        ("calib_method",   "calib_method_combo"),
        ("continuum_type", "continuum_type_combo"),
    )

    def _load_settings(self):
        s = QSettings()
        self._loading_settings = True
        try:
            for key, attr in self._OPT_CHECKS:
                cb = getattr(self, attr, None)
                if cb is None:
                    continue
                # setChecked fires toggled, which runs the enable/disable
                # sync for the denoise and stretch sub-options.
                cb.setChecked(bool(s.value(_SKEY + key, cb.isChecked(),
                                           type=bool)))
            for key, attr in self._OPT_COMBOS:
                cmb = getattr(self, attr, None)
                if cmb is None:
                    continue
                i = cmb.findData(s.value(_SKEY + key, cmb.currentData()))
                if i >= 0:
                    cmb.setCurrentIndex(i)
            self._sync_calib_controls()

            self.denoise_strength = float(
                s.value(_SKEY + "denoise_strength", self.denoise_strength,
                        type=float))
            self.denoise_strength_btn.setText(f"{self.denoise_strength:.2f}")

            self.target_stars = int(
                s.value(_SKEY + "target_stars", self.target_stars, type=int))
            self.threshold_btn.setText(str(self.target_stars))

            geom = s.value(_SKEY + "geometry", None)
            if geom is not None:
                try:
                    self.restoreGeometry(geom)
                except Exception:
                    pass
        except Exception:
            # A corrupt or half-written settings store must not stop the
            # tool from opening -- the defaults are already in place.
            pass
        finally:
            self._loading_settings = False

    def _reset_to_factory(self):
        """Every processing option back to its factory default. The loaded
        NB images and Continuum images stay."""
        if not self.execute_button.isEnabled():
            return                      # a run is in progress
        restore_controls(self._factory)   # the checkboxes save on toggle
        self.denoise_strength, self.target_stars = self._factory_values
        self.denoise_strength_btn.setText(f"{self.denoise_strength:.2f}")
        self.threshold_btn.setText(str(self.target_stars))
        self._save_settings()

    def _save_settings(self):
        if getattr(self, "_loading_settings", False):
            return
        try:
            s = QSettings()
            for key, attr in self._OPT_CHECKS:
                cb = getattr(self, attr, None)
                if cb is not None:
                    s.setValue(_SKEY + key, bool(cb.isChecked()))
            for key, attr in self._OPT_COMBOS:
                cmb = getattr(self, attr, None)
                if cmb is not None and cmb.currentData() is not None:
                    s.setValue(_SKEY + key, str(cmb.currentData()))
            s.setValue(_SKEY + "denoise_strength", float(self.denoise_strength))
            s.setValue(_SKEY + "target_stars", int(self.target_stars))
        except Exception:
            pass

    def _apply_loaded_image(self, channel: str, image, header, bit_depth, is_mono, name_or_path,
                            source=None):
        """Common handler after loading from either View or File. `source` is
        the open document or the file path the image came from."""
        label_text = str(name_or_path) if name_or_path else self.tr("From View")
        try:
            if isinstance(name_or_path, str) and os.path.isabs(name_or_path):
                label_text = os.path.basename(name_or_path)
        except Exception:
            pass

        is_starless = "(Starless)" in channel
        base = channel.replace(" (Starless)", "")
        self._from_composite.discard(channel)
        self._stars_only_waived.discard(channel)

        if base == "Ha":
            if is_starless:
                self.ha_starless_image = image
                self.haStarlessLabel.setText(label_text)
            else:
                self.ha_image = image
                self.haLabel.setText(label_text)

        elif base == "SII":
            if is_starless:
                self.sii_starless_image = image
                self.siiStarlessLabel.setText(label_text)
            else:
                self.sii_image = image
                self.siiLabel.setText(label_text)

        elif base == "OIII":
            if is_starless:
                self.oiii_starless_image = image
                self.oiiiStarlessLabel.setText(label_text)
            else:
                self.oiii_image = image
                self.oiiiLabel.setText(label_text)

        elif base == "Red":
            if is_starless:
                self.red_starless_image = image
                self.redStarlessLabel.setText(label_text)
            else:
                self.red_image = image
                self.redLabel.setText(label_text)

        elif base == "Green":
            if is_starless:
                self.green_starless_image = image
                self.greenStarlessLabel.setText(label_text)
            else:
                self.green_image = image
                self.greenLabel.setText(label_text)

        elif base == "Blue":
            if is_starless:
                self.blue_starless_image = image
                self.blueStarlessLabel.setText(label_text)
            else:
                self.blue_image = image
                self.blueLabel.setText(label_text)

        elif base == "OSC":
            if is_starless:
                self.osc_starless_image = image
                self.oscStarlessLabel.setText(label_text)
            else:
                self.osc_image = image
                self.oscLabel.setText(label_text)

        elif base == "HaO3":
            if not (isinstance(image, np.ndarray) and image.ndim == 3 and image.shape[2] >= 2):
                self._offer_mono_for_composite(channel, "Ha", image, header, bit_depth,
                                               is_mono, name_or_path, source)
                return
            if is_starless:
                self.hao3_starless_image = image
                self.hao3StarlessLabel.setText(label_text)
            else:
                self.hao3_image = image
                self.hao3Label.setText(label_text)

            img32 = image.astype(np.float32, copy=False)
            ha_from_r = img32[..., 0]
            o3_from_g = img32[..., 1]

            if is_starless:
                self.ha_starless_image = ha_from_r
                self._from_composite.add("Ha (Starless)")
                self.haStarlessLabel.setText(self.tr("{0} [R → Ha (starless)]").format(label_text))
                self._o3_from_hao3_starless = o3_from_g
                self._update_oiii_from_composites(starless=True)
            else:
                self.ha_image = ha_from_r
                self._from_composite.add("Ha")
                self.haLabel.setText(self.tr("{0} [R → Ha]").format(label_text))
                self._o3_from_hao3 = o3_from_g
                self._update_oiii_from_composites(starless=False)

        elif base == "S2O3":
            if not (isinstance(image, np.ndarray) and image.ndim == 3 and image.shape[2] >= 2):
                self._offer_mono_for_composite(channel, "SII", image, header, bit_depth,
                                               is_mono, name_or_path, source)
                return
            if is_starless:
                self.s2o3_starless_image = image
                self.s2o3StarlessLabel.setText(label_text)
            else:
                self.s2o3_image = image
                self.s2o3Label.setText(label_text)

            img32 = image.astype(np.float32, copy=False)
            s2_from_r = img32[..., 0]
            o3_from_g = img32[..., 1]

            if is_starless:
                self.sii_starless_image = s2_from_r
                self._from_composite.add("SII (Starless)")
                self.siiStarlessLabel.setText(self.tr("{0} [R → SII (starless)]").format(label_text))
                self._o3_from_s2o3_starless = o3_from_g
                self._update_oiii_from_composites(starless=True)
            else:
                self.sii_image = s2_from_r
                self._from_composite.add("SII")
                self.siiLabel.setText(self.tr("{0} [R → SII]").format(label_text))
                self._o3_from_s2o3 = o3_from_g
                self._update_oiii_from_composites(starless=False)

        else:
            QMessageBox.critical(self, self.tr("Error"), self.tr("Unknown channel '{0}'.").format(channel))
            return

        self.original_header = header
        self.is_mono         = is_mono
        if header is not None:
            # the starless ones too: a starless result takes its own (_result_header)
            self._headers[channel] = header
        self._sources[channel] = source
        self._gaia_waived.discard("no_wcs")     # a new image: ask about it again

    def _load_from_view(self, channel: str, doc=None):
        """View on a row; `doc` is a view dropped on the row, taken as if
        picked from the list."""
        self._picked_doc = None
        result = self.loadImageFromView(channel) if doc is None else self._result_from_view_doc(doc)
        if result:
            # the open image picked; a File load chosen from the no-images
            # prompt gives its path instead
            src = self._picked_doc
            if src is None and isinstance(result[4], str) and os.path.isfile(result[4]):
                src = result[4]
            self._load_checked(channel, result, src)

    def _load_from_file(self, channel: str):
        result = self.loadImageFromFile(channel)
        if result:
            self._load_checked(channel, result, result[4])

    def _load_checked(self, channel: str, result, source):
        """Put an image the user picked into its slot, unless it is a stars-only
        one: say so first."""
        if not self._is_stars_only(result[0], source, result[4]):
            self._apply_loaded_image(channel, *result, source=source)
            return
        name = os.path.basename(str(result[4] or "")) or self.tr("This image")
        print(f"[ContSub] {channel}: {name} looks like a stars-only image")
        from setiastro.saspro.widgets.action_prompt import Action, ask_action
        actions = [Action("file", self.tr("Load from File…"), "neutral",
                          self.tr("Pick the right image from disk."))]
        if len(self._iter_open_docs()) > 1:
            actions.insert(0, Action("view", self.tr("Pick Another Open Image"), "recommended",
                                     self.tr("Choose the right one from the images open in SASpro.")))
        actions.append(Action("go", self.tr("Use It Anyway"), "risky",
                              self.tr("Only if this is not a stars-only image.")))
        choice = ask_action(
            self, self.tr("That Is a Stars-Only Image"),
            self.tr("{0} looks like a stars-only image: just the stars, with no sky or nebula behind "
                    "them.").format(name) + "\n\n" + self._stars_only_rule(),
            actions, icon="error", cancel_label=self.tr("Don't Load It"))
        if choice == "view":
            self._load_from_view(channel)
        elif choice == "file":
            self._load_from_file(channel)
        elif choice == "go":
            self._apply_loaded_image(channel, *result, source=source)
            self._stars_only_waived.add(channel)

    def _stars_only_rule(self) -> str:
        return self.tr("Stars-only images are never used here. Load these instead:\n"
                       "• Main row: your normal image with its stars in it, from before any star removal.\n"
                       "• +starless row: that same image with its stars removed. If you don't have one, "
                       "leave it empty and click Make Starless Images.")

    def _is_stars_only(self, image, source=None, *names) -> bool:
        """True when an image is the layer a star remover took out. `source`: the
        open document or the file path it came from."""
        from setiastro.saspro.imageops.stars_only import looks_stars_only, name_says_stars_only
        md = getattr(source, "metadata", None) or {}
        if not isinstance(source, str) and source is not None:
            names += (md.get("source"), os.path.basename(str(md.get("file_path") or "").split("::")[0]))
        return looks_stars_only(image, named=name_says_stars_only(source if isinstance(source, str) else "", *names))

    def _stars_only_slots(self):
        """The loaded slots that hold a stars-only image, in row order, without the
        ones the user chose to keep."""
        memo, bad = {}, []
        for starless in ("", " (Starless)"):
            for slot in self._SLOT_ATTR:
                key = slot + starless
                img = self._slot_image(key)
                if img is None or key in self._stars_only_waived or key in self._from_composite:
                    continue
                if id(img) not in memo:
                    memo[id(img)] = self._is_stars_only(img, self._sources.get(key), self._slot_label(key).text())
                if memo[id(img)]:
                    bad.append(key)
        return bad

    def _stars_only_ok(self) -> bool:
        """Execute and Make Starless Images: True when no slot holds a stars-only
        image, or the user keeps them. False = taken out, or cancelled."""
        bad = self._stars_only_slots()
        if not bad:
            return True
        lines = ["• " + self.tr("{0}: {1}").format(k.replace("(Starless)", "(starless)"), self._slot_label(k).text())
                 for k in bad]
        print("[ContSub] stars-only images loaded in: " + ", ".join(bad))
        from setiastro.saspro.widgets.action_prompt import Action, ask_action
        choice = ask_action(
            self, self.tr("Stars-Only Images Loaded"),
            self.tr("These look like stars-only images: just the stars, with no sky or nebula behind "
                    "them.") + "\n\n" + "\n".join(lines) + "\n\n" + self._stars_only_rule(),
            [Action("drop", self.tr("Take Them Out"), "recommended",
                    self.tr("Empties those rows so you can load the right images. Nothing runs yet.")),
             Action("go", self.tr("Use Them Anyway"), "risky",
                    self.tr("Only if they are not stars-only images."))],
            icon="error")
        if choice == "go":
            self._stars_only_waived.update(bad)
            return True
        if choice == "drop":
            for k in bad:
                self._empty_slot(k)
            msg = self.tr("Stars-only images taken out. Load your normal images, stars and all, in: {0}.").format(
                ", ".join(k.replace("(Starless)", "(starless)") for k in bad))
            self.statusLabel.setText(msg)
            from setiastro.saspro.widgets.guide_hint import point_at
            point_at(self._slot_label(bad[0]), msg)
        return False

    def _slot_label(self, key: str):
        slot = key.replace(" (Starless)", "")
        attr = self._SLOT_ATTR[slot].replace("_image", "")
        return getattr(self, attr + ("StarlessLabel" if "(Starless)" in key else "Label"))

    def _empty_texts(self) -> dict:
        """What each slot's label says when it is empty."""
        return {
            "Ha": self.tr("No Ha"), "SII": self.tr("No SII"), "OIII": self.tr("No OIII"),
            "HaO3": self.tr("No HaO3"), "S2O3": self.tr("No S2O3"),
            "Red": self.tr("No Red"), "Green": self.tr("No Green"), "Blue": self.tr("No Blue"),
            "OSC": self.tr("No OSC"),
            "Ha (Starless)": self.tr("No Ha (starless)"), "SII (Starless)": self.tr("No SII (starless)"),
            "OIII (Starless)": self.tr("No OIII (starless)"),
            "HaO3 (Starless)": self.tr("No HaO3 (starless)"), "S2O3 (Starless)": self.tr("No S2O3 (starless)"),
            "Red (Starless)": self.tr("No Red (starless)"), "Green (Starless)": self.tr("No Green (starless)"),
            "Blue (Starless)": self.tr("No Blue (starless)"), "OSC (Starless)": self.tr("No OSC (starless)"),
        }

    def _empty_slot(self, key: str):
        """Empty one slot; a composite takes the lines it filled with it."""
        slot, starless = key.replace(" (Starless)", ""), "(Starless)" in key
        sl = "_starless" if starless else ""
        keys = [key]
        if slot in ("HaO3", "S2O3"):
            end = " (Starless)" if starless else ""
            keys += [k for k in (("Ha" if slot == "HaO3" else "SII") + end, "OIII" + end)
                     if k in self._from_composite]
            setattr(self, f"_o3_from_{slot.lower()}{sl}", None)
        for k in keys:
            s = k.replace(" (Starless)", "")
            attr = self._SLOT_ATTR[s]
            setattr(self, attr.replace("_image", "_starless_image") if starless else attr, None)
            self._slot_label(k).setText(self._empty_texts()[k])
            self._from_composite.discard(k)
            self._stars_only_waived.discard(k)
            self._sources.pop(k, None)
            self._headers.pop(k, None)
        if len(keys) > 1 and keys[-1].startswith("OIII"):
            self._update_oiii_from_composites(starless)      # the other composite's OIII, if it is loaded

    # ── making the starless images here ──────────────────────────────────
    def _starless_jobs(self):
        """(slot, channels, headers) for every loaded star-filled image that will be
        used and has no starless one: the composites first, so a line's own image
        replaces the one split from a composite, as when loading."""
        nb = [s for s in ("Ha", "SII", "OIII") if self._slot_image(s) is not None]
        red, green = (not nb or "Ha" in nb or "SII" in nb), (not nb or "OIII" in nb)
        mono = {"Red": red, "Green": green, "Blue": green}
        solved = self._header_for("")                        # registered frames: one solution serves them all
        jobs = []
        for slot in ("HaO3", "S2O3", "Ha", "SII", "OIII", "Red", "Green", "Blue", "OSC"):
            img = self._slot_image(slot)
            if img is None or slot in self._from_composite or not mono.get(slot, True):
                continue
            a = np.asarray(img)
            if slot in ("HaO3", "S2O3"):
                lines = ("Ha" if slot == "HaO3" else "SII", "OIII")
                if all(not self._slot_empty(s, True) for s in lines):
                    continue
                planes = [a[..., 0], a[..., 1]]
            elif not self._slot_empty(slot, True):
                continue
            elif slot == "OSC":
                used = ((red and self.red_image is None)
                        or (green and (self.green_image is None or self.blue_image is None)))
                if not used:
                    continue
                planes = [a[..., c] for c in range(min(3, a.shape[2]))] if a.ndim == 3 else [a]
            else:
                planes = [a[..., 0] if a.ndim == 3 else a]
            own = self._headers.get(slot)
            jobs.append((slot, planes, [h for h in (own, solved) if h is not None]))
        return jobs

    def _make_starless_clicked(self):
        """The Make Starless Images button; while it runs the button stops it."""
        from setiastro.saspro.thread_keeper import thread_running
        if thread_running(self._starless_maker):
            self._starless_maker.requestInterruption()
            self.starless_button.setEnabled(False)
            self.statusLabel.setText(self.tr("Stopping Dark Star…"))
            return
        if self._stars_only_ok():
            self._make_starless()

    def _make_starless(self, then=None) -> bool:
        """Start Dark Star for the empty +starless rows; `then` runs after every one
        of them was made. False when there is nothing to do or no model to do it with."""
        from setiastro.saspro.widgets.guide_hint import point_at
        jobs = self._starless_jobs()
        if not jobs:
            loaded = any(self._slot_image(s) is not None for s in self._SLOT_ATTR)
            msg = (self.tr("Every loaded image already has a starless one.") if loaded else
                   self.tr("Load your normal star-filled images first. Dark Star makes the starless ones from them."))
            self.statusLabel.setText(msg)
            point_at(self.starless_button if loaded else self.haLabel, msg)
            return False
        from setiastro.saspro.remove_stars import darkstar_models_ready, _ensure_darkstar_model_available
        models = darkstar_models_ready()
        if not models:
            if not _ensure_darkstar_model_available(self):       # offers the download
                return False
            models = "AI4"
        from setiastro.saspro.thread_keeper import start_owned_thread
        t = _StarlessMaker(jobs, models)
        self._starless_then = then
        t.step.connect(self._on_starless_step)
        t.made.connect(self._on_starless_made)
        t.ended.connect(self._on_starless_ended)
        self._starless_maker = t
        self._set_starless_running(True)
        start_owned_thread(t)
        return True

    def _set_starless_running(self, on: bool):
        for w in (*self._slot_boxes, self.execute_button, self.clear_button, self.fill_button):
            w.setEnabled(not on)
        self.starless_button.setEnabled(True)
        self.starless_button.setText(self.tr("Stop Dark Star") if on else self.tr("Make Starless Images"))

    def _on_starless_step(self, slot: str, models: str, n: int, total: int, percent: int):
        if self.starless_button.isEnabled():                     # not after Stop
            self.statusLabel.setText(self.tr("Dark Star ({0}) is removing the stars from {1} (image {2} of {3}): {4}%").format(
                models, slot, n, total, percent))

    def _on_starless_made(self, slot: str, starless, models: str):
        # A line with an image of its own keeps the starless one it has.
        keep = []
        if slot in ("HaO3", "S2O3"):
            for line in ("Ha" if slot == "HaO3" else "SII", "OIII"):
                if line not in self._from_composite and not self._slot_empty(line, True):
                    attr = self._SLOT_ATTR[line].replace("_image", "_starless_image")
                    keep.append((attr, getattr(self, attr), self._slot_label(line + " (Starless)")))
        keep = [(attr, img, lab, lab.text()) for attr, img, lab in keep]
        label = self.tr("{0}, stars removed by Dark Star").format(self._slot_label(slot).text())
        header = self._headers.get(slot)
        self._apply_loaded_image(f"{slot} (Starless)", starless, header.copy() if header is not None else None,
                                 "32-bit floating point", starless.ndim == 2, label)
        for attr, img, lab, text in keep:
            setattr(self, attr, img)
            lab.setText(text)
        print(f"[ContSub] {slot} (starless): made with Dark Star {models}")

    def _on_starless_ended(self, error: str):
        self._set_starless_running(False)
        then, self._starless_then = self._starless_then, None
        if error == "stopped":
            self.statusLabel.setText(self.tr("Dark Star stopped. The starless images it had finished are loaded."))
        elif error:
            self.statusLabel.setText(self.tr("Dark Star failed: {0}").format(error))
            QMessageBox.critical(self, self.tr("Dark Star Error"), self.tr("Dark Star failed:\n{0}").format(error))
        else:
            self.statusLabel.setText(self.tr("Starless images are in the +starless rows."))
            if then is not None:
                then()

    def _offer_mono_for_composite(self, channel, line, image, header, bit_depth, is_mono,
                                  name_or_path, source=None):
        """A one-channel image went into a two-line slot (HaO3 / S2O3, whose
        lines are its red and green channels): offer to load it as either line."""
        from setiastro.saspro.widgets.action_prompt import Action, ask_action
        comp = "HaO3" if line == "Ha" else "S2O3"
        choice = ask_action(
            self, self.tr("{0} Load").format(comp),
            self.tr("{0} takes a color image with {1} in red and OIII in green. This image has "
                    "one channel, so the two lines can't be split from it.").format(comp, line),
            [Action(line, self.tr("Load as {0}").format(line), "neutral",
                    self.tr("Puts this image in the {0} slot instead.").format(line)),
             Action("OIII", self.tr("Load as {0}").format("OIII"), "neutral",
                    self.tr("Puts this image in the {0} slot instead.").format("OIII"))])
        if choice in (line, "OIII"):
            starless = " (Starless)" if "(Starless)" in channel else ""
            self._apply_loaded_image(choice + starless, image, header, bit_depth, is_mono,
                                     name_or_path, source)

    def _change_denoise_strength(self):
        val, ok = QInputDialog.getDouble(
            self,
            self.tr("Denoise Strength"),
            self.tr("Cosmic Clarity denoise strength (0.0–1.0):"),
            self.denoise_strength,
            0.0, 1.0, 2
        )
        if ok:
            self.denoise_strength = float(val)
            self.denoise_strength_btn.setText(f"{self.denoise_strength:.2f}")
            self._save_settings()

    def _change_target_stars(self):
        val, ok = QInputDialog.getInt(
            self,
            self.tr("WB Star Detection"),
            self.tr("Stop lowering the detection σ once this many stars are found:"),
            self.target_stars,
            20, 20000, 50
        )
        if ok:
            self.target_stars = int(val)
            self.threshold_btn.setText(str(self.target_stars))
            self._save_settings()


    def _main_window(self) -> QMainWindow | None:
        # 1) explicit parent the tool may have been created with
        mw = self.parent_window
        if mw and hasattr(mw, "mdi"):
            return mw
        # 2) walk up the parent chain
        p = self.parent()
        while p is not None:
            if hasattr(p, "mdi"):
                return p  # main window
            p = p.parent()
        # 3) search top-level widgets
        for w in QApplication.topLevelWidgets():
            if hasattr(w, "mdi"):
                return w
        return None

    def _iter_open_docs(self):
        """Yield (doc, title) for all open subwindows."""
        mw = self._main_window()
        if not mw or not hasattr(mw, "mdi"):
            return []
        out = []
        for sw in mw.mdi.subWindowList():
            w = sw.widget()
            d = getattr(w, "document", None)
            if d is not None:
                out.append((d, sw.windowTitle()))
        return out


    # ── filling the slots from open images ───────────────────────────────
    # Everything comes from the document's metadata, the way DocManager keeps
    # it: the filter keyword through nb_filter_names (FILTER, FILTER1, INDI,
    # ESO; original_header, fits_header or an XISF dict), and the star-removal
    # mark apply_edit leaves. The file name / view title is read only when
    # the metadata has no filter keyword at all -- a keyword naming something
    # else (L, UV/IR) is an answer too, as in the Stacking Suite and NBExtract.
    # Siril's FILTER = Starless is the exception: a starless mark, not a filter.
    _CLASS_SLOT = {"MONO_HA": "Ha", "MONO_SII": "SII", "MONO_OIII": "OIII",
                   "DUAL_HA_OIII": "HaO3", "DUAL_SII_OIII": "S2O3"}
    _BB_SLOT = {"R": "Red", "G": "Green", "B": "Blue"}

    @staticmethod
    def _header_value(h, key):
        """A card's value from a fits.Header, a dict, or an XISF property
        dict ({'FITSKeywords': {key: [{'value': ...}]}})."""
        if h is None:
            return None
        try:
            if key in h:
                v = h[key]
                if isinstance(v, (list, tuple)):
                    v = v[0] if v else None
                if isinstance(v, dict):
                    v = v.get("value")
                return v
        except Exception:
            pass
        try:
            fk = h.get("FITSKeywords") if isinstance(h, dict) else None
            if fk and key in fk:
                e = fk[key]
                e = e[0] if isinstance(e, (list, tuple)) and e else e
                return e.get("value") if isinstance(e, dict) else e
        except Exception:
            pass
        return None

    @staticmethod
    def _doc_file_name(doc, title: str) -> str:
        """The fallback text: the file name, else the view title."""
        md = getattr(doc, "metadata", None) or {}
        name = os.path.basename(str(md.get("file_path") or "").split("::")[0])
        return name or str(title or "")

    @staticmethod
    def _doc_filter_name(md) -> str:
        """The filter keyword's value, '' when there is none: through
        nb_filter_names, then the identity keys a tool set directly."""
        from setiastro.saspro.nb_filter_names import filter_name_from_metadata
        name = str(filter_name_from_metadata(md) or "").strip()
        if not name:
            for key in ("FILTER", "FILTNAM", "FILTNAME"):
                v = md.get(key)
                if v is not None and str(v).strip():
                    return str(v).strip()
        return name

    @staticmethod
    def _is_starless_filter(name) -> bool:
        """Siril's star removal writes FILTER = Starless (Siril 1.4.5,
        2026-12-13): a starless mark, not a filter."""
        return str(name or "").strip().lower() == "starless"

    def _doc_is_starless(self, doc, title: str) -> bool:
        """Starless when a star-removal tool marked the edit (StarNet, Dark
        Star, SyQon, StarXTerminator: DocManager.apply_edit records it), when
        a saved file carries the STARLESS card it wrote or Siril's FILTER =
        Starless, and -- only as a fallback -- when the file name or title
        says 'starless'."""
        md = getattr(doc, "metadata", None) or {}
        if md.get("stars_removed"):
            return True
        for key in ("original_header", "fits_header", "header"):
            v = self._header_value(md.get(key), "STARLESS")
            if isinstance(v, str):
                v = v.strip().upper() in ("T", "TRUE", "1", "YES")
            if v:
                return True
        if self._is_starless_filter(self._doc_filter_name(md)):
            return True
        try:
            from setiastro.saspro.doc_manager import _descriptors_from_title
            for text in (self._doc_file_name(doc, title), title):
                if "starless" in _descriptors_from_title(str(text)):
                    return True
        except Exception:
            pass
        return False

    def _classify_doc(self, doc, title: str):
        """(slot, starless, nb_width_nm or None, source) for one open image,
        or None when its metadata (or, without a filter keyword, its name)
        does not say which slot it belongs in."""
        import re
        from setiastro.saspro.nb_filter_names import classify_filter_name, broadband_channel
        img = getattr(doc, "image", None)
        if not isinstance(img, np.ndarray) or img.ndim not in (2, 3):
            return None
        mono = img.ndim == 2 or img.shape[2] == 1
        md = getattr(doc, "metadata", None) or {}
        name = self._doc_filter_name(md)
        if self._is_starless_filter(name):
            name = ""               # Siril's starless mark names no filter: use the file name
        source = "keyword"
        if not name:
            name, source = self._doc_file_name(doc, title), "name"
        cls = classify_filter_name(name)
        slot = self._CLASS_SLOT.get(cls)
        if slot is None and cls == "UNKNOWN":
            slot = self._BB_SLOT.get(broadband_channel(name))
        width = None
        if slot in ("Ha", "SII", "OIII"):
            m = re.search(r"(\d+(?:[.,]\d+)?)\s*nm(?![a-z])", name, flags=re.I)
            if m:
                try:
                    w = float(m.group(1).replace(",", "."))
                    width = w if 0.5 <= w <= 30.0 else None
                except ValueError:
                    pass
        starless = self._doc_is_starless(doc, title)
        if mono:
            if slot in (None, "HaO3", "S2O3"):
                return None
            return slot, starless, width, source
        # colour image: a dual-band composite, else a broadband OSC (a
        # keyword like UV/IR or L, or none at all, says broadband)
        if slot in ("HaO3", "S2O3"):
            return slot, starless, None, source
        if slot in (None, "Red", "Green", "Blue"):
            # without a keyword it is OSC for being a colour image, not by name
            return "OSC", starless, None, ("keyword" if source == "keyword" else "colour")
        return None

    _SLOT_ATTR = {"Ha": "ha_image", "SII": "sii_image", "OIII": "oiii_image",
                  "Red": "red_image", "Green": "green_image", "Blue": "blue_image",
                  "OSC": "osc_image", "HaO3": "hao3_image", "S2O3": "s2o3_image"}

    def _slot_empty(self, slot: str, starless: bool) -> bool:
        attr = self._SLOT_ATTR[slot]
        if starless:
            attr = attr.replace("_image", "_starless_image")
        return getattr(self, attr, None) is None

    def autofill_from_open_docs(self, announce: bool = True) -> int:
        """Load open images into the empty slots their metadata points at:
        the filter keyword (the file name only when there is none) and the
        star-removal mark, which sends a starless image to a starless row.
        Only unambiguous matches, and only images of one size (the frames
        must be registered). Returns how many slots were filled."""
        seen = set()
        cands, left = {}, []
        for doc, title in self._iter_open_docs():
            base = getattr(doc, "_base_doc", None) or doc
            if getattr(base, "_roi_info", None) or getattr(doc, "_parent_doc", None) is not None:
                continue                              # a preview region, not an image
            if id(base) in seen:
                continue                              # the same image in a second view
            seen.add(id(base))
            try:
                c = self._classify_doc(base, title)
            except Exception:
                c = None
            if c is None:
                continue
            if self._is_stars_only(base.image, base, title):
                left.append(title)                    # the layer a star remover took out: never an input
                continue
            slot, starless, width, source = c
            cands.setdefault((slot, starless), []).append((base, title, width, source))
        # one candidate per slot, empty slots only
        picks = {k: v[0] for k, v in cands.items() if len(v) == 1 and self._slot_empty(*k)}
        ambiguous = sorted(f"{s}{' (starless)' if sl else ''}" for (s, sl), v in cands.items()
                           if len(v) > 1 and self._slot_empty(s, sl))
        # registered frames share one size: keep the largest same-size group
        sizes = {}
        for k, (doc, _t, _w, _s) in picks.items():
            sizes.setdefault(tuple(np.asarray(doc.image).shape[:2]), []).append(k)
        if len(sizes) > 1:
            keep = max(sizes.values(), key=len)
            picks = {k: v for k, v in picks.items() if k in keep}
        filled, by_name = [], []
        s = QSettings()
        for (slot, starless), (doc, title, width, source) in sorted(picks.items()):
            res = self._image_from_doc(doc)
            if not res:
                continue
            img, header, bd, mono, _path = res
            channel = f"{slot} (Starless)" if starless else slot
            self._apply_loaded_image(channel, img, header, bd, mono, title, source=doc)
            filled.append(f"{slot}{' (starless)' if starless else ''}")
            if source == "name":
                by_name.append(filled[-1])
            if width and slot in ("Ha", "SII", "OIII") and not s.contains(_SKEY + f"nb_fwhm_{slot}"):
                s.setValue(_SKEY + f"nb_fwhm_{slot}", float(width))
        if filled:
            self._refresh_filters_summary()
        if announce or filled or left:
            # Short: each slot already shows the image it was filled with.
            if filled:
                msg = self.tr("Filled {0} slot(s) from open images.").format(len(filled))
                if by_name:
                    msg += "  " + self.tr("By file name (no filter keyword): {0}.").format(
                        ", ".join(by_name))
            elif ambiguous or left:
                msg = ""
            elif cands:
                msg = self.tr("The slots the open images belong in are already filled.")
            else:
                msg = self.tr("No open image's filter keyword (or name) matched an empty slot.")
            if ambiguous:
                msg += "  " + self.tr("More than one image for: {0}.").format(", ".join(ambiguous))
            if left:
                msg += "  " + self.tr("Left out, stars-only images are not used here: {0}.").format(", ".join(left))
            self.statusLabel.setText(msg.strip())
        return len(filled)

    def clear_loaded_images(self):
        for attr in (
            "ha_image","sii_image","oiii_image","red_image","green_image","osc_image",
            "ha_starless_image","sii_starless_image","oiii_starless_image",
            "red_starless_image","green_starless_image","osc_starless_image",
            "blue_image","blue_starless_image",
            # NEW composite attrs
            "hao3_image","s2o3_image",
            "hao3_starless_image","s2o3_starless_image"
        ):
            setattr(self, attr, None)
        self._headers = {}
        self._sources = {}

        self._from_composite.clear()
        self._stars_only_waived.clear()
        for key, text in self._empty_texts().items():
            self._slot_label(key).setText(text)
        self._wb_diag_entries = []
        if hasattr(self, "wb_diag_button"):
            self.wb_diag_button.setEnabled(False)
        self._close_wb_diag()

        # NEW: clear OIII-from-composite caches
        self._o3_from_hao3 = None
        self._o3_from_s2o3 = None
        self._o3_from_hao3_starless = None
        self._o3_from_s2o3_starless = None

        self.combined_image = None
        self.statusLabel.setText(self.tr("All loaded images cleared."))


    # --- NEW: helper to combine OIII from HaO3 and S2O3 ---
    def _update_oiii_from_composites(self, starless: bool):
        """
        Average all available composite-derived green channels into a single OIII NB image.
        Only averages HaO3+S2O3 (does NOT touch any manually loaded OIII).
        """
        sources = []
        labels = []

        if starless:
            if self._o3_from_hao3_starless is not None:
                sources.append(self._o3_from_hao3_starless)
                labels.append("HaO3")
            if self._o3_from_s2o3_starless is not None:
                sources.append(self._o3_from_s2o3_starless)
                labels.append("S2O3")
        else:
            if self._o3_from_hao3 is not None:
                sources.append(self._o3_from_hao3)
                labels.append("HaO3")
            if self._o3_from_s2o3 is not None:
                sources.append(self._o3_from_s2o3)
                labels.append("S2O3")

        if not sources:
            return

        try:
            combo = np.mean(np.stack(sources, axis=0), axis=0).astype(np.float32, copy=False)
        except ValueError:
            # shape mismatch – fall back to last one
            combo = sources[-1]

        if starless:
            self.oiii_starless_image = combo
            self._from_composite.add("OIII (Starless)")
            base_label = self.tr("OIII from {0} (starless)").format("+".join(labels))
            self.oiiiStarlessLabel.setText(base_label)
        else:
            self.oiii_image = combo
            self._from_composite.add("OIII")
            base_label = self.tr("OIII from {0}").format("+".join(labels))
            self.oiiiLabel.setText(base_label)


    def _collect_open_documents(self):
        # kept for compatibility with callers; returns only docs
        return [d for d, _ in self._iter_open_docs()]

    def _select_document_via_dropdown(self, title: str):
        items = self._iter_open_docs()
        if not items:
            QMessageBox.information(self, self.tr("Select View — {0}").format(title),
                                    self.tr("No images are open. Open one first (File > Open, or drag a file "
                                            "onto SASpro), or click File on this row to load it from disk."))
            return None

        # default to active view if present
        mw = self._main_window()
        active_doc = None
        if mw and mw.mdi.activeSubWindow():
            active_doc = getattr(mw.mdi.activeSubWindow().widget(), "document", None)

        if len(items) == 1:
            # nothing to choose between: say which image it took
            self.statusLabel.setText(self.tr("{0}: took {1}, the only open image.").format(
                title, items[0][1]))
            return items[0][0]

        names = [t for _, t in items]
        default_index = next((i for i, (d, _) in enumerate(items) if d is active_doc), 0)

        choice, ok = QInputDialog.getItem(
            self, self.tr("Select View — {0}").format(title), self.tr("Choose:"), names, default_index, False
        )
        if not ok:
            return None
        return items[names.index(choice)][0]

    def _image_from_doc(self, doc):
        """(np.ndarray, header, bit_depth, is_mono, file_path) from an ImageDocument."""
        arr = getattr(doc, "image", None)
        if arr is None:
            QMessageBox.warning(self, self.tr("No image"), self.tr("Selected view has no image."))
            return None
        meta = getattr(doc, "metadata", {}) or {}
        header = meta.get("original_header") or meta.get("fits_header") or meta.get("header")
        bit_depth = meta.get("bit_depth", "Unknown")
        is_mono = False
        try:
            import numpy as np
            is_mono = isinstance(arr, np.ndarray) and (arr.ndim == 2 or (arr.ndim == 3 and arr.shape[2] == 1))
        except Exception:
            pass
        return arr, header, bit_depth, is_mono, meta.get("file_path")

    def _ask_no_open_images(self, channel: str):
        """View was clicked with no image open: offer this row's File load, or
        File > Open. Returns the chosen key, or None."""
        from setiastro.saspro.widgets.action_prompt import Action, ask_action
        choice = ask_action(
            self, self.tr("Select View — {0}").format(channel),
            self.tr("No images are open in SASpro, so there is no view to pick."),
            [Action("file", self.tr("Load from File…"), "recommended",
                    self.tr("Loads the {0} image from disk into this row, as its File button "
                            "does.").format(channel)),
             Action("open", self.tr("Open in SASpro…"), "neutral",
                    self.tr("Opens the image in SASpro (File > Open), then picks it "
                            "here."))],
            icon="info")
        if choice == "open":
            act = getattr(self._main_window(), "act_open", None)
            if act is None:
                return None
            act.trigger()
        return choice

    def loadImageFromView(self, channel: str):
        if not self._iter_open_docs():
            choice = self._ask_no_open_images(channel)
            if choice == "file":
                return self.loadImageFromFile(channel)
            if choice != "open" or not self._iter_open_docs():
                return None
        doc = self._select_document_via_dropdown(channel)
        if not doc:
            return None
        return self._result_from_view_doc(doc)

    def _result_from_view_doc(self, doc):
        """loadImageFromView's result for the open document picked."""
        self._picked_doc = doc
        res = self._image_from_doc(doc)
        if not res:
            return None

        img, header, bit_depth, is_mono, _ = res

        # Build a human-friendly name for the label (view/subwindow title)
        title = ""
        try:
            title = doc.display_name()
        except Exception:
            mw = self._main_window()
            if mw and mw.mdi.activeSubWindow():
                title = mw.mdi.activeSubWindow().windowTitle()

        # Return with the "path" field set to the title so the caller can label it
        return img, header, bit_depth, is_mono, title


    def loadImageFromFile(self, channel: str):
        file_filter = "Images (*.png *.tif *.tiff *.fits *.fit *.xisf)"
        path, _ = QFileDialog.getOpenFileName(self, self.tr("Select {0} Image").format(channel), "", file_filter)
        if not path:
            return None
        try:
            image, header, bit_depth, is_mono = legacy_load_image(path)  # ← use the alias
        except Exception as e:
            QMessageBox.critical(self, self.tr("Error"), self.tr("Failed to load {0} image:\n{1}").format(channel, e))
            return None
        return image, header, bit_depth, is_mono, path

    # ── Gaia XP check before Execute ─────────────────────────────────────
    def _slot_image(self, key: str):
        """The array in slot `key` ("Ha", "OSC (Starless)", ...)."""
        attr = self._SLOT_ATTR.get(key.replace(" (Starless)", ""))
        if attr is None:
            return None
        if "(Starless)" in key:
            attr = attr.replace("_image", "_starless_image")
        return getattr(self, attr, None)

    def _solve_candidate(self, lines):
        """(slot, open document or file path) to plate-solve for Gaia XP on
        these NB lines: the NB image first, then its composite, the Continuum
        image and OSC, then the starless ones. The frames are registered, so
        one solution serves them all (_header_for). (None, None) when no
        loaded image is still open at its loaded size, or on disk."""
        comp = {"Ha": ("HaO3",), "SII": ("S2O3",), "OIII": ("HaO3", "S2O3")}
        keys = []
        for ln in lines:
            keys += [ln, *comp.get(ln, ())]
        for ln in lines:
            keys += ["Green", "Blue"] if ln == "OIII" else ["Red"]
        keys.append("OSC")
        keys += [k + " (Starless)" for k in list(keys)] + list(self._sources)
        open_docs = [(d, getattr(d, "_base_doc", None) or d) for d, _t in self._iter_open_docs()]
        seen = set()
        for key in keys:
            if key in seen:
                continue
            seen.add(key)
            src, img = self._sources.get(key), self._slot_image(key)
            if src is None or img is None:
                continue
            if isinstance(src, str):
                if os.path.isfile(src):
                    return key, src
                continue
            if not any(src is d or src is b for d, b in open_docs):
                continue                                  # closed since it was loaded
            dimg = getattr(src, "image", None)
            if dimg is not None and np.asarray(dimg).shape[:2] == np.asarray(img).shape[:2]:
                return key, src
        return None, None

    def _doc_for_path(self, path: str):
        """The open document of a file, opening it in SASpro when it isn't."""
        want = os.path.normcase(os.path.abspath(path))
        for d, _t in self._iter_open_docs():
            b = getattr(d, "_base_doc", None) or d
            fp = str((getattr(b, "metadata", None) or {}).get("file_path") or "").split("::")[0]
            if fp and os.path.normcase(os.path.abspath(fp)) == want:
                return b
        dm = self.doc_manager
        if dm is None or not hasattr(dm, "open_path"):
            return None
        try:
            return dm.open_path(path)
        except Exception as e:
            QMessageBox.warning(self, self.tr("Open Failed"),
                                self.tr("Could not open {0}:\n\n{1}").format(os.path.basename(path), e))
            return None

    def _plate_solve_slot(self, key: str, src) -> bool:
        """Plate-solve the image slot `key` was loaded from and use its new
        header for the run. True when solved."""
        doc = self._doc_for_path(src) if isinstance(src, str) else src
        img, dimg = self._slot_image(key), getattr(doc, "image", None)
        if doc is None or img is None or dimg is None:
            return False
        if np.asarray(dimg).shape[:2] != np.asarray(img).shape[:2]:
            self.statusLabel.setText(self.tr("The opened {0} image is not the size of the loaded one, "
                                             "so its plate solution can't be used.").format(key))
            return False
        from setiastro.saspro.plate_solver import solve_doc_with_fixes
        try:
            ok = bool(solve_doc_with_fixes(self, doc, QSettings(),
                                           solve_parent=self._main_window() or self))
        except Exception as e:
            QMessageBox.warning(self, self.tr("Plate Solve Failed"),
                                self.tr("The Plate Solver could not solve this image:\n\n{0}").format(e))
            return False
        meta = getattr(doc, "metadata", None) or {}
        header = meta.get("original_header") or meta.get("fits_header") or meta.get("header")
        if not ok or _ccal.wcs_from_header(header) is None:
            return False
        self._headers[key] = header
        self._sources[key] = doc
        print(f"[ContSub] Plate-solved the {key} image for Gaia XP.")
        return True

    def _gaia_ready_or_ask(self, lines) -> bool:
        """Execute with the Spectrophotometric (Gaia XP) method: when Gaia
        would be skipped (no XP library, or no plate-solved image), say so
        and offer the fix. True = run (ready, solved now, or the user chose
        to go on without Gaia); False = don't run."""
        from setiastro.saspro.widgets.action_prompt import Action, ask_action
        without = self.tr("Uses the stars' measured photometry alone (the same fit, without Gaia): "
                          "no spectra to tell line-emitting stars from continuum, and no galaxy "
                          "prediction.")
        if (self.continuum_type_combo.currentData() or CONT_STARS) == CONT_GALAXY:
            without += " " + self.tr("Q = 1 then matches the field stars, not galaxy light.")
        go_on = Action("continue", self.tr("Continue Without Gaia"), "advanced", without)
        try:
            from setiastro.saspro.gaia_database import get_library
            have_lib = bool(get_library().installed_bands())
        except Exception as e:
            print(f"[ContSub] Gaia XP library check skipped: {e}")
            have_lib = True                            # unknown: the run reports it
        if not have_lib:
            if "no_library" in self._gaia_waived:
                return True
            choice = ask_action(
                self, self.tr("Gaia XP Library Not Installed"),
                self.tr("The Spectrophotometric (Gaia XP) method checks each star against its Gaia "
                        "XP spectrum, but no Gaia XP library is installed, so Gaia would be skipped."),
                [Action("library", self.tr("Open the Gaia Library"), "recommended",
                        self.tr("Opens the Gaia Library, where XP spectra are installed on the "
                                "Spectrum Library tab. Click Execute again once one is in.")),
                 go_on], icon="info")
            if choice == "library":
                act = getattr(self._main_window(), "act_gaia_database", None)
                if act is not None:
                    act.trigger()
                return False
            if choice != "continue":
                return False
            self._gaia_waived.add("no_library")
            print("[ContSub] No Gaia XP library: running without Gaia (user's choice).")
            return True
        if all(_ccal.wcs_from_header(self._header_for(ln)) is not None for ln in lines):
            return True
        if "no_wcs" in self._gaia_waived:
            return True
        key, src = self._solve_candidate(lines)
        text = self.tr("The Spectrophotometric (Gaia XP) method finds each star's Gaia XP spectrum "
                       "by its sky position, but neither the NB image nor the Continuum image is "
                       "plate-solved, so Gaia would be skipped.")
        actions = []
        if key is not None:
            detail = self.tr("Solves the {0} image with the Plate Solver, then runs.").format(key)
            if isinstance(src, str):
                detail += " " + self.tr("It opens in SASpro to be solved.")
            actions.append(Action("solve", self.tr("Plate Solve and Retry"), "recommended", detail))
        else:
            text += "\n\n" + self.tr("To use Gaia, plate-solve the NB image in SASpro, then load "
                                     "it again with View.")
        actions.append(go_on)
        choice = ask_action(self, self.tr("Image Not Plate-Solved"), text, actions, icon="info")
        if choice == "continue":
            self._gaia_waived.add("no_wcs")
            print("[ContSub] No plate solution: running without Gaia XP (user's choice).")
            return True
        if choice != "solve":
            return False
        return self._plate_solve_slot(key, src)

    def _starless_pairs_ok(self, pairs, blue_starry, blue_starless, method) -> bool:
        """Execute: each starless image runs with its starry image's
        calibration, so it must be that image with the stars removed, on the
        same scale (starless_scale_mismatch). When one isn't, say which and
        offer to run without the starless images. True = run (`pairs` loses
        its starless images when the user chose that); False = don't run."""
        bad, redo, memo = [], [], {}

        def mismatch(a, b):
            key = (id(a), id(b))
            if key not in memo:
                memo[key] = starless_scale_mismatch(a, b)
            return memo[key]

        for p in pairs:
            if p["starless_only"] or p["nb_sl"] is None or p["cont_sl"] is None:
                continue
            green = p["name"] == "OIII"
            checks = [(self.tr("NB image"), p["nb"], p["nb_sl"], p["name"]),
                      (self.tr("Continuum image"), p["cont"], p["cont_sl"], "Green" if green else "Red")]
            if green and method == CALIB_PHOTOMETRIC:
                checks.append((self.tr("blue Continuum image"), blue_starry, blue_starless, "Blue"))
            for what, a, b, slot in checks:
                if (a is None or b is None
                        or np.asarray(a).shape[:2] != np.asarray(b).shape[:2]):
                    continue
                m = mismatch(a, b)
                if m is not None:
                    bad.append((p["name"], what, *m))
                    redo.append(slot)
        if not bad:
            return True

        lines = []
        for name, what, med_st, med_sl in bad:
            if med_sl > 0.1 and med_st < 0.05:
                why = self.tr("it looks stretched")
            elif med_st > 0.1 and med_sl < 0.05:
                why = self.tr("the starry image looks stretched")
            elif med_st > 0 and med_sl > 0:
                r = med_sl / med_st
                why = (self.tr("{0:.1f}× brighter").format(r) if r > 1
                       else self.tr("{0:.1f}× fainter").format(1.0 / r))
            else:
                why = self.tr("not on the same scale")
            lines.append("• " + self.tr("{0}, starless {1}: background {2:.4g}, starry {3:.4g} ({4})")
                         .format(name, what, med_sl, med_st, why))
            print(f"[ContSub] {name}: starless {what} median {med_sl:.5g} vs starry {med_st:.5g}")
        from setiastro.saspro.widgets.action_prompt import Action, ask_action
        choice = ask_action(
            self, self.tr("Starless Images Don't Match"),
            self.tr("Each starless image is subtracted with its starry image's calibration, so it "
                    "has to be the starry image with the stars removed, on the same scale. "
                    "These are not:") + "\n\n" + "\n".join(lines) + "\n\n"
            + self.tr("As they are, those starless results would come out black or wrong. Dark Star can "
                      "make matching ones from the star-filled images you loaded."),
            [Action("make", self.tr("Make New Ones with Dark Star"), "recommended",
                    self.tr("Replaces those starless images here, then runs. Your open images are not changed.")),
             Action("drop", self.tr("Run Without the Starless Images"), "neutral",
                    self.tr("Makes the starry results as usual and skips the starless ones.")),
             Action("go", self.tr("Run Anyway"), "risky",
                    self.tr("Uses the starless images as they are; their results will not be right."))])
        if choice == "make":
            for slot in redo:
                self._empty_starless_used_for(slot)
            self._make_starless(then=lambda: self.startContinuumSubtraction(ask_gaia=True))
            return False                                 # runs when they are made
        if choice == "drop":
            for p in pairs:
                if not p["starless_only"]:
                    p["nb_sl"] = p["cont_sl"] = None
            print("[ContSub] Starless images don't match their starry images: running without them "
                  "(user's choice).")
            return True
        if choice == "go":
            print("[ContSub] Starless images don't match their starry images: running anyway "
                  "(user's choice).")
            return True
        return False

    def _empty_starless_used_for(self, slot: str):
        """Empty the +starless row a run takes `slot`'s starless image from: its own,
        or the composite / OSC one it was split from."""
        key = slot + " (Starless)"
        if key in self._from_composite:
            for comp in {"Ha": ("HaO3",), "SII": ("S2O3",)}.get(slot, ("HaO3", "S2O3")):
                if not self._slot_empty(comp, True):
                    self._empty_slot(comp + " (Starless)")
        elif self._slot_empty(slot, True) and slot in self._BB_SLOT.values():
            self._empty_slot("OSC (Starless)")
        else:
            self._empty_slot(key)

    def startContinuumSubtraction(self, ask_gaia: bool = False):
        """ask_gaia: the Execute button, which may stop to ask first (starless
        images that don't match their starry ones; stars-only images; a
        Spectrophotometric (Gaia XP) run that would skip Gaia). Other callers never prompt."""
        if ask_gaia and not self._stars_only_ok():
            return
        cont_red_starry     = self.red_image   if self.red_image   is not None else (self.osc_image[..., 0]         if self.osc_image         is not None else None)
        cont_green_starry   = self.green_image if self.green_image is not None else (self.osc_image[..., 1]         if self.osc_image         is not None else None)
        cont_red_starless   = self.red_starless_image   if self.red_starless_image   is not None else (self.osc_starless_image[..., 0] if self.osc_starless_image is not None else None)
        cont_green_starless = self.green_starless_image if self.green_starless_image is not None else (self.osc_starless_image[..., 1] if self.osc_starless_image is not None else None)

        def _osc_blue(osc):
            a = osc
            if isinstance(a, np.ndarray) and a.ndim == 3 and a.shape[2] >= 3:
                return a[..., 2]
            return None
        cont_blue_starry   = self.blue_image if self.blue_image is not None else _osc_blue(self.osc_image)
        cont_blue_starless = (self.blue_starless_image if self.blue_starless_image is not None
                              else _osc_blue(self.osc_starless_image))

        pairs = []
        def add_pair(name, nb_starry, cont_starry, nb_starless, cont_starless):
            has_starry   = (nb_starry   is not None and cont_starry   is not None)
            has_starless = (nb_starless is not None and cont_starless is not None)
            if has_starry or has_starless:
                pairs.append({
                    "name": name,
                    "nb": nb_starry, "cont": cont_starry,
                    "nb_sl": nb_starless, "cont_sl": cont_starless,
                    "starless_only": (has_starless and not has_starry),
                })

        add_pair("Ha",   self.ha_image,   cont_red_starry,   self.ha_starless_image,   cont_red_starless)
        add_pair("SII",  self.sii_image,  cont_red_starry,   self.sii_starless_image,  cont_red_starless)
        add_pair("OIII", self.oiii_image, cont_green_starry, self.oiii_starless_image, cont_green_starless)

        if not pairs:
            from setiastro.saspro.widgets.guide_hint import point_at
            # images opened after this tool was: fill the empty slots from them
            # (loading only; nothing runs until Execute is clicked again)
            if self.autofill_from_open_docs(announce=False):
                point_at(self.execute_button,
                         self.tr("Slots filled from the open images. Check them, then click Execute again."))
                return
            nb = next(((line, starry is not None) for line, starry, starless in (
                ("Ha", self.ha_image, self.ha_starless_image),
                ("SII", self.sii_image, self.sii_starless_image),
                ("OIII", self.oiii_image, self.oiii_starless_image))
                if starry is not None or starless is not None), None)
            if nb is None:
                target = self.haLabel
                msg = self.tr("Load an NB image first: click View on the Ha, SII or OIII row to pick an open "
                              "image, or File to load one from disk.")
            else:
                line, starry = nb
                cont = "Green" if line == "OIII" else "Red"
                if starry:
                    target = self.greenLabel if line == "OIII" else self.redLabel
                    msg = self.tr("Load the Continuum image for {0}: click View or File on the {1} row, "
                                  "or on the OSC row for a color image.").format(line, cont)
                else:
                    target = self.greenStarlessLabel if line == "OIII" else self.redStarlessLabel
                    msg = self.tr("Your {0} NB image is starless, so it needs a starless Continuum image: "
                                  "click View or File on the +starless row under {1} (or under OSC).").format(line, cont)
            self.statusLabel.setText(msg)
            point_at(target, msg)
            return

        if ask_gaia and not self._starless_pairs_ok(pairs, cont_blue_starry, cont_blue_starless,
                                                     self._calib_method()):
            return
        if (ask_gaia and self._calib_method() == CALIB_PHOTOMETRIC
                and not self._gaia_ready_or_ask([p["name"] for p in pairs])):
            return

        self.showSpinner()
        # A Q Preview from the last run would apply its Q to this run's
        # entries; close it (it saves its geometry) before they change.
        self._close_q_preview()
        self._threads          = []
        self._calib_entries    = {}   # name -> entry dict
        self._calib_threads    = {}   # name -> ContinuumProcessingThread
        self._calib_pending    = 0
        self._final_threads    = []   # kept alive
        self._results          = []
        self._pushed_results   = False
        self._wb_diag_entries  = []
        self._calib_sigma      = {}   # name -> sigma the waterfall settled on
        self._close_wb_diag()         # its cards describe the previous run

        # How many final result signals to expect (set after Q accepted)
        self._expected_results = 0

        denoise_linear   = self.denoise_checkbox.isChecked()
        denoise_strength = self.denoise_strength
        denoise_gpu      = self.denoise_gpu_checkbox.isChecked()
        do_stretch       = self.stretch_checkbox.isChecked()
        do_median_sub    = self.median_sub_checkbox.isChecked()
        do_curves        = self.curves_checkbox.isChecked()
        no_black_clip    = self.no_black_clip_checkbox.isChecked()

        method     = self._calib_method()
        per_star   = self.per_star_checkbox.isChecked()
        cont_type  = self.continuum_type_combo.currentData() or CONT_STARS
        curves     = self._curve_names()
        curve_path = self._curve_paths()

        def _same_shape(a, b):
            return (a is not None and b is not None
                    and np.asarray(a).shape[:2] == np.asarray(b).shape[:2])

        for p in pairs:
            name = p["name"]
            # [OIII] 500.7 nm sits on the boundary between B and G filters:
            # with a blue frame loaded its continuum is a fitted blend of the
            # two. Only when the starless pair (if any) has its blue as well,
            # so both passes subtract the same model.
            extra, extra_sl = [], []
            bands = ["G"] if name == "OIII" else ["R"]
            if (name == "OIII" and method == CALIB_PHOTOMETRIC
                    and _same_shape(p["cont"], cont_blue_starry)
                    and (p["cont_sl"] is None or _same_shape(p["cont_sl"], cont_blue_starless))):
                extra = [cont_blue_starry]
                extra_sl = [cont_blue_starless] if p["cont_sl"] is not None else []
                bands = ["G", "B"]
            bb_names = [curves[b] for b in bands]
            fallback = [_ccal.GENERIC_BANDS_NM[b] for b in bands]
            t = ContinuumProcessingThread(
                p["nb"], p["cont"], self.linear_output_checkbox.isChecked(),
                starless_nb=p["nb_sl"], starless_cont=p["cont_sl"],
                starless_only=p["starless_only"],
                auto_min_stars=self.target_stars,
                denoise_linear=denoise_linear,
                denoise_strength=denoise_strength,
                denoise_gpu=denoise_gpu,
                do_stretch=do_stretch,
                do_median_sub=do_median_sub,
                do_curves=do_curves,
                no_black_clip=no_black_clip,
                method=method, line=name, header=self._header_for(name),
                cont_extra=extra, starless_cont_extra=extra_sl,
                curve_names={"sensor": "(None)", "bb": bb_names, "lp": curves["lp"],
                             "fallback": fallback},
                curve_paths=curve_path, nb_fwhm=self._nb_fwhm(name),
                per_star=per_star, continuum_type=cont_type,
            )

            t.calibration_ready.connect(self._onCalibrationReady)
            t.processing_complete.connect(
                lambda img, stars, raw, after, n=name:
                    self._onOneResult(n, img, stars, raw, after)
            )
            t.processing_complete_starless.connect(
                lambda img, stars, raw, after, n=f"{name} (starless)":
                    self._onOneResult(n, img, stars, raw, after)
            )
            t.status_update.connect(self.update_status_label)

            self._calib_threads[name] = t
            self._calib_pending += 1

            # kick off calibration via a dedicated thread
            calib_runner = _CalibrationRunner(t, name)
            calib_runner.finished.connect(lambda r=calib_runner: self._threads.remove(r) if r in self._threads else None)
            self._threads.append(calib_runner)
            calib_runner.start()

    def _onAllCalibrationsReady(self):
        self.hideSpinner()
        entries = list(self._calib_entries.values())

        self._close_q_preview()
        dlg = QPreviewDialog(entries, parent=self)
        dlg.accepted_q.connect(self._onQAccepted)
        self._q_preview_dlg = dlg   # prevent GC
        dlg.show()

        # Open the diagnostics beside it. Choosing Q without them means
        # judging a subtraction by eye while the numbers that describe the
        # fit sit behind a button you have not pressed yet.
        if self._wb_diag_entries:
            self._show_wb_diagnostics()
            # Side by side the first time only. After that both windows
            # reopen where they were closed (each saves its own geometry).
            if not dlg.geometry_restored:
                self._tile_with_preview(dlg, getattr(self, "_wb_diag_dlg", None))

    def _close_q_preview(self):
        """Close the Q Preview if one is open, so it saves its geometry.
        Closing it is a Cancel: nothing is emitted."""
        dlg = getattr(self, "_q_preview_dlg", None)
        self._q_preview_dlg = None
        if dlg is not None:
            try:
                dlg.close()
                dlg.deleteLater()           # no threads of its own
            except RuntimeError:
                pass

    @staticmethod
    def _tile_with_preview(q_dlg, diag_dlg):
        """Put the Q dialog and the diagnostics side by side.

        Only on the first paired open (no saved Q Preview geometry yet):
        after that both windows come back where they were closed.
        """
        if q_dlg is None or diag_dlg is None:
            return
        try:
            avail = QApplication.primaryScreen().availableGeometry()
            gap = 8
            total = avail.width() - 3 * gap
            if total < 900:
                return                      # too narrow to tile usefully
            q_w = max(520, min(q_dlg.width(), int(total * 0.52)))
            d_w = total - q_w
            if d_w < 420:
                return
            h = min(max(q_dlg.height(), diag_dlg.height()),
                    avail.height() - 2 * gap)
            y = avail.y() + gap
            q_dlg.setGeometry(avail.x() + gap, y, q_w, h)
            diag_dlg.setGeometry(avail.x() + gap + q_w + gap, y, d_w, h)
        except Exception:
            pass

    def _onQAccepted(self, q_values: dict):
        """User clicked Accept in QPreviewDialog — run final subtracts."""
        self.showSpinner()
        self._results          = []
        self._pushed_results   = False
        self._wb_diag_entries  = []

        # count expected signals
        self._expected_results = 0
        for name, entry in self._calib_entries.items():
            recipe = entry["recipe"]
            is_sl  = recipe.get("starless_only", False)
            t      = self._calib_threads.get(name)
            if t is None:
                continue
            # starry result (or starless-only result)
            self._expected_results += 1
            # paired starless
            if not is_sl and t.starless_nb is not None and t.starless_cont is not None:
                self._expected_results += 1

        for name, entry in self._calib_entries.items():
            q = q_values.get(name, DEFAULT_Q)
            t = self._calib_threads.get(name)
            if t is None:
                continue
            ft = FinalSubtractThread(t, name, entry, q)
            ft.finished.connect(lambda f=ft: self._final_threads.remove(f) if f in self._final_threads else None)
            self._final_threads.append(ft)
            ft.start()

    def _onCalibrationReady(self, entry: dict):
        name = entry["name"]
        self._calib_entries[name] = entry
        if not hasattr(self, "_calib_sigma"):
            self._calib_sigma = {}
        self._calib_sigma[name] = entry.get("used_sigma")

        # Cards now, not after the final subtract -- they are what the Q
        # decision should be made against.
        _rec = entry.get("recipe") or {}
        if _rec.get("method") == CALIB_PHOTOMETRIC:
            self._build_photometric_card(name, entry)
        else:
            self._build_diag_card(name, int(entry.get("star_count", 0) or 0),
                                  _rec.get("fit_raw"), _rec.get("fit_after"))

        self._calib_pending -= 1
        self.update_status_label(self.tr("Calibration done for {0}.").format(name))
        if self._calib_pending == 0:
            self._onAllCalibrationsReady()

    def _onOneResult(self, filt, img, star_count, raw_pixels, after_pixels):
        try:
            # quick sip check — if self has been destroyed, any attr access will raise
            _ = self.wb_diag_button
        except RuntimeError:
            return
        self._results.append({
            "filter": filt, "image": img, "stars": star_count,
            "raw": raw_pixels, "after": after_pixels
        })

        if (not getattr(self, "_pushed_results", False)
                and len(self._results) == getattr(self, "_expected_results", 0)):
            self._pushed_results = True
            self.hideSpinner()
            self._pushResultsToDocs(self._results)

    @staticmethod
    def _photometric_plot(info: dict, gal_rel: float):
        """Each star's NB/continuum ratio over the calibrated k: against its
        Gaia colour when XP was used (with each star's own XP prediction),
        else against its brightness. QPixmap, or None without cv2."""
        if cv2 is None:
            return None
        g = info.get("gaia") or {}
        if g.get("used"):
            pl = g["plot"]
            x = np.asarray(pl["col"], float)
            y = np.asarray(pl["ratio"], float)
            pred = np.asarray(pl["pred"], float)
            fit = np.asarray(pl["fit"], bool)
            emis = np.asarray(pl["emission"], bool)
            xlab = "Gaia XP colour, 450 / 750 nm (mag)"
        else:
            rp = info.get("ratio_plot") or {}
            f = np.asarray(rp.get("flux", []), float)
            y = np.asarray(rp.get("ratio", []), float)
            ok = f > 0
            x, y = np.log10(f[ok]), y[ok]
            pred = np.full(x.size, np.nan)
            fit = np.ones(x.size, bool)
            emis = np.zeros(x.size, bool)
            xlab = "Continuum flux (log10)"
        good = np.isfinite(x) & np.isfinite(y)
        if good.sum() < 3:
            return None
        W, H = 760, 560
        L, R, T, B = 72, 18, 18, 58
        img = np.full((H, W, 3), 255, np.uint8)
        x0, x1 = np.percentile(x[good], [0.5, 99.5])
        pad = 0.06 * max(x1 - x0, 1e-3)
        x0, x1 = x0 - pad, x1 + pad
        # The axis follows the stars in the fit (and their predictions);
        # clipped outliers are drawn pinned to its edges, not allowed to
        # squash the population into a sliver.
        core = good & fit
        ys = np.concatenate([y[core if core.sum() >= 3 else good],
                             pred[np.isfinite(pred) & good]])
        y0 = min(0.9, float(np.percentile(ys, 1)) - 0.04)
        y1 = max(1.1, float(np.percentile(ys, 99)) + 0.04)
        if np.isfinite(gal_rel):
            y0, y1 = min(y0, gal_rel - 0.03), max(y1, gal_rel + 0.03)
        y0, y1 = max(0.3, y0), min(2.5, y1)

        def px(xv):
            return int(round(L + (xv - x0) / (x1 - x0) * (W - L - R)))

        def py(yv):
            return int(round(T + (y1 - yv) / (y1 - y0) * (H - T - B)))
        font = cv2.FONT_HERSHEY_SIMPLEX
        # NOTE: drawn into an RGB buffer (Format_RGB888 below), not BGR.
        grid = (226, 226, 226)
        for v in np.arange(np.ceil(y0 * 10) / 10, y1 + 1e-9, 0.1):
            cv2.line(img, (L, py(v)), (W - R, py(v)), grid, 1)
            cv2.putText(img, f"{v:.1f}", (8, py(v) + 5), font, 0.5, (90, 90, 90), 1, cv2.LINE_AA)
        step = 0.5 if (x1 - x0) > 1.6 else 0.25
        for v in np.arange(np.ceil(x0 / step) * step, x1 + 1e-9, step):
            cv2.line(img, (px(v), T), (px(v), H - B), grid, 1)
            cv2.putText(img, f"{v:.2f}".rstrip("0").rstrip("."), (px(v) - 14, H - B + 20),
                        font, 0.5, (90, 90, 90), 1, cv2.LINE_AA)
        cv2.line(img, (L, py(1.0)), (W - R, py(1.0)), (40, 40, 40), 2, cv2.LINE_AA)
        # k label under its line, galaxy label above its own: they sit a
        # few percent apart and would print over each other on one side.
        cv2.putText(img, "k (Q = 1)", (W - R - 92, py(1.0) + 18), font, 0.5, (40, 40, 40), 1, cv2.LINE_AA)
        if np.isfinite(gal_rel) and abs(gal_rel - 1.0) > 1e-3:
            yy = py(gal_rel)
            for xs in range(L, W - R, 14):
                cv2.line(img, (xs, yy), (min(xs + 7, W - R), yy), (30, 140, 60), 2)
            cv2.putText(img, "galaxy", (W - R - 62, yy - 6 if gal_rel >= 1.0 else yy + 18),
                        font, 0.5, (30, 140, 60), 1, cv2.LINE_AA)
        for i in np.where(good)[0]:
            if np.isfinite(pred[i]):
                cx, cy = px(x[i]), py(np.clip(pred[i], y0, y1))
                cv2.line(img, (cx - 4, cy), (cx + 4, cy), (230, 140, 20), 1)
                cv2.line(img, (cx, cy - 4), (cx, cy + 4), (230, 140, 20), 1)
        for i in np.where(good)[0]:
            cx, cy = px(x[i]), py(np.clip(y[i], y0, y1))
            if emis[i]:
                cv2.circle(img, (cx, cy), 6, (210, 40, 40), -1, cv2.LINE_AA)
            elif fit[i]:
                cv2.circle(img, (cx, cy), 4, (40, 80, 200), -1, cv2.LINE_AA)
            else:
                cv2.circle(img, (cx, cy), 4, (150, 150, 150), 1, cv2.LINE_AA)
        cv2.rectangle(img, (L, T), (W - R, H - B), (0, 0, 0), 1)
        (tw, _th), _ = cv2.getTextSize(xlab, font, 0.55, 1)
        cv2.putText(img, xlab, ((W - tw) // 2, H - 12), font, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(img, "NB / continuum, over k", (L + 6, T + 16), font, 0.5,
                    (0, 0, 0), 1, cv2.LINE_AA)
        q = QImage(img.data, W, H, 3 * W, QImage.Format.Format_RGB888).copy()
        return QPixmap.fromImage(q)

    def _build_photometric_card(self, filt: str, entry: dict):
        """Diagnostics for a spectrophotometric calibration: what k is, what
        it was measured from, what Gaia said, and what was matched."""
        try:
            _ = self.wb_diag_button
        except RuntimeError:
            return
        if any(e.get("filter") == filt for e in self._wb_diag_entries):
            return
        rec = entry.get("recipe") or {}
        cal = rec.get("cal")
        if cal is None:
            return
        info = cal.info
        g = info.get("gaia") or {}
        k_used = float(rec.get("k_used", cal.k))
        k_field = float(cal.k)
        gal_rel = (cal.k_galaxy / k_field) if np.isfinite(cal.k_galaxy) else float("nan")
        pct = lambda v, d=1: "—" if not np.isfinite(v) else f"{v * 100:.{d}f}%"

        rows = [(self.tr("SCALE (Q = 1)"),)]
        rows.append(("k", f"{k_used:.5f}", self.tr(
            "Narrowband signal per unit of continuum. Q = 1 subtracts exactly "
            "this much continuum; Q scales it.")))
        matched = (self.tr("Galaxy") if rec.get("continuum_type") == CONT_GALAXY
                   and np.isfinite(cal.k_galaxy) else self.tr("Field stars"))
        rows.append((self.tr("Matched to"), matched, self.tr(
            "Field stars: the ratio measured on this field's stars. Galaxy: the "
            "ratio Gaia-calibrated galaxy spectra predict.")))
        rows.append((self.tr("Stars in the fit"),
                     self.tr("{0} of {1} measured").format(info.get("n_fit", 0), info.get("n_usable", 0)),
                     self.tr("Isolated, unsaturated stars measured in both frames with "
                             "a local background annulus, after outlier clipping.")))
        rows.append((self.tr("Star-to-star scatter"), pct(info.get("scatter_measured", float("nan"))),
                     self.tr("Robust spread of the stars' ratios. Stars of different "
                             "colour genuinely differ; per-star cancellation removes "
                             "each at its own ratio.")))
        share = info.get("blend_share")
        if share:
            rows.append((self.tr("Continuum blend"),
                         f"G {share[0] * 100:.0f}% · B {share[1] * 100:.0f}%",
                         self.tr("[OIII] 500.7 nm sits between the B and G filters, so its "
                                 "continuum is a non-negative blend of both, fitted on the "
                                 "stars. On M33 that cut the star-to-star scatter from 4.1% "
                                 "to 1.6%.")))
        rows.append((self.tr("GAIA XP"),))
        if g.get("used"):
            rows.append((self.tr("XP stars in the fit"), f"{g['n_fit']} / {g['n_xp']}",
                         self.tr("Detected stars with a Gaia XP spectrum, and how many "
                                 "survived the fit.")))
            rows.append((self.tr("Prediction residual"), pct(g["residual"]),
                         self.tr("How well each star's own spectrum, through your sensor "
                                 "and filter curves, predicts its measured ratio.")))
            rows.append((self.tr("Colour term"), f"{g['colour_term'] * 100:+.1f}%/mag",
                         self.tr("A trend left after the prediction. Near zero means the "
                                 "curves describe your system; a large value usually means "
                                 "a filter curve that does not match your filter. The fit "
                                 "absorbs it either way.")))
            rows.append((self.tr("Stars with line emission"), f"{g['n_emission']}",
                         self.tr("Brighter in the narrowband than their own continuum allows. "
                                 "Their excess is kept in the result.")))
            if np.isfinite(gal_rel):
                rows.append((self.tr("Galaxy continuum"), self.tr("Q = {0:.3f}").format(gal_rel),
                             self.tr("Where galaxy light cancels, relative to the field's stars. "
                                     "Anything a galaxy still shows past this Q is line emission.")))
            if cal.eps > 0:
                rows.append((self.tr("Line inside the continuum frame"), pct(cal.eps),
                             self.tr("The broadband frame carries some of the line too, so "
                                     "subtracting it removes that much of the line. The result "
                                     "is scaled up to put it back.")))
            rpu = g.get("rayleigh_per_unit")
            if rpu and np.isfinite(rpu):
                rows.append((self.tr("Surface brightness"),
                             self.tr("0.001 = {0:.1f} R").format(rpu * 0.001),
                             self.tr("Linear line signal of 0.001 above the background is "
                                     "this many Rayleigh ({0:.2e} erg s⁻¹ cm⁻² arcsec⁻²), "
                                     "assuming your filter width is right.").format(
                                         g.get("sb_per_unit_cgs", float("nan")) * 0.001)))
            cn = g.get("curves") or {}
            rows.append((self.tr("Filter curves"),
                         " · ".join(str(n) if n else self.tr("typical passband")
                                    for n in cn.get("bb") or []),
                         self.tr("From Filters… (shared with SFCC). No sensor curve is "
                                 "used: the fit's colour term measures your system's "
                                 "response across each filter.")))
        else:
            code = g.get("code")
            why = {"no_wcs": self.tr("the image is not plate-solved"),
                   "no_library": self.tr("no Gaia XP library is installed"),
                   "no_curves": self.tr("the curve library could not be read"),
                   "few_xp": self.tr("only {0} Gaia XP stars in the field").format(g.get("n", 0)),
                   "few_fit": self.tr("only {0} Gaia XP stars survived the fit").format(g.get("n", 0)),
                   "error": self.tr("an error: {0}").format(g.get("detail", "")),
                   }.get(code, self.tr("turned off"))
            rows.append((self.tr("Not used"), why,
                         self.tr("Without Gaia the scale still comes from the stars' "
                                 "photometry; there is no galaxy prediction and no "
                                 "emission referee from spectra.")))
        rows.append((self.tr("STARS"),))
        rows.append((self.tr("Detected"), f"{info.get('n_detected', 0)}", ""))
        rows.append((self.tr("Saturated"), f"{info.get('n_saturated', 0)}",
                     self.tr("Clipped in either frame: no ratio can be measured, and "
                             "their cores cannot cancel.")))
        ps = info.get("per_star")
        if ps:
            rows.append((self.tr("Cancelled at their own ratio"), f"{ps['n_cancelled']}", ""))
            rows.append((self.tr("Kept as line emission"), f"{ps['n_emission_kept']}",
                         self.tr("Above their Gaia continuum, or above x{0:.2f} of k "
                                 "(the reddest real stellar continuum) without Gaia.").format(ps["hi"])))
        rows.append((self.tr("MATCHING"),))
        rbb = info.get("r50_bb") or []
        rows.append((self.tr("PSF half-light radius"),
                     self.tr("NB {0:.2f} px · continuum {1}").format(
                         info.get("r50_nb", float("nan")),
                         ", ".join(f"{r:.2f}" for r in rbb) + " px"),
                     self.tr("The sharper frame is blurred to the other's PSF before "
                             "anything is measured or subtracted.")))
        bl = [info.get("blur_nb", 0.0)] + list(info.get("blur_bb") or [])
        rows.append((self.tr("Blur applied (σ)"),
                     " · ".join("—" if not v else f"{v:.2f} px" for v in bl), ""))
        al = info.get("align") or []
        txt = []
        for a, M in zip(al, cal.affines):
            if M is None:
                txt.append(self.tr("within 0.03 px") if a.get("n", 0) >= 12
                           else self.tr("not measured"))
            else:
                txt.append(self.tr("{0:.2f} px corrected").format(a["shift_px"]))
        rows.append((self.tr("Alignment"), " · ".join(txt), self.tr(
            "The continuum frame is warped onto the narrowband frame from the "
            "two frames' star centroids. Residual misalignment leaves dark/bright "
            "dipoles on every star.")))

        sub = self.tr("{0} stars measured · k = {1:.4f} · {2}").format(
            info.get("n_fit", 0), k_used,
            self.tr("Gaia XP: {0} stars").format(g["n_fit"]) if g.get("used")
            else self.tr("no Gaia XP"))
        cap = (self.tr(
            "One point per star: its narrowband/continuum ratio over k. Blue: in "
            "the fit; grey rings: clipped; red: line emission. Orange crosses are "
            "each star's own continuum ratio predicted from its Gaia spectrum. The "
            "dark line is Q = 1; the green dashed line is where galaxy light cancels.")
               if g.get("used") else self.tr(
            "One point per star: its narrowband/continuum ratio over k, against "
            "its brightness. The dark line is Q = 1."))
        card = {
            "filter": filt, "kind": "photometric", "subtitle": sub,
            "scatter_pix": self._photometric_plot(info, gal_rel),
            "plot_title": self.tr("Star ratios"), "plot_caption": cap, "rows": rows,
        }
        self._wb_diag_entries.append(card)
        try:
            self.wb_diag_button.setEnabled(True)
        except RuntimeError:
            return
        _dlg = getattr(self, "_wb_diag_dlg", None)
        if _dlg is not None:
            try:
                _dlg.add_entry(card)
            except RuntimeError:
                self._wb_diag_dlg = None

    def _build_diag_card(self, filt, star_count, raw_pixels,
                         after_pixels):
        """Build one filter's diagnostics card and register it.

        Called from _onCalibrationReady, i.e. BEFORE the Q Preview
        dialog opens -- the whole point of these numbers is to be
        readable while Q is being chosen. The final subtract adds
        nothing to them: the star samples, centroids and measured
        floors are all fixed by calibration.
        """
        try:
            _ = self.wb_diag_button
        except RuntimeError:
            return
        if any(e.get("filter") == filt
               for e in self._wb_diag_entries):
            return                      # already have this filter

        # store full-res pixmaps for the diagnostics dialog
        make_scatter = (
            isinstance(raw_pixels, np.ndarray) and
            raw_pixels.ndim == 2 and raw_pixels.shape[1] >= 2 and
            raw_pixels.shape[0] >= 3 and cv2 is not None
        )

        # The recipe holds what the sample arrays cannot carry: where each
        # star was, and the floor measured on that frame.
        _rec = (((getattr(self, "_calib_entries", None) or {}).get(
            filt.replace(" (starless)", "")) or {}).get("recipe") or {})
        _xy = _rec.get("fit_xy")
        _shape = _rec.get("fit_shape")
        _floor = _rec.get("fit_floor", FIT_CLIP_LO)
        _floor_after = _rec.get("fit_floor_after", FIT_CLIP_LO)

        scatter_pix = None
        fit_info = {}
        if make_scatter:
            nb_flux   = raw_pixels[:, 0].astype(np.float32, copy=False)
            cont_flux = raw_pixels[:, 1].astype(np.float32, copy=False)
            # 512, not 256: at 256 the points sat on top of one another and
            # the axis type was unreadable once the card scaled it down.
            h, w = 512, 512
            _sc = w / 256.0          # scale every drawn feature with it
            # NOTE: this buffer is handed to QImage.Format_RGB888 further
            # down, so these triples are read as RGB -- not as cv2's usual
            # BGR. Write them in RGB order or the plot lies about itself.
            _C_FIT  = (210, 40, 40)     # the fit line
            _C_KEPT = (40, 80, 200)     # a star that went into the fit
            _C_DROP = (150, 150, 150)   # rejected: clipped or noise floor
            _C_AXIS = (0, 0, 0)
            scatter_img = np.ones((h, w, 3), np.uint8) * 255

            raw_stats = fit_star_flux(nb_flux, cont_flux, clip_lo=_floor,
                                      xy=_xy, shape=_shape)
            # Guide lines drawn at the bounds the fit actually applied.
            CLIP_HI = FIT_CLIP_HI
            CLIP_LO = (raw_stats.get("floor") or (FIT_CLIP_LO,))[0]
            fit_info = raw_stats
            keep_mask = raw_stats["keep"]
            band = raw_stats["band"]
            m, c = raw_stats["slope"], raw_stats["intercept"]
            try:
                if not raw_stats["ok"]:
                    raise ValueError("fit did not converge")
                print(f"[ContSub/{filt}] scatter fit: {raw_stats['n_fit']}/"
                      f"{raw_stats['n_hard']} stars after {FIT_SIGMA}-sigma "
                      f"clipping ({raw_stats['n_total'] - raw_stats['n_hard']}"
                      f" hard-clipped), slope={m:.4f} intercept={c:.4f}, "
                      f"scatter={raw_stats['scatter'] * 100:.2f}%")

                x0 = 0;      y0 = int((1 - float(np.clip(c,     0, 1))) * (h-1))
                x1 = w - 1;  y1 = int((1 - float(np.clip(m + c, 0, 1))) * (h-1))
                cv2.line(scatter_img, (x0, y0), (x1, y1), _C_FIT,
                         max(1, int(round(2 * _sc))), cv2.LINE_AA)
                # Draw clip boundaries so the rejected zone is obvious.
                clip_y = int((1 - CLIP_HI) * (h-1))
                clip_x = int(CLIP_HI * (w-1))
                cv2.line(scatter_img, (0, clip_y), (w-1, clip_y),
                        (205, 205, 205), max(1, int(round(_sc))), cv2.LINE_AA)
                cv2.line(scatter_img, (clip_x, 0), (clip_x, h-1),
                        (205, 205, 205), max(1, int(round(_sc))), cv2.LINE_AA)
                if band is not None:
                    _k, _xref = band
                    # Not a straight line: constant width below x_ref, a
                    # wedge above it. Drawn as a polyline so it is the real
                    # boundary and not an approximation of it.
                    _xs = np.linspace(0.0, 1.0, 48)
                    _off = _k * np.maximum(_xs, _xref)
                    for sgn in (-1.0, 1.0):
                        _ys = m * _xs + c + sgn * _off
                        pts = np.stack([
                            (_xs * (w - 1)).astype(np.int32),
                            ((1 - np.clip(_ys, 0, 1)) * (h - 1)).astype(
                                np.int32)], axis=1)
                        cv2.polylines(scatter_img, [pts], False,
                                      (165, 165, 195),
                                      max(1, int(round(_sc))), cv2.LINE_AA)
            except Exception:
                keep_mask = np.ones_like(nb_flux, dtype=bool)

            xs = (np.clip(cont_flux, 0, 1) * (w-1)).astype(int)
            ys = ((1 - np.clip(nb_flux, 0, 1)) * (h-1)).astype(int)
            _r_keep = max(2, int(round(1.6 * _sc)))
            _r_drop = max(2, int(round(2.2 * _sc)))
            for x, y, kept in zip(xs, ys, keep_mask):
                if 0 <= x < w and 0 <= y < h:
                    if kept:
                        cv2.circle(scatter_img, (x, y), _r_keep, _C_KEPT, -1,
                                   cv2.LINE_AA)
                    else:
                        cv2.circle(scatter_img, (x, y), _r_drop, _C_DROP,
                                   max(1, int(round(_sc))), cv2.LINE_AA)
            _ax = max(1, int(round(_sc)))
            cv2.line(scatter_img, (0, h-1), (w-1, h-1), _C_AXIS, _ax)
            cv2.line(scatter_img, (0, 0),   (0, h-1),   _C_AXIS, _ax)
            # Axis type is sized for the plot, not scaled with it -- at a
            # full 2x it swamped the data.
            font = cv2.FONT_HERSHEY_SIMPLEX
            _fs = 0.62
            _ft = 2
            ((tw, th), _) = cv2.getTextSize("BB Flux", font, _fs, _ft)
            cv2.putText(scatter_img, "BB Flux", ((w-tw)//2, h - int(8*_sc)),
                        font, _fs, _C_AXIS, _ft, cv2.LINE_AA)
            _step = int(th * 1.45)
            for i, ch in enumerate("NB Flux"):
                cv2.putText(scatter_img, ch,
                            (int(4*_sc), int(10*_sc) + th + i*_step),
                            font, _fs, _C_AXIS, _ft, cv2.LINE_AA)
            qscatter = QImage(scatter_img.data, w, h, 3*w, QImage.Format.Format_RGB888).copy()
            scatter_pix = QPixmap.fromImage(qscatter)

        # The plot above is drawn from the RAW samples, so its slope is the
        # field's measured NB/BB ratio. The balanced samples are the ones
        # that should land on y = x, and that is the quality number.
        wb_stats = None
        if (isinstance(after_pixels, np.ndarray) and after_pixels.ndim == 2
                and after_pixels.shape[1] >= 2 and after_pixels.shape[0] >= 3):
            wb_stats = fit_star_flux(after_pixels[:, 0].astype(np.float32),
                                     after_pixels[:, 1].astype(np.float32),
                                     clip_lo=_floor_after,
                                     xy=_xy, shape=_shape)

        # Only the starry frame has a star-based white balance to diagnose.
        # A starless frame is handed the starry frame's recipe, and a
        # starless-ONLY run never fits stars at all -- both produced a card
        # with a blank overlay, an "n/a" scatter and nothing to look at.
        is_starless = "(starless)" in filt
        if not is_starless and int(star_count) > 0:
            base = filt.replace(" (starless)", "")
            sig = (getattr(self, "_calib_sigma", {}) or {}).get(base)
            if wb_stats is not None and wb_stats["ok"]:
                sub = self.tr("{0} of {1} stars "
                              "in the fit  ·  balanced slope "
                              "{2:.3f}  ·  "
                              "{3}").format(wb_stats['n_fit'], wb_stats['n_total'],
                                            wb_stats['slope'], wb_fit_verdict(wb_stats)[0])
            elif fit_info and fit_info.get("ok"):
                sub = self.tr("{0} of {1} stars "
                              "in the fit").format(fit_info['n_fit'], fit_info['n_total'])
            else:
                sub = self.tr("{0} stars detected").format(star_count)
            if sig:
                sub += f"  ·  σ = {float(sig):g}"
            self._wb_diag_entries.append({
                "filter":      filt,
                "subtitle":    sub,
                "fit":         fit_info,
                "wb_fit":      wb_stats,
                "sigma":       sig,
                "detected":    int(star_count),
                "scatter_pix": scatter_pix,   # 512×512, or None
            })

        try:
            if hasattr(self, "wb_diag_button"):
                self.wb_diag_button.setEnabled(bool(self._wb_diag_entries))
        except RuntimeError:
            return  # widget was deleted

        # If the panel is already open, hand it this filter rather than
        # making the user close and reopen to see it.
        _dlg = getattr(self, "_wb_diag_dlg", None)
        if _dlg is not None and self._wb_diag_entries:
            try:
                _dlg.add_entry(self._wb_diag_entries[-1])
            except RuntimeError:
                self._wb_diag_dlg = None


    def _show_wb_diagnostics(self):
        if not self._wb_diag_entries:
            from setiastro.saspro.widgets.guide_hint import point_at
            point_at(self.execute_button,
                     self.tr("Nothing to show yet: load a starry NB image and its Continuum image, then "
                             "click Execute. Starless-only runs fit no stars, so they have no diagnostics."))
            return
        dlg = getattr(self, "_wb_diag_dlg", None)
        if dlg is not None:
            try:
                # Already open: bring it forward rather than stacking a
                # second copy of the same cards.
                dlg.show()
                dlg.raise_()
                dlg.activateWindow()
                return
            except RuntimeError:
                self._wb_diag_dlg = None

        # Modeless, so the rest of SASpro stays usable while it is open --
        # the point of the panel is to compare it against the result.
        # WA_DeleteOnClose would be wrong here for the same reason: the tab
        # keeps a reference and clears it on destroyed().
        dlg = _WBDiagnosticsDialog(self._wb_diag_entries, self)
        dlg.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self._wb_diag_dlg = dlg
        dlg.destroyed.connect(self._on_wb_diag_destroyed)
        dlg.show()
        dlg.raise_()

    def _on_wb_diag_destroyed(self, *_):
        self._wb_diag_dlg = None

    def _close_wb_diag(self):
        """Close the diagnostics panel if one is open.

        Called when the cards it is showing stop being true: a new run, a
        Clear Images, or the tool closing.
        """
        dlg = getattr(self, "_wb_diag_dlg", None)
        self._wb_diag_dlg = None
        if dlg is not None:
            try:
                dlg.close()
            except RuntimeError:
                pass

    def eventFilter(self, source, event):
        # catch mouse releases on any of our clickable labels
        if event.type() == QEvent.Type.MouseButtonRelease and source in self._clickable_images:
            pix = self._clickable_images[source]
            self._showEnlarged(pix)
            return True
        return super().eventFilter(source, event)

    def _showEnlarged(self, pixmap: QPixmap):
        """
        Detail View dialog with themed zoom controls, autostretch, and 'push to document'.
        Uses ZoomableGraphicsView + QGraphicsScene (consistent with CLAHE).
        """
        from PyQt6.QtCore import Qt
        from PyQt6.QtGui import QImage, QPixmap
        from PyQt6.QtWidgets import (
            QDialog, QVBoxLayout, QHBoxLayout, QMessageBox,
            QLabel, QPushButton, QGraphicsScene, QGraphicsPixmapItem
        )


        from setiastro.saspro.widgets.graphics_views import ZoomableGraphicsView
        from setiastro.saspro.imageops.stretch import stretch_color_image, stretch_mono_image

        # ---------- helpers ----------
        def _float01_from_qimage(qimg: QImage) -> np.ndarray:
            """QImage -> float32 [0..1]. Handles Grayscale8 and RGB888; converts others to RGB888."""
            if qimg is None or qimg.isNull():
                return np.zeros((1, 1), dtype=np.float32)

            fmt = qimg.format()
            if fmt not in (QImage.Format.Format_Grayscale8, QImage.Format.Format_RGB888):
                qimg = qimg.convertToFormat(QImage.Format.Format_RGB888)
                fmt = QImage.Format.Format_RGB888

            h = qimg.height()
            w = qimg.width()
            bpl = qimg.bytesPerLine()

            ptr = qimg.bits()
            ptr.setsize(h * bpl)
            buf = np.frombuffer(ptr, dtype=np.uint8).reshape((h, bpl))

            if fmt == QImage.Format.Format_Grayscale8:
                return (buf[:, :w].astype(np.float32) / 255.0).clip(0.0, 1.0)

            # RGB888
            rgb = buf[:, :w * 3].reshape((h, w, 3)).astype(np.float32) / 255.0
            return rgb.clip(0.0, 1.0)

        def _qimage_from_float01(arr: np.ndarray) -> QImage:
            """float32 [0..1] -> QImage (RGB888 or Grayscale8), deep-copied."""
            a = np.clip(np.asarray(arr, dtype=np.float32), 0.0, 1.0)

            if a.ndim == 2:
                u8 = (a * 255.0 + 0.5).astype(np.uint8, copy=False)
                h, w = u8.shape
                q = QImage(u8.data, w, h, w, QImage.Format.Format_Grayscale8)
                return q.copy()

            if a.ndim == 3 and a.shape[2] == 1:
                return _qimage_from_float01(a[..., 0])

            if a.ndim == 3 and a.shape[2] == 3:
                u8 = (a * 255.0 + 0.5).astype(np.uint8, copy=False)
                h, w, _ = u8.shape
                q = QImage(u8.data, w, h, 3 * w, QImage.Format.Format_RGB888)
                return q.copy()

            # fallback
            raise ValueError(f"Unexpected image shape: {a.shape}")

        def _pixmap_from_float01(arr: np.ndarray) -> QPixmap:
            return QPixmap.fromImage(_qimage_from_float01(arr))

        # ---------- dialog ----------
        dlg = QDialog(self)
        dlg.setWindowTitle(self.tr("Detail View"))
        dlg.resize(980, 820)

        outer = QVBoxLayout(dlg)

        # Convert input pixmap -> float01 working buffer
        try:
            base_qimg = pixmap.toImage()
            current_arr = _float01_from_qimage(base_qimg)
        except Exception:
            current_arr = np.zeros((1, 1), dtype=np.float32)

        # Ensure "display" is always RGB for the pixmap item (GraphicsView)
        def _ensure_rgb(a: np.ndarray) -> np.ndarray:
            a = np.asarray(a, dtype=np.float32)
            if a.ndim == 2:
                return np.stack([a, a, a], axis=-1)
            if a.ndim == 3 and a.shape[2] == 1:
                return np.repeat(a, 3, axis=2)
            return a

        # Graphics view
        scene = QGraphicsScene(dlg)
        view = ZoomableGraphicsView(scene)
        view.setAlignment(Qt.AlignmentFlag.AlignCenter)

        pix_item = QGraphicsPixmapItem()
        pix_item.setToolTip(self.tr("Mouse wheel: zoom. Drag: pan."))
        scene.addItem(pix_item)
        outer.addWidget(view, stretch=1)

        def _set_scene_from_arr(arr01: np.ndarray):
            rgb = _ensure_rgb(arr01)
            pm = _pixmap_from_float01(rgb)
            pix_item.setPixmap(pm)
            scene.setSceneRect(pix_item.boundingRect())

        _set_scene_from_arr(current_arr)

        # Toolbar row (themed zoom helper)
        row = QHBoxLayout()


        def _zoom_1to1():
            # one image pixel per screen pixel, keeping the centre in place
            centre = view.mapToScene(view.viewport().rect().center())
            view.reset_zoom()
            view.centerOn(centre)

        row.addStretch(1)

        btn_autostretch = QPushButton(self.tr("Autostretch"))
        btn_autostretch.setToolTip(self.tr("Stretch what is shown so faint parts are visible. Each click "
                                           "stretches it again."))
        row.addWidget(btn_autostretch)

        btn_push = QPushButton(self.tr("Push to New Document"))
        btn_push.setToolTip(self.tr("Open what is shown here as a new image window."))
        row.addWidget(btn_push)

        btn_close = QPushButton(self.tr("Close"))
        row.addWidget(btn_close)

        outer.addLayout(row)

        # Actions
        no_black_clip = self.no_black_clip_checkbox.isChecked()

        def _do_autostretch():
            nonlocal current_arr
            try:
                a = np.asarray(current_arr, dtype=np.float32)
                if a.ndim == 2:
                    stretched = stretch_mono_image(a, target_median=0.25,
                                                   no_black_clip=no_black_clip)
                    current_arr = np.clip(stretched, 0.0, 1.0).astype(np.float32, copy=False)
                elif a.ndim == 3 and a.shape[2] == 1:
                    stretched = stretch_mono_image(a[..., 0], target_median=0.25,
                                                   no_black_clip=no_black_clip)
                    current_arr = np.clip(stretched, 0.0, 1.0).astype(np.float32, copy=False)
                else:
                    stretched = stretch_color_image(a, target_median=0.25, linked=False,
                                                    no_black_clip=no_black_clip)
                    current_arr = np.clip(stretched, 0.0, 1.0).astype(np.float32, copy=False)
                _set_scene_from_arr(current_arr)
            except Exception as e:
                QMessageBox.warning(dlg, self.tr("Detail View"), self.tr("Autostretch failed:\n{0}").format(e))

        def _do_push_to_doc():
            dm = getattr(self, "doc_manager", None)
            mw = self._main_window() if hasattr(self, "_main_window") else None

            if dm is None or mw is None or not hasattr(mw, "_spawn_subwindow_for"):
                QMessageBox.critical(dlg, self.tr("Detail View"), self.tr("Cannot create document: missing DocManager or MainWindow."))
                return

            try:
                img = np.asarray(current_arr, dtype=np.float32)

                # Preserve mono where appropriate
                is_mono = (img.ndim == 2) or (img.ndim == 3 and img.shape[2] == 1)

                counter = getattr(self, "_detail_doc_counter", 0) + 1
                self._detail_doc_counter = counter
                name = f"DetailView_{counter}"

                meta = {
                    "display_name": name,
                    "file_path": name,
                    "bit_depth": "32-bit floating point",
                    "is_mono": bool(is_mono),
                    "original_header": getattr(self, "original_header", None),
                    "source": "Continuum Subtract — Detail View",
                }

                doc = dm.create_document(img, metadata=meta, name=name)
                mw._spawn_subwindow_for(doc)

                try:
                    if hasattr(self, "statusLabel") and self.statusLabel is not None:
                        self.statusLabel.setText(self.tr("Pushed detail view → '{0}'.").format(name))
                except Exception:
                    pass

            except Exception as e:
                QMessageBox.critical(dlg, self.tr("Detail View"), self.tr("Failed to create document:\n{0}").format(e))

        btn_autostretch.clicked.connect(_do_autostretch)
        btn_push.clicked.connect(_do_push_to_doc)
        btn_close.clicked.connect(dlg.accept)

        # Initial fit
        try:
            view.fit_to_item(pix_item)
        except Exception:
            pass

        dlg.zoom_bar = PreviewZoomBar.under(
            dlg,
            view.viewport(),
            actual=_zoom_1to1,
            zoom_out=view.zoom_out,
            zoom_in=view.zoom_in,
            fit=lambda: view.fit_to_item(pix_item),
            scale=lambda: abs(view.transform().m11()),
        )
        dlg.exec()


    def _pushResultsToDocs(self, results):
        dm = getattr(self, "doc_manager", None)
        mw = self._main_window()
        if dm is None or mw is None or not hasattr(mw, "_spawn_subwindow_for"):
            QMessageBox.critical(self, self.tr("Continuum Subtract"),
                                self.tr("Cannot create documents: missing DocManager or MainWindow."))
            return

        created = 0
        for entry in results:
            filt = entry["filter"]
            img  = np.asarray(entry["image"], dtype=np.float32)  # keep everything float32
            name = f"{filt}_ContSub"

            meta = {
                "display_name": name,                 # nice title in the UI
                "file_path": name,                    # placeholder path until user saves
                "bit_depth": "32-bit floating point",
                "is_mono": (img.ndim == 2 or (img.ndim == 3 and img.shape[2] == 1)),
                "original_header": self._result_header(filt),
                "source": "Continuum Subtract",
            }

            try:
                # create a proper ImageDocument and register it
                doc = dm.create_document(img, metadata=meta, name=name)
                # show it as an MDI subwindow
                mw._spawn_subwindow_for(doc)
                created += 1
            except Exception as e:
                QMessageBox.critical(self, self.tr("Continuum Subtract"),
                                    self.tr("Failed to create document '{0}':\n{1}").format(name, e))

        self.statusLabel.setText(self.tr("Created {0} document(s).").format(created))


    def update_status_label(self, message):
        self.statusLabel.setText(message)

    def showSpinner(self):
        self.spinnerLabel.setText(self.tr("Processing…"))
        self.spinnerLabel.show()
        if hasattr(self, "execute_button"):
            self.execute_button.setEnabled(False)
            self.starless_button.setEnabled(False)

    def hideSpinner(self):
        self.spinnerLabel.hide()
        self.spinnerLabel.clear()
        if hasattr(self, "execute_button"):
            self.execute_button.setEnabled(True)
            self.starless_button.setEnabled(True)

    def closeEvent(self, event):
        try:
            self._save_settings()
            QSettings().setValue(_SKEY + "geometry", self.saveGeometry())
        except Exception:
            pass
        # Parented here, so Qt would destroy them with us anyway -- close
        # them explicitly so they save their own geometry first.
        self._close_wb_diag()
        self._close_q_preview()
        # Disconnect all threads to prevent signals firing into a dead widget
        for t in list(getattr(self, '_calib_threads', {}).values()):
            try:
                t.calibration_ready.disconnect()
                t.processing_complete.disconnect()
                t.processing_complete_starless.disconnect()
                t.status_update.disconnect()
            except Exception:
                pass
        for t in list(getattr(self, '_final_threads', [])):
            try:
                t.finished.disconnect()
            except Exception:
                pass
        t, self._starless_maker = self._starless_maker, None
        if t is not None:
            try:                                 # thread_keeper holds it until it has stopped
                t.requestInterruption()
                for sig in (t.step, t.made, t.ended):
                    sig.disconnect()
            except Exception:
                pass
        try:
            self._release_memory()
        except Exception:
            pass
        super().closeEvent(event)

    def _release_memory(self):
        """Drop loaded channel arrays so RAM can be reclaimed on close."""
        if getattr(self, "_memory_released", False):
            return
        self._memory_released = True

        for attr in (
            "ha_image", "sii_image", "oiii_image", "red_image", "green_image", "osc_image",
            "ha_starless_image", "sii_starless_image", "oiii_starless_image",
            "red_starless_image", "green_starless_image", "osc_starless_image",
            "blue_image", "blue_starless_image",
            "hao3_image", "s2o3_image",
            "hao3_starless_image", "s2o3_starless_image",
            "_o3_from_hao3", "_o3_from_s2o3",
            "_o3_from_hao3_starless", "_o3_from_s2o3_starless",
            "combined_image",
        ):
            try:
                setattr(self, attr, None)
            except Exception:
                pass
        self._wb_diag_entries = []
        self._calib_threads = {}
        self._final_threads = []

        # Full-res balanced RGB lives in _calib_entries; drop it explicitly.
        try:
            for entry in list((getattr(self, "_calib_entries", None) or {}).values()):
                if isinstance(entry, dict):
                    entry["balanced"] = None
                    entry["preview"] = None
                    entry.pop("raw_star_pixels", None)
                    entry.pop("after_star_pixels", None)
            self._calib_entries = {}
        except Exception:
            self._calib_entries = {}

        try:
            from setiastro.saspro.free_torch_memory import trim_process_memory
            trim_process_memory()
        except Exception:
            pass

class ContinuumProcessingThread(QThread):
    # emitted once per filter when calibration is done (pre-subtraction)
    calibration_ready = pyqtSignal(dict)          # one entry dict per filter
    # emitted once per filter for the final result (post Q-accept)
    # (result, star_count, raw_star_pixels, after_star_pixels)
    processing_complete          = pyqtSignal(np.ndarray, int, np.ndarray, np.ndarray)
    processing_complete_starless = pyqtSignal(np.ndarray, int, np.ndarray, np.ndarray)
    status_update = pyqtSignal(str)

    # Max pixels on the long axis for the interactive preview. Big enough
    # that a fitted view rarely magnifies it; past that, the Q Preview
    # redraws what is on screen from the full-resolution frame.
    PREVIEW_MAX = 2048

    def __init__(self, nb_image, continuum_image, output_linear, *,
                 starless_nb=None, starless_cont=None, starless_only=False,
                 auto_min_stars: int = AUTO_STARS_DEFAULT,
                 auto_ladder=AUTO_SIGMA_LADDER,
                 denoise_linear: bool = False, denoise_strength: float = 0.90,
                 denoise_gpu: bool = True,
                 do_stretch: bool = True, do_median_sub: bool = True,
                 do_curves: bool = True, no_black_clip: bool = False,
                 method: str = CALIB_CLASSIC, line: str = "Ha", header=None,
                 cont_extra=None, starless_cont_extra=None,
                 curve_names: dict | None = None, curve_paths=None,
                 nb_fwhm: float = NB_FWHM_DEFAULT, per_star: bool = True,
                 continuum_type: str = CONT_STARS):
        super().__init__(parent=None)
        self.nb_image        = nb_image
        self.continuum_image = continuum_image
        # Spectrophotometric calibration (CALIB_PHOTOMETRIC). cont_extra is a
        # second continuum frame to blend with (blue, for OIII).
        self.method          = method
        self.line            = line
        self.header          = header
        self.cont_extra      = list(cont_extra or [])
        self.starless_cont_extra = list(starless_cont_extra or [])
        self.curve_names     = curve_names
        self.curve_paths     = list(curve_paths or [])
        self.nb_fwhm         = float(nb_fwhm)
        self.per_star        = bool(per_star)
        self.continuum_type  = continuum_type
        self.output_linear   = output_linear
        self.starless_nb     = starless_nb
        self.starless_cont   = starless_cont
        self.starless_only   = starless_only
        self.background_reference = None
        self.auto_min_stars  = int(auto_min_stars)
        self.auto_ladder     = tuple(float(v) for v in auto_ladder)
        # NOTE: no q_factor here. Q comes from the Q Preview dialog, per
        # filter, via set_accepted_q / run_final_subtract.
        self.used_sigma      = None     # resolved by the waterfall, for the UI
        self.denoise_linear  = bool(denoise_linear)
        self.denoise_strength = float(denoise_strength)
        self.denoise_gpu     = bool(denoise_gpu)
        self.do_stretch      = bool(do_stretch)
        self.do_median_sub   = bool(do_median_sub)
        self.do_curves       = bool(do_curves)
        self.no_black_clip   = bool(no_black_clip)

        # set by the tab after the user accepts Q values
        self._accepted_q: float | None = None

    def set_accepted_q(self, q: float):
        self._accepted_q = q

    # ── helpers (unchanged from original) ─────────────────────────────────────

    @staticmethod
    def _to_mono(img):
        a = np.asarray(img)
        if a.ndim == 3:
            if a.shape[2] == 3: return a[..., 0]
            if a.shape[2] == 1: return a[..., 0]
        return a

    @staticmethod
    def _as_rgb(nb, cont):
        r = np.asarray(nb,   dtype=np.float32)
        g = np.asarray(cont, dtype=np.float32)
        if r.ndim == 3: r = r[..., 0]
        if g.ndim == 3: g = g[..., 0]
        if r.dtype.kind in "ui":
            r = r / (255.0 if r.dtype == np.uint8 else 65535.0)
        if g.dtype.kind in "ui":
            g = g / (255.0 if g.dtype == np.uint8 else 65535.0)
        b = g
        return np.stack([r, g, b], axis=-1).astype(np.float32, copy=False)

    @staticmethod
    def _axis_floor(plane: np.ndarray) -> float:
        """Background + FIT_FLOOR_K sigma for one channel.

        This is the level a star has to clear before its flux means
        anything -- an aperture SNR of FIT_FLOOR_SNR on the circular
        median that is actually sampled. Measured per frame because the
        alternative -- a fixed number in [0,1] -- is only ever right for
        one exposure scale: on linear narrowband data the whole frame can
        sit below 0.02, and a 0.005 floor then throws away most of the
        field.
        """
        a = np.asarray(plane, dtype=np.float32).reshape(-1)
        a = a[np.isfinite(a)]
        if a.size == 0:
            return float(FIT_CLIP_LO)
        if a.size > 400_000:            # MAD on a sample is plenty
            a = a[:: max(1, a.size // 400_000)]
        med = float(np.median(a))
        mad = float(np.median(np.abs(a - med)))
        sigma = 1.4826 * mad
        if not np.isfinite(sigma) or sigma <= 0:
            sigma = float(np.std(a))
        return float(max(FIT_CLIP_LO, med + FIT_FLOOR_K * sigma))

    @classmethod
    def _plane_floors(cls, rgb: np.ndarray) -> tuple[float, float]:
        """(NB floor, broadband floor) for an (H,W,3) working image."""
        return (cls._axis_floor(rgb[..., 0]), cls._axis_floor(rgb[..., 1]))

    @staticmethod
    def _fit_ab(x, y):
        x = x.reshape(-1).astype(np.float32)
        y = y.reshape(-1).astype(np.float32)
        N = min(x.size, 100_000)
        if x.size > N:
            # np.random.choice(replace=False) permutes every index of the frame
            # (1.6 s per call on 22 MP, three calls per filter). Generator.choice
            # draws the same uniform sample in milliseconds; seeding it from the
            # global RNG keeps CLI runs (np.random.seed per step) repeatable.
            rng = np.random.default_rng(np.random.randint(0, 2**31 - 1))
            idx = rng.choice(x.size, N, replace=False)
            x = x[idx]; y = y[idx]
        # Reject samples saturated in EITHER axis — a star clipped at 1.0 in
        # both input and output gives a (1,1) point that falsely anchors the
        # fit at the top of the dynamic range.
        keep = (x < 0.95) & (y < 0.95) & (x > 0.005) & (y > 0.005) \
            & np.isfinite(x) & np.isfinite(y)
        if keep.sum() >= 10:
            x, y = x[keep], y[keep]
        A = np.vstack([x, np.ones_like(x)]).T
        a, b = np.linalg.lstsq(A, y, rcond=None)[0]
        return float(a), float(b)

    def _nonlinear_finalize_with_opts(self, lin_img: np.ndarray) -> np.ndarray:
        if not self.do_stretch:
            return np.clip(lin_img, 0.0, 1.0).astype(np.float32, copy=False)
        target_median = 0.25
        stretched = stretch_color_image(lin_img, target_median, True, False,
                                        no_black_clip=self.no_black_clip)
        if self.do_median_sub:
            stretched = stretched - 0.7 * np.median(stretched)
            stretched = np.clip(stretched, 0.0, 1.0)
        if self.do_curves:
            stretched = apply_curves_adjustment(stretched, np.median(stretched), 0.5)
        return np.clip(stretched, 0.0, 1.0).astype(np.float32, copy=False)

    def _compute_bg_pedestal(self, rgb):
        height, width, _ = rgb.shape
        num_boxes, box_size, iterations = 200, 25, 25
        boxes = [(np.random.randint(0, height - box_size),
                  np.random.randint(0, width - box_size)) for _ in range(num_boxes)]
        best = np.full(num_boxes, np.inf, dtype=np.float32)
        for _ in range(iterations):
            for i, (y, x) in enumerate(boxes):
                if y + box_size <= height and x + box_size <= width:
                    patch = rgb[y:y+box_size, x:x+box_size]
                    med = np.median(patch) if patch.size else np.inf
                    best[i] = min(best[i], med)
                    sv = []
                    for dy in (-1, 0, 1):
                        for dx in (-1, 0, 1):
                            yy, xx = y + dy*box_size, x + dx*box_size
                            if 0 <= yy < height-box_size and 0 <= xx < width-box_size:
                                p2 = rgb[yy:yy+box_size, xx:xx+box_size]
                                if p2.size: sv.append(np.median(p2))
                    if sv:
                        k = int(np.argmin(sv))
                        y += (k // 3 - 1) * box_size
                        x += (k %  3 - 1) * box_size
                        boxes[i] = (y, x)
        darkest = np.inf; ref = None
        for y, x in boxes:
            if y+box_size <= height and x+box_size <= width:
                patch = rgb[y:y+box_size, x:x+box_size]
                med = np.median(patch) if patch.size else np.inf
                if med < darkest:
                    darkest, ref = med, patch
        ped = np.zeros(3, dtype=np.float32)
        if ref is not None:
            self.background_reference = np.median(ref.reshape(-1, 3), axis=0)
            # per channel: same values as np.median(rgb, axis=(0, 1)), which
            # transposes the whole frame first (~2 s on 22 MP)
            chan_meds = np.array([np.median(np.array(rgb[..., c], order="C", copy=True),
                                            overwrite_input=True)
                                  for c in range(rgb.shape[2])])
            ped = np.maximum(0.0, chan_meds - self.background_reference)
            r_ref = float(self.background_reference[0])
            for ch in (1, 2):
                if self.background_reference[ch] < r_ref:
                    ped[ch] += (r_ref - self.background_reference[ch])
        return ped

    @staticmethod
    def _apply_pedestal(rgb, ped):
        return np.clip(rgb + ped.reshape(1, 1, 3), 0.0, 1.0)

    @staticmethod
    def _normalize_red_to_green(rgb):
        r = rgb[..., 0]; g = rgb[..., 1]
        mad_r = float(np.mean(np.abs(r - np.mean(r))))
        mad_g = float(np.mean(np.abs(g - np.mean(g))))
        med_r = float(np.median(r))
        med_g = float(np.median(g))
        g_gain = mad_g / max(mad_r, 1e-9)
        g_offs = -g_gain * med_r + med_g
        rgb2 = rgb.copy()
        rgb2[..., 0] = np.clip(r * g_gain + g_offs, 0.0, 1.0)
        return rgb2, g_gain, g_offs

    def _linear_subtract(self, rgb, Q, green_median):
        r = rgb[..., 0]; g = rgb[..., 1]
        return np.clip(r - Q * (g - green_median), 0.0, 1.0)

    def _denoise_linear_image(self, img: np.ndarray) -> np.ndarray:
        try:
            if img is None or _cc_denoise is None:
                return img
            preset = {
                "mode": "denoise",
                "denoise_luma": self.denoise_strength,
                "denoise_color": self.denoise_strength,
                "denoise_mode": "full",
                "separate_channels": False,
                "denoise_lite": False,
                "denoise_walking": False,
                "gpu": self.denoise_gpu,
                "chunk_size": 256,
                "overlap": 64,
                "temp_stretch": False,
                "target_median": 0.25,
            }
            arr = np.clip(np.asarray(img, dtype=np.float32), 0.0, 1.0)
            result = _cc_denoise(arr, preset)
            return np.clip(np.asarray(result, dtype=np.float32), 0.0, 1.0)
        except Exception as e:
            try: self.status_update.emit(self.tr("Cosmic Clarity denoise failed: {0}").format(e))
            except Exception: pass
            return img

    @staticmethod
    def _downsample(arr: np.ndarray, max_px: int) -> np.ndarray:
        """Downsample arr so its long axis is ≤ max_px."""
        h, w = arr.shape[:2]
        long = max(h, w)
        if long <= max_px:
            return arr
        scale = max_px / long
        nh, nw = max(1, int(h * scale)), max(1, int(w * scale))
        # simple block-average via reshape when divisible, otherwise slice stride
        try:
            if cv2 is not None:
                return cv2.resize(arr, (nw, nh), interpolation=cv2.INTER_AREA)
        except Exception:
            pass
        # fallback: nearest-neighbour via index stride
        sy = max(1, h // nh); sx = max(1, w // nw)
        return arr[::sy, ::sx][: nh, :nw]

    # ── spectrophotometric calibration (runs in thread) ──────────────────────

    @staticmethod
    def _mono_float(img) -> np.ndarray:
        a = np.asarray(img)
        if a.ndim == 3:
            a = a[..., 0]
        if a.dtype.kind in "ui":
            a = a.astype(np.float32) / (255.0 if a.dtype == np.uint8 else 65535.0)
        return np.asarray(a, dtype=np.float32)

    def _load_curves(self):
        if not self.curve_names or not self.curve_paths:
            return None
        try:
            return _ccal.load_curves(self.curve_paths, self.curve_names.get("sensor", "(None)"),
                                     self.curve_names.get("bb", []), self.curve_names.get("lp", []),
                                     self.line, self.nb_fwhm,
                                     bb_fallback=self.curve_names.get("fallback"))
        except Exception as e:
            print(f"[ContSub/{self.line}] curve library not read: {e}")
            return None

    def _photometric_rgb(self, nb, bbs, recipe, *, with_stars: bool) -> np.ndarray:
        """(NB matched, k*continuum, k*continuum) on the NB frame's grid: the
        same 'balanced' layout the Q Preview and final subtract use."""
        cal = recipe["cal"]
        k_used = float(recipe["k_used"])
        cont = _ccal.continuum_model(cal, bbs, with_stars=with_stars, k_used=k_used)
        cont *= np.float32(k_used)
        nbm = _ccal.matched_nb(cal, nb)
        shift = float(recipe.get("r_shift", 0.0) or 0.0)
        if shift:
            nbm = nbm - np.float32(shift)
        return np.stack([nbm, cont, cont], axis=-1)

    @staticmethod
    def _floor_shift(rgb, gmed, sigma) -> tuple[float, float]:
        """(shift, floor) putting the line image's floor -- its 2nd
        percentile on a binned copy, i.e. the emptiest sky, measured after
        the subtraction -- 5 sigma above zero. The NB pedestal would
        otherwise ride along and flatten every stretch; 5 sigma keeps all
        but ~3e-7 of the noise above the clip."""
        small = ContinuumProcessingThread._downsample(rgb, 1024)
        line = small[..., 0] - (small[..., 1] - np.float32(gmed))
        floor = float(np.percentile(line[np.isfinite(line)], 2.0))
        ped = float(np.clip(5.0 * float(sigma), 1e-4, 0.05))
        return floor - ped, ped

    @staticmethod
    def _photometric_line(rgb, q, gmed, recipe) -> np.ndarray:
        """NB - Q*k*continuum with the line the continuum frame itself
        carried put back (1 / (1 - Q*eps)) about the image's floor."""
        r = rgb[..., 0]
        lin = r - np.float32(q) * (rgb[..., 1] - np.float32(gmed))
        eps = float(recipe.get("eps", 0.0) or 0.0) * float(q)
        if 0.0 < eps < 0.5:
            bg = np.float32(recipe.get("out_bg", 0.0))
            lin = bg + (lin - bg) / np.float32(1.0 - eps)
        return np.clip(lin, 0.0, 1.0).astype(np.float32, copy=False)

    def _calibrate_photometric(self, nb, cont, name: str) -> dict | None:
        try:
            nb2 = self._mono_float(nb)
            bbs = [self._mono_float(cont)] + [self._mono_float(e) for e in self.cont_extra]
            if any(b.shape != nb2.shape for b in bbs):
                raise ValueError("the narrowband and continuum frames differ in size")
            self.status_update.emit(self.tr("[{0}] Measuring stars in both frames…").format(name))
            curves = self._load_curves()
            cal = _ccal.calibrate_pair(nb2, bbs, line=self.line, header=self.header,
                                       curves=curves, use_gaia=True,
                                       per_star=self.per_star, log=print)
            k_used = cal.k
            if self.continuum_type == CONT_GALAXY and np.isfinite(cal.k_galaxy):
                k_used = float(cal.k_galaxy)
            recipe = {
                "method": CALIB_PHOTOMETRIC, "cal": cal, "k_used": k_used,
                "continuum_type": self.continuum_type, "eps": cal.eps, "nb_bg": cal.nb_bg,
                "green_median": k_used * cal.cont_bg,
                "fit_star_count": int(cal.info.get("n_fit", 0)),
                "fit_raw": np.empty((0, 2), float), "fit_after": np.empty((0, 2), float),
                "fit_xy": None, "fit_shape": tuple(nb2.shape[:2]), "fit_sigma": None,
                "fit_floor": (FIT_CLIP_LO, FIT_CLIP_LO),
                "fit_floor_after": (FIT_CLIP_LO, FIT_CLIP_LO),
            }
            self.status_update.emit(self.tr("[{0}] Building the continuum model…").format(name))
            balanced = self._photometric_rgb(nb2, bbs, recipe, with_stars=self.per_star)
            shift, ped = self._floor_shift(balanced, recipe["green_median"],
                                           cal.info.get("nb_sigma", 0.0))
            balanced[..., 0] -= np.float32(shift)
            recipe["r_shift"] = shift          # the starless pass shifts the same
            recipe["out_bg"] = ped
            g = cal.info.get("gaia") or {}
            note = self.tr("Q = 1 = k {0:.4f} from {1} stars").format(k_used, cal.info.get("n_fit", 0))
            if g.get("used"):
                note += self.tr(" · Gaia XP {0}").format(g["n_fit"])
                if np.isfinite(cal.k_galaxy) and self.continuum_type != CONT_GALAXY:
                    note += self.tr(" · galaxy continuum at Q {0:.2f}").format(cal.k_galaxy / cal.k)
            return {
                "name": name,
                "balanced": balanced,
                "green_med": recipe["green_median"],
                "recipe": recipe,
                "preview": self._downsample(balanced, self.PREVIEW_MAX),
                "star_count": int(cal.info.get("n_fit", 0)),
                "used_sigma": None,
                "status_note": note,
            }
        except Exception as e:
            print(f"[ContSub/{name}] spectrophotometric calibration failed: {e}")
            self.status_update.emit(
                self.tr("[{0}] Star photometry failed ({1}); using the star white balance.").format(name, e))
            return None

    # ── calibration pass (runs in thread) ─────────────────────────────────────

    def _calibrate(self, nb, cont, name: str) -> dict | None:
        """
        Run everything up to (but not including) the linear subtract.
        Returns a dict that can be handed to QPreviewDialog and later
        to _final_subtract().
        """
        if self.method == CALIB_PHOTOMETRIC:
            entry = self._calibrate_photometric(nb, cont, name)
            if entry is not None:
                return entry
        try:
            rgb = self._as_rgb(nb, cont)

            self.status_update.emit(self.tr("[{0}] Background neutralization…").format(name))
            ped = self._compute_bg_pedestal(rgb)
            rgb = self._apply_pedestal(rgb, ped)

            self.status_update.emit(self.tr("[{0}] Normalizing red to green…").format(name))
            rgb, g_gain, g_offs = self._normalize_red_to_green(rgb)

            self.status_update.emit(
                self.tr("[{0}] Star-based white balance (auto σ)…").format(name))

            def _resolved(sig, _n=name):
                self.used_sigma = float(sig)
                self.status_update.emit(
                    self.tr("[{0}] star detection settled at σ={1:g}").format(_n, float(sig)))

            # reuse_cached_sources is deliberately OFF here. The cache in
            # starbasedwhitebalance is module-global and, in auto-σ mode, its
            # gate is image SHAPE alone -- so Ha, SII and OIII (same shape,
            # and calibrated in parallel threads) would silently share
            # whichever filter detected first, as would any same-size image
            # left behind by the White Balance tool. Each filter resolves its
            # own σ against its own data.
            balanced_rgb, star_count, _overlay, raw_pix, after_pix, star_xy = \
                apply_star_based_white_balance(
                    # with_overlay=False: nothing displays the star overlay
                    # any more, and building it costs a full-resolution
                    # autostretch plus one ellipse per detected star.
                    rgb, with_overlay=False,
                    reuse_cached_sources=False, return_star_colors=True,
                    # positions: so the diagnostics can say WHERE the
                    # fitted stars were, and so the fit can refuse to be
                    # decided by one crowded region.
                    return_positions=True,
                    auto_sigma=True,
                    auto_sigma_ladder=self.auto_ladder,
                    auto_sigma_min_stars=self.auto_min_stars,
                    on_sigma_resolved=_resolved,
                )

            wb_a = np.zeros(3, np.float32)
            wb_b = np.zeros(3, np.float32)
            for c in range(3):
                a, b = self._fit_ab(rgb[..., c], balanced_rgb[..., c])
                wb_a[c], wb_b[c] = a, b

            green_med = float(np.median(balanced_rgb[..., 1]))

            preview = self._downsample(balanced_rgb, self.PREVIEW_MAX)

            recipe = {
                "pedestal":    ped,
                "rnorm_gain":  g_gain,
                "rnorm_offs":  g_offs,
                "wb_a":        wb_a,
                "wb_b":        wb_b,
                "green_median": green_med,
                "fit_star_count": int(star_count),
                "fit_sigma": (float(self.used_sigma)
                              if self.used_sigma is not None else None),
                "fit_raw":   np.array(raw_pix,   copy=True),
                "fit_after": np.array(after_pix, copy=True),
                "fit_xy":    (None if star_xy is None
                              else np.array(star_xy, copy=True)),
                "fit_shape": tuple(rgb.shape[:2]),
                "fit_floor":       self._plane_floors(rgb),
                "fit_floor_after": self._plane_floors(balanced_rgb),
            }

            return {
                "name":       name,
                "balanced":   balanced_rgb,   # full-res, kept for final subtract
                "green_med":  green_med,
                "recipe":     recipe,
                "preview":    preview,         # downsampled
                "star_count": int(star_count),
                "used_sigma": (float(self.used_sigma)
                               if self.used_sigma is not None else None),
            }

        except Exception as e:
            self.status_update.emit(self.tr("[{0}] Calibration failed: {1}").format(name, e))
            return None

    def run_calibration_only(self, name: str):
        """Entry point: calibrate and emit calibration_ready. Called from run()."""
        if self.starless_only:
            self._run_starless_only_calibrate(name)
            return

        entry = self._calibrate(self.nb_image, self.continuum_image, name)
        if entry is not None:
            self.calibration_ready.emit(entry)

    def _run_starless_only_calibrate(self, name: str):
        """Starless-only path: no WB, just BG+norm, then emit calibration_ready."""
        try:
            rgb = self._as_rgb(self.starless_nb, self.starless_cont)
            self.status_update.emit(self.tr("[{0}] Background neutralization…").format(name))
            ped = self._compute_bg_pedestal(rgb)
            rgb = self._apply_pedestal(rgb, ped)
            self.status_update.emit(self.tr("[{0}] Normalizing…").format(name))
            rgb, _, _ = self._normalize_red_to_green(rgb)
            green_med = float(np.median(rgb[..., 1]))
            preview   = self._downsample(rgb, self.PREVIEW_MAX)
            recipe    = {
                "pedestal": np.zeros(3, np.float32),
                "rnorm_gain": 1.0, "rnorm_offs": 0.0,
                "wb_a": np.ones(3, np.float32), "wb_b": np.zeros(3, np.float32),
                "green_median": green_med,
                "fit_star_count": 0,
                "fit_sigma": None,
                "fit_raw":   np.empty((0, 2), float),
                "fit_after": np.empty((0, 2), float),
                "fit_xy":    None,
                "fit_shape": tuple(rgb.shape[:2]),
                "fit_floor":       (FIT_CLIP_LO, FIT_CLIP_LO),
                "fit_floor_after": (FIT_CLIP_LO, FIT_CLIP_LO),
                "starless_only": True,
            }
            entry = {
                "name":       name,
                "balanced":   rgb,
                "green_med":  green_med,
                "recipe":     recipe,
                "preview":    preview,
                "star_count": 0,
                "used_sigma": None,
            }
            self.calibration_ready.emit(entry)
        except Exception as e:
            self.status_update.emit(self.tr("[{0}] Starless calibration failed: {1}").format(name, e))

    def run_final_subtract(self, name: str, entry: dict, q: float):
        """
        Called from a second QThread (FinalSubtractThread) after Q is accepted.
        Does the actual subtraction + optional denoise + stretch and emits results.
        """
        try:
            balanced  = entry["balanced"]
            green_med = entry["green_med"]
            recipe    = entry["recipe"]
            is_sl     = recipe.get("starless_only", False)

            self.status_update.emit(self.tr("[{0}] Applying Q={1:.2f} subtraction…").format(name, q))
            photometric = recipe.get("method") == CALIB_PHOTOMETRIC
            if photometric:
                linear = self._photometric_line(balanced, q, green_med, recipe)
            else:
                linear = self._linear_subtract(balanced, q, green_med)

            if self.denoise_linear:
                self.status_update.emit(self.tr("[{0}] Denoising…").format(name))
                linear = self._denoise_linear_image(linear)

            star_count = recipe["fit_star_count"]
            raw_pix    = recipe["fit_raw"]
            after_pix  = recipe["fit_after"]

            if self.output_linear:
                result = np.clip(linear, 0, 1)
            else:
                self.status_update.emit(self.tr("[{0}] Stretching…").format(name))
                result = self._nonlinear_finalize_with_opts(linear)

            self._describe_final(name, recipe, q, green_med)
            sig = self.processing_complete_starless if is_sl else self.processing_complete
            sig.emit(result, star_count,
                     np.array(raw_pix), np.array(after_pix))

            # paired starless pass (apply same recipe + new Q)
            if (not is_sl and
                    self.starless_nb is not None and
                    self.starless_cont is not None):
                self.status_update.emit(self.tr("[{0}] Applying recipe to starless…").format(name))
                bbs_sl = None
                if photometric:
                    bbs_sl = ([self._mono_float(self.starless_cont)]
                              + [self._mono_float(e) for e in self.starless_cont_extra])
                    if len(bbs_sl) < len(recipe["cal"].weights):
                        bbs_sl = None           # no blue for the starless blend
                if photometric and bbs_sl is not None:
                    # Same alignment, blur, blend and k as the starry frame;
                    # no per-star terms, there are no stars.
                    rgb_sl = self._photometric_rgb(self._mono_float(self.starless_nb), bbs_sl,
                                                   recipe, with_stars=False)
                    lin_sl = self._photometric_line(rgb_sl, q, green_med, recipe)
                elif photometric:
                    raise ValueError("starless continuum is missing the blue frame")
                else:
                    rgb_sl = self._as_rgb(self.starless_nb, self.starless_cont)
                    rgb_sl = self._apply_pedestal(rgb_sl, recipe["pedestal"])
                    rgb_sl[..., 0] = np.clip(
                        rgb_sl[..., 0] * recipe["rnorm_gain"] + recipe["rnorm_offs"],
                        0.0, 1.0
                    )
                    for c in range(3):
                        rgb_sl[..., c] = np.clip(
                            rgb_sl[..., c] * recipe["wb_a"][c] + recipe["wb_b"][c],
                            0.0, 1.0
                        )
                    lin_sl = self._linear_subtract(rgb_sl, q, green_med)
                if self.denoise_linear:
                    lin_sl = self._denoise_linear_image(lin_sl)
                if self.output_linear:
                    res_sl = np.clip(lin_sl, 0, 1)
                else:
                    res_sl = self._nonlinear_finalize_with_opts(lin_sl)
                self.processing_complete_starless.emit(
                    res_sl, star_count,
                    np.array(raw_pix, copy=True),
                    np.array(after_pix, copy=True)
                )
                try:
                    from setiastro.saspro.process_console import detail
                    detail(f"{name}: starless pair subtracted with the same calibration and "
                           f"Q = {float(q):.2f}")
                except Exception:
                    pass

        except Exception as e:
            self.status_update.emit(self.tr("[{0}] Final subtract failed: {1}").format(name, e))

    def _describe_final(self, name: str, recipe: dict, q: float, green_med: float) -> None:
        """Write the committed subtraction for one filter to the process
        console: the formula as run, and the calibration it used (all values
        the calibration pass stored in the recipe). Never raises."""
        try:
            from setiastro.saspro.process_console import detail
            q = float(q)
            lines = []
            if recipe.get("method") == CALIB_PHOTOMETRIC:
                cal = recipe["cal"]
                info = cal.info or {}
                k = float(cal.k)
                k_used = float(recipe.get("k_used", k))
                shift = float(recipe.get("r_shift", 0.0) or 0.0)
                eps = float(recipe.get("eps", 0.0) or 0.0) * q
                lines.append(f"{name}: line = clip(NB_m − s − Q·k·(M − bg_M))   (spectrophotometric)")
                w = [float(v) for v in np.asarray(cal.weights).reshape(-1)]
                blur = "blur σ NB image {0:.2f} px, Continuum image {1} px".format(
                    float(cal.blur_nb), ", ".join(f"{float(s):.2f}" for s in (cal.blur_bb or [])) or "0")
                if len(w) > 1:
                    share = info.get("blend_share") or w
                    lines.append("NB_m, M: NB image and Continuum image blend (weights "
                                 + " + ".join(f"{v:.3f}" for v in w)
                                 + ", flux share " + " / ".join(f"{100 * float(v):.0f} %" for v in share)
                                 + f") on one grid and PSF; {blur}")
                else:
                    lines.append(f"NB_m, M: NB image and Continuum image on one grid and PSF; {blur}")
                lines.append(f"Q = {q:.2f} · k = {k_used:.5f}"
                             + ("" if abs(k_used - k) < 1e-12 else f" (galaxy continuum; stars {k:.5f})")
                             + f" · bg_M = {float(cal.cont_bg):.5f} · s = {shift:+.5f} puts the "
                             f"emptiest sky at {float(recipe.get('out_bg', 0.0) or 0.0):.5f}")
                n_fit, n_use = int(info.get("n_fit", 0)), int(info.get("n_usable", 0))
                sc = info.get("scatter_measured")
                lines.append(f"k fitted as the median NB/continuum star flux ratio (log, 2.5σ clip): "
                             f"{n_fit:,} of {n_use:,} usable stars"
                             + (f", scatter {100 * float(sc):.1f} %" if sc is not None else "")
                             + f" ({int(info.get('n_saturated', 0)):,} saturated left out)")
                g = info.get("gaia") or {}
                if g.get("used"):
                    lines.append(f"Gaia XP: {int(g.get('n_fit', 0)):,}/{int(g.get('n_xp', 0)):,} stars, "
                                 f"residual {100 * float(g.get('residual', 0.0)):.1f} %, colour term "
                                 f"{100 * float(g.get('colour_term', 0.0)):+.1f} %/mag, "
                                 f"{int(g.get('n_emission', 0)):,} with line emission")
                elif g.get("why"):
                    lines.append(f"Gaia XP not used: {g.get('why')}")
                if 0.0 < eps < 0.5:
                    lines.append(f"line the continuum carried put back: "
                                 f"line' = b + (line − b)/(1 − Q·ε),  Q·ε = {eps:.4f}")
                ps = info.get("per_star")
                if self.per_star and ps:
                    lines.append(f"per-star: {int(ps.get('n_cancelled', 0)):,} stars cancelled at their "
                                 f"own ratio, {int(ps.get('n_emission_kept', 0)):,} kept as line emission")
            else:
                ped = np.asarray(recipe.get("pedestal", np.zeros(3)), dtype=np.float64).reshape(-1)
                wa = np.asarray(recipe.get("wb_a", np.ones(3)), dtype=np.float64).reshape(-1)
                wb = np.asarray(recipe.get("wb_b", np.zeros(3)), dtype=np.float64).reshape(-1)
                gg = float(recipe.get("rnorm_gain", 1.0))
                go = float(recipe.get("rnorm_offs", 0.0))
                lines.append(f"{name}: line = clip(NB' − Q·(C' − med C'))   "
                             "(NB' and C' = NB image and Continuum image after the steps below)")
                if recipe.get("starless_only"):
                    lines.append("NB' = NB image normalized to the Continuum image (pedestal, "
                                 "mean-|dev| gain, median match); C' = Continuum image; no star "
                                 "white balance (starless pair only)")
                else:
                    lines.append(f"pedestal added: NB image {float(ped[0]):+.5f}, "
                                 f"Continuum image {float(ped[1]):+.5f}")
                    lines.append(f"NB image normalized to the Continuum image: ×{gg:.4f} {go:+.5f}"
                                 "  (gain = mean |C − mean C| / mean |NB − mean NB|, medians matched)")
                    sig = recipe.get("fit_sigma")
                    lines.append(f"star white balance on {int(recipe.get('fit_star_count', 0)):,} stars"
                                 + (f" (σ {float(sig):g})" if sig is not None else "")
                                 + "; as a least-squares line per channel (≤ 100,000 random "
                                 "pixels, 0.005–0.95 in both): "
                                 f"NB image ×{wa[0]:.4f} {wb[0]:+.5f},  "
                                 f"Continuum image ×{wa[1]:.4f} {wb[1]:+.5f}")
                lines.append(f"Q = {q:.2f} · med C' = {float(green_med):.5f}")
            tail = []
            if self.denoise_linear:
                tail.append(f"Cosmic Clarity denoise {self.denoise_strength:.2f}")
            if self.output_linear:
                tail.append("linear output")
            else:
                st = "stretched to median 0.25" if self.do_stretch else "clipped to [0,1]"
                if self.do_stretch and self.do_median_sub:
                    st += ", − 0.7·median"
                if self.do_stretch and self.do_curves:
                    st += ", curves 0.5"
                tail.append(st)
            lines.append(" · ".join(tail))
            detail(*lines)
        except Exception:
            pass

    def run(self):
        # This run() is only used for the calibration phase now.
        # The tab calls run_calibration_only() by kicking off one thread per filter.
        pass


class FinalSubtractThread(QThread):
    """Thin wrapper that calls thread.run_final_subtract() off the UI thread."""
    def __init__(self, thread: ContinuumProcessingThread,
                 name: str, entry: dict, q: float, parent=None):
        super().__init__(parent=None)
        self._t     = thread
        self._name  = name
        self._entry = entry
        self._q     = q

    def run(self):
        self._t.run_final_subtract(self._name, self._entry, self._q)