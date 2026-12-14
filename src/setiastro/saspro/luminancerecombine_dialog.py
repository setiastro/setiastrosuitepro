# src/setiastro/saspro/luminancerecombine_dialog.py
"""Recombine Luminance: pick an L source, tune it, and watch a live preview.

The math lives in luminancerecombine.py, which stays free of Qt widgets
because imageops/stretch.py imports it. This module is only the window, the
same split as lunar_solver / lunar_solver_dialog.

The preview:
  * shows the whole frame from a copy whose long side is at most _BASE_MAX px;
  * when you zoom in past that copy, recomputes the visible area at screen
    resolution (full resolution from 1:1 up), so chrominance NR and noise
    look as they will after Apply;
  * measures one display stretch on the target and uses it for before and
    after, so the comparison shows only what the recombine changes;
  * offers Before/After/Split/Side by side from widgets.before_after;
  * blends through the target's active mask as Apply does, and refreshes
    when the mask changes (target_doc.changed).

Apply runs the same computation as the headless command on the full image,
as one undo step, and records the settings for Replay. The grip carries the
same settings (get_preset) to a shortcut or, dropped on an image, to
run_recombine_luminance_via_preset.
"""
from __future__ import annotations

import math
import threading

import cv2
import numpy as np
from PyQt6.QtCore import (
    QCoreApplication, QEventLoop, QSettings, QSize, Qt, QThread, QTimer, pyqtSignal,
)
from PyQt6.QtGui import QImage, QPainter, QPixmap, QTransform
from PyQt6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFrame,
    QGraphicsPixmapItem, QGraphicsScene, QGraphicsView, QHBoxLayout, QLabel,
    QMessageBox, QPushButton, QScrollArea, QSizePolicy, QSlider, QVBoxLayout,
    QWidget,
)

from setiastro.saspro.luminancerecombine import (
    _boost_saturation,
    _chrominance_nr,
    _run_row_blocks,
    _source_titles_of,
    _to_float01_strict,
    blend_through_mask,
    canonicalize_luma_key,
    find_sensor_profile_key_by_display_name,
    guess_profile_from_metadata,
    iter_luma_profiles_by_category,
    recombine_luminance_compute,
    recombine_luminance_linear_scale,
    recombine_weights,
    source_for_target,
    source_luminance,
    target_mask,
)

_CTX = "RecombineLuminanceDialog"
COMMAND_ID = "recombine_luminance"
STEP_NAME = "Recombine Luminance"

_BASE_MAX = 1600            # long side of the whole-frame preview copy, px
_ROI_MAX_PX = 4_000_000     # largest screen-resolution crop a zoomed view computes
_ROI_PAD_SCREEN = 96        # screen px computed past each visible edge (small pans reuse it)
_TARGET_MEDIAN = 0.25       # preview auto-stretch
_ZOOM_MIN, _ZOOM_MAX = 0.02, 32.0
_DEBOUNCE_MS = 150


def _tr(text: str) -> str:
    return QCoreApplication.translate(_CTX, text)


def _root(a):
    while isinstance(getattr(a, "base", None), np.ndarray):
        a = a.base
    return a


def _same_img(a, b) -> bool:
    """The same pixels: the same array, or views of one buffer with the same
    start, shape and strides. A preview (ROI) tab's document hands out a
    new slice of its parent on every .image read."""
    if a is b:
        return True
    if not (isinstance(a, np.ndarray) and isinstance(b, np.ndarray)):
        return False
    return (a.shape == b.shape and a.strides == b.strides and a.dtype == b.dtype
            and a.__array_interface__["data"][0] == b.__array_interface__["data"][0]
            and _root(a) is _root(b))


def _mask_layer_data(layer):
    """A mask layer's array, looked up the way extract_mask_resized does.
    A bare array first: its .data is a new memoryview on every read, which
    would make the mask look changed every time."""
    if isinstance(layer, np.ndarray):
        return layer
    for attr in ("data", "mask", "image", "array"):
        v = getattr(layer, attr, None)
        if v is not None:
            return v
    if isinstance(layer, dict):
        for k in ("data", "mask", "image", "array"):
            if layer.get(k) is not None:
                return layer[k]
    return layer if isinstance(layer, np.ndarray) else None


def _same_mask(a, b) -> bool:
    """Mask tokens (id, layer, data, revision) are equal, by identity."""
    if a is None or b is None:
        return a is b
    return a[0] == b[0] and a[1] is b[1] and a[2] is b[2] and a[3] == b[3]


class _MaskSnapshot:
    """What target_mask reads (active_mask_id, masks), taken on the GUI
    thread so a worker never walks the live document."""
    __slots__ = ("active_mask_id", "masks")

    def __init__(self, mid, layer):
        self.active_mask_id = mid
        self.masks = {mid: layer}


# ─────────────────────────────────────────────────────────────────────────
# Preview rendering (worker thread; no widgets)
# ─────────────────────────────────────────────────────────────────────────
def _as_float(a) -> np.ndarray:
    """The image as float32 without copying a float32 one. Integer images are
    scaled as to_float01_strict does. Not clipped: whoever crops clips."""
    a = np.asarray(a)
    if a.dtype == np.float32:
        return a
    return _to_float01_strict(a)


def _clip01(a) -> np.ndarray:
    return np.clip(np.asarray(a, dtype=np.float32), 0.0, 1.0)


def _base_size(w: int, h: int) -> tuple[int, int]:
    s = min(1.0, _BASE_MAX / float(max(w, h, 1)))
    return max(1, int(round(w * s))), max(1, int(round(h * s)))


def _resize(a, ws: int, hs: int) -> np.ndarray:
    a = np.ascontiguousarray(a, dtype=np.float32)
    if a.shape[1] == ws and a.shape[0] == hs:
        return a
    return cv2.resize(a, (int(ws), int(hs)), interpolation=cv2.INTER_AREA)


def _full_luminance(src_img, resolved: str, w, hw: tuple[int, int]) -> np.ndarray:
    """The L plane on the target's pixel grid, as Apply builds it: a mono
    source as is, a colour one through the profile; resized to the target
    when the sizes differ. A mono float32 source is not copied (crops clip)."""
    src = np.asarray(src_img)
    if src.ndim == 2 or (src.ndim == 3 and src.shape[2] == 1):
        L = _as_float(src if src.ndim == 2 else src[..., 0])
    else:
        L = source_luminance(src, resolved, w)
    if L.shape[:2] != tuple(hw):
        L = cv2.resize(_clip01(np.ascontiguousarray(L)), (int(hw[1]), int(hw[0])),
                       interpolation=cv2.INTER_LINEAR)
    return L


def _to_u8(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float32)
    out = np.empty(a.shape, dtype=np.uint8)

    def _blk(r0, r1):
        out[r0:r1] = (np.clip(a[r0:r1], 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)

    _run_row_blocks(a.shape[0], _blk, block=max(1, (1 << 18) // max(1, a.shape[1])))
    return out


def _display_qimage(a: np.ndarray, stretch) -> QImage:
    """Float RGB through the shared display stretch (or none) as an RGB888
    QImage that owns its bytes. A QImage, unlike a QPixmap, may be built off
    the GUI thread."""
    if stretch is not None:
        from setiastro.saspro.widgets.before_after import apply_display_stretch
        a = apply_display_stretch(a, stretch)
    u8 = np.ascontiguousarray(_to_u8(a)[..., :3])
    h, w = u8.shape[:2]
    q = QImage(u8.data, w, h, int(u8.strides[0]), QImage.Format.Format_RGB888).copy()
    try:
        from setiastro.saspro.color_space_manager import tag_qimage_with_working_color_space
        q = tag_qimage_with_working_color_space(q)
    except Exception:
        pass
    return q


def _render(job: dict) -> dict:
    """One preview. The caches come in as None when they must be built and
    go back out in the result to be kept for the next run."""
    tgt = job["target"]
    H, W = tgt.shape[:2]
    p = job["params"]
    resolved, w, _name, rw = recombine_weights(p["method"])
    res = {"gen": job["gen"]}

    L_full = job.get("L")
    if L_full is None:
        L_full = _full_luminance(job["source"], resolved, w, (H, W))
        res["L"] = L_full

    base_s = job.get("base_s")
    if base_s is None and (job["need_base"] or job.get("stretch") is None):
        ws, hs = _base_size(W, H)
        base_s = _clip01(_resize(_as_float(tgt), ws, hs))
        res["base_s"] = base_s

    # One display stretch for every layer, measured on the target. The
    # before is built at full resolution so it is exact at any zoom.
    if job.get("stretch") is None:
        params = None
        if job["auto"]:
            from setiastro.saspro.widgets.before_after import display_stretch_params
            params = display_stretch_params(base_s, target_median=_TARGET_MEDIAN,
                                            linked=True, ignore_zeros=True)
        res["stretch"] = params
        res["before"] = _display_qimage(_as_float(tgt), params)
        stretch = params
    else:
        stretch = job["stretch"][0]

    def _recombine(rgb_pre, L):
        return recombine_luminance_linear_scale(
            rgb_pre, L, weights=rw, blend=float(p["blend"]),
            highlight_soft_knee=float(p["knee"]), pedestal=float(p["pedestal"]))

    sat, cnr = float(p["sat"]), float(p["cnr"])

    # The target's active mask on its pixel grid: white takes the
    # recombine, black keeps the untouched target (as Apply blends)
    M_full = None
    if job.get("mask") is not None:
        M_full = job.get("M")
        if M_full is None:
            M_full = target_mask(job["mask"], H, W)
            res["M"] = M_full

    if job["need_base"]:
        hs, ws = base_s.shape[:2]
        L_s = job.get("L_s")
        if L_s is None:
            L_s = _clip01(_resize(L_full, ws, hs))
            res["L_s"] = L_s
        pre_s = job.get("pre_s")
        if pre_s is None:
            # chrominance NR sigma is in image pixels: scale it to the copy
            pre_s = _chrominance_nr(_boost_saturation(base_s, sat), cnr * ws / float(W))
            res["pre_s"] = pre_s
        out_s = _recombine(pre_s, L_s)
        if M_full is not None:
            M_s = job.get("M_s")
            if M_s is None:
                M_s = _clip01(_resize(M_full, ws, hs))
                res["M_s"] = M_s
            out_s = blend_through_mask(base_s, out_s, M_s)
        res["base"] = _display_qimage(out_s, stretch)
        res["base_size"] = (ws, hs)

    roi = job.get("roi")
    if roi is not None:
        x0, y0, x1, y1, r = roi
        pad = int(math.ceil(3.0 * cnr)) + 2 if cnr >= 0.1 else 0
        X0, Y0 = max(0, x0 - pad), max(0, y0 - pad)
        X1, Y1 = min(W, x1 + pad), min(H, y1 + pad)
        b = _to_float01_strict(tgt[Y0:Y1, X0:X1])
        Lc = _clip01(L_full[Y0:Y1, X0:X1])
        Mc = M_full[Y0:Y1, X0:X1] if M_full is not None else None
        wc, hc = X1 - X0, Y1 - Y0
        sx = sy = 1.0
        if r < 0.999:
            wr, hr = max(1, int(round(wc * r))), max(1, int(round(hc * r)))
            b = _resize(b, wr, hr)
            Lc = _resize(Lc, wr, hr)
            if Mc is not None:
                Mc = _clip01(_resize(Mc, wr, hr))
            sx, sy = wr / float(wc), hr / float(hc)
        out = _recombine(_chrominance_nr(_boost_saturation(b, sat), cnr * sx), Lc)
        if Mc is not None:
            out = blend_through_mask(b, out, Mc)
        jx0, jy0 = int(round((x0 - X0) * sx)), int(round((y0 - Y0) * sy))
        jx1, jy1 = int(round((x1 - X0) * sx)), int(round((y1 - Y0) * sy))
        out = out[jy0:jy1, jx0:jx1]
        if out.size:
            res["roi"] = (_display_qimage(out, stretch),
                          X0 + jx0 / sx, Y0 + jy0 / sy, 1.0 / sx, 1.0 / sy)
    return res


class _PreviewWorker(QThread):
    ready = pyqtSignal(object)

    def __init__(self, job: dict):
        super().__init__()          # no parent: thread_keeper owns it
        self.job = job

    def run(self):
        try:
            res = _render(self.job)
        except Exception as e:
            res = {"gen": self.job.get("gen"), "error": f"{type(e).__name__}: {e}"}
        res["meta"] = self.job.get("meta")
        self.job = None             # drop the image references now
        self.ready.emit(res)


def _run_in_thread(fn):
    """Run fn on a plain thread while the GUI keeps painting (no user input),
    and return its result or raise its exception. A plain thread, not a
    QThread: the process console counts QThread starts as part of a step."""
    box: dict = {}

    def _run():
        try:
            box["r"] = fn()
        except BaseException as e:      # handed back to the caller below
            box["e"] = e

    t = threading.Thread(target=_run, name="RecombineLuminanceApply", daemon=True)
    t.start()
    while t.is_alive():
        QApplication.processEvents(QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents, 50)
        t.join(0.02)
    if "e" in box:
        raise box["e"]
    return box.get("r")


# ─────────────────────────────────────────────────────────────────────────
# Widgets
# ─────────────────────────────────────────────────────────────────────────
class _PreviewView(QGraphicsView):
    """Wheel zooms about the cursor, drag pans. In fit mode the image is
    refitted whenever the view changes size."""

    viewChanged = pyqtSignal()

    def __init__(self, scene, parent=None):
        super().__init__(scene, parent)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        self.fit_mode = True
        self.horizontalScrollBar().valueChanged.connect(self._changed)
        self.verticalScrollBar().valueChanged.connect(self._changed)

    def _changed(self, *_):
        self.viewChanged.emit()

    def zoom(self) -> float:
        return float(self.transform().m11())

    def zoom_by(self, f: float, *, at_mouse: bool = False):
        z = self.zoom()
        if z <= 0:
            return
        nz = max(_ZOOM_MIN, min(_ZOOM_MAX, z * float(f)))
        if abs(nz - z) < 1e-9:
            return
        old = self.transformationAnchor()
        if not at_mouse:
            self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.scale(nz / z, nz / z)
        self.setTransformationAnchor(old)
        self.fit_mode = False
        self.viewChanged.emit()

    def zoom_to(self, z: float):
        cur = self.zoom()
        if cur > 0:
            self.zoom_by(float(z) / cur)
            self.fit_mode = False

    def fit(self):
        r = self.scene().sceneRect()
        self.fit_mode = True
        if r.isEmpty():
            return
        self.fitInView(r, Qt.AspectRatioMode.KeepAspectRatio)
        self.viewChanged.emit()

    def wheelEvent(self, ev):
        dy = ev.angleDelta().y()
        if dy == 0:
            ev.ignore()
            return
        self.zoom_by(1.25 if dy > 0 else 0.8, at_mouse=True)
        ev.accept()

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        if self.fit_mode:
            self.fit()
        else:
            self.viewChanged.emit()


class _SettingsScroll(QScrollArea):
    """The settings column: as tall as its contents when the window has the
    room, scrolling when it has not (survey_gradient's pattern: a plain
    QScrollArea caps its size hint at ~24 lines and mis-measures wrapping
    labels)."""

    _MIN_H = 200

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        self.viewport().setAutoFillBackground(False)

    def setWidget(self, w):
        w.setAutoFillBackground(False)
        super().setWidget(w)

    def content_height(self, width: int | None = None) -> int:
        w = self.widget()
        if w is None:
            return 0
        if width is None or width <= 0:
            width = self.viewport().width() if self.viewport().width() > 0 else w.sizeHint().width()
        if w.hasHeightForWidth():
            h = w.heightForWidth(int(width))
            if h >= 0:
                return h
        return w.sizeHint().height()

    def hasHeightForWidth(self):
        w = self.widget()
        return w is not None and w.hasHeightForWidth()

    def heightForWidth(self, width):
        return self.content_height(width) if self.widget() is not None else -1

    def sizeHint(self):
        w = self.widget()
        if w is None:
            return super().sizeHint()
        return QSize(w.sizeHint().width(), self.content_height())

    def minimumSizeHint(self):
        w = self.widget()
        if w is None:
            return super().minimumSizeHint()
        return QSize(w.minimumSizeHint().width(), min(self.content_height(), self._MIN_H))


def _unwrap(d):
    try:
        from setiastro.saspro.headless_utils import unwrap_docproxy
        return unwrap_docproxy(d)
    except Exception:
        return d


def _same_doc(a, b) -> bool:
    if a is None or b is None:
        return False
    return a is b or _unwrap(a) is _unwrap(b)


def _candidate_docs(main, target_doc) -> list:
    """(title, doc) for every other open image that can serve as L: mono,
    or 1/3-channel."""
    out = []
    try:
        docs = main._subwindow_docs()
    except Exception:
        docs = []
    for title, d in docs:
        if _same_doc(d, target_doc):
            continue
        img = getattr(d, "image", None)
        if img is None:
            continue
        if img.ndim == 2 or (img.ndim == 3 and img.shape[2] in (1, 3)):
            out.append((title, d))
    return out


def _doc_name(doc) -> str:
    try:
        return str(doc.display_name())
    except Exception:
        return "image"


# ─────────────────────────────────────────────────────────────────────────
# Dialog
# ─────────────────────────────────────────────────────────────────────────
class RecombineLuminanceDialog(QDialog):
    """Recombine Luminance with a live preview. The target is the colour
    image the tool was opened on. Non-modal, so an image's tab can be dropped
    on the source list. WA_DeleteOnClose is set by the opener
    (open_recombine_luminance_dialog)."""

    _GEOMETRY_KEY = "recombine_luminance/window_geometry"
    _ADVANCED_KEY = "recombine_luminance/advanced_open"
    _COMPARE_KEY = "recombine_luminance/compare"

    def __init__(self, main, target_doc, parent=None):
        super().__init__(parent if parent is not None else main)
        self._main = main
        self.target_doc = target_doc
        self.setWindowTitle(self.tr("Recombine Luminance"))
        self.setWindowFlag(Qt.WindowType.Window, True)
        import platform
        if platform.system() == "Darwin":
            self.setWindowFlag(Qt.WindowType.Tool, True)
        self.setWindowModality(Qt.WindowModality.NonModal)
        self.setModal(False)

        self._closed = False
        self._applying = False
        self._geom_restored = False
        self._user_override = False     # the user picked a profile: keep it
        self._gen = 0
        self._pv_thread = None
        self._pv_pending = False
        # caches (holding the arrays they were made from, compared with
        # _same_img / _same_mask)
        self._c_L = None        # (source image, method, target (H, W), L on the target grid, L_s)
        self._c_base = None     # (target image, base copy)
        self._c_pre = None      # (target image, sat, cnr, pre-processed copy)
        self._c_stretch = None  # (target image, auto, stretch params, before pixmap)
        self._c_mask = None     # (mask token, target (H, W), mask on the target grid, mask copy)
        self._mask_rev = 0      # bumped by target_doc.changed (a mask edited in place)
        self._base_state = None  # (target, source, key, auto, mask token) of the copy on screen
        self._roi_state = None   # (target, source, key, auto, mask token, x0, y0, x1, y1, r)
        self._img_size = None
        self._base_size = None

        self._pv_timer = QTimer(self)
        self._pv_timer.setSingleShot(True)
        self._pv_timer.setInterval(_DEBOUNCE_MS)
        self._pv_timer.timeout.connect(self._start_preview)
        self._busy_timer = QTimer(self)        # "Updating" only for slow runs
        self._busy_timer.setSingleShot(True)
        self._busy_timer.setInterval(300)
        self._busy_timer.timeout.connect(self._show_busy)

        self._build_ui()
        self._populate_sources()
        self._select_profile_key(self._pick_default_for_source(self._current_source()))

        # Sources come and go while the dialog is open; disconnected in _shutdown
        self._dm = getattr(main, "docman", None) or getattr(main, "doc_manager", None)
        self._dm_conn = None
        if self._dm is not None and hasattr(self._dm, "documentRemoved"):
            try:
                self._dm.documentRemoved.connect(self._on_doc_removed)
                self._dm.documentAdded.connect(self._on_doc_added)
                self._dm_conn = True
            except Exception:
                self._dm_conn = None

        # A mask applied, removed or edited on the target (and undo) emits
        # changed: refresh the preview. The signal object is kept so _shutdown
        # disconnects the one connected (a view's proxy re-resolves).
        self._doc_changed_sig = None
        try:
            sig = getattr(self.target_doc, "changed", None)
            if sig is not None:
                sig.connect(self._on_target_changed)
                self._doc_changed_sig = sig
        except Exception:
            self._doc_changed_sig = None

        self._schedule_preview()

    # ── UI ──────────────────────────────────────────────────────────────
    def _build_ui(self):
        from setiastro.saspro.widgets.before_after import BeforeAfterCompare
        from setiastro.saspro.widgets.hold_preview import compare_hint
        from setiastro.saspro.widgets.factory_reset import make_reset_button, snapshot_controls
        from setiastro.saspro.widgets.themed_buttons import themed_toolbtn

        root = QHBoxLayout(self)

        # Preview (left)
        left = QVBoxLayout()
        self.scene = QGraphicsScene(self)
        self.view = _PreviewView(self.scene, self)
        hint = compare_hint(self.tr("Preview of the whole image. Mouse wheel zooms, drag pans; in Split mode, "
                                    "drag the divider line."))
        self._pix_base = QGraphicsPixmapItem()
        self._pix_base.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
        self._pix_roi = QGraphicsPixmapItem()
        self._pix_roi.setZValue(1.0)
        self._pix_roi.setVisible(False)
        for it in (self._pix_base, self._pix_roi):
            it.setToolTip(hint)      # the view shows item tooltips only
            self.scene.addItem(it)
        self._cmp = BeforeAfterCompare(self.view, self.scene, [self._pix_base, self._pix_roi],
                                       settings_key=self._COMPARE_KEY, host=self)
        self._cmp.fitRequested.connect(self.view.fit)
        left.addWidget(self._cmp.toolbar)

        zrow = QHBoxLayout()
        zrow.setSpacing(4)
        self.btn_zoom_out = themed_toolbtn("zoom-out", self.tr("Zoom Out"))
        self.btn_zoom_in = themed_toolbtn("zoom-in", self.tr("Zoom In"))
        self.btn_zoom_1 = themed_toolbtn("zoom-original", "1:1")
        self.btn_fit = themed_toolbtn("zoom-fit-best", self.tr(
            "Fit the whole image in the preview and keep it fitted as the window is "
            "resized."))
        for b, fallback in ((self.btn_zoom_out, "−"), (self.btn_zoom_in, "+"),
                            (self.btn_zoom_1, "1:1"), (self.btn_fit, self.tr("Fit"))):
            if b.icon().isNull():
                b.setText(fallback)
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            zrow.addWidget(b)
        self.btn_zoom_out.clicked.connect(lambda: self.view.zoom_by(0.8))
        self.btn_zoom_in.clicked.connect(lambda: self.view.zoom_by(1.25))
        self.btn_zoom_1.clicked.connect(lambda: self.view.zoom_to(1.0))
        self.btn_fit.clicked.connect(self.view.fit)
        self.lbl_zoom = QLabel("")
        self.lbl_zoom.setMinimumWidth(44)
        zrow.addWidget(self.lbl_zoom)
        zrow.addSpacing(12)
        self.cb_autostretch = QCheckBox(self.tr("Auto-stretch preview"))
        self.cb_autostretch.setToolTip(self.tr(
            "Stretch the preview so linear (unstretched) data is visible. Display only: "
            "the image itself is never stretched. On when the image looks linear."))
        try:
            from setiastro.saspro.first_steps_tour import looks_linear
            self.cb_autostretch.setChecked(bool(looks_linear(self.target_doc.image)))
        except Exception:
            self.cb_autostretch.setChecked(True)
        self.cb_autostretch.toggled.connect(lambda *_: self._schedule_preview())
        zrow.addWidget(self.cb_autostretch)
        zrow.addStretch(1)
        self.lbl_status = QLabel("")
        self.lbl_status.setStyleSheet("color:#9a9a9a;")
        zrow.addWidget(self.lbl_status)
        left.addLayout(zrow)
        left.addWidget(self.view, 1)
        root.addLayout(left, 1)

        self.view.viewChanged.connect(self._on_view_changed)

        # Settings (right)
        settings = QWidget()
        lay = QVBoxLayout(settings)
        lay.setContentsMargins(0, 0, 6, 0)

        self.lbl_target = QLabel(self.tr("Target image: {0}").format(_doc_name(self.target_doc)))
        self.lbl_target.setWordWrap(True)
        self.lbl_target.setToolTip(self.tr(
            "The color image whose luminance is replaced. To use another one, click its "
            "window and open Recombine Luminance again."))
        lay.addWidget(self.lbl_target)
        lay.addSpacing(6)

        lay.addWidget(QLabel(self.tr("Luminance source:")))
        self.src_combo = QComboBox()
        self.src_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.src_combo.setMinimumContentsLength(16)
        lay.addWidget(self.src_combo)
        # an image's tab dropped on the list picks it (the dialog is non-modal for this)
        from setiastro.saspro.view_drop import install_combo_view_drop
        install_combo_view_drop(self.src_combo, repopulate=self._populate_sources)

        lay.addSpacing(8)
        lbl_prof = QLabel(
            self.tr("Luminance weighting profile:\n"
            "Controls how R, G, B are weighted when computing/replacing Y.\n"
            "For sensor data, pick the matching sensor; Rec.709 is a safe default."))
        lbl_prof.setWordWrap(True)
        lay.addWidget(lbl_prof)
        self.profile_combo = QComboBox()
        self.profile_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.profile_combo.setMinimumContentsLength(16)
        self._fill_profiles()
        lay.addWidget(self.profile_combo)

        lay.addSpacing(8)
        lbl_blend = QLabel(self.tr("Blend strength  (1.0 = full L replacement):"))
        lbl_blend.setWordWrap(True)
        lay.addWidget(lbl_blend)
        row, self.blend_slider, self.blend_spin = self._linked_row(0.0, 1.0, 2, 0.05, 1.0)
        lay.addLayout(row)

        lay.addSpacing(8)
        self.adv_btn = QPushButton(self.tr("▶  Advanced"))
        self.adv_btn.setCheckable(True)
        self.adv_btn.setFlat(True)
        self.adv_btn.setStyleSheet("text-align:left; font-weight:600;")
        lay.addWidget(self.adv_btn)

        self.adv_frame = QFrame()
        self.adv_frame.setFrameShape(QFrame.Shape.StyledPanel)
        self.adv_frame.setVisible(False)
        adv = QVBoxLayout(self.adv_frame)
        adv.setContentsMargins(8, 6, 8, 6)
        adv.setSpacing(6)

        def _adv_label(text):
            lab = QLabel(text)
            lab.setWordWrap(True)
            adv.addWidget(lab)

        _adv_label(self.tr("Saturation boost  (0.0 = no change, applied before recombine):\n"
            "Enriches colour before L is placed — cannot skew the new luminance.\n"
            "Negative values desaturate."))
        row, self.sat_slider, self.sat_spin = self._linked_row(-1.0, 3.0, 2, 0.05, 0.0, scale=100)
        adv.addLayout(row)
        adv.addSpacing(4)
        _adv_label(self.tr("Chrominance NR  (σ px, 0.0 = disabled, applied before recombine):\n"
            "Blurs only Cb/Cr — preserves luma detail while reducing colour noise.\n"
            "Typical range: 0.5–3.0 px."))
        row, self.cnr_slider, self.cnr_spin = self._linked_row(0.0, 20.0, 1, 0.5, 0.0, scale=10)
        adv.addLayout(row)
        adv.addSpacing(4)
        _adv_label(self.tr("Noise-floor pedestal  (0.05 = default 5% lift):\n"
            "Prevents near-zero hue skew in deep shadows.\n"
            "0.0 = disabled (pure linear scaling)."))
        row, self.ped_slider, self.ped_spin = self._linked_row(0.0, 0.5, 3, 0.005, 0.05, scale=1000)
        adv.addLayout(row)
        adv.addSpacing(4)
        _adv_label(self.tr("Highlight soft-knee  (0.0 = disabled):\n"
            "Compresses over-bright scaling to protect highlights."))
        row, self.knee_slider, self.knee_spin = self._linked_row(0.0, 1.0, 2, 0.05, 0.0)
        adv.addLayout(row)
        lay.addWidget(self.adv_frame)
        lay.addStretch(1)
        self.adv_btn.toggled.connect(self._toggle_advanced)

        self._settings_scroll = _SettingsScroll()
        self._settings_scroll.setWidget(settings)

        right_w = QWidget()
        right_w.setFixedWidth(380)
        right = QVBoxLayout(right_w)
        right.setContentsMargins(0, 0, 0, 0)
        right.addWidget(self._settings_scroll, 1)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self.btn_apply = QPushButton(self.tr("Apply"))
        self.btn_apply.setToolTip(self.tr(
            "Recombine the full-resolution image as one undoable step, then close."))
        self.btn_apply.setDefault(True)
        self.btn_apply.clicked.connect(self._apply)
        self.btn_reset = make_reset_button(self)
        self.btn_reset.clicked.connect(self._reset_to_factory)
        self.btn_close = QPushButton(self.tr("Close"))
        self.btn_close.clicked.connect(self.reject)
        for b in (self.btn_apply, self.btn_reset, self.btn_close):
            buttons.addWidget(b)
        right.addLayout(buttons)

        # Grip (left) and help (right) on their own row under the buttons
        help_row = QHBoxLayout()
        help_row.setContentsMargins(0, 0, 0, 0)
        try:
            from setiastro.saspro.shortcuts import PresetDragHandle   # here: no import cycle
            self.preset_drag_handle = PresetDragHandle(
                COMMAND_ID, self.get_preset, icon=_tool_icon(),
                tooltip=self.tr(
                    "Drag to the canvas to create a Recombine Luminance shortcut with "
                    "these exact settings, including the luminance source.\n"
                    "Drop directly on an image to apply them headlessly."),
                parent=self,
            )
            help_row.addWidget(self.preset_drag_handle)
        except Exception:
            self.preset_drag_handle = None
        help_row.addStretch(1)
        try:
            from setiastro.saspro.help_support import make_help_button
            help_row.addWidget(make_help_button("luminance_recombine", self))
        except Exception:
            pass
        right.addLayout(help_row)
        root.addWidget(right_w)

        self.src_combo.currentIndexChanged.connect(self._on_source_changed)
        self.profile_combo.activated.connect(self._on_profile_user_changed)   # user only
        self.profile_combo.currentIndexChanged.connect(lambda *_: self._schedule_preview())
        for sp in (self.blend_spin, self.sat_spin, self.cnr_spin, self.ped_spin, self.knee_spin):
            sp.valueChanged.connect(lambda *_: self._schedule_preview())

        self.resize(1180, 760)
        # Factory defaults: the slider values above. The source, the profile
        # (Reset re-picks it), the Advanced fold and the preview's display
        # choices stay as they are.
        self._factory = snapshot_controls(
            self, exclude=(self.src_combo, self.profile_combo, self.adv_btn,
                           self._cmp.toolbar, self.cb_autostretch))

        try:
            open_adv = QSettings().value(self._ADVANCED_KEY, False, type=bool)
        except Exception:
            open_adv = False
        self.adv_btn.setChecked(bool(open_adv))

    def _linked_row(self, lo, hi, decimals, step, default, scale=100):
        """(row layout, slider, spin box); scale sets the slider's int range."""
        row = QHBoxLayout()
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(int(round(lo * scale)), int(round(hi * scale)))
        slider.setValue(int(round(default * scale)))
        spin = QDoubleSpinBox()
        spin.setRange(lo, hi)
        spin.setSingleStep(step)
        spin.setDecimals(decimals)
        spin.setValue(default)
        spin.setFixedWidth(72)
        slider.valueChanged.connect(lambda v, s=spin, sc=scale: s.setValue(v / sc))
        spin.valueChanged.connect(lambda v, sl=slider, sc=scale: sl.setValue(int(round(v * sc))))
        row.addWidget(slider, 1)
        row.addWidget(spin)
        return row, slider, spin

    def _toggle_advanced(self, checked: bool):
        self.adv_frame.setVisible(checked)
        self.adv_btn.setText(self.tr("▼  Advanced") if checked else self.tr("▶  Advanced"))

    def _fill_profiles(self):
        combo = self.profile_combo
        current_category: list = []
        widest = 0
        fm = combo.fontMetrics()
        for category_path, key, description, info in iter_luma_profiles_by_category():
            if category_path != current_category:
                if combo.count() > 0:
                    combo.insertSeparator(combo.count())
                cat_label = " / ".join(category_path) if category_path else ""
                header_idx = combo.count()
                combo.addItem(f"— {cat_label} —")
                model = combo.model()
                item = model.item(header_idx) if hasattr(model, "item") else None
                if item is not None:
                    item.setEnabled(False)
                current_category = list(category_path)
            combo.addItem(description, userData=key)
            widest = max(widest, fm.horizontalAdvance(description))
            if info:
                combo.setItemData(combo.count() - 1, info, Qt.ItemDataRole.ToolTipRole)
        combo.view().setMinimumWidth(widest + 48)

    # ── sources and profiles ────────────────────────────────────────────
    def _populate_sources(self):
        """(Re)fill the source list from the open images, keeping the pick.
        On first fill the first mono image is chosen."""
        combo = self.src_combo
        cur = combo.currentData() if combo.count() else None
        first_fill = combo.count() == 0
        cands = _candidate_docs(self._main, self.target_doc)
        combo.blockSignals(True)
        try:
            combo.clear()
            widest = 0
            fm = combo.fontMetrics()
            for title, d in cands:
                combo.addItem(title, d)
                widest = max(widest, fm.horizontalAdvance(title))
            combo.view().setMinimumWidth(widest + 48)
            idx = -1
            if cur is not None:
                for i in range(combo.count()):
                    if _same_doc(combo.itemData(i), cur):
                        idx = i
                        break
            if idx < 0 and first_fill:
                for i, (_t, d) in enumerate(cands):
                    img = getattr(d, "image", None)
                    if img is not None and img.ndim == 2:
                        idx = i
                        break
            if idx < 0 and combo.count():
                idx = 0
            combo.setCurrentIndex(idx)
        finally:
            combo.blockSignals(False)
        self.btn_apply.setEnabled(combo.count() > 0)
        if not first_fill and not _same_doc(combo.currentData(), cur):
            self._on_source_changed(combo.currentIndex())

    def _current_source(self):
        return self.src_combo.currentData() if self.src_combo.count() else None

    def _profile_key_exists(self, key) -> bool:
        return bool(key) and self.profile_combo.findData(key) >= 0

    def _select_profile_key(self, key) -> bool:
        i = self.profile_combo.findData(key)
        if i >= 0:
            self.profile_combo.setCurrentIndex(i)
            return True
        return False

    def _pick_default_for_source(self, src_doc) -> str:
        """
        Priority:
          1. Source doc's luma_method metadata (L was extracted with a known method).
          2. Legacy recovery: source doc's luma_profile display name (for older
             extracted-L docs where luma_method was collapsed to 'rec709' but
             the sensor name survived in luma_profile).
          3. Target doc metadata auto-detect (INSTRUME etc.).
          4. The main window's luma_method (the last profile applied).
          5. rec709.
        """
        src_meta = dict(getattr(src_doc, "metadata", {}) or {}) if src_doc is not None else {}

        src_method = src_meta.get("luma_method")
        if src_method and self._profile_key_exists(str(src_method)):
            return str(src_method)

        legacy_key = find_sensor_profile_key_by_display_name(src_meta.get("luma_profile"))
        if legacy_key and self._profile_key_exists(legacy_key):
            return legacy_key

        auto_key = guess_profile_from_metadata(getattr(self.target_doc, "metadata", {}) or {})
        if auto_key and self._profile_key_exists(auto_key):
            return auto_key

        global_key = getattr(self._main, "luma_method", None)
        if global_key and self._profile_key_exists(str(global_key)):
            return str(global_key)

        return "rec709"

    def _on_profile_user_changed(self, _idx):
        self._user_override = True

    def _on_source_changed(self, _idx):
        # Once the user has picked a profile, a new source does not change it
        if not self._user_override:
            self._select_profile_key(self._pick_default_for_source(self._current_source()))
        self._schedule_preview()

    def _on_doc_added(self, _doc):
        if not self._closed:
            # the main window opens the view from its own documentAdded slot
            QTimer.singleShot(0, self._refresh_after_doc_change)

    def _on_doc_removed(self, doc):
        if self._closed:
            return
        if _same_doc(doc, self.target_doc):
            QTimer.singleShot(0, self.reject)     # nothing left to recombine into
            return
        QTimer.singleShot(0, self._refresh_after_doc_change)

    def _refresh_after_doc_change(self):
        if self._closed or self._applying:
            return
        self._populate_sources()
        if self.src_combo.count() == 0:
            self.lbl_status.setText(self.tr("No luminance image is open. Open one to use as the source."))

    def _reset_to_factory(self):
        """Every setting back to its factory default; the controls schedule
        the (debounced) preview as for a user change."""
        from setiastro.saspro.widgets.factory_reset import restore_controls
        if self._applying:
            return
        restore_controls(self._factory)
        self._user_override = False
        self._select_profile_key(self._pick_default_for_source(self._current_source()))

    # ── presets (grip, shortcuts, replay) ───────────────────────────────
    def get_preset(self) -> dict:
        """The current settings in the headless command's keys
        (run_recombine_luminance_via_preset): what the grip carries and
        what Apply records for Replay. The source goes by name."""
        p = self._params()
        out = {
            "method": p["method"],
            "blend": p["blend"],
            "soft_knee": p["knee"],
            "pedestal": p["pedestal"],
            "saturation_boost": p["sat"],
            "chrominance_nr_sigma": p["cnr"],
        }
        src = self._current_source()
        if src is not None:
            out["source_title"] = _doc_name(src)
        return out

    def seed_from_preset(self, preset: dict | None):
        """Set the controls from a preset (a shortcut's settings). A named
        source is picked when it is open; a profile in the preset counts as
        the user's choice, so changing the source keeps it."""
        p = dict(preset or {})
        st = str(p.get("source_title") or "").strip().lower()
        if st:
            for i in range(self.src_combo.count()):
                d = self.src_combo.itemData(i)
                if (st in _source_titles_of(d)
                        or self.src_combo.itemText(i).strip().lower() == st):
                    self.src_combo.setCurrentIndex(i)
                    break
        method = p.get("method")
        if method and self._select_profile_key(canonicalize_luma_key(method)):
            self._user_override = True
        for key, spin in (("blend", self.blend_spin), ("soft_knee", self.knee_spin),
                          ("pedestal", self.ped_spin), ("saturation_boost", self.sat_spin),
                          ("chrominance_nr_sigma", self.cnr_spin)):
            v = p.get(key)
            if v is None:
                continue
            try:
                spin.setValue(float(v))
            except (TypeError, ValueError):
                pass
        self._schedule_preview()

    def _on_target_changed(self, *_):
        if self._closed or self._applying:
            return
        self._mask_rev += 1
        self._schedule_preview()

    # ── preview ─────────────────────────────────────────────────────────
    def _params(self) -> dict:
        return {
            "method": self.profile_combo.currentData() or "rec709",
            "blend": round(float(self.blend_spin.value()), 6),
            "knee": round(float(self.knee_spin.value()), 6),
            "pedestal": round(float(self.ped_spin.value()), 6),
            "sat": round(float(self.sat_spin.value()), 6),
            "cnr": round(float(self.cnr_spin.value()), 6),
        }

    @staticmethod
    def _key(p: dict) -> tuple:
        return (p["method"], p["blend"], p["knee"], p["pedestal"], p["sat"], p["cnr"])

    def _schedule_preview(self):
        if not self._closed:
            self._pv_timer.start()

    def _visible_rect(self, W: int, H: int):
        vis = self.view.mapToScene(self.view.viewport().rect()).boundingRect()
        x0 = max(0, int(math.floor(vis.left())))
        y0 = max(0, int(math.floor(vis.top())))
        x1 = min(W, int(math.ceil(vis.right())))
        y1 = min(H, int(math.ceil(vis.bottom())))
        if x1 - x0 < 1 or y1 - y0 < 1:
            return None
        return x0, y0, x1, y1

    def _wanted_roi(self):
        """(request rect + scale, visible rect) when the zoom magnifies the
        whole-frame copy, else None. Scale = device px per image px, capped
        at 1 (full resolution)."""
        if self._img_size is None or self._base_size is None:
            return None
        W, H = self._img_size
        ws = self._base_size[0]
        if ws >= W:
            return None             # the whole-frame copy is already full resolution
        try:
            dpr = float(self.view.devicePixelRatioF()) or 1.0
        except Exception:
            dpr = 1.0
        screen = self.view.zoom() * dpr
        if screen <= (ws / float(W)) * 1.15:
            return None
        vis = self._visible_rect(W, H)
        if vis is None:
            return None
        r = min(1.0, screen)
        pad = _ROI_PAD_SCREEN / screen
        x0 = max(0, int(math.floor(vis[0] - pad)))
        y0 = max(0, int(math.floor(vis[1] - pad)))
        x1 = min(W, int(math.ceil(vis[2] + pad)))
        y1 = min(H, int(math.ceil(vis[3] + pad)))
        if (x1 - x0) * (y1 - y0) * r * r > _ROI_MAX_PX:
            return None
        return (x0, y0, x1, y1, r), vis

    def _target_image(self):
        return getattr(self.target_doc, "image", None)

    def _source_image(self):
        """The source on the target's grid (cropped for a preview tab)."""
        d = self._current_source()
        img = getattr(d, "image", None) if d is not None else None
        return source_for_target(self.target_doc, img) if img is not None else None

    def _mask_state(self):
        """(token, snapshot) of the target's active mask, or (None, None)."""
        d = self.target_doc
        try:
            mid = getattr(d, "active_mask_id", None)
            layer = (getattr(d, "masks", {}) or {}).get(mid) if mid else None
        except Exception:
            layer = None
        if layer is None:
            return None, None
        return ((mid, layer, _mask_layer_data(layer), self._mask_rev),
                _MaskSnapshot(mid, layer))

    def _state_matches(self, st, tgt, src, key, auto, mtok) -> bool:
        return (st is not None and _same_img(st[0], tgt) and _same_img(st[1], src)
                and st[2] == key and st[3] == auto and _same_mask(st[4], mtok))

    def _roi_covers(self, want, tgt, src, key, auto, mtok) -> bool:
        st = self._roi_state
        if not self._state_matches(st, tgt, src, key, auto, mtok):
            return False
        (_x0, _y0, _x1, _y1, r), vis = want
        sx0, sy0, sx1, sy1, sr = st[5:10]
        return (abs(sr - r) < 1e-6 and sx0 <= vis[0] and sy0 <= vis[1]
                and sx1 >= vis[2] and sy1 >= vis[3])

    def _start_preview(self):
        from setiastro.saspro.thread_keeper import start_owned_thread, thread_running
        self._pv_timer.stop()
        if self._closed or self._applying:
            return
        tgt = self._target_image()
        src = self._source_image()
        if tgt is None or src is None:
            return
        if thread_running(self._pv_thread):
            self._pv_pending = True       # rerun with the newest settings when it lands
            return
        p = self._params()
        key = self._key(p)
        auto = bool(self.cb_autostretch.isChecked())
        H, W = tgt.shape[:2]
        if self._img_size != (W, H):
            self._img_size = (W, H)
            self._base_size = _base_size(W, H)

        mtok, msnap = self._mask_state()
        need_base = not self._state_matches(self._base_state, tgt, src, key, auto, mtok)
        # nothing fitted yet: the first run is the whole frame only
        want = self._wanted_roi() if self._base_state is not None else None
        roi = None
        if want is not None and (need_base
                                 or not self._roi_covers(want, tgt, src, key, auto, mtok)):
            roi = want[0]
        if not need_base and roi is None:
            return

        c = self._c_L
        L = (c[3] if (c is not None and _same_img(c[0], src) and c[1] == p["method"]
                      and c[2] == (H, W)) else None)
        L_s = c[4] if L is not None else None
        c = self._c_base
        base_s = c[1] if (c is not None and _same_img(c[0], tgt)) else None
        c = self._c_pre
        pre_s = (c[3] if (base_s is not None and c is not None and _same_img(c[0], tgt)
                          and c[1] == p["sat"] and c[2] == p["cnr"]) else None)
        c = self._c_stretch
        stretch = (c[2],) if (c is not None and _same_img(c[0], tgt) and c[1] == auto) else None
        c = self._c_mask
        M = M_s = None
        if mtok is not None and c is not None and _same_mask(c[0], mtok) and c[1] == (H, W):
            M, M_s = c[2], c[3]

        self._gen += 1
        job = {
            "gen": self._gen, "target": tgt, "source": src, "params": p,
            "need_base": need_base, "roi": roi, "auto": auto,
            "L": L, "L_s": L_s, "base_s": base_s, "pre_s": pre_s, "stretch": stretch,
            "mask": msnap, "M": M, "M_s": M_s,
        }
        meta = {"gen": self._gen, "target": tgt, "source": src, "key": key, "auto": auto,
                "method": p["method"], "sat": p["sat"], "cnr": p["cnr"], "hw": (H, W),
                "roi": roi, "mtok": mtok}
        job["meta"] = meta
        thr = _PreviewWorker(job)
        thr.ready.connect(self._on_preview_ready)
        thr.finished.connect(self._on_preview_finished)
        self._pv_thread = thr
        self._busy_timer.start()
        start_owned_thread(thr)

    def _show_busy(self):
        from setiastro.saspro.thread_keeper import thread_running
        if not self._closed and thread_running(self._pv_thread):
            self.lbl_status.setText(self.tr("Updating preview…"))

    def _on_preview_ready(self, res: dict):
        if self._closed:
            return
        m = res.get("meta") or {}
        tgt, src, mtok = m.get("target"), m.get("source"), m.get("mtok")
        cur_tgt = self._target_image()
        cur_src = self._source_image()
        cur_mtok, _snap = self._mask_state()
        if "error" in res:
            self.lbl_status.setText(self.tr("Preview failed: {0}").format(res["error"]))
            return

        # Keep what was built while it still describes the open images
        if _same_img(tgt, cur_tgt):
            if "base_s" in res:
                self._c_base = (tgt, res["base_s"])
                self._c_pre = None
            if "pre_s" in res:
                self._c_pre = (tgt, m["sat"], m["cnr"], res["pre_s"])
            if "before" in res:
                self._c_stretch = (tgt, m["auto"], res["stretch"],
                                   QPixmap.fromImage(res["before"]))
        if _same_img(src, cur_src):
            if "L" in res:
                self._c_L = (src, m["method"], m["hw"], res["L"], res.get("L_s"))
            elif "L_s" in res and self._c_L is not None and _same_img(self._c_L[0], src):
                c = self._c_L
                self._c_L = (c[0], c[1], c[2], c[3], res["L_s"])
        if mtok is not None and _same_mask(mtok, cur_mtok):
            if "M" in res:
                self._c_mask = (mtok, m["hw"], res["M"], res.get("M_s"))
            elif "M_s" in res and self._c_mask is not None and _same_mask(self._c_mask[0], mtok):
                c = self._c_mask
                self._c_mask = (c[0], c[1], c[2], res["M_s"])

        if (res.get("gen") != self._gen or not _same_img(tgt, cur_tgt)
                or not _same_img(src, cur_src) or not _same_mask(mtok, cur_mtok)):
            return                        # a newer request is queued or running

        W, H = self._img_size
        first = self._base_state is None
        if "base" in res:
            ws, hs = res["base_size"]
            self._pix_base.setPixmap(QPixmap.fromImage(res["base"]))
            self._pix_base.setTransform(QTransform.fromScale(W / float(ws), H / float(hs)))
            self._base_state = (tgt, src, m["key"], m["auto"], mtok)
            if "roi" not in res:
                self._pix_roi.setVisible(False)      # it showed older settings
                self._roi_state = None
        if "roi" in res:
            qimg, px, py, sx, sy = res["roi"]
            x0, y0, x1, y1, r = m["roi"]
            self._pix_roi.setPixmap(QPixmap.fromImage(qimg))
            self._pix_roi.setPos(px, py)
            self._pix_roi.setTransform(QTransform.fromScale(sx, sy))
            self._roi_state = (tgt, src, m["key"], m["auto"], mtok, x0, y0, x1, y1, r)
            self._pix_roi.setVisible(self._wanted_roi() is not None)
        st = self._c_stretch
        if first or "before" in res:
            self._cmp.set_image_size(W, H)
            self._cmp.set_before(st[3] if (st is not None and _same_img(st[0], tgt)) else None)
        if first and self.view.fit_mode:
            self.view.fit()
        self._sync_transform_modes()
        if not self._pv_pending:
            self._busy_timer.stop()
            self.lbl_status.setText("")

    def _on_preview_finished(self):
        if self._pv_pending and not self._closed:
            self._pv_pending = False
            self._pv_timer.start()

    def _on_view_changed(self):
        if self._closed:
            return
        self.lbl_zoom.setText(f"{self.view.zoom() * 100.0:.0f}%")
        self._sync_transform_modes()
        want = self._wanted_roi()
        if want is None:
            self._pix_roi.setVisible(False)
            return
        tgt = self._target_image()
        src = self._source_image()
        mtok, _snap = self._mask_state()
        st = self._roi_state
        key, auto = self._key(self._params()), bool(self.cb_autostretch.isChecked())
        if self._state_matches(st, tgt, src, key, auto, mtok):
            self._pix_roi.setVisible(True)
        if not self._roi_covers(want, tgt, src, key, auto, mtok):
            self._schedule_preview()

    def _sync_transform_modes(self):
        """Smooth when zoomed out, nearest when zoomed in so pixels stay
        sharp; the whole-frame copy is always smooth (it is magnified until
        the zoomed crop lands)."""
        mode = (Qt.TransformationMode.SmoothTransformation if self.view.zoom() < 1.0
                else Qt.TransformationMode.FastTransformation)
        for it in self.scene.items():
            if isinstance(it, QGraphicsPixmapItem) and it is not self._pix_base:
                if it.transformationMode() != mode:
                    it.setTransformationMode(mode)

    # ── apply ───────────────────────────────────────────────────────────
    def _still_open(self, d) -> bool:
        # non-modal: either image may have been closed meanwhile
        if d is None or getattr(d, "image", None) is None:
            return False
        try:
            dm = self._dm
            return dm is None or bool(dm.is_doc_valid(_unwrap(d)))
        except Exception:
            return True

    def _set_busy(self, on: bool):
        for w in (self.btn_apply, self.btn_reset, self.btn_close, self.src_combo,
                  self.profile_combo, self._settings_scroll):
            w.setEnabled(not on)

    def _apply(self):
        if self._applying or self._closed:
            return
        src_doc = self._current_source()
        if src_doc is None:
            from setiastro.saspro.widgets.guide_hint import point_at
            point_at(self.src_combo, self.tr("No luminance image is open. Open one to use as the source."))
            return
        if not (self._still_open(self.target_doc) and self._still_open(src_doc)):
            QMessageBox.information(
                self, self.tr("Recombine Luminance"),
                self.tr("An image this dialog was using has been closed. "
                        "Run Recombine Luminance again."))
            return

        p = self._params()
        method = p["method"]
        # The chosen profile becomes the default the next time
        if method:
            try:
                self._main.luma_method = method
            except Exception:
                pass
        sel_title = self.src_combo.currentText()
        profile_label = self.profile_combo.currentText()
        preset = self.get_preset()
        tgt_img = np.asarray(self.target_doc.image)
        src_img = source_for_target(self.target_doc, np.asarray(src_doc.image))
        _mtok, msnap = self._mask_state()

        def _compute():
            # what apply_recombine_to_doc does, off the GUI thread
            out, md = recombine_luminance_compute(
                tgt_img, src_img, method=method, weights=None, noise_sigma=None,
                blend=p["blend"], soft_knee=p["knee"], pedestal=p["pedestal"],
                saturation_boost=p["sat"], chrominance_nr_sigma=p["cnr"])
            M = target_mask(msnap, tgt_img.shape[0], tgt_img.shape[1]) if msnap else None
            if M is not None:
                out = blend_through_mask(tgt_img, out, M)
                md["masked"] = True
            # for history and preview-tab replay (not kept in live metadata)
            md["command_id"] = COMMAND_ID
            md["preset"] = dict(preset)
            return out, md

        self._applying = True
        self._pv_timer.stop()
        self._set_busy(True)
        self.lbl_status.setText(self.tr("Applying…"))
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            out, md = _run_in_thread(_compute)
            self.target_doc.apply_edit(out, metadata=md, step_name=STEP_NAME)
        except Exception as e:
            QApplication.restoreOverrideCursor()
            self._applying = False
            self._set_busy(False)
            self.lbl_status.setText("")
            QMessageBox.critical(self, self.tr("Recombine Luminance"),
                                 self.tr("Failed: {0}").format(e))
            return
        QApplication.restoreOverrideCursor()
        try:
            log = getattr(self._main, "_log", None)
            if callable(log):
                log(f"Recombine Luminance: '{sel_title}' → '{_doc_name(self.target_doc)}'"
                    f" [{profile_label}] blend={p['blend']:.2f}  pedestal={p['pedestal']:.3f}"
                    f"  knee={p['knee']:.2f}  sat={p['sat']:.2f}"
                    f"  cnr={p['cnr']:.1f}px"
                    + ("  (through the active mask)" if md.get("masked") else ""))
        except Exception:
            pass
        # Replay Last Action / the history re-run these settings headlessly
        try:
            remember = getattr(self._main, "_remember_last_headless_command", None)
            if callable(remember):
                remember(COMMAND_ID, preset, description="Recombine Luminance")
        except Exception:
            pass
        self._applying = False
        self.accept()

    # ── life cycle ──────────────────────────────────────────────────────
    def showEvent(self, ev):
        super().showEvent(ev)
        if not self._geom_restored:
            self._geom_restored = True
            try:
                g = QSettings().value(self._GEOMETRY_KEY, None)
                if g is not None:
                    self.restoreGeometry(g)
            except Exception:
                pass
        QTimer.singleShot(0, self._fit_if_fitting)

    def _fit_if_fitting(self):
        if not self._closed and self.view.fit_mode:
            self.view.fit()

    def reject(self):
        if self._applying:
            return
        super().reject()

    def _shutdown(self):
        """Once, however the dialog goes (Close, Esc, Apply, the title bar)."""
        if self._closed:
            return
        self._closed = True
        self._pv_timer.stop()
        self._busy_timer.stop()
        if self._dm_conn:
            for sig, slot in ((getattr(self._dm, "documentRemoved", None), self._on_doc_removed),
                              (getattr(self._dm, "documentAdded", None), self._on_doc_added)):
                try:
                    sig.disconnect(slot)
                except Exception:
                    pass
        self._dm_conn = None
        if self._doc_changed_sig is not None:
            try:
                self._doc_changed_sig.disconnect(self._on_target_changed)
            except Exception:
                pass
        self._doc_changed_sig = None
        try:
            s = QSettings()
            s.setValue(self._GEOMETRY_KEY, self.saveGeometry())
            s.setValue(self._ADVANCED_KEY, bool(self.adv_btn.isChecked()))
        except Exception:
            pass
        try:
            self._cmp.detach()
        except Exception:
            pass
        # The pixmaps and planes are the big buffers: let them go now
        self._pix_base.setPixmap(QPixmap())
        self._pix_roi.setPixmap(QPixmap())
        self._c_L = self._c_base = self._c_pre = self._c_stretch = self._c_mask = None
        self._base_state = self._roi_state = None

    def done(self, r):
        if self._applying:
            return
        self._shutdown()
        super().done(r)

    def closeEvent(self, ev):
        if self._applying:
            ev.ignore()
            return
        self._shutdown()
        super().closeEvent(ev)


# ─────────────────────────────────────────────────────────────────────────
# Opener
# ─────────────────────────────────────────────────────────────────────────
def _tool_icon():
    try:
        from PyQt6.QtGui import QIcon
        from setiastro.saspro.resources import LInsert_path
        return QIcon(LInsert_path)
    except Exception:
        return None


def open_recombine_luminance_with_preset(main_window, preset: dict | None = None):
    """Double-clicking a Recombine Luminance shortcut: the dialog on the
    active image, seeded from the shortcut's settings."""
    return open_recombine_luminance_dialog(main_window, None, preset=preset or {})


def open_recombine_luminance_dialog(main, target_doc=None, preset: dict | None = None):
    """Recombine Luminance from the menu, toolbar, command or shortcut.

    target_doc None = the active image. Checks the target is colour and that
    a second image is open (offering to open one, then coming back here),
    then shows the dialog, seeded from preset when one is given. Returns it,
    or None.
    """
    title = _tr("Recombine Luminance")
    if target_doc is None:
        mdi = getattr(main, "mdi", None)
        sw = mdi.activeSubWindow() if mdi is not None else None
        if not sw:
            prompt = getattr(main, "_prompt_open_image", None)
            if callable(prompt):
                prompt(title)
            return None
        target_doc = getattr(sw.widget(), "document", None)
        if target_doc is None or getattr(target_doc, "image", None) is None:
            QMessageBox.information(main, title, _tr("Active window has no image."))
            return None

    tgt_img = np.asarray(target_doc.image)
    if tgt_img.ndim != 3 or tgt_img.shape[2] != 3:
        QMessageBox.warning(main, title,
                            _tr("Recombine Luminance puts a luminance image into a color "
                                "image, and this image is mono. Click a color (RGB) image, "
                                "then run it again."))
        return None

    if not _candidate_docs(main, target_doc):
        from setiastro.saspro.widgets.action_prompt import Action, ask_action
        choice = ask_action(
            main, title,
            _tr("Recombine Luminance needs a second open image to use as the "
                "luminance (L), usually a mono one, and none is open."),
            [Action("open", _tr("Open Luminance Image…"), "recommended",
                    _tr("Opens the L image, then comes back here to recombine it."))],
            icon="info")
        if choice != "open":
            return None
        mdi = getattr(main, "mdi", None)
        n_before = len(mdi.subWindowList()) if mdi is not None else 0
        main.open_files()

        def _retry(d=target_doc, n=n_before, pr=preset):
            if mdi is not None and len(mdi.subWindowList()) > n:     # something opened
                open_recombine_luminance_dialog(main, target_doc=d, preset=pr)
        QTimer.singleShot(0, _retry)
        return None

    dlg = RecombineLuminanceDialog(main, target_doc)
    dlg.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
    icon = _tool_icon()
    if icon is not None and not icon.isNull():
        dlg.setWindowIcon(icon)
    if preset:
        dlg.seed_from_preset(preset)
    dlg.show()
    dlg.raise_()
    dlg.activateWindow()
    return dlg
