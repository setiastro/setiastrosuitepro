# src/setiastro/saspro/planetary_stacker.py
# SetiAstro Suite Pro  ·  Franklin Marek  ·  www.setiastro.com
"""
The Planetary Stacker: one window that opens a planetary clip and takes it
through alignment, analysis, frame selection and stacking.

    left    the clip: Open, what it is, debayer; Trim, Calibration and Display
            folded; Batch Stack… at the bottom
    middle  one view with four modes: Frames (the clip, with the ROI, the
            surface anchor and the planet centre drawn on it), Alignment points
            (the reference, points added and removed with the mouse), Blink
            (the frames that will be stacked, aligned, rejected one by one) and
            Result (the last stack); the quality graph and the log under it
    right   the steps in order, 1 Align, 2 Analyze, 3 Select frames, 4 Stack,
            the advanced settings folded; Analyze and Stack pinned at the bottom

Stack runs whatever is missing first: Analyze when there is no analysis or a
setting it uses has changed since, a re-align when the alignment points
changed. Log lines stay English (support reads them).
"""
from __future__ import annotations
from setiastro.saspro.widgets.preview_zoom import PreviewZoomBar, zoom_step

import os
import platform as _platform
import threading
import traceback
import weakref

import numpy as np

from PyQt6.QtCore import (
    QCoreApplication, QEvent, QEventLoop, QObject, QPointF, QRectF, QSettings, QSize,
    QT_TRANSLATE_NOOP, QThread, QTimer, Qt, pyqtSignal, pyqtSlot)
from PyQt6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import (
    QButtonGroup, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
    QFileDialog, QFormLayout, QFrame, QGridLayout, QHBoxLayout, QLabel, QLineEdit,
    QMessageBox, QPlainTextEdit, QProgressBar, QProgressDialog, QPushButton,
    QRadioButton, QScrollArea, QSizePolicy, QSlider, QSpinBox, QSplitter,
    QStackedWidget, QToolButton, QVBoxLayout, QWidget)

from setiastro.saspro.imageops.serloader import PlanetaryFrameSource
from setiastro.saspro.ser_stack_config import SERStackConfig
from setiastro.saspro.ser_stacker import AnalyzeResult, auto_crop_log_line
from setiastro.saspro.ser_stacker_dialog import (
    QualityGraph, _AnalyzeWorker, _ExportAlignedWorker, _PLANET_ROT_PRESETS_DEG_PER_MIN,
    _ReAlignWorker, _StackWorker, _push_as_new_doc, stack_for_planet_maps,
)
from setiastro.saspro.widgets.collapsible_section import CollapsibleSection
from setiastro.saspro.widgets.factory_reset import (
    make_reset_button, restore_controls, snapshot_controls)
from setiastro.saspro.widgets.guide_hint import point_at
from setiastro.saspro.widgets.theme_colors import (
    CARD_RADIUS, CONTROL_RADIUS, keep_themed, mix, soft_text, theme_colors)

try:
    from setiastro.saspro.imageops.stretch import stretch_color_image, stretch_mono_image
except Exception:  # pragma: no cover - display only
    stretch_mono_image = None
    stretch_color_image = None


_IS_MAC = (_platform.system() == "Darwin")
_PREFIX = "planetary_stacker/"

# On macOS Qt swaps Control<->Meta and AppKit delivers Ctrl+click as a right
# click; the canvas takes Ctrl or Cmd with Shift, and Shift + right-drag.
ANCHOR_GESTURE = (QT_TRANSLATE_NOOP("PlanetaryStacker", "⌃⇧-drag") if _IS_MAC
                  else QT_TRANSLATE_NOOP("PlanetaryStacker", "Ctrl+Shift+drag"))

_CLIP_EXTS = (".ser", ".avi", ".mp4", ".mov", ".mkv", ".png", ".tif", ".tiff", ".jpg",
              ".jpeg", ".bmp", ".webp", ".fit", ".fits", ".fts", ".fz", ".gz", ".xisf",
              ".cr2", ".cr3", ".nef", ".arw", ".dng", ".raf", ".orf", ".rw2", ".pef")

# A run that outlives its window: the QThread stays referenced here until it
# ends (a QThread destroyed while running aborts the process).
_ORPHANS: set = set()


def _park(obj) -> None:
    _ORPHANS.add(obj)
    try:
        obj.finished.connect(lambda o=obj: _ORPHANS.discard(o))
    except Exception:
        pass


def _to_qimage(arr: np.ndarray) -> QImage:
    a = np.clip(arr, 0.0, 1.0)
    if a.ndim == 2:
        u = np.ascontiguousarray((a * 255.0 + 0.5).astype(np.uint8))
        h, w = u.shape
        return QImage(u.data, w, h, w, QImage.Format.Format_Grayscale8).copy()
    u = np.ascontiguousarray((a[..., :3] * 255.0 + 0.5).astype(np.uint8))
    h, w, _ = u.shape
    return QImage(u.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()


def _even_roi(x: int, y: int, w: int, h: int, W: int, H: int):
    """An ROI inside a W x H frame with an even origin and size (keeps the
    Bayer phase)."""
    x = max(0, min(W - 2, int(x))) & ~1
    y = max(0, min(H - 2, int(y))) & ~1
    w = max(2, int(w)) & ~1
    h = max(2, int(h)) & ~1
    if x + w > W:
        w = max(2, (W - x) & ~1)
    if y + h > H:
        h = max(2, (H - y) & ~1)
    return int(x), int(y), int(w), int(h)


# ---------------------------------------------------------------------------
# workers that the old viewer had (opening a clip with a progress bar, trim)
# ---------------------------------------------------------------------------

class _TrimExportWorker(QObject):
    progress = pyqtSignal(int, int)   # done, total
    finished = pyqtSignal(str)        # out_path
    failed = pyqtSignal(str)          # error text
    canceled = pyqtSignal()

    def __init__(self, src: PlanetaryFrameSource, out_path: str, start: int, end: int, *,
                 bayer_pattern: str | None, store_raw_mosaic_if_forced: bool,
                 progress_every: int = 10):
        super().__init__()
        self._src = src
        self._out_path = out_path
        self._start = int(start)
        self._end = int(end)
        self._bp = bayer_pattern
        self._store_raw = bool(store_raw_mosaic_if_forced)
        self._progress_every = int(progress_every)
        self._cancel_evt = threading.Event()

    def request_cancel(self) -> None:
        self._cancel_evt.set()

    @pyqtSlot()
    def run(self) -> None:
        try:
            from setiastro.saspro.imageops.serloader import export_trimmed_to_ser

            def _cb(done: int, total: int) -> None:
                if self._cancel_evt.is_set():
                    # the exporter swallows callback errors, so stop it hard
                    raise RuntimeError("CANCELLED_BY_USER")
                self.progress.emit(int(done), int(total))

            export_trimmed_to_ser(
                self._src, self._out_path, self._start, self._end,
                bayer_pattern=self._bp, store_raw_mosaic_if_forced=self._store_raw,
                progress_cb=_cb, progress_every=self._progress_every)
            n = int(self._end - self._start + 1)
            self.progress.emit(n, n)
            self.finished.emit(self._out_path)
        except Exception as e:
            msg = str(e) if e is not None else "Unknown error"
            if "CANCELLED_BY_USER" in msg:
                self.canceled.emit()
            else:
                self.failed.emit(msg)


class _SequenceOpenWorker(QObject):
    """Opens a planetary source with an eager preload on a worker thread, so
    the window can show a 'Loading frames' bar. SER/AVI ignore the preload
    (cheap random access); image sequences read every frame through the
    global loader (full bit depth, header, Bayer), which is what the bar is
    for."""
    progress = pyqtSignal(int, int)   # done, total
    finished = pyqtSignal(object)     # the opened PlanetaryFrameSource
    failed = pyqtSignal(str)

    def __init__(self, source_spec, *, cache_items: int = 10):
        super().__init__()
        self._source_spec = source_spec
        self._cache_items = int(cache_items)

    @pyqtSlot()
    def run(self) -> None:
        try:
            from setiastro.saspro.imageops.serloader import open_planetary_source

            def _cb(done: int, total: int) -> None:
                self.progress.emit(int(done), int(total))

            src = open_planetary_source(self._source_spec, cache_items=self._cache_items,
                                        preload=True, progress_cb=_cb)
            self.finished.emit(src)
        except Exception as e:
            self.failed.emit(str(e))


# ---------------------------------------------------------------------------
# the view
# ---------------------------------------------------------------------------

class _Canvas(QWidget):
    """An image at any zoom, panned by dragging, with overlays painted on top
    in screen pixels (pens keep their width at every zoom). Only the visible
    part is drawn, so a 4K frame at 800 % costs no more than at Fit.

    The owner sets `overlay(painter, canvas)`, `placeholder`, `set_banner(text)`
    (a note on top, for what a drag does while a Draw button is on), `drag_tool`
    ("roi" / "anchor": a plain left drag draws that box), `gestures` (Shift+drag
    draws the ROI, Ctrl/Cmd+Shift+drag or Shift+right-drag the anchor),
    `click_mode` (short clicks are reported) and `key_handler(event) -> bool`.
    """
    clicked = pyqtSignal(float, float, int)                    # image x, y; 1 left, 2 right
    rectDrawn = pyqtSignal(str, float, float, float, float)   # kind, x, y, w, h (image px)
    viewChanged = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(300, 200)
        self._img: QImage | None = None
        self._iw = self._ih = 0
        self._fit = True
        self._zoom = 1.0
        self._cx = self._cy = 0.0
        self._scaled_key = None
        self._scaled_pm = None
        self._view_key = None
        self._views: dict = {}
        self._press = None
        self._rect = None
        self.placeholder = ""
        self.banner = ""
        self.overlay = None
        self.drag_tool = None
        self.gestures = False
        self.click_mode = False
        self.key_handler = None

    # ── image and view ──────────────────────────────────────────────────
    def has_image(self) -> bool:
        return self._img is not None

    def image_size(self):
        return self._iw, self._ih

    def set_image(self, qimg: QImage | None, view_key=None):
        """Show `qimg`. Each `view_key` keeps its own zoom and position, so
        going back to a mode finds the view where it was left."""
        if view_key != self._view_key:
            if self._view_key is not None and self._img is not None:
                self._views[self._view_key] = (self._fit, self._zoom, self._cx, self._cy,
                                               self._iw, self._ih)
            self._view_key = view_key
            saved = self._views.get(view_key)
            if qimg is not None and saved is not None and saved[4:] == (qimg.width(), qimg.height()):
                self._fit, self._zoom, self._cx, self._cy = saved[:4]
            else:
                self._fit = True
        elif qimg is not None and (qimg.width(), qimg.height()) != (self._iw, self._ih):
            self._fit = True
        self._img = qimg
        self._iw = qimg.width() if qimg is not None else 0
        self._ih = qimg.height() if qimg is not None else 0
        if self._fit:
            self._cx, self._cy = self._iw * 0.5, self._ih * 0.5
        self._scaled_key = None
        self._scaled_pm = None
        self.update()
        self.viewChanged.emit()

    def zoom(self) -> float:
        if self._img is None or self._iw <= 0 or self._ih <= 0:
            return 1.0
        if self._fit:
            return max(1e-3, min(self.width() / self._iw, self.height() / self._ih, 16.0))
        return self._zoom

    def is_fit(self) -> bool:
        return self._fit

    def _origin(self, z: float):
        if self._fit:
            return ((self.width() - self._iw * z) * 0.5, (self.height() - self._ih * z) * 0.5)
        return (self.width() * 0.5 - self._cx * z, self.height() * 0.5 - self._cy * z)

    def to_screen(self, x: float, y: float) -> QPointF:
        z = self.zoom()
        ox, oy = self._origin(z)
        return QPointF(ox + x * z, oy + y * z)

    def to_image(self, p: QPointF):
        z = self.zoom()
        ox, oy = self._origin(z)
        return (p.x() - ox) / z, (p.y() - oy) / z

    def _clamp_center(self):
        self._cx = min(max(self._cx, 0.0), float(self._iw))
        self._cy = min(max(self._cy, 0.0), float(self._ih))

    def _to_manual(self):
        if self._fit:
            self._zoom = self.zoom()
            self._fit = False
            self._cx, self._cy = self._iw * 0.5, self._ih * 0.5

    def set_zoom(self, z: float, anchor: QPointF | None = None):
        if self._img is None:
            return
        current = self.zoom()
        z = zoom_step(current, float(z) / current, 0.02, 32.0)
        if anchor is None:
            anchor = QPointF(self.width() * 0.5, self.height() * 0.5)
        ix, iy = self.to_image(anchor)
        self._fit = False
        self._zoom = z
        self._cx = ix - (anchor.x() - self.width() * 0.5) / z
        self._cy = iy - (anchor.y() - self.height() * 0.5) / z
        self._clamp_center()
        self.update()
        self.viewChanged.emit()

    def zoom_by(self, f: float, anchor: QPointF | None = None):
        self.set_zoom(self.zoom() * float(f), anchor)

    def fit(self):
        self._fit = True
        self._cx, self._cy = self._iw * 0.5, self._ih * 0.5
        self.update()
        self.viewChanged.emit()

    def zoom_to_rect(self, x: float, y: float, w: float, h: float, margin: float = 0.08):
        if self._img is None or w <= 0 or h <= 0:
            return
        z = min(self.width() / (w * (1 + 2 * margin)), self.height() / (h * (1 + 2 * margin)))
        self._fit = False
        self._zoom = float(max(0.02, min(32.0, z)))
        self._cx, self._cy = x + w * 0.5, y + h * 0.5
        self._clamp_center()
        self.update()
        self.viewChanged.emit()

    # ── painting ────────────────────────────────────────────────────────
    def paintEvent(self, ev):
        p = QPainter(self)
        c = theme_colors()
        p.fillRect(self.rect(), mix(c.window, QColor(0, 0, 0), 0.45))
        if self._img is None:
            if self.placeholder:
                p.setPen(c.soft)
                flags = int(Qt.AlignmentFlag.AlignCenter.value) | int(Qt.TextFlag.TextWordWrap.value)
                p.drawText(self.rect().adjusted(30, 30, -30, -30), flags, self.placeholder)
            p.end()
            return
        z = self.zoom()
        ox, oy = self._origin(z)
        if z < 1.0:
            sw = max(1, int(round(self._iw * z)))
            sh = max(1, int(round(self._ih * z)))
            if self._scaled_key != (sw, sh):
                self._scaled_pm = QPixmap.fromImage(self._img.scaled(
                    sw, sh, Qt.AspectRatioMode.IgnoreAspectRatio,
                    Qt.TransformationMode.SmoothTransformation))
                self._scaled_key = (sw, sh)
            p.drawPixmap(QPointF(ox, oy), self._scaled_pm)
        else:
            x0 = max(0, int(np.floor(-ox / z)))
            y0 = max(0, int(np.floor(-oy / z)))
            x1 = min(self._iw, int(np.ceil((self.width() - ox) / z)))
            y1 = min(self._ih, int(np.ceil((self.height() - oy) / z)))
            if x1 > x0 and y1 > y0:
                # past 2x, real pixels rather than interpolated mush
                p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, z < 2.0)
                p.drawImage(QRectF(ox + x0 * z, oy + y0 * z, (x1 - x0) * z, (y1 - y0) * z),
                            self._img, QRectF(x0, y0, x1 - x0, y1 - y0))
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        if self.overlay is not None:
            try:
                self.overlay(p, self)
            except Exception as e:
                print(f"[Planetary Stacker] overlay: {e}")
        if self._rect is not None:
            kind, x0, y0, x1, y1 = self._rect
            col = QColor(0, 230, 0) if kind == "roi" else QColor(0, 170, 255)
            fill = QColor(col)
            fill.setAlpha(40)
            p.setPen(QPen(col, 2))
            p.setBrush(fill)
            p.drawRect(QRectF(self.to_screen(min(x0, x1), min(y0, y1)),
                              self.to_screen(max(x0, x1), max(y0, y1))))
        if self.banner:
            # what a plain drag does right now (a Draw button is on)
            p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            fm = p.fontMetrics()
            maxw = max(120, self.width() - 40)
            br = fm.boundingRect(0, 0, maxw, 1000, int(Qt.TextFlag.TextWordWrap.value), self.banner)
            box = QRectF((self.width() - br.width()) * 0.5 - 12, 10, br.width() + 24, br.height() + 12)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(0, 0, 0, 190))
            p.drawRoundedRect(box, 6, 6)
            p.setPen(QColor(255, 255, 255))
            p.drawText(box.adjusted(12, 6, -12, -6),
                       int(Qt.AlignmentFlag.AlignCenter.value) | int(Qt.TextFlag.TextWordWrap.value),
                       self.banner)
        p.end()

    def set_banner(self, text: str):
        self.banner = str(text or "")
        self._idle_cursor()
        self.update()

    def _idle_cursor(self):
        if self.drag_tool:
            self.setCursor(Qt.CursorShape.CrossCursor)
        else:
            self.unsetCursor()

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self.viewChanged.emit()

    # ── mouse and keys ──────────────────────────────────────────────────
    def _clamped_image_point(self, pos: QPointF):
        ix, iy = self.to_image(pos)
        return min(max(ix, 0.0), float(self._iw)), min(max(iy, 0.0), float(self._ih))

    def mousePressEvent(self, ev):
        if self._img is None:
            return super().mousePressEvent(ev)
        btn = ev.button()
        mods = ev.modifiers()
        left, right = Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton
        shift = bool(mods & Qt.KeyboardModifier.ShiftModifier)
        ctrl = bool(mods & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.MetaModifier))
        kind = None
        if btn == left and self.drag_tool:
            kind = "rect:" + str(self.drag_tool)
        elif self.gestures and shift and btn in (left, right):
            kind = "rect:anchor" if (ctrl or btn == right) else "rect:roi"
        elif btn in (left, Qt.MouseButton.MiddleButton):
            kind = "pan"
        elif btn == right and self.click_mode:
            kind = "rclick"
        if kind is None:
            return super().mousePressEvent(ev)
        pos = ev.position()
        ix, iy = self.to_image(pos)
        self._press = dict(kind=kind, pos=pos, btn=btn, ix=ix, iy=iy,
                           cx=self._cx, cy=self._cy, moved=False)
        if kind.startswith("rect:"):
            sx, sy = self._clamped_image_point(pos)
            self._press["ix"], self._press["iy"] = sx, sy
            self._rect = (kind[5:], sx, sy, sx, sy)
            self.setCursor(Qt.CursorShape.CrossCursor)
        ev.accept()

    def mouseMoveEvent(self, ev):
        pr = self._press
        if pr is None:
            return super().mouseMoveEvent(ev)
        pos = ev.position()
        d = pos - pr["pos"]
        if abs(d.x()) + abs(d.y()) > 3:
            pr["moved"] = True
        k = pr["kind"]
        if k == "pan" and pr["moved"]:
            if self._fit:
                self._to_manual()
                pr["cx"], pr["cy"] = self._cx, self._cy
            self._cx = pr["cx"] - d.x() / self._zoom
            self._cy = pr["cy"] - d.y() / self._zoom
            self._clamp_center()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            self.update()
            self.viewChanged.emit()
        elif k.startswith("rect:"):
            ix, iy = self._clamped_image_point(pos)
            self._rect = (k[5:], pr["ix"], pr["iy"], ix, iy)
            self.update()
        ev.accept()

    def mouseReleaseEvent(self, ev):
        pr = self._press
        if pr is None:
            return super().mouseReleaseEvent(ev)
        self._press = None
        self._idle_cursor()
        k = pr["kind"]
        if k.startswith("rect:"):
            r, self._rect = self._rect, None
            self.update()
            if r is not None:
                _, x0, y0, x1, y1 = r
                w, h = abs(x1 - x0), abs(y1 - y0)
                if w >= 4 and h >= 4:
                    self.rectDrawn.emit(k[5:], min(x0, x1), min(y0, y1), w, h)
        elif k == "pan" and not pr["moved"] and self.click_mode and pr["btn"] == Qt.MouseButton.LeftButton:
            self.clicked.emit(pr["ix"], pr["iy"], 1)
        elif k == "rclick" and not pr["moved"]:
            self.clicked.emit(pr["ix"], pr["iy"], 2)
        ev.accept()

    def wheelEvent(self, ev):
        if self._img is None:
            return
        ad = ev.angleDelta()
        pd = ev.pixelDelta()
        ctrl = bool(ev.modifiers() & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.MetaModifier))
        if ctrl or pd.isNull():
            steps = ad.y() / 120.0
            if steps:
                self.zoom_by(1.25 ** steps, ev.position())
        else:
            # a trackpad's two-finger scroll pans (pinch zooms, below)
            self._to_manual()
            self._cx -= pd.x() / self._zoom
            self._cy -= pd.y() / self._zoom
            self._clamp_center()
            self.update()
            self.viewChanged.emit()
        ev.accept()

    def event(self, ev):
        if ev.type() == QEvent.Type.NativeGesture and self._img is not None:
            try:
                if ev.gestureType() == Qt.NativeGestureType.ZoomNativeGesture:
                    self.zoom_by(1.0 + float(ev.value()), ev.position())
                    return True
            except Exception:
                pass
        return super().event(ev)

    def keyPressEvent(self, ev):
        if self.key_handler is not None:
            try:
                if self.key_handler(ev):
                    ev.accept()
                    return
            except Exception as e:
                print(f"[Planetary Stacker] key: {e}")
        super().keyPressEvent(ev)

    def pan_by(self, delta):
        if self._img is None or self._fit:
            return
        self._cx -= delta.x() / self._zoom
        self._cy -= delta.y() / self._zoom
        self._clamp_center()
        self.update()
        self.viewChanged.emit()



class _ColumnScroll(QScrollArea):
    """A side column in a vertical-only scroll area that is never narrower
    than the column: its minimum width is the column's own, plus the scroll
    bar's while the bar shows. A plain QScrollArea lets the splitter squeeze
    it below that, and with the horizontal bar off the right edge was cut
    off (long translated labels with the sections open). Same idea as
    magnitude_tool._ColumnScroll. The column's floor width goes in here, not
    in setMinimumWidth on the column: an explicit minimum overrides the one
    the layout computes, so the splitter would never see this one."""

    def __init__(self, parent=None, floor: int = 0):
        super().__init__(parent)
        self._floor = int(floor)
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.verticalScrollBar().rangeChanged.connect(lambda *_: self.updateGeometry())

    def minimumSizeHint(self):
        w = self.widget()
        if w is None:
            return super().minimumSizeHint()
        bar = self.verticalScrollBar()
        extra = bar.sizeHint().width() if bar.maximum() > 0 else 0
        return QSize(max(self._floor, w.minimumSizeHint().width() + extra),
                     super().minimumSizeHint().height())


class _StepCard(QFrame):
    """One numbered step of the right column: a badge, a title and a status
    on top, the step's controls under them."""

    def __init__(self, number: str, title: str, parent=None):
        super().__init__(parent)
        self.setObjectName("StepCard")
        self._kind = ""
        v = QVBoxLayout(self)
        v.setContentsMargins(10, 8, 10, 10)
        v.setSpacing(6)
        head = QHBoxLayout()
        head.setSpacing(8)
        self.badge = QLabel(number, self)
        self.badge.setObjectName("StepBadge")
        self.badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.badge.setFixedSize(22, 22)
        self.title = QLabel(title, self)
        f = self.title.font()
        f.setBold(True)
        self.title.setFont(f)
        self.status = QLabel("", self)
        self.status.setObjectName("StepStatus")
        self.status.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        head.addWidget(self.badge)
        head.addWidget(self.title)
        head.addWidget(self.status, 1)
        v.addLayout(head)
        self._body = QVBoxLayout()
        self._body.setSpacing(6)
        v.addLayout(self._body)
        keep_themed(self, self._sheet)

    def body(self) -> QVBoxLayout:
        return self._body

    def set_status(self, text: str, kind: str = ""):
        """`kind`: "" (plain), "ok" (done) or "warn" (needs a look)."""
        self.status.setText(text or "")
        self.status.setToolTip(text or "")
        if kind != self._kind:
            self._kind = kind
            self.setStyleSheet(self._sheet())

    def _sheet(self) -> str:
        c = theme_colors()
        if self._kind == "ok":
            col = mix(c.text, QColor(70, 175, 95), 0.75)
        elif self._kind == "warn":
            col = mix(c.text, QColor(235, 150, 30), 0.85)
        else:
            col = c.soft
        return ("QFrame#StepCard { border: 1px solid %s; border-radius: %dpx; }"
                "QLabel#StepBadge { background: %s; color: %s; border-radius: 11px; font-weight: bold; }"
                "QLabel#StepStatus { color: %s; }"
                % (c.line.name(), CARD_RADIUS, c.accent.name(), c.on_accent.name(), col.name()))


# ---------------------------------------------------------------------------
# the window
# ---------------------------------------------------------------------------

class PlanetaryStacker(QDialog):
    """See the module docstring."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Planetary Stacker"))
        self.setWindowFlag(Qt.WindowType.Window, True)
        if _IS_MAC:
            self.setWindowFlag(Qt.WindowType.Tool, True)
        self.setWindowModality(Qt.WindowModality.NonModal)
        self.setAcceptDrops(True)
        self._main = parent

        self.reader: PlanetaryFrameSource | None = None
        self._source_spec = None
        self._cur = 0
        self._frame_cache = None          # (key, float frame) on screen
        self._com = None                  # planet centre in the frame, full-frame px
        self._anchor_full = None          # surface anchor (x, y, w, h), full-frame px
        self._analysis: AnalyzeResult | None = None
        self._analysis_sig = None         # the settings it was made with
        self._analysis_ctx = None         # roi / debayer / bayer it read the frames with
        self._q_sorted = None
        self._rank_of = None
        self._aps_dirty = False           # points edited or re-placed since the last align
        self._rejected: set = set()       # frame indices rejected in Blink
        self._blink_i = 0
        self._blink_cache = None
        self._result = None               # (out, diag) of the last stack
        self._result_doc = None           # weak reference to the image it was opened as
        self._derot_disk = None           # Set Disk result + the ROI it was set in
        self._flat_path = None
        self._chain: list = []            # the steps Stack runs after the current one
        self._busy = None                 # the running worker (QThread)
        self._alive: set = set()          # workers kept referenced until their thread ends
        self._pending_sig = None
        self._pending_ctx = None
        self._trim_thread = None
        self._trim_worker = None
        self._mode = "frames"
        self._persist: list = []

        self._timer = QTimer(self)
        self._timer.setInterval(33)       # about 30 frames per second
        self._timer.timeout.connect(self._tick_playback)
        self._ap_timer = QTimer(self)
        self._ap_timer.setSingleShot(True)
        self._ap_timer.setInterval(250)
        self._ap_timer.timeout.connect(self._autoplace_aps_now)

        self._build_ui()
        # no default button: Enter in a spin box must not open a file dialog
        for b in self.findChildren(QPushButton):
            b.setAutoDefault(False)
            b.setDefault(False)
        self._wire()
        # Reset leaves the clip's own state alone: the frame, the trim range,
        # the ROI and anchor (drawn on this clip), the display and the flat.
        self._factory = snapshot_controls(self, exclude=(
            self.mode_bar, self.strip, self.sec_trim, self.sec_disp, self.chk_flat,
            self.w_roi_nums, self.btn_draw_roi, self.btn_draw_anchor))
        self._bind_persist()
        self._load_settings()
        self._restore_layout()
        self._set_mode("frames")
        self._sync_all()

        self.zoom_bar = PreviewZoomBar.under(
            self, self.canvas,
            zoom_out=lambda: self.canvas.zoom_by(1 / 1.25),
            zoom_in=lambda: self.canvas.zoom_by(1.25),
            actual=lambda: self.canvas.set_zoom(1.0),
            fit=self.canvas.fit,
            scale=self.canvas.zoom, pinch_zoom=self.canvas.zoom_by,
            native_middle=True,
        )
        self.canvas.viewChanged.connect(self._sync_zoom_mode)


    # ═════════════════════════════════════════════════════════════════════
    # UI
    # ═════════════════════════════════════════════════════════════════════
    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 6)
        root.setSpacing(6)

        self.split_h = QSplitter(Qt.Orientation.Horizontal, self)
        self.split_h.setChildrenCollapsible(False)
        self.split_h.addWidget(self._build_left())
        self.split_h.addWidget(self._build_middle())
        self.split_h.addWidget(self._build_right())
        self.split_h.setStretchFactor(0, 0)
        self.split_h.setStretchFactor(1, 1)
        self.split_h.setStretchFactor(2, 0)
        self.split_h.setSizes([250, 900, 350])
        root.addWidget(self.split_h, 1)

        # grip at the lower left, Reset and help at the lower right
        bottom = QHBoxLayout()
        bottom.setContentsMargins(0, 0, 0, 0)
        try:
            from setiastro.saspro.shortcuts import ShortcutGrip
            bottom.addWidget(ShortcutGrip("planetary_stacker", self))
        except Exception:
            pass
        bottom.addStretch(1)
        self.btn_reset = make_reset_button(self)
        bottom.addWidget(self.btn_reset)
        from setiastro.saspro.help_support import make_help_button
        bottom.addWidget(make_help_button("planetary_stacker", self))
        root.addLayout(bottom)

    # ── left: the clip ──────────────────────────────────────────────────
    def _build_left(self) -> QWidget:
        outer = QWidget(self)
        ov = QVBoxLayout(outer)
        ov.setContentsMargins(0, 0, 4, 0)
        ov.setSpacing(6)

        self.btn_open = QPushButton(self.tr("Open Clip…"), outer)
        self.btn_open.setMinimumHeight(30)
        self.btn_open.setToolTip(self.tr(
            "Open one SER or video file (AVI, MP4, MOV, MKV), or select several image files to "
            "load them as a frame sequence, sorted by file name. You can also drop files on "
            "this window."))
        ov.addWidget(self.btn_open)

        scroll = _ColumnScroll(outer, floor=220)
        self.left_body = body = QWidget(scroll)
        v = QVBoxLayout(body)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(8)

        self.lbl_info = QLabel(self.tr("No clip open."), body)
        self.lbl_info.setWordWrap(True)
        self.lbl_info.setTextFormat(Qt.TextFormat.RichText)
        self.lbl_info.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        v.addWidget(self.lbl_info)

        self.chk_debayer = QCheckBox(self.tr("Debayer (color camera)"), body)
        self.chk_debayer.setChecked(True)
        self.chk_debayer.setToolTip(self.tr(
            "Convert raw one-shot-color (Bayer) frames to RGB, for the view, the analysis and "
            "the stack. Off treats the frames as mono. No effect on mono data."))
        v.addWidget(self.chk_debayer)
        brow = QHBoxLayout()
        lab = QLabel(self.tr("Bayer pattern"), body)
        self.cmb_bayer = QComboBox(body)
        self.cmb_bayer.addItem(self.tr("Auto"), "AUTO")
        for pat in ("RGGB", "GRBG", "GBRG", "BGGR"):
            self.cmb_bayer.addItem(pat, pat)
        self.cmb_bayer.setToolTip(self.tr(
            "Color filter layout of the camera sensor. Auto reads it from the SER header; a "
            "video is checked when it opens. If the colors look wrong, try another pattern."))
        lab.setToolTip(self.cmb_bayer.toolTip())
        brow.addWidget(lab)
        brow.addWidget(self.cmb_bayer, 1)
        v.addLayout(brow)

        # Trim
        self.sec_trim = CollapsibleSection(self.tr("Trim"), body)
        tf = QFormLayout()
        tf.setContentsMargins(0, 0, 0, 0)
        self.spin_trim_start = QSpinBox(body)
        self.spin_trim_end = QSpinBox(body)
        self.spin_trim_start.setToolTip(self.tr(
            "First frame to keep in the trimmed SER (frame numbers start at 0)."))
        self.spin_trim_end.setToolTip(self.tr(
            "Last frame to keep in the trimmed SER, included. It can't be earlier than the "
            "start frame."))
        tf.addRow(self.tr("Start frame"), self.spin_trim_start)
        tf.addRow(self.tr("End frame"), self.spin_trim_end)
        self.sec_trim.body_layout().addLayout(tf)
        self.btn_save_trimmed = QPushButton(self.tr("Save Trimmed SER…"), body)
        self.btn_save_trimmed.setToolTip(self.tr(
            "Write the frames from Start to End to a new SER file. A SER source is copied as "
            "is; a video or image sequence is saved as raw Bayer when a Bayer pattern other "
            "than Auto is picked, otherwise as 8-bit RGB."))
        self.sec_trim.body_layout().addWidget(self.btn_save_trimmed)
        v.addWidget(self.sec_trim)

        # Calibration
        self.sec_cal = CollapsibleSection(self.tr("Calibration"), body)
        cl = self.sec_cal.body_layout()
        self.chk_flat = QCheckBox(self.tr("Apply master flat"), body)
        self.chk_flat.setToolTip(self.tr(
            "Divide every frame by a master flat to remove vignetting, dust shadows and "
            "Newton's rings before analyzing and stacking. Choosing a file ticks this box."))
        cl.addWidget(self.chk_flat)
        frow = QHBoxLayout()
        self.ln_flat = QLineEdit(body)
        self.ln_flat.setReadOnly(True)
        self.ln_flat.setPlaceholderText(self.tr("(no flat chosen)"))
        self.ln_flat.setToolTip(self.tr(
            "The master flat. A .ser flat video is combined with the method below; a .tif or "
            ".fit file is used as is. It must match the clip's sensor size and binning."))
        self.btn_flat = QPushButton(self.tr("Browse…"), body)
        self.btn_flat.setToolTip(self.tr(
            "Choose a master flat (.ser, .tif or .fit). Choosing one ticks Apply master flat."))
        frow.addWidget(self.ln_flat, 1)
        frow.addWidget(self.btn_flat)
        cl.addLayout(frow)
        mrow = QHBoxLayout()
        lab = QLabel(self.tr("Combine (SER flat)"), body)
        self.cmb_flat_method = QComboBox(body)
        self.cmb_flat_method.addItem(self.tr("Median"), "median")
        self.cmb_flat_method.addItem(self.tr("Mean"), "mean")
        self.cmb_flat_method.setToolTip(self.tr(
            "How the frames of a .ser flat video are combined. Median ignores outliers such as "
            "cosmic-ray hits; Mean is a little smoother on clean flats. Not used for a single "
            ".tif or .fit flat."))
        lab.setToolTip(self.cmb_flat_method.toolTip())
        mrow.addWidget(lab)
        mrow.addWidget(self.cmb_flat_method, 1)
        cl.addLayout(mrow)
        self.lbl_flat = QLabel("", body)
        self.lbl_flat.setWordWrap(True)
        soft_text(self.lbl_flat)
        cl.addWidget(self.lbl_flat)
        v.addWidget(self.sec_cal)

        # Display
        self.sec_disp = CollapsibleSection(self.tr("Display"), body)
        dl = self.sec_disp.body_layout()
        df = QFormLayout()
        df.setContentsMargins(0, 0, 0, 0)
        self.cmb_stretch = QComboBox(body)
        self.cmb_stretch.addItem(self.tr("Linear"), "linear")
        self.cmb_stretch.addItem(self.tr("Levels (1–99.5 %)"), "levels")
        self.cmb_stretch.addItem(self.tr("Autostretch"), "auto")
        self.cmb_stretch.setToolTip(self.tr(
            "How the view shows the data. Linear: as captured. Levels: stretched between the "
            "1 % and 99.5 % brightness points. Autostretch: a strong stretch for faint detail. "
            "Display only: the analysis and the stack are not affected."))
        self.sld_bright = QSlider(Qt.Orientation.Horizontal, body)
        self.sld_bright.setRange(-100, 100)
        self.sld_bright.setValue(0)
        self.sld_bright.setToolTip(self.tr(
            "Brighten (right) or darken (left) the view. Display only."))
        self.sld_gamma = QSlider(Qt.Orientation.Horizontal, body)
        self.sld_gamma.setRange(30, 300)
        self.sld_gamma.setValue(100)
        self.sld_gamma.setToolTip(self.tr(
            "View gamma, 0.3 to 3.0 (1.0 = no change). Right darkens the midtones, left "
            "brightens them. Display only."))
        df.addRow(self.tr("Stretch"), self.cmb_stretch)
        df.addRow(self.tr("Brightness"), self.sld_bright)
        df.addRow(self.tr("Gamma"), self.sld_gamma)
        for w in (self.cmb_stretch, self.sld_bright, self.sld_gamma):
            lab = df.labelForField(w)
            if lab is not None:
                lab.setToolTip(w.toolTip())
        dl.addLayout(df)
        v.addWidget(self.sec_disp)

        v.addStretch(1)
        scroll.setWidget(body)
        ov.addWidget(scroll, 1)

        self.btn_batch = QPushButton(self.tr("Batch Stack…"), outer)
        self.btn_batch.setToolTip(self.tr(
            "Stack several video files one after another with the settings in this window. The "
            "clip open here is added to the list."))
        ov.addWidget(self.btn_batch)
        return outer

    # ── middle: the view ────────────────────────────────────────────────
    def _build_middle(self) -> QWidget:
        self.split_v = QSplitter(Qt.Orientation.Vertical, self)
        self.split_v.setChildrenCollapsible(False)

        top = QWidget(self.split_v)
        tv = QVBoxLayout(top)
        tv.setContentsMargins(4, 0, 4, 0)
        tv.setSpacing(4)

        bar = QHBoxLayout()
        bar.setSpacing(4)
        self.mode_bar = QWidget(top)
        mb = QHBoxLayout(self.mode_bar)
        mb.setContentsMargins(0, 0, 0, 0)
        mb.setSpacing(0)
        self._mode_group = QButtonGroup(self)
        self._mode_group.setExclusive(True)
        self._mode_btns = {}
        self._mode_tips: dict[str, str] = {}
        for key, text, tip in (
                ("frames", self.tr("Frames"), self.tr(
                    "The clip, frame by frame, with the ROI, the surface anchor and the planet "
                    "center drawn on it.")),
                ("aps", self.tr("Alignment Points"), self.tr(
                    "The reference image with its alignment points, after Analyze. Add and "
                    "remove points with the mouse.")),
                ("blink", self.tr("Blink"), self.tr(
                    "The frames that will be stacked, aligned, best first. Reject bad ones "
                    "one by one.")),
                ("result", self.tr("Result"), self.tr("The last stack."))):
            b = QToolButton(self.mode_bar)
            b.setObjectName("ModeButton")
            b.setText(text)
            b.setToolTip(tip)
            b.setCheckable(True)
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            self._mode_group.addButton(b)
            mb.addWidget(b)
            self._mode_btns[key] = b
            self._mode_tips[key] = tip
        keep_themed(self.mode_bar, self._mode_bar_sheet)
        bar.addWidget(self.mode_bar)
        bar.addStretch(1)
        tv.addLayout(bar)

        self.canvas = _Canvas(top)
        tv.addWidget(self.canvas, 1)

        self.strip = QStackedWidget(top)
        self.strip.addWidget(self._build_frames_strip())
        self.strip.addWidget(self._build_aps_strip())
        self.strip.addWidget(self._build_blink_strip())
        self.strip.addWidget(self._build_result_strip())
        self.strip.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        tv.addWidget(self.strip)

        bottom = QWidget(self.split_v)
        bv = QVBoxLayout(bottom)
        bv.setContentsMargins(4, 2, 4, 0)
        bv.setSpacing(4)
        self.graph = QualityGraph(bottom)
        self.graph.setMinimumHeight(90)
        self.graph.setToolTip(self.tr(
            "Frame quality, best (left) to worst (right), after Analyze. Click or drag to move "
            "the yellow Keep line; double-click to show that frame. The cyan line is the frame "
            "on screen; red ticks are frames rejected in Blink."))
        bv.addWidget(self.graph, 1)
        self.sec_log = CollapsibleSection(self.tr("Log"), bottom)
        self.sec_log.body_layout().setContentsMargins(0, 4, 0, 0)
        self.log = QPlainTextEdit(bottom)
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(5000)
        self.log.setMinimumHeight(110)
        self.sec_log.body_layout().addWidget(self.log)
        bv.addWidget(self.sec_log)

        self.split_v.addWidget(top)
        self.split_v.addWidget(bottom)
        self.split_v.setStretchFactor(0, 1)
        self.split_v.setStretchFactor(1, 0)
        self.split_v.setSizes([680, 170])
        return self.split_v

    def _strip_page(self):
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 2, 0, 0)
        v.setSpacing(2)
        row = QHBoxLayout()
        row.setSpacing(6)
        v.addLayout(row)
        return w, v, row

    def _strip_hint(self, text: str, parent) -> QLabel:
        lab = QLabel(text, parent)
        lab.setWordWrap(True)
        soft_text(lab, "font-size: 11px;")
        return lab

    def _build_frames_strip(self) -> QWidget:
        w, v, row = self._strip_page()
        self.btn_play = QToolButton(w)
        self.btn_play.setText("▶")
        self.btn_play.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_play.setToolTip(self.tr(
            "Play the clip in a loop, about 30 frames per second (Space). Click again to pause."))
        self.sld_frame = QSlider(Qt.Orientation.Horizontal, w)
        self.sld_frame.setRange(0, 0)
        self.sld_frame.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.sld_frame.setToolTip(self.tr(
            "Show any frame of the clip (← and → step one frame when the view has the keys)."))
        self.lbl_frame = QLabel("0 / 0", w)
        self.lbl_frame.setMinimumWidth(80)
        self.lbl_rank = QLabel("", w)
        soft_text(self.lbl_rank)
        self.btn_zoom_roi = QToolButton(w)
        self.btn_zoom_roi.setText(self.tr("Zoom to ROI"))
        self.btn_zoom_roi.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_zoom_roi.setToolTip(self.tr("Zoom the view onto the green ROI box."))
        row.addWidget(self.btn_play)
        row.addWidget(self.sld_frame, 1)
        row.addWidget(self.lbl_frame)
        row.addWidget(self.lbl_rank)
        row.addWidget(self.btn_zoom_roi)
        self.lbl_frames_hint = self._strip_hint(self.tr(
            "Drag to pan, scroll to zoom. Shift+drag draws the ROI and {0} the surface anchor; "
            "the Draw buttons on the right do the same with a plain drag.").format(
                QCoreApplication.translate("PlanetaryStacker", ANCHOR_GESTURE)), w)
        v.addWidget(self.lbl_frames_hint)
        return w

    def _build_aps_strip(self) -> QWidget:
        w, v, row = self._strip_page()
        self.lbl_ap_count = QLabel("", w)
        self.lbl_ap_count.setMinimumWidth(90)
        self.spin_ap_size2 = QSpinBox(w)
        self.spin_ap_spacing2 = QSpinBox(w)
        self.spin_ap_min2 = QDoubleSpinBox(w)
        self.btn_ap_auto = QPushButton(self.tr("Auto-Place"), w)
        self.btn_ap_auto.setToolTip(self.tr(
            "Replace all points with an automatic grid over the bright area, from Size, "
            "Spacing and Min mean."))
        self.btn_ap_clear = QPushButton(self.tr("Clear"), w)
        self.btn_ap_clear.setToolTip(self.tr("Remove every point, to place them by hand."))
        self.btn_realign = QPushButton(self.tr("Re-align"), w)
        self.btn_realign.setToolTip(self.tr(
            "Measure every frame's alignment again with these points. Stack does this for you "
            "when the points changed."))
        for b in (self.btn_ap_auto, self.btn_ap_clear, self.btn_realign):
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        row.addWidget(self.lbl_ap_count)
        for text, sp in ((self.tr("Size"), self.spin_ap_size2),
                         (self.tr("Spacing"), self.spin_ap_spacing2),
                         (self.tr("Min mean"), self.spin_ap_min2)):
            lab = QLabel(text, w)
            row.addWidget(lab)
            row.addWidget(sp)
            self._ap_strip_labels = getattr(self, "_ap_strip_labels", []) + [(lab, sp)]
        row.addStretch(1)
        # The buttons share the hint's row, whose text wraps: all seven controls in one row were
        # the widest thing in the middle column (760 px in Russian) and, with the step column,
        # pushed the window past a 1366 px screen.
        row2 = QHBoxLayout()
        row2.setSpacing(6)
        row2.addWidget(self._strip_hint(self.tr(
            "Left-click adds a point, right-click removes the nearest one, drag pans. Changing "
            "Size, Spacing or Min mean places all the points again."), w), 1)
        for b in (self.btn_ap_auto, self.btn_ap_clear, self.btn_realign):
            row2.addWidget(b, 0, Qt.AlignmentFlag.AlignTop)
        v.addLayout(row2)
        return w

    def _build_blink_strip(self) -> QWidget:
        w, v, row = self._strip_page()
        self.btn_blink_prev = QToolButton(w)
        self.btn_blink_prev.setText("◀")
        self.btn_blink_prev.setToolTip(self.tr("Previous frame (←)"))
        self.sld_blink = QSlider(Qt.Orientation.Horizontal, w)
        self.sld_blink.setRange(0, 0)
        self.sld_blink.setToolTip(self.tr("Move through the frames that will be stacked, best first."))
        self.btn_blink_next = QToolButton(w)
        self.btn_blink_next.setText("▶")
        self.btn_blink_next.setToolTip(self.tr("Next frame (→)"))
        self.lbl_blink = QLabel("", w)
        self.btn_reject = QPushButton(self.tr("Reject"), w)
        self.btn_reject.setCheckable(True)
        self.btn_reject.setToolTip(self.tr(
            "Leave this frame out of the stack (or put it back) and go to the next one. "
            "Keyboard: R or Space."))
        self.lbl_rejected = QLabel("", w)
        soft_text(self.lbl_rejected)
        self.btn_keep_all = QPushButton(self.tr("Keep All"), w)
        self.btn_keep_all.setToolTip(self.tr("Put every rejected frame back."))
        for b in (self.btn_blink_prev, self.btn_blink_next, self.btn_reject, self.btn_keep_all,
                  self.sld_blink):
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        row.addWidget(self.btn_blink_prev)
        row.addWidget(self.sld_blink, 1)
        row.addWidget(self.btn_blink_next)
        row.addWidget(self.lbl_blink)
        row.addWidget(self.btn_reject)
        row.addWidget(self.lbl_rejected)
        row.addWidget(self.btn_keep_all)
        v.addWidget(self._strip_hint(self.tr(
            "R or Space rejects the frame (or keeps it again) and moves on; Backspace does it "
            "and goes back; ← and → step. Click the view first so it has the keys."), w))
        return w

    def _build_result_strip(self) -> QWidget:
        w, v, row = self._strip_page()
        self.lbl_result = QLabel("", w)
        self.lbl_result.setWordWrap(True)
        self.btn_open_result = QPushButton(self.tr("Open as New Image"), w)
        self.btn_open_result.setToolTip(self.tr("Open this stack as a new image window in SASpro."))
        self.chk_auto_open = QCheckBox(self.tr("Open each stack as a new image"), w)
        self.chk_auto_open.setChecked(True)
        self.chk_auto_open.setToolTip(self.tr(
            "Open every finished stack as a new image window. Untick it to compare stacks here "
            "first and open only the one you keep."))
        self.btn_maps = QPushButton(self.tr("Ephemeris and Maps…"), w)
        self.btn_maps.setToolTip(self.tr(
            "Send this stack to Planetary Ephemeris and Maps, with its capture time, to derotate, map or measure it. "
            "If you have sharpened the image it was opened as, the sharpened image is sent. Stacks of the same planet "
            "are collected in one window."))
        row.addWidget(self.lbl_result, 1)
        row.addWidget(self.btn_open_result)
        row.addWidget(self.btn_maps)
        v.addWidget(self.chk_auto_open, 0, Qt.AlignmentFlag.AlignRight)
        return w

    # ── right: the steps ────────────────────────────────────────────────
    def _build_right(self) -> QWidget:
        outer = QWidget(self)
        ov = QVBoxLayout(outer)
        ov.setContentsMargins(4, 0, 0, 0)
        ov.setSpacing(6)

        scroll = _ColumnScroll(outer, floor=296)
        self.steps_body = body = QWidget(scroll)
        v = QVBoxLayout(body)
        v.setContentsMargins(0, 0, 6, 0)
        v.setSpacing(8)
        v.addWidget(self._build_step_align(body))
        v.addWidget(self._build_step_analyze(body))
        v.addWidget(self._build_step_select(body))
        v.addWidget(self._build_step_stack(body))
        v.addStretch(1)
        scroll.setWidget(body)
        ov.addWidget(scroll, 1)

        self.lbl_prog = QLabel("", outer)
        soft_text(self.lbl_prog)
        self.lbl_prog.setVisible(False)
        self.prog = QProgressBar(outer)
        self.prog.setRange(0, 100)
        self.prog.setTextVisible(False)
        self.prog.setMaximumHeight(10)
        self.prog.setVisible(False)
        ov.addWidget(self.lbl_prog)
        ov.addWidget(self.prog)
        row = QHBoxLayout()
        self.btn_analyze = QPushButton(self.tr("Analyze"), outer)
        self.btn_analyze.setMinimumHeight(32)
        self.btn_analyze.setToolTip(self.tr(
            "Score every frame's sharpness, build the reference, place the alignment points and "
            "measure each frame's shift. Optional: Stack runs it when needed. Run it yourself to "
            "check the quality graph, the points or the frames before stacking."))
        self.btn_stack = QPushButton(self.tr("Stack"), outer)
        self.btn_stack.setMinimumHeight(32)
        self.btn_stack.setToolTip(self.tr(
            "Stack the kept frames, weighted by quality, with the settings above. Runs Analyze "
            "first when there is no analysis or a setting it uses has changed."))
        keep_themed(self.btn_stack, self._stack_button_sheet)
        row.addWidget(self.btn_analyze, 1)
        row.addWidget(self.btn_stack, 1)
        ov.addLayout(row)
        return outer

    def _build_step_align(self, parent) -> QWidget:
        card = self.card_align = _StepCard("1", self.tr("Align"), parent)
        b = card.body()
        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        self.cmb_track = QComboBox(card)
        self.cmb_track.addItem(self.tr("Planetary"), "planetary")
        self.cmb_track.addItem(self.tr("Surface"), "surface")
        self.cmb_track.addItem(self.tr("Off (already aligned)"), "off")
        self.cmb_track.setToolTip(self.tr(
            "How the frames are aligned.\n"
            "Planetary: follows the planet's brightness center (the yellow cross). For Jupiter, "
            "Saturn, Mars, Venus.\n"
            "Surface: follows a patch you mark on the view. For the Moon, the Sun, or a target "
            "that fills the frame.\n"
            "Off: no alignment, for a clip that is already aligned (an exported aligned SER)."))
        form.addRow(self.tr("Tracking"), self.cmb_track)
        form.labelForField(self.cmb_track).setToolTip(self.cmb_track.toolTip())
        b.addLayout(form)

        self.w_planetary = QWidget(card)
        pl = QHBoxLayout(self.w_planetary)
        pl.setContentsMargins(0, 0, 0, 0)
        thr_tip = self.tr(
            "Pixels brighter than this (0–1) are used to find the planet's center, shown as "
            "the yellow cross on the view. Lower takes in the dim limb; higher, the core only. "
            "Default 0.05.")
        lab = QLabel(self.tr("Threshold"), self.w_planetary)
        lab.setToolTip(thr_tip)
        self.sld_thresh = QSlider(Qt.Orientation.Horizontal, self.w_planetary)
        self.sld_thresh.setRange(0, 100)
        self.sld_thresh.setValue(5)
        self.sld_thresh.setToolTip(thr_tip)
        self.spin_thresh = QDoubleSpinBox(self.w_planetary)
        self.spin_thresh.setRange(0.0, 1.0)
        self.spin_thresh.setDecimals(2)
        self.spin_thresh.setSingleStep(0.01)
        self.spin_thresh.setValue(0.05)
        self.spin_thresh.setToolTip(thr_tip)
        pl.addWidget(lab)
        pl.addWidget(self.sld_thresh, 1)
        pl.addWidget(self.spin_thresh)
        b.addWidget(self.w_planetary)

        # ROI: what is set, then the ways to set it or take it away
        self._roi_on = False
        self.lbl_roi = QLabel("", card)
        self.lbl_roi.setWordWrap(True)
        b.addWidget(self.lbl_roi)
        rrow = QHBoxLayout()
        self.btn_draw_roi = QPushButton(self.tr("Draw ROI"), card)
        self.btn_draw_roi.setCheckable(True)
        self.btn_draw_roi.setToolTip(self.tr(
            "Click, then drag a box on the view around the target. Only that region is analyzed "
            "and stacked: faster, and other bright objects stay out of the tracking. Esc cancels."))
        self.btn_fit_roi = QPushButton(self.tr("Fit to Planet"), card)
        self.btn_fit_roi.setToolTip(self.tr(
            "Place the ROI around the planet, with a margin for its drift, from a few frames "
            "spread over the clip."))
        self.btn_clear_roi = QPushButton(self.tr("Clear"), card)
        self.btn_clear_roi.setToolTip(self.tr("Remove the ROI: the whole frame is used again."))
        keep_themed(self.btn_draw_roi, self._draw_button_sheet)
        rrow.addWidget(self.btn_draw_roi, 1)
        rrow.addWidget(self.btn_fit_roi, 1)
        rrow.addWidget(self.btn_clear_roi)
        b.addLayout(rrow)
        self.w_roi_nums = QWidget(card)
        g = QGridLayout(self.w_roi_nums)
        g.setContentsMargins(0, 0, 0, 0)
        g.setHorizontalSpacing(6)
        self.spin_x = QSpinBox(card)
        self.spin_y = QSpinBox(card)
        self.spin_w = QSpinBox(card)
        self.spin_h = QSpinBox(card)
        for sp in (self.spin_x, self.spin_y):
            sp.setRange(0, 99998)
            sp.setSingleStep(2)
        for sp in (self.spin_w, self.spin_h):
            sp.setRange(2, 99998)
            sp.setSingleStep(2)
            sp.setValue(512)
        self.spin_x.setToolTip(self.tr("Left edge of the ROI, in pixels of the full frame (always even, which keeps the Bayer pattern intact)."))
        self.spin_y.setToolTip(self.tr("Top edge of the ROI, in pixels of the full frame (always even)."))
        self.spin_w.setToolTip(self.tr("Width of the ROI in pixels (always even)."))
        self.spin_h.setToolTip(self.tr("Height of the ROI in pixels (always even)."))
        for col, (text, sp) in enumerate((("x", self.spin_x), ("y", self.spin_y))):
            g.addWidget(QLabel(text, card), 0, col * 2)
            g.addWidget(sp, 0, col * 2 + 1)
        for col, (text, sp) in enumerate((("w", self.spin_w), ("h", self.spin_h))):
            g.addWidget(QLabel(text, card), 1, col * 2)
            g.addWidget(sp, 1, col * 2 + 1)
        g.setColumnStretch(1, 1)
        g.setColumnStretch(3, 1)
        b.addWidget(self.w_roi_nums)

        # Surface anchor (Surface tracking only)
        self.w_surface = QWidget(card)
        sv = QVBoxLayout(self.w_surface)
        sv.setContentsMargins(0, 4, 0, 0)
        sv.setSpacing(4)
        self.lbl_anchor = QLabel("", self.w_surface)
        self.lbl_anchor.setWordWrap(True)
        sv.addWidget(self.lbl_anchor)
        arow = QHBoxLayout()
        self.btn_draw_anchor = QPushButton(self.tr("Draw Anchor"), self.w_surface)
        self.btn_draw_anchor.setCheckable(True)
        self.btn_draw_anchor.setToolTip(self.tr(
            "Then drag a box on the view around a distinctive, high-contrast feature (a crater "
            "rim or a sunspot group) away from the frame edge. Surface tracking follows it "
            "through every frame; frames where it is out of view are dropped."))
        self.btn_clear_anchor = QPushButton(self.tr("Clear"), self.w_surface)
        self.btn_clear_anchor.setToolTip(self.tr("Remove the surface anchor."))
        keep_themed(self.btn_draw_anchor, self._draw_button_sheet)
        arow.addWidget(self.btn_draw_anchor, 1)
        arow.addWidget(self.btn_clear_anchor)
        sv.addLayout(arow)
        b.addWidget(self.w_surface)

        self.sec_corr = CollapsibleSection(self.tr("Corrections"), card)
        cl = self.sec_corr.body_layout()
        self.chk_field_rot = QCheckBox(self.tr("Correct field rotation"), card)
        self.chk_field_rot.setToolTip(self.tr(
            "Also correct each frame's small rotation, as on an alt-az mount without a field "
            "rotator. Turns about the planet center (Planetary) or the surface anchor (Surface)."))
        cl.addWidget(self.chk_field_rot)
        rrow2 = QHBoxLayout()
        rrow2.setContentsMargins(20, 0, 0, 0)
        lab = QLabel(self.tr("Largest rotation"), card)
        self.spin_rot_max = QDoubleSpinBox(card)
        self.spin_rot_max.setRange(1.0, 45.0)
        self.spin_rot_max.setDecimals(1)
        self.spin_rot_max.setValue(10.0)
        self.spin_rot_max.setSuffix(" °")
        self.spin_rot_max.setToolTip(self.tr(
            "Largest rotation searched (default 10°). Raise it for long clips or fast field "
            "rotation; a wider search is slower."))
        lab.setToolTip(self.spin_rot_max.toolTip())
        rrow2.addWidget(lab)
        rrow2.addWidget(self.spin_rot_max)
        rrow2.addStretch(1)
        cl.addLayout(rrow2)
        self.chk_disp = QCheckBox(self.tr("Correct atmospheric dispersion"), card)
        self.chk_disp.setToolTip(self.tr(
            "Line up the red and blue channels on green, removing the color fringes the "
            "atmosphere adds to a low planet (most useful below about 30° altitude). Planetary "
            "tracking with Debayer on only."))
        cl.addWidget(self.chk_disp)
        self.chk_center = QCheckBox(self.tr("Center the planet in the output"), card)
        self.chk_center.setToolTip(self.tr(
            "Put the planet's center at the center of the stack instead of where it sits in the "
            "reference frame. Planetary tracking only."))
        cl.addWidget(self.chk_center)
        b.addWidget(self.sec_corr)
        return card

    def _build_step_analyze(self, parent) -> QWidget:
        card = self.card_analyze = _StepCard("2", self.tr("Analyze"), parent)
        b = card.body()
        rrow = QHBoxLayout()
        lab = QLabel(self.tr("Reference"), card)
        self.cmb_ref = QComboBox(card)
        self.cmb_ref.addItem(self.tr("Best frame"), "best_frame")
        self.cmb_ref.addItem(self.tr("Best N frames"), "best_stack")
        # Best N is the default: with one frame as the reference, the local AP warp pulls every
        # frame onto that frame's own seeing distortion; the mean of N aligned frames has none.
        self.cmb_ref.setCurrentIndex(self.cmb_ref.findData("best_stack"))
        self.cmb_ref.setToolTip(self.tr(
            "The image the frames are aligned to. Best frame: the sharpest frame (fast). Best "
            "N frames: the average of the N sharpest, smoother on noisy data. Surface tracking "
            "always uses the first frame."))
        lab.setToolTip(self.cmb_ref.toolTip())
        self.spin_refN = QSpinBox(card)
        self.spin_refN.setRange(2, 200)
        self.spin_refN.setValue(10)
        self.spin_refN.setPrefix("N = ")
        self.spin_refN.setToolTip(self.tr("How many of the sharpest frames are averaged into the reference."))
        rrow.addWidget(lab)
        rrow.addWidget(self.cmb_ref, 1)
        rrow.addWidget(self.spin_refN)
        b.addLayout(rrow)

        self.sec_aps = CollapsibleSection(self.tr("Alignment points"), card)
        af = QFormLayout()
        af.setContentsMargins(0, 0, 0, 0)
        self.spin_ap_size = QSpinBox(card)
        self.spin_ap_spacing = QSpinBox(card)
        self.spin_ap_min = QDoubleSpinBox(card)
        for sp, sp2 in ((self.spin_ap_size, self.spin_ap_size2),
                        (self.spin_ap_spacing, self.spin_ap_spacing2)):
            for s in (sp, sp2):
                s.setSingleStep(8)
                s.setSuffix(" px")
        for s in (self.spin_ap_size, self.spin_ap_size2):
            s.setRange(16, 256)
            s.setValue(64)
            s.setToolTip(self.tr(
                "Side of each alignment point box (default 64 px). Larger is steadier; smaller "
                "follows finer seeing distortion. Changing it places the points again."))
        for s in (self.spin_ap_spacing, self.spin_ap_spacing2):
            s.setRange(8, 256)
            s.setValue(48)
            s.setToolTip(self.tr(
                "Distance between the points' centers (default 48 px). Below the box size the "
                "boxes overlap. Changing it places the points again."))
        for s in (self.spin_ap_min, self.spin_ap_min2):
            s.setRange(0.0, 1.0)
            s.setDecimals(3)
            s.setSingleStep(0.005)
            s.setValue(0.03)
            s.setToolTip(self.tr(
                "Points are only placed where the reference's mean brightness (0–1) is above "
                "this. Raise it to keep them on the bright disk; lower it for a dim limb or "
                "terminator. Default 0.03."))
        self.cmb_ap_scale = QComboBox(card)
        self.cmb_ap_scale.addItem(self.tr("Single"), "single")
        self.cmb_ap_scale.addItem(self.tr("Multi-scale (2× / 1× / ½×)"), "multi")
        self.cmb_ap_scale.setToolTip(self.tr(
            "Single: measure each point at its set size. Multi-scale: at 2×, 1× and ½× the size, "
            "combined; slower, but steadier when the scene has both fine and coarse detail."))
        self.chk_brute = QCheckBox(self.tr("Brute-force fine alignment"), card)
        self.chk_brute.setToolTip(self.tr(
            "Fine alignment tries every offset within 5 pixels instead of stepping downhill from "
            "the first guess. Slower; try it if frames still look misaligned."))
        af.addRow(self.tr("Size"), self.spin_ap_size)
        af.addRow(self.tr("Spacing"), self.spin_ap_spacing)
        af.addRow(self.tr("Min mean"), self.spin_ap_min)
        af.addRow(self.tr("Scale"), self.cmb_ap_scale)
        for w in (self.spin_ap_size, self.spin_ap_spacing, self.spin_ap_min, self.cmb_ap_scale):
            af.labelForField(w).setToolTip(w.toolTip())
        self.sec_aps.body_layout().addLayout(af)
        self.sec_aps.body_layout().addWidget(self.chk_brute)
        b.addWidget(self.sec_aps)
        return card

    def _build_step_select(self, parent) -> QWidget:
        card = self.card_select = _StepCard("3", self.tr("Select frames"), parent)
        b = card.body()
        krow = QHBoxLayout()
        lab = QLabel(self.tr("Keep"), card)
        self.spin_keep = QDoubleSpinBox(card)
        self.spin_keep.setRange(0.1, 100.0)
        self.spin_keep.setDecimals(1)
        self.spin_keep.setSingleStep(1.0)
        self.spin_keep.setValue(20.0)
        self.spin_keep.setSuffix(" %")
        self.spin_keep.setToolTip(self.tr(
            "Share of the frames, sharpest first, that go into the stack. Lower = sharper but "
            "noisier. 20–30 % is typical; raise it on steady nights."))
        lab.setToolTip(self.spin_keep.toolTip())
        self.lbl_kept = QLabel("", card)
        soft_text(self.lbl_kept)
        krow.addWidget(lab)
        krow.addWidget(self.spin_keep)
        krow.addWidget(self.lbl_kept, 1)
        b.addLayout(krow)
        b.addWidget(self._strip_hint(self.tr(
            "Or drag the yellow line on the quality graph; double-click the graph to see a frame."),
            card))
        brow = QHBoxLayout()
        self.btn_goto_blink = QPushButton(self.tr("Review in Blink"), card)
        self.btn_goto_blink.setToolTip(self.tr(
            "Step through the frames that will be stacked and reject bad ones by hand."))
        self.btn_goto_aps = QPushButton(self.tr("Edit Points"), card)
        self.btn_goto_aps.setToolTip(self.tr(
            "Show the alignment points on the reference, to add or remove them with the mouse."))
        brow.addWidget(self.btn_goto_blink)
        brow.addWidget(self.btn_goto_aps)
        b.addLayout(brow)
        return card

    def _build_step_stack(self, parent) -> QWidget:
        card = self.card_stack = _StepCard("4", self.tr("Stack"), parent)
        b = card.body()
        self.chk_auto_crop = QCheckBox(self.tr("Auto-crop edges"), card)
        self.chk_auto_crop.setToolTip(self.tr(
            "Crop the stack to the area every kept frame covers, removing the border that drift, "
            "field rotation and the local warp leave. Leave it off when stacks must match in size "
            "(R, G and B stacked separately, for example)."))
        b.addWidget(self.chk_auto_crop)

        # Drizzle
        self.sec_drizzle = CollapsibleSection(self.tr("Drizzle"), card)
        dl = self.sec_drizzle.body_layout()
        df = QFormLayout()
        df.setContentsMargins(0, 0, 0, 0)
        srow = QHBoxLayout()
        self.cmb_drizzle = QComboBox(card)
        for data, text in (("1", self.tr("Off")), ("1.5", "1.5×"), ("2", "2×"), ("3", "3×"), ("4", "4×")):
            self.cmb_drizzle.addItem(text, data)
        self.cmb_drizzle.setToolTip(self.tr(
            "Output scale. Drizzle can recover detail when the camera undersamples and there are "
            "many good frames. Time grows with the square: 2× takes about 4 times as long."))
        self.btn_drizzle_info = QToolButton(card)
        self.btn_drizzle_info.setText("?")
        self.btn_drizzle_info.setToolTip(self.tr("What drizzle does, what it costs, and when it helps"))
        srow.addWidget(self.cmb_drizzle, 1)
        srow.addWidget(self.btn_drizzle_info)
        self.spin_pixfrac = QDoubleSpinBox(card)
        self.spin_pixfrac.setRange(0.30, 1.00)
        self.spin_pixfrac.setDecimals(2)
        self.spin_pixfrac.setSingleStep(0.05)
        self.spin_pixfrac.setValue(0.80)
        self.spin_pixfrac.setToolTip(self.tr(
            "Drop size (pixfrac): how much of each input pixel lands on the finer output grid. "
            "Lower is sharper but can leave gaps and noise. About 0.8 at 1.5×, 0.7 at 2×."))
        self.spin_sigma = QDoubleSpinBox(card)
        self.spin_sigma.setRange(0.0, 10.0)
        self.spin_sigma.setDecimals(2)
        self.spin_sigma.setSingleStep(0.05)
        self.spin_sigma.setValue(0.0)
        self.spin_sigma.setSpecialValueText(self.tr("Auto"))
        self.spin_sigma.setToolTip(self.tr(
            "Width of each Gaussian drop, in output pixels. Auto = half the drop size. Higher is "
            "smoother coverage, lower slightly sharper."))
        df.addRow(self.tr("Scale"), srow)
        df.addRow(self.tr("Drop size"), self.spin_pixfrac)
        df.addRow(self.tr("Drop width"), self.spin_sigma)
        df.labelForField(srow).setToolTip(self.cmb_drizzle.toolTip())
        for w in (self.spin_pixfrac, self.spin_sigma):
            df.labelForField(w).setToolTip(w.toolTip())
        dl.addLayout(df)
        b.addWidget(self.sec_drizzle)

        # Planet rotation
        self.sec_derot = CollapsibleSection(self.tr("Planet rotation"), card)
        rl = self.sec_derot.body_layout()
        self.chk_derot = QCheckBox(self.tr("Undo the planet's rotation"), card)
        self.chk_derot.setToolTip(self.tr(
            "Turn every frame back to the reference frame's instant on a sphere, so a long "
            "capture of a fast-spinning planet (Jupiter, Saturn, Mars) stacks without smearing. "
            "The disk, the axis and the spin direction are measured from the clip. Planetary "
            "tracking only."))
        rl.addWidget(self.chk_derot)
        rf = QFormLayout()
        rf.setContentsMargins(0, 0, 0, 0)
        self.cmb_planet = QComboBox(card)
        for key, text in (("Jupiter (System III)", self.tr("Jupiter (System III)")),
                          ("Saturn", self.tr("Saturn")),
                          ("Mars", self.tr("Mars")),
                          ("Venus (retrograde)", self.tr("Venus (retrograde)")),
                          ("Mercury", self.tr("Mercury")),
                          ("Uranus (retrograde)", self.tr("Uranus (retrograde)")),
                          ("Neptune", self.tr("Neptune")),
                          ("Moon", self.tr("Moon")),
                          ("Custom…", self.tr("Custom rate"))):
            self.cmb_planet.addItem(text, key)
        self.cmb_planet.setToolTip(self.tr(
            "The planet, for its rotation rate (and, for Saturn, to size the globe inside the "
            "rings). Custom rate: enter the rate yourself."))
        self.spin_rate = QDoubleSpinBox(card)
        self.spin_rate.setRange(-10.0, 10.0)
        self.spin_rate.setDecimals(5)
        self.spin_rate.setSingleStep(0.001)
        self.spin_rate.setSuffix(" °/min")
        self.spin_rate.setToolTip(self.tr(
            "Rotation rate in degrees per minute; set by the planet, editable for Custom rate. "
            "The direction is measured from the clip, so the sign rarely matters."))
        self.spin_fps = QDoubleSpinBox(card)
        self.spin_fps.setRange(0.0, 10000.0)
        self.spin_fps.setDecimals(2)
        self.spin_fps.setSuffix(" fps")
        self.spin_fps.setSpecialValueText(self.tr("From the clip"))
        self.spin_fps.setToolTip(self.tr(
            "Only for a clip that carries no frame times (no SER timestamps, no video frame "
            "rate): the capture frame rate, so each frame's time is known."))
        rf.addRow(self.tr("Planet"), self.cmb_planet)
        rf.addRow(self.tr("Rate"), self.spin_rate)
        rf.addRow(self.tr("Frame rate"), self.spin_fps)
        for w in (self.cmb_planet, self.spin_rate, self.spin_fps):
            rf.labelForField(w).setToolTip(w.toolTip())
        rl.addLayout(rf)
        self.lbl_disk = QLabel("", card)
        self.lbl_disk.setWordWrap(True)
        soft_text(self.lbl_disk)
        rl.addWidget(self.lbl_disk)
        drow = QHBoxLayout()
        self.btn_set_disk = QPushButton(self.tr("Set Disk…"), card)
        self.btn_set_disk.setToolTip(self.tr(
            "Optional, after Analyze: mark the planet's disk and axis on the reference yourself, "
            "if the automatic fit is wrong (the log says what was used)."))
        self.btn_disk_auto = QPushButton(self.tr("Automatic"), card)
        self.btn_disk_auto.setToolTip(self.tr("Forget the disk set by hand and measure it from the clip again."))
        drow.addWidget(self.btn_set_disk)
        drow.addWidget(self.btn_disk_auto)
        drow.addStretch(1)
        rl.addLayout(drow)
        self.chk_disk_axis = QCheckBox(self.tr("Use the axis from Set Disk"), card)
        self.chk_disk_axis.setChecked(True)
        self.chk_disk_axis.setToolTip(self.tr(
            "Use the axis angle set by hand. Untick it to measure the axis from the clip "
            "instead, which is better for a round disk such as Mars, where the axis can't be "
            "seen in the outline."))
        rl.addWidget(self.chk_disk_axis)
        b.addWidget(self.sec_derot)

        self.btn_export = QPushButton(self.tr("Export Aligned SER…"), card)
        self.btn_export.setToolTip(self.tr(
            "Optional, after Analyze: save the frames, already aligned, as a new SER, for fast "
            "restacking with Tracking set to Off or for use in other software."))
        b.addWidget(self.btn_export)
        return card

    # ── sheets ──────────────────────────────────────────────────────────
    def _mode_bar_sheet(self) -> str:
        c = theme_colors()
        return ("QToolButton#ModeButton { padding: 4px 14px; border: 1px solid %s; background: %s; }"
                "QToolButton#ModeButton:hover:!checked { background: %s; }"
                "QToolButton#ModeButton:checked { background: %s; color: %s; border-color: %s; }"
                "QToolButton#ModeButton:disabled { color: %s; }"
                "QToolButton#ModeButton[unavailable=\"true\"] { color: %s; }"
                % (c.line.name(), c.raised.name(), c.hover.name(), c.accent.name(),
                   c.on_accent.name(), c.accent.name(), c.muted.name(), c.muted.name()))

    def _draw_button_sheet(self) -> str:
        # an armed Draw button turns accent, like the mode bar: the next drag on the view draws
        c = theme_colors()
        return ("QPushButton:checked { background: %s; color: %s; border: 1px solid %s; }"
                "QPushButton:checked:hover { background: %s; }"
                % (c.accent.name(), c.on_accent.name(), c.accent.name(), c.accent_hover.name()))

    def _stack_button_sheet(self) -> str:
        c = theme_colors()
        return ("QPushButton { background: %s; color: %s; border: 1px solid %s; border-radius: %dpx;"
                " padding: 5px 14px; font-weight: 600; }"
                "QPushButton:hover { background: %s; }"
                "QPushButton:disabled { background: %s; color: %s; border-color: %s; }"
                % (c.accent.name(), c.on_accent.name(), c.accent.name(), CONTROL_RADIUS,
                   c.accent_hover.name(), c.raised.name(), c.muted.name(), c.line.name()))

    # ═════════════════════════════════════════════════════════════════════
    # wiring, settings
    # ═════════════════════════════════════════════════════════════════════
    def _wire(self):
        self.btn_open.clicked.connect(self._open_clip)
        self.btn_batch.clicked.connect(self._open_batch)
        self.btn_reset.clicked.connect(self._reset_to_factory)
        self.btn_save_trimmed.clicked.connect(self._save_trimmed)
        self.spin_trim_start.valueChanged.connect(self._on_trim_changed)
        self.spin_trim_end.valueChanged.connect(self._on_trim_changed)
        self.btn_flat.clicked.connect(self._browse_flat)
        self.chk_flat.toggled.connect(self._on_settings_changed)
        self.cmb_flat_method.currentIndexChanged.connect(self._on_settings_changed)

        self.chk_debayer.toggled.connect(self._on_source_display_changed)
        self.cmb_bayer.currentIndexChanged.connect(self._on_source_display_changed)
        for w in (self.cmb_stretch,):
            w.currentIndexChanged.connect(self._on_display_changed)
        for w in (self.sld_bright, self.sld_gamma):
            w.valueChanged.connect(self._on_display_changed)

        for key, b in self._mode_btns.items():
            b.clicked.connect(lambda _=False, k=key: self._set_mode(k))
        self.canvas.viewChanged.connect(self._update_zoom_label)
        self.canvas.rectDrawn.connect(self._on_rect_drawn)
        self.canvas.clicked.connect(self._on_canvas_click)
        self.canvas.overlay = self._paint_overlay
        self.canvas.key_handler = self._on_key

        self.btn_play.clicked.connect(self._toggle_play)
        self.sld_frame.valueChanged.connect(self._on_frame_slider)
        self.btn_zoom_roi.clicked.connect(self._zoom_to_roi)

        self.btn_ap_auto.clicked.connect(self._autoplace_aps_now)
        self.btn_ap_clear.clicked.connect(self._clear_aps)
        self.btn_realign.clicked.connect(self._on_realign_clicked)
        self._mirror(self.spin_ap_size, self.spin_ap_size2)
        self._mirror(self.spin_ap_spacing, self.spin_ap_spacing2)
        self._mirror(self.spin_ap_min, self.spin_ap_min2)
        for sp in (self.spin_ap_size, self.spin_ap_spacing, self.spin_ap_min):
            sp.valueChanged.connect(self._on_ap_params_changed)
        self.cmb_ap_scale.currentIndexChanged.connect(self._on_ap_method_changed)
        self.chk_brute.toggled.connect(self._on_ap_method_changed)

        self.btn_blink_prev.clicked.connect(lambda: self._blink_step(-1))
        self.btn_blink_next.clicked.connect(lambda: self._blink_step(+1))
        self.sld_blink.valueChanged.connect(self._on_blink_slider)
        self.btn_reject.clicked.connect(lambda: self._toggle_reject(+1))
        self.btn_keep_all.clicked.connect(self._keep_all)

        self.btn_open_result.clicked.connect(self._open_result_as_image)
        self.btn_maps.clicked.connect(self._result_to_maps)

        self.cmb_track.currentIndexChanged.connect(self._on_track_changed)
        self.sld_thresh.valueChanged.connect(self._on_thresh_slider)
        self.spin_thresh.valueChanged.connect(self._on_thresh_spin)
        self.btn_draw_anchor.toggled.connect(lambda on: self._on_draw_toggled("anchor", on))
        self.btn_draw_roi.toggled.connect(lambda on: self._on_draw_toggled("roi", on))
        self.btn_fit_roi.clicked.connect(self._fit_roi_to_planet)
        self.btn_clear_roi.clicked.connect(self._clear_roi)
        self.btn_clear_anchor.clicked.connect(self._clear_anchor)
        for sp in (self.spin_x, self.spin_y, self.spin_w, self.spin_h):
            sp.valueChanged.connect(self._on_roi_changed)
        for w in (self.chk_field_rot, self.chk_disp, self.chk_center):
            w.toggled.connect(self._on_settings_changed)
        self.spin_rot_max.valueChanged.connect(self._on_settings_changed)
        self.cmb_ref.currentIndexChanged.connect(self._on_settings_changed)
        self.spin_refN.valueChanged.connect(self._on_settings_changed)

        self.spin_keep.valueChanged.connect(self._on_keep_changed)
        self.graph.keepChanged.connect(self._on_graph_keep)
        self.graph.frameRequested.connect(self._on_graph_frame)
        self.btn_goto_blink.clicked.connect(lambda: self._set_mode("blink"))
        self.btn_goto_aps.clicked.connect(lambda: self._set_mode("aps"))

        self.chk_auto_crop.toggled.connect(self._sync_all)
        self.cmb_drizzle.currentIndexChanged.connect(self._on_drizzle_scale_changed)
        self.spin_pixfrac.valueChanged.connect(self._sync_all)
        self.btn_drizzle_info.clicked.connect(self._show_drizzle_info)
        self.chk_derot.toggled.connect(self._on_derot_toggled)
        self.cmb_planet.currentIndexChanged.connect(self._on_planet_changed)
        self.spin_rate.valueChanged.connect(self._sync_all)
        self.btn_set_disk.clicked.connect(self._set_disk)
        self.btn_disk_auto.clicked.connect(self._disk_automatic)
        self.chk_disk_axis.toggled.connect(self._sync_all)
        self.btn_export.clicked.connect(self._export_aligned)

        self.btn_analyze.clicked.connect(self._on_analyze_clicked)
        self.btn_stack.clicked.connect(self._on_stack_clicked)

        for key, sec in (("trim", self.sec_trim), ("cal", self.sec_cal), ("disp", self.sec_disp),
                         ("corr", self.sec_corr), ("aps", self.sec_aps), ("drizzle", self.sec_drizzle),
                         ("derot", self.sec_derot), ("log", self.sec_log)):
            sec.toggled.connect(lambda on, k=key: self._settings().setValue(_PREFIX + "open/" + k, bool(on)))
        self.sec_log.toggled.connect(self._on_log_toggled)

    @staticmethod
    def _mirror(a, b):
        def _copy(src, dst):
            def f(v):
                if dst.value() != v:
                    blk = dst.blockSignals(True)
                    dst.setValue(v)
                    dst.blockSignals(blk)
                    # the mirror never announces: `a` is the one the window listens to
                    if dst is a:
                        a.valueChanged.emit(v)
            return f
        a.valueChanged.connect(_copy(a, b))
        b.valueChanged.connect(_copy(b, a))

    def _settings(self) -> QSettings:
        s = getattr(self._main, "settings", None)
        return s if isinstance(s, QSettings) else QSettings()

    def _bind_persist(self):
        self._persist = [
            ("track", self.cmb_track), ("thresh", self.spin_thresh), ("debayer", self.chk_debayer),
            ("bayer", self.cmb_bayer), ("field_rot", self.chk_field_rot),
            ("field_rot_max", self.spin_rot_max), ("dispersion", self.chk_disp),
            ("center_planet", self.chk_center), ("ref_mode", self.cmb_ref), ("ref_n", self.spin_refN),
            ("ap_size", self.spin_ap_size), ("ap_spacing", self.spin_ap_spacing),
            ("ap_min", self.spin_ap_min), ("ap_scale", self.cmb_ap_scale), ("ssd_brute", self.chk_brute),
            ("keep", self.spin_keep), ("auto_crop", self.chk_auto_crop), ("drizzle", self.cmb_drizzle),
            ("pixfrac", self.spin_pixfrac), ("sigma", self.spin_sigma), ("derot", self.chk_derot),
            ("derot_planet", self.cmb_planet), ("derot_rate", self.spin_rate), ("derot_fps", self.spin_fps),
            ("stretch", self.cmb_stretch), ("brightness", self.sld_bright), ("gamma", self.sld_gamma),
            ("flat_method", self.cmb_flat_method), ("auto_open", self.chk_auto_open),
        ]
        for key, w in self._persist:
            if isinstance(w, QComboBox):
                w.currentIndexChanged.connect(lambda _=0, k=key, ww=w: self._save_one(k, ww))
            elif isinstance(w, QCheckBox):
                w.toggled.connect(lambda _=False, k=key, ww=w: self._save_one(k, ww))
            else:
                w.valueChanged.connect(lambda _=0, k=key, ww=w: self._save_one(k, ww))

    def _save_one(self, key, w):
        if getattr(self, "_loading", False):
            return
        if isinstance(w, QComboBox):
            v = w.currentData()
        elif isinstance(w, QCheckBox):
            v = bool(w.isChecked())
        else:
            v = w.value()
        self._settings().setValue(_PREFIX + key, v)

    def _load_settings(self):
        s = self._settings()
        self._loading = True
        try:
            for key, w in self._persist:
                v = s.value(_PREFIX + key, None)
                if v is None:
                    continue
                try:
                    if isinstance(w, QComboBox):
                        i = w.findData(str(v))
                        if i >= 0:
                            w.setCurrentIndex(i)
                    elif isinstance(w, QCheckBox):
                        w.setChecked(str(v).strip().lower() in ("1", "true", "yes"))
                    elif isinstance(w, QDoubleSpinBox):
                        w.setValue(float(v))
                    else:
                        w.setValue(int(float(v)))
                except Exception:
                    pass
        finally:
            self._loading = False
        self._on_planet_changed()

    def _restore_layout(self):
        s = self._settings()
        g = s.value(_PREFIX + "geometry")
        restored = False
        if g is not None:
            try:
                restored = bool(self.restoreGeometry(g))
            except Exception:
                restored = False
        if not restored:
            scr = self.screen() or (self._main.screen() if self._main is not None else None)
            if scr is not None:
                av = scr.availableGeometry()
                self.resize(min(1500, av.width() - 40), min(940, av.height() - 60))
            else:
                self.resize(1500, 940)
        for key, spl in (("split_h", self.split_h), ("split_v", self.split_v)):
            st = s.value(_PREFIX + key)
            if st is not None:
                try:
                    spl.restoreState(st)
                except Exception:
                    pass
        for key, sec in (("trim", self.sec_trim), ("cal", self.sec_cal), ("disp", self.sec_disp),
                         ("corr", self.sec_corr), ("aps", self.sec_aps), ("drizzle", self.sec_drizzle),
                         ("derot", self.sec_derot), ("log", self.sec_log)):
            v = s.value(_PREFIX + "open/" + key, None)
            if v is not None:
                blk = sec.blockSignals(True)
                sec.set_expanded(str(v).strip().lower() in ("1", "true", "yes"))
                sec.blockSignals(blk)

    def _save_layout(self):
        s = self._settings()
        try:
            s.setValue(_PREFIX + "geometry", self.saveGeometry())
            s.setValue(_PREFIX + "split_h", self.split_h.saveState())
            s.setValue(_PREFIX + "split_v", self.split_v.saveState())
        except Exception:
            pass

    def _reset_to_factory(self):
        if self._is_busy():
            return
        restore_controls(self._factory)
        self._sync_all()

    def _last_open_dir(self) -> str:
        s = self._settings()
        return (s.value(_PREFIX + "last_open_dir", "", type=str)
                or s.value("serviewer/last_open_dir", "", type=str) or "")

    def _set_last_open_dir(self, path: str):
        try:
            d = os.path.dirname(os.path.abspath(path))
        except Exception:
            return
        if d:
            self._settings().setValue(_PREFIX + "last_open_dir", d)

    # ═════════════════════════════════════════════════════════════════════
    # small helpers
    # ═════════════════════════════════════════════════════════════════════
    def _log(self, line: str):
        line = str(line)
        try:
            self.log.appendPlainText(line)
            last = line.strip().splitlines()[-1] if line.strip() else ""
            self.sec_log.set_summary(last[:160])
        except Exception:
            pass

    def _guide(self, widget, text: str):
        """point_at(), opening the folded sections on the way."""
        p = widget.parentWidget() if widget is not None else None
        while p is not None:
            if isinstance(p, CollapsibleSection) and not p.is_expanded():
                p.set_expanded(True)
            p = p.parentWidget()
        point_at(widget, text)

    def _track(self) -> str:
        return str(self.cmb_track.currentData() or "planetary")

    def _bayer_for_cfg(self):
        if not self.chk_debayer.isChecked():
            return None
        bp = str(self.cmb_bayer.currentData() or "AUTO")
        return None if bp == "AUTO" else bp

    def _frame_size(self):
        if self.reader is None:
            return 0, 0
        m = self.reader.meta
        return int(m.width), int(m.height)

    def _roi_tuple(self):
        if not self._roi_on or self.reader is None:
            return None
        W, H = self._frame_size()
        return _even_roi(self.spin_x.value(), self.spin_y.value(),
                         self.spin_w.value(), self.spin_h.value(), W, H)

    def _anchor_roi_space(self):
        a = self._anchor_full
        if a is None:
            return None
        x, y, w, h = [int(round(v)) for v in a]
        roi = self._roi_tuple()
        if roi is None:
            return (x, y, w, h)
        rx, ry, rw, rh = roi
        x0, y0 = max(0, x - rx), max(0, y - ry)
        x1, y1 = min(rw, x - rx + w), min(rh, y - ry + h)
        if x1 - x0 < 4 or y1 - y0 < 4:
            return None
        return (int(x0), int(y0), int(x1 - x0), int(y1 - y0))

    def _is_busy(self) -> bool:
        return self._busy is not None or self._trim_thread is not None

    def _keep_k(self) -> int:
        if self._analysis is None:
            return 0
        n = int(self._analysis.frames_total)
        return max(1, min(n, int(round(n * float(self.spin_keep.value()) / 100.0))))

    def _keepers(self) -> np.ndarray:
        if self._analysis is None:
            return np.zeros((0,), np.int64)
        return np.asarray(self._analysis.order, dtype=np.int64)[:self._keep_k()]

    def _keep_mask(self):
        if not self._rejected or self._analysis is None:
            return None
        n = int(self._analysis.frames_total)
        km = np.ones((n,), dtype=bool)
        for f in self._rejected:
            if 0 <= f < n:
                km[f] = False
        return km

    def _kept_count(self) -> int:
        k = self._keepers()
        if not self._rejected:
            return int(k.size)
        return int(sum(1 for f in k.tolist() if f not in self._rejected))

    def _drizzle_scale(self) -> float:
        try:
            return float(self.cmb_drizzle.currentData() or 1.0)
        except Exception:
            return 1.0

    def _planet_key(self) -> str:
        return str(self.cmb_planet.currentData() or "")

    def _valid_disk(self):
        d = self._derot_disk
        if d is None or self._analysis is None:
            return None
        if tuple(d.get("roi") or ()) != tuple(self._analysis.roi_used or ()):
            return None
        return d

    # ═════════════════════════════════════════════════════════════════════
    # state
    # ═════════════════════════════════════════════════════════════════════
    def _analysis_signature(self):
        track = self._track()
        planetary = track == "planetary"
        flat_on = bool(self.chk_flat.isChecked())
        ref_mode = self.cmb_ref.currentData()
        rot = bool(self.chk_field_rot.isChecked())
        return (
            repr(self._source_spec), self._roi_tuple(), track,
            self._anchor_roi_space() if track == "surface" else None,
            bool(self.chk_debayer.isChecked()), self._bayer_for_cfg(),
            round(float(self.spin_thresh.value()), 3) if planetary else None,
            ref_mode, int(self.spin_refN.value()) if ref_mode == "best_stack" else 1,
            rot, round(float(self.spin_rot_max.value()), 2) if rot else None,
            bool(planetary and self.chk_debayer.isChecked() and self.chk_disp.isChecked()),
            bool(planetary and self.chk_center.isChecked()),
            flat_on, self._flat_path if flat_on else None,
            self.cmb_flat_method.currentData() if flat_on else None,
        )

    def _analysis_is_stale(self) -> bool:
        return self._analysis is not None and self._analysis_signature() != self._analysis_sig

    def _clear_analysis(self):
        self._analysis = None
        self._analysis_sig = None
        self._analysis_ctx = None
        self._q_sorted = None
        self._rank_of = None
        self._aps_dirty = False
        self._blink_cache = None
        self.graph.set_data(None)
        self.graph.set_marks(None, None)

    def _sync_all(self, *_):
        has = self.reader is not None
        busy = self._is_busy()
        track = self._track()
        planetary = track == "planetary"
        an = self._analysis is not None
        stale = self._analysis_is_stale()

        self.w_planetary.setVisible(planetary)
        self.w_surface.setVisible(track == "surface")
        self.btn_fit_roi.setVisible(planetary)
        roi_on = bool(self._roi_on)
        self.w_roi_nums.setVisible(roi_on and has)
        self.btn_clear_roi.setEnabled(roi_on and has)
        self.btn_clear_anchor.setEnabled(self._anchor_full is not None)
        self.btn_draw_roi.setEnabled(has)
        self.btn_fit_roi.setEnabled(has)
        self.btn_draw_anchor.setEnabled(has)
        self._update_roi_label()
        self.chk_center.setEnabled(planetary)
        self.chk_disp.setEnabled(planetary and self.chk_debayer.isChecked())
        self.spin_rot_max.setEnabled(self.chk_field_rot.isChecked())
        # surface tracking always aligns to frame 0 (the tooltip says so): the choice is moot there
        self.cmb_ref.setEnabled(track != "surface")
        self.spin_refN.setEnabled(track != "surface" and self.cmb_ref.currentData() == "best_stack")
        self.cmb_bayer.setEnabled(self.chk_debayer.isChecked())

        derot = bool(self.chk_derot.isChecked())
        custom = self._planet_key() == "Custom…"
        for w in (self.cmb_planet, self.spin_fps):
            w.setEnabled(derot)
        self.spin_rate.setEnabled(derot)
        self.spin_rate.setReadOnly(not custom)
        self.btn_set_disk.setEnabled(derot and has)
        self.btn_disk_auto.setEnabled(derot and self._derot_disk is not None)
        self.chk_disk_axis.setEnabled(derot and self._derot_disk is not None)
        dz = self._drizzle_scale() > 1.0
        self.spin_pixfrac.setEnabled(dz)
        self.spin_sigma.setEnabled(dz)

        # steps
        if track == "surface" and self._anchor_roi_space() is None:
            self.card_align.set_status(self.tr("Anchor needed"), "warn")
        else:
            self.card_align.set_status("")
        if not an:
            self.card_analyze.set_status(self.tr("Not run yet") if has else "")
        elif stale:
            self.card_analyze.set_status(self.tr("Settings changed: run again"), "warn")
        elif self._aps_dirty:
            self.card_analyze.set_status(self.tr("Points changed: re-align"), "warn")
        else:
            self.card_analyze.set_status(self.tr("✓ {0} frames").format(int(self._analysis.frames_total)), "ok")
        if an:
            n = int(self._analysis.frames_total)
            kept = self._kept_count()
            if self._rejected:
                self.lbl_kept.setText(self.tr("{0} of {1} frames, {2} rejected by hand").format(
                    kept, n, len(self._rejected)))
            else:
                self.lbl_kept.setText(self.tr("{0} of {1} frames").format(kept, n))
            self.card_select.set_status(self.tr("{0} frames").format(kept))
        else:
            self.lbl_kept.setText("")
            self.card_select.set_status("")
        self.card_stack.set_status(self.tr("✓ Stacked") if self._result is not None else "",
                                   "ok" if self._result is not None else "")

        # modes and buttons. A mode, or a button that needs Analyze, stays
        # clickable once a clip is open and says what to do first (_set_mode,
        # _export_aligned, _set_disk) instead of sitting disabled with no reason.
        self._mode_btns["frames"].setEnabled(has)
        for k in ("aps", "blink", "result"):
            b = self._mode_btns[k]
            b.setEnabled(has)
            ready = self._mode_ready(k)
            if bool(b.property("unavailable")) == ready:
                b.setProperty("unavailable", not ready)
                b.style().unpolish(b)
                b.style().polish(b)
            b.setToolTip(self._mode_tips[k] if ready
                         else self._mode_tips[k] + "\n\n" + self._mode_needs(k))
        self.btn_open.setEnabled(not busy)
        self.left_body.setEnabled(not busy)
        self.steps_body.setEnabled(not busy)
        self.btn_batch.setEnabled(not busy)
        self.btn_reset.setEnabled(not busy)
        self.btn_analyze.setEnabled(has and not busy)
        self.btn_stack.setEnabled(has and not busy)
        self.btn_export.setEnabled(has and not busy)
        self.btn_goto_blink.setEnabled(has)
        self.btn_goto_aps.setEnabled(has)
        self.btn_save_trimmed.setEnabled(has)
        self.btn_play.setEnabled(has and self._trim_thread is None)
        self.sld_frame.setEnabled(has and self._trim_thread is None)
        self.btn_zoom_roi.setVisible(roi_on and has)
        for w in (self.btn_ap_auto, self.btn_ap_clear, self.btn_realign,
                  self.spin_ap_size2, self.spin_ap_spacing2, self.spin_ap_min2):
            w.setEnabled(an and not busy)
        self.btn_realign.setEnabled(an and not busy and self._aps_dirty)
        for w in (self.btn_reject, self.btn_keep_all):
            w.setEnabled(an and not busy)
        self.btn_open_result.setEnabled(self._result is not None)
        self.btn_maps.setVisible(self._main is not None and self._result_is_planet())

        self._update_anchor_label()
        self._update_disk_label()
        self._update_flat_label()
        self._update_summaries()
        if self._mode != "frames" and not self._mode_ready(self._mode):
            self._set_mode("frames")

    def _update_summaries(self):
        n = int(self.reader.meta.frames) if self.reader is not None else 0
        a, b = int(self.spin_trim_start.value()), int(self.spin_trim_end.value())
        if n and (a > 0 or b < n - 1):
            self.sec_trim.set_summary(self.tr("Frames {0}–{1}").format(a, b))
        else:
            self.sec_trim.set_summary(self.tr("All frames") if n else "")
        if self.chk_flat.isChecked() and self._flat_path:
            self.sec_cal.set_summary(os.path.basename(self._flat_path), active=True)
        else:
            self.sec_cal.set_summary(self.tr("Off"))
        st = self.cmb_stretch.currentText()
        if self.sld_bright.value() != 0 or self.sld_gamma.value() != 100:
            st = self.tr("{0}, adjusted").format(st)
        self.sec_disp.set_summary(st)

        planetary = self._track() == "planetary"
        parts = []
        if self.chk_field_rot.isChecked():
            parts.append(self.tr("field rotation"))
        if planetary and self.chk_debayer.isChecked() and self.chk_disp.isChecked():
            parts.append(self.tr("dispersion"))
        if planetary and self.chk_center.isChecked():
            parts.append(self.tr("centered"))
        self.sec_corr.set_summary(", ".join(parts) if parts else self.tr("Off"), active=bool(parts))
        self.sec_aps.set_summary(self.tr("{0} px, every {1} px").format(
            int(self.spin_ap_size.value()), int(self.spin_ap_spacing.value())))
        dz = self._drizzle_scale()
        if dz > 1.0:
            self.sec_drizzle.set_summary(self.tr("{0}× · drop {1:.2f}").format(
                ("%g" % dz), float(self.spin_pixfrac.value())), active=True)
        else:
            self.sec_drizzle.set_summary(self.tr("Off"))
        if self.chk_derot.isChecked():
            if not planetary:
                self.sec_derot.set_summary(self.tr("Planetary tracking only"))
            else:
                self.sec_derot.set_summary(self.tr("{0} · {1:.3f}°/min").format(
                    self.cmb_planet.currentText(), abs(float(self.spin_rate.value()))), active=True)
        else:
            self.sec_derot.set_summary(self.tr("Off"))

    def _update_roi_label(self):
        roi = self._roi_tuple()
        if self.reader is None:
            self.lbl_roi.setText("")
        elif roi is None:
            self.lbl_roi.setText(self.tr("ROI: whole frame"))
        else:
            x, y, w, h = roi
            self.lbl_roi.setText(self.tr("ROI: {0}×{1} at ({2}, {3})").format(w, h, x, y))

    def _update_anchor_label(self):
        if self._track() != "surface":
            return
        a = self._anchor_full
        if a is None:
            self.lbl_anchor.setText(self.tr("Anchor: not set"))
            self.lbl_anchor.setStyleSheet("color: #d08030;")
        elif self._anchor_roi_space() is None:
            self.lbl_anchor.setText(self.tr("Anchor: outside the ROI"))
            self.lbl_anchor.setStyleSheet("color: #d08030;")
        else:
            x, y, w, h = [int(round(v)) for v in a]
            self.lbl_anchor.setText(self.tr("Anchor: {0}×{1} at ({2}, {3})").format(w, h, x, y))
            self.lbl_anchor.setStyleSheet("")

    def _update_disk_label(self):
        d = self._derot_disk
        if d is None:
            self.lbl_disk.setText(self.tr("Disk and axis: measured from the clip."))
        elif self._valid_disk() is None and self._analysis is not None:
            self.lbl_disk.setText(self.tr("The disk was set for another ROI; it is measured from the clip."))
        else:
            if self.chk_disk_axis.isChecked():
                self.lbl_disk.setText(self.tr("Disk set by hand: radius {0:.0f} px, axis {1:.0f}°.").format(
                    float(d["r"]), float(d["axis_pa_deg"])))
            else:
                self.lbl_disk.setText(self.tr("Disk set by hand: radius {0:.0f} px; axis measured from the clip.").format(
                    float(d["r"])))

    def _update_flat_label(self):
        if not self.chk_flat.isChecked():
            self.lbl_flat.setText("")
        elif not self._flat_path:
            self.lbl_flat.setText(self.tr("No flat chosen yet: click Browse…"))
        else:
            try:
                mb = os.path.getsize(self._flat_path) / (1024.0 * 1024.0)
            except OSError:
                mb = 0.0
            self.lbl_flat.setText(self.tr("{0} ({1:.1f} MB)").format(os.path.basename(self._flat_path), mb))

    def _update_zoom_label(self):
        if hasattr(self, 'zoom_bar'):
            self.zoom_bar.refresh()

    # ═════════════════════════════════════════════════════════════════════
    # opening a clip
    # ═════════════════════════════════════════════════════════════════════
    def _open_clip(self):
        if self._is_busy():
            return
        dlg = QFileDialog(self, self.tr("Open Planetary Clip"))
        start_dir = self._last_open_dir()
        if start_dir:
            dlg.setDirectory(start_dir)
        dlg.setFileMode(QFileDialog.FileMode.ExistingFiles)
        dlg.setNameFilters([
            self.tr("Planetary clips") + " (*.ser *.avi *.mp4 *.mov *.mkv "
            "*.png *.tif *.tiff *.jpg *.jpeg *.bmp *.webp "
            "*.fit *.fits *.fts *.fz *.gz *.xisf "
            "*.cr2 *.cr3 *.nef *.arw *.dng *.raf *.orf *.rw2 *.pef)",
            "SER (*.ser)",
            "AVI/Video (*.avi *.mp4 *.mov *.mkv)",
            self.tr("Images") + " (*.png *.tif *.tiff *.jpg *.jpeg *.bmp *.webp)",
            "FITS/XISF (*.fit *.fits *.fts *.fz *.gz *.xisf)",
            self.tr("RAW camera") + " (*.cr2 *.cr3 *.nef *.arw *.dng *.raf *.orf *.rw2 *.pef)",
            self.tr("All files") + " (*)",
        ])
        if not dlg.exec():
            return
        files = dlg.selectedFiles()
        # what the dialog handed back, so a short count in a user's log can be
        # told apart from a load failure
        print(f"[Planetary Stacker] open: the file dialog returned {len(files)} file(s)")
        try:
            from setiastro.saspro.widgets.file_dialogs import (
                native_file_dialogs_in_use, offer_whole_folder)
            if native_file_dialogs_in_use():
                files = offer_whole_folder(self, files, title=self.tr("Open Planetary Clip"))
        except Exception:
            pass
        self._open_files(files)

    def _open_files(self, files):
        files = [os.fspath(f) for f in (files or []) if f]
        try:
            from setiastro.saspro.file_utils import is_appledouble
            files = [f for f in files if not is_appledouble(f)]   # macOS "._" sidecars
        except Exception:
            pass
        if not files:
            return
        files = sorted(files, key=lambda p: os.path.basename(p).lower())
        spec = files[0] if len(files) == 1 else files

        pd = QProgressDialog(self.tr("Loading frames…"), None, 0, max(1, len(files)), self)
        pd.setWindowTitle(self.tr("Opening"))
        pd.setWindowModality(Qt.WindowModality.WindowModal)
        pd.setCancelButton(None)
        pd.setAutoClose(False)
        pd.setAutoReset(False)
        pd.setMinimumDuration(0)
        pd.setValue(0)

        thread = QThread()
        worker = _SequenceOpenWorker(spec, cache_items=max(10, len(files)))
        worker.moveToThread(thread)
        loop = QEventLoop(self)
        result = {"src": None, "err": None}

        def _progress(done, total):
            total = max(1, int(total))
            if pd.maximum() != total:
                pd.setMaximum(total)
            pd.setValue(int(done))
            pd.setLabelText(self.tr("Loading frames… {0}/{1}").format(int(done), total))

        def _finished(src):
            result["src"] = src
            loop.quit()

        def _failed(msg):
            result["err"] = msg
            loop.quit()

        worker.progress.connect(_progress)
        worker.finished.connect(_finished)
        worker.failed.connect(_failed)
        thread.started.connect(worker.run)
        thread.start()
        pd.show()
        loop.exec()
        thread.quit()
        thread.wait(5000)
        pd.close()

        if result["err"] is not None or result["src"] is None:
            self._log(f"Open failed: {result['err']}")
            QMessageBox.critical(self, self.tr("Planetary Stacker"), self.tr(
                "Could not open the clip:\n{0}").format(result["err"] or self.tr("unknown error")))
            return
        self._adopt(result["src"], spec, files[0])

    def _adopt(self, src, spec, first_path: str):
        self._stop_play()
        old = self.reader
        self.reader = src
        self._source_spec = spec
        if old is not None and old is not src:
            try:
                old.close()
            except Exception:
                pass
        self._set_last_open_dir(first_path)
        self._clear_analysis()
        self._rejected.clear()
        self._result = None
        self._derot_disk = None
        self._anchor_full = None
        self._frame_cache = None
        self._com = None
        self._cur = 0

        m = src.meta
        n = max(0, int(m.frames))
        blk = self.sld_frame.blockSignals(True)
        self.sld_frame.setRange(0, max(0, n - 1))
        self.sld_frame.setValue(0)
        self.sld_frame.blockSignals(blk)
        for sp, val in ((self.spin_trim_start, 0), (self.spin_trim_end, max(0, n - 1))):
            blk = sp.blockSignals(True)
            sp.setRange(0, max(0, n - 1))
            sp.setValue(val)
            sp.blockSignals(blk)
        W, H = int(m.width), int(m.height)
        x, y, w, h = _even_roi(W // 2 - 256, H // 2 - 256, min(512, W), min(512, H), W, H)
        for sp, val in ((self.spin_x, x), (self.spin_y, y), (self.spin_w, w), (self.spin_h, h)):
            blk = sp.blockSignals(True)
            sp.setValue(val)
            sp.blockSignals(blk)
        self._roi_on = False

        base = os.path.basename(getattr(m, "path", None) or first_path or "")
        kind = getattr(m, "source_kind", "")
        timing = ""
        how = ""
        try:
            from setiastro.saspro.planetary_metadata import frame_times
            times, how, _abs = frame_times(src, spec)
            timing = self.tr("frame times known") if times is not None else self.tr("no frame times")
        except Exception:
            timing = ""
        kind_txt = {"sequence": self.tr("image sequence"), "avi": self.tr("video"),
                    "ser": "SER"}.get(kind, kind or "")
        line2 = self.tr("{0}×{1} · {2} frames · {3}-bit · {4}").format(
            W, H, n, getattr(m, "pixel_depth", "?"), getattr(m, "color_name", ""))
        soft = theme_colors().soft.name()
        extra = " · ".join(t for t in (kind_txt, timing) if t)
        self.lbl_info.setText("<b>%s</b><br><span style='color:%s'>%s<br>%s</span>" % (
            base.replace("&", "&amp;").replace("<", "&lt;"), soft, line2, extra))
        self.setWindowTitle(self.tr("Planetary Stacker") + " — " + base)
        self._log(f"Opened {base}: {W}x{H}, {n} frames, {getattr(m, 'pixel_depth', '?')}-bit "
                  f"{getattr(m, 'color_name', '')}" + (f"; frame times from {how}" if how else
                                                         "; no frame times"))

        # a raw Bayer video (AUTO cannot read a pattern from a video header)
        if kind == "avi" and self.cmb_bayer.currentData() == "AUTO" and self._detect_bayer_fft(src):
            self.cmb_bayer.setCurrentIndex(self.cmb_bayer.findData("RGGB"))
            self.lbl_info.setText(self.lbl_info.text() + "<br><span style='color:#e08a2a'>%s</span>" % self.tr(
                "The frames look like a raw Bayer mosaic: the pattern is set to RGGB. If the colors "
                "look wrong, pick your sensor's pattern under Bayer pattern."))
            self._log("Bayer mosaic detected in the video: pattern set to RGGB.")

        self._set_mode("frames")
        self._render()
        self.canvas.fit()
        self._sync_all()

    @staticmethod
    def _detect_bayer_fft(src) -> bool:
        """True if the first frame looks like a raw Bayer mosaic (a strong
        checkerboard peak at the Nyquist corners of its spectrum)."""
        try:
            frame = src.get_frame(0, roi=None, debayer=False, to_float01=True,
                                  force_rgb=False, bayer_pattern=None)
            m = frame[..., 0] if frame.ndim == 3 else frame
            m = m.astype(np.float32, copy=False)
            H, W = m.shape[:2]
            cs = min(256, H, W)
            y0, x0 = (H - cs) // 2, (W - cs) // 2
            crop = m[y0:y0 + cs, x0:x0 + cs].copy()
            crop -= crop.mean()
            F = np.fft.fftshift(np.abs(np.fft.fft2(crop)))
            ch, cw = F.shape
            cy, cx = ch // 2, cw // 2
            corner = np.zeros_like(F, dtype=bool)
            for yy, xx in ((0, 0), (0, cw - 1), (ch - 1, 0), (ch - 1, cw - 1)):
                corner[max(0, yy - 3):min(ch, yy + 4), max(0, xx - 3):min(cw, xx + 4)] = True
            dc = np.zeros_like(F, dtype=bool)
            dc[cy - 8:cy + 9, cx - 8:cx + 9] = True
            rest = ~corner & ~dc
            ratio = float(F[corner].mean()) / max(float(F[rest].mean()), 1e-9)
            return ratio > 2.5
        except Exception:
            return False

    def dragEnterEvent(self, ev):
        md = ev.mimeData()
        if not self._is_busy() and md is not None and md.hasUrls():
            paths = [u.toLocalFile() for u in md.urls() if u.isLocalFile()]
            if paths and all(os.path.splitext(p)[1].lower() in _CLIP_EXTS for p in paths):
                ev.acceptProposedAction()
                return
        ev.ignore()

    def dropEvent(self, ev):
        md = ev.mimeData()
        paths = [u.toLocalFile() for u in md.urls() if u.isLocalFile()] if md is not None else []
        if paths:
            ev.acceptProposedAction()
            QTimer.singleShot(0, lambda p=paths: self._open_files(p))

    # ═════════════════════════════════════════════════════════════════════
    # the view
    # ═════════════════════════════════════════════════════════════════════
    def _mode_ready(self, mode: str) -> bool:
        if self.reader is None:
            return False
        if mode in ("aps", "blink"):
            return self._analysis is not None
        if mode == "result":
            return self._result is not None
        return True

    def _mode_needs(self, mode: str) -> str:
        """What to do before ``mode`` has something to show."""
        if self._is_busy():
            return self.tr("A run is going: this opens once it has finished.")
        if mode == "aps":
            return self.tr("Run Analyze first: it places the alignment points on its reference image.")
        if mode == "blink":
            return self.tr("Run Analyze first: Blink shows the frames it ranked, best first.")
        return self.tr("Run Stack first: Result shows the stack.")

    def _set_mode(self, mode: str):
        if mode != "frames" and not self._mode_ready(mode):
            # a click on a mode with nothing to show yet: stay, and say why
            cur = self._mode_btns.get(self._mode)
            if cur is not None:
                cur.setChecked(True)
            if self.reader is None:
                point_at(self.btn_open, self.tr("Open a clip first: a SER or video file, or a set of images."))
            elif self._is_busy():
                point_at(self._mode_btns[mode], self._mode_needs(mode))
            else:
                point_at(self.btn_stack if mode == "result" else self.btn_analyze, self._mode_needs(mode))
            return
        if mode != "frames":
            self._stop_play()
            self._uncheck_draw_tools()
        self._mode = mode
        b = self._mode_btns.get(mode)
        if b is not None and not b.isChecked():
            b.setChecked(True)
        self.strip.setCurrentIndex(("frames", "aps", "blink", "result").index(mode))
        cv = self.canvas
        cv.gestures = (mode == "frames")
        cv.click_mode = (mode == "aps")
        cv.drag_tool = self._active_draw_tool() if mode == "frames" else None
        if mode == "blink":
            self._sync_blink_range()
        self._render()
        if mode in ("blink", "aps"):
            cv.setFocus(Qt.FocusReason.OtherFocusReason)

    def _render(self):
        m = self._mode
        try:
            if m == "frames":
                self._render_frame()
            elif m == "aps":
                self._render_ref()
            elif m == "blink":
                self._render_blink()
            elif m == "result":
                self._render_result()
        except Exception as e:
            self._log(f"View: {e}")
            traceback.print_exc()

    def _display_qimage(self, arr: np.ndarray) -> QImage:
        a = np.asarray(arr, dtype=np.float32)
        if a.ndim == 3 and a.shape[2] == 1:
            a = a[..., 0]
        elif a.ndim == 3 and a.shape[2] > 3:
            a = a[..., :3]
        mode = self.cmb_stretch.currentData()
        if mode == "levels":
            sample = a[::4, ::4]
            lum = sample if sample.ndim == 2 else sample.mean(axis=2)
            lo, hi = (float(v) for v in np.percentile(lum, (1.0, 99.5)))
            if hi <= lo + 1e-6:
                hi = lo + 1e-3
            a = (a - lo) / (hi - lo)
        elif mode == "auto":
            try:
                a1 = np.clip(a, 0.0, 1.0)
                if a1.ndim == 2 and stretch_mono_image is not None:
                    a = stretch_mono_image(a1, target_median=0.25)
                elif a1.ndim == 3 and stretch_color_image is not None:
                    a = stretch_color_image(a1, target_median=0.25, linked=True)
            except Exception:
                pass
        a = np.clip(a, 0.0, 1.0)
        b = float(self.sld_bright.value()) / 100.0 * 0.25
        g = float(self.sld_gamma.value()) / 100.0
        if abs(b) > 1e-6:
            a = np.clip(a + b, 0.0, 1.0)
        if abs(g - 1.0) > 1e-6 and g > 0:
            a = np.power(a, g)
        return _to_qimage(a)

    def _read_frame(self, i: int, roi=None):
        return self.reader.get_frame(int(i), roi=roi, debayer=bool(self.chk_debayer.isChecked()),
                                     to_float01=True, force_rgb=False,
                                     bayer_pattern=self._bayer_for_cfg())

    def _render_frame(self):
        cv = self.canvas
        if self.reader is None:
            cv.placeholder = self.tr(
                "Open a clip to start: a SER or video file, or a set of images. You can also "
                "drop files here.")
            cv.set_image(None, "frames")
            return
        n = int(self.reader.meta.frames)
        self._cur = max(0, min(n - 1, int(self._cur)))
        key = (self._cur, bool(self.chk_debayer.isChecked()), self._bayer_for_cfg())
        if self._frame_cache is None or self._frame_cache[0] != key:
            try:
                img = self._read_frame(self._cur)
            except Exception as e:
                self._log(f"Frame {self._cur} could not be read: {e}")
                return
            self._frame_cache = (key, img)
        img = self._frame_cache[1]
        self._recompute_com()
        cv.set_image(self._display_qimage(img), "frames")
        self.lbl_frame.setText(f"{self._cur + 1} / {n}")
        self._update_rank_label()

    def _recompute_com(self):
        self._com = None
        if self._frame_cache is None or self._track() != "planetary":
            return
        img = self._frame_cache[1]
        roi = self._roi_tuple()
        ox = oy = 0
        if roi is not None:
            x, y, w, h = roi
            img = img[y:y + h, x:x + w]
            ox, oy = x, y
        try:
            from setiastro.saspro.ser_tracking import compute_planet_center
            c = compute_planet_center(img, smooth_sigma=1.5, simple_thresh=float(self.spin_thresh.value()))
        except Exception:
            c = None
        if c is not None:
            self._com = (float(c[0]) + ox, float(c[1]) + oy)

    def _update_rank_label(self):
        an = self._analysis
        if an is None or self._rank_of is None or self.reader is None:
            self.lbl_rank.setText("")
            self.graph.set_marks(None, self._rejected_ranks())
            return
        if not (0 <= self._cur < self._rank_of.size):
            return
        r = int(self._rank_of[self._cur])
        n = int(an.frames_total)
        if self._cur in self._rejected:
            state = self.tr("rejected by hand")
        elif r < self._keep_k():
            state = self.tr("kept")
        else:
            state = self.tr("not kept")
        self.lbl_rank.setText(self.tr("quality rank {0} of {1} · {2}").format(r + 1, n, state))
        self.graph.set_marks(r, self._rejected_ranks())

    def _rejected_ranks(self):
        if self._rank_of is None or not self._rejected:
            return None
        return [int(self._rank_of[f]) for f in self._rejected if 0 <= f < self._rank_of.size]

    def _render_ref(self):
        an = self._analysis
        if an is None:
            return
        self.canvas.set_image(self._display_qimage(an.ref_image), "ref")
        self._update_ap_count()

    def _update_ap_count(self):
        an = self._analysis
        c = 0 if an is None or an.ap_centers is None else int(np.asarray(an.ap_centers).reshape(-1, 2).shape[0])
        self.lbl_ap_count.setText(self.tr("{0} points").format(c))

    def _render_result(self):
        if self._result is None:
            return
        out, diag = self._result
        self.canvas.set_image(self._display_qimage(out), "result")
        parts = [self.tr("Kept {0} of {1} frames").format(diag.get("frames_kept", "?"), diag.get("frames_total", "?"))]
        dz = float(diag.get("drizzle_scale", 1.0) or 1.0)
        if dz > 1.0:
            parts.append(self.tr("drizzle {0}×").format("%g" % dz))
        if diag.get("derotated"):
            parts.append(self.tr("derotated"))
        if diag.get("auto_crop"):
            parts.append(self.tr("auto-cropped"))
        h, w = np.asarray(out).shape[:2]
        parts.append(f"{w}×{h}")
        self.lbl_result.setText(" · ".join(parts))

    # ── overlays ────────────────────────────────────────────────────────
    def _paint_overlay(self, p: QPainter, cv: _Canvas):
        if self._mode == "frames":
            self._paint_frames_overlay(p, cv)
        elif self._mode == "aps":
            self._paint_aps_overlay(p, cv)
        elif self._mode == "blink":
            self._paint_blink_overlay(p, cv)

    def _paint_frames_overlay(self, p: QPainter, cv: _Canvas):
        if self.reader is None:
            return
        iw, ih = cv.image_size()
        roi = self._roi_tuple()
        if roi is not None:
            x, y, w, h = roi
            r = QRectF(cv.to_screen(x, y), cv.to_screen(x + w, y + h))
            full = QRectF(cv.to_screen(0, 0), cv.to_screen(iw, ih))
            shade = QColor(0, 0, 0, 120)
            for rect in (QRectF(full.left(), full.top(), full.width(), max(0.0, r.top() - full.top())),
                         QRectF(full.left(), r.bottom(), full.width(), max(0.0, full.bottom() - r.bottom())),
                         QRectF(full.left(), r.top(), max(0.0, r.left() - full.left()), r.height()),
                         QRectF(r.right(), r.top(), max(0.0, full.right() - r.right()), r.height())):
                p.fillRect(rect, shade)
            p.setPen(QPen(QColor(0, 230, 0), 2))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRect(r)
        if self._track() == "surface" and self._anchor_full is not None:
            x, y, w, h = self._anchor_full
            p.setPen(QPen(QColor(0, 170, 255), 2))
            p.setBrush(QColor(0, 170, 255, 35))
            p.drawRect(QRectF(cv.to_screen(x, y), cv.to_screen(x + w, y + h)))
        if self._track() == "planetary" and self._com is not None:
            c = cv.to_screen(*self._com)
            p.setPen(QPen(QColor(255, 220, 0), 2))
            p.drawLine(QPointF(c.x() - 10, c.y()), QPointF(c.x() + 10, c.y()))
            p.drawLine(QPointF(c.x(), c.y() - 10), QPointF(c.x(), c.y() + 10))

    def _paint_aps_overlay(self, p: QPainter, cv: _Canvas):
        an = self._analysis
        if an is None:
            return
        pts = np.asarray(an.ap_centers if an.ap_centers is not None else np.zeros((0, 2))).reshape(-1, 2)
        z = cv.zoom()
        s = float(self.spin_ap_size.value()) * z
        rects = []
        for x, y in pts.tolist():
            c = cv.to_screen(x, y)
            rects.append(QRectF(c.x() - s * 0.5, c.y() - s * 0.5, s, s))
        p.setPen(QPen(QColor(0, 255, 0), 1))
        p.setBrush(Qt.BrushStyle.NoBrush)
        if rects:
            p.drawRects(rects)
        d = self._valid_disk()
        if d is not None and self.chk_derot.isChecked():
            c = cv.to_screen(float(d["cx"]), float(d["cy"]))
            r = float(d["r"]) * z
            pen = QPen(QColor(0, 200, 255), 1)
            pen.setStyle(Qt.PenStyle.DashLine)
            p.setPen(pen)
            p.drawEllipse(c, r, r)
            if self.chk_disk_axis.isChecked():
                pa = np.deg2rad(float(d["axis_pa_deg"]))
                ax, ay = np.sin(pa) * r, -np.cos(pa) * r     # the axis: across the equator ellipse
                p.drawLine(QPointF(c.x() - ax, c.y() - ay), QPointF(c.x() + ax, c.y() + ay))

    def _paint_blink_overlay(self, p: QPainter, cv: _Canvas):
        k = self._keepers()
        if k.size == 0:
            return
        fi = int(k[max(0, min(k.size - 1, self._blink_i))])
        if fi in self._rejected:
            iw, ih = cv.image_size()
            r = QRectF(cv.to_screen(0, 0), cv.to_screen(iw, ih))
            p.setPen(QPen(QColor(255, 70, 70), 4))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRect(r.adjusted(2, 2, -2, -2))
            f = p.font()
            f.setBold(True)
            f.setPointSize(max(9, f.pointSize() + 2))
            p.setFont(f)
            p.drawText(QPointF(r.left() + 12, r.top() + 26), self.tr("Rejected"))

    # ── frames mode ─────────────────────────────────────────────────────
    def _on_frame_slider(self, v: int):
        self._cur = int(v)
        if self._mode == "frames":
            self._render_frame()

    def _goto_frame(self, i: int):
        self._cur = int(i)
        blk = self.sld_frame.blockSignals(True)
        self.sld_frame.setValue(self._cur)
        self.sld_frame.blockSignals(blk)
        if self._mode != "frames":
            self._set_mode("frames")
        else:
            self._render_frame()

    def _toggle_play(self):
        if self.reader is None:
            return
        if self._timer.isActive():
            self._stop_play()
        else:
            if self._mode != "frames":
                self._set_mode("frames")
            self._timer.start()
            self.btn_play.setText("⏸")

    def _stop_play(self):
        if self._timer.isActive():
            self._timer.stop()
        self.btn_play.setText("▶")

    def _tick_playback(self):
        if self.reader is None or self._mode != "frames":
            self._stop_play()
            return
        n = int(self.reader.meta.frames)
        self._goto_frame(0 if self._cur >= n - 1 else self._cur + 1)

    def _zoom_to_roi(self):
        roi = self._roi_tuple()
        if roi is not None:
            if self._mode != "frames":
                self._set_mode("frames")
            self.canvas.zoom_to_rect(*roi)

    def _active_draw_tool(self):
        if self.btn_draw_roi.isChecked():
            return "roi"
        if self.btn_draw_anchor.isChecked():
            return "anchor"
        return None

    def _uncheck_draw_tools(self):
        for b in (self.btn_draw_roi, self.btn_draw_anchor):
            if b.isChecked():
                blk = b.blockSignals(True)
                b.setChecked(False)
                b.blockSignals(blk)
        self.canvas.drag_tool = None
        self.canvas.set_banner("")

    def _on_draw_toggled(self, tool: str, on: bool):
        other = self.btn_draw_anchor if tool == "roi" else self.btn_draw_roi
        if on and other.isChecked():
            blk = other.blockSignals(True)
            other.setChecked(False)
            other.blockSignals(blk)
        if on and self._mode != "frames":
            self._set_mode("frames")
        self.canvas.drag_tool = self._active_draw_tool() if self._mode == "frames" else None
        # Say on the view what a drag does now: the button alone was easy to miss.
        active = self.canvas.drag_tool
        if active == "roi":
            self.canvas.set_banner(self.tr("Drag a box on the view to set the ROI. Esc cancels."))
        elif active == "anchor":
            self.canvas.set_banner(self.tr(
                "Drag a box around a sharp, high-contrast feature for the surface anchor. Esc cancels."))
        else:
            self.canvas.set_banner("")
        if on and self.reader is not None:
            self.canvas.setFocus(Qt.FocusReason.OtherFocusReason)

    def _clear_roi(self):
        if not self._roi_on:
            return
        self._uncheck_draw_tools()
        self._roi_on = False
        self._log("ROI cleared: the whole frame is used.")
        self._on_roi_changed()

    def _clear_anchor(self):
        if self._anchor_full is None:
            return
        self._uncheck_draw_tools()
        self._anchor_full = None
        self._log("Surface anchor cleared.")
        self.canvas.update()
        self._sync_all()

    def _on_rect_drawn(self, kind: str, x: float, y: float, w: float, h: float):
        if self._mode != "frames" or self.reader is None:
            return
        W, H = self._frame_size()
        if kind == "roi":
            ex, ey, ew, eh = _even_roi(int(round(x)), int(round(y)), int(round(w)), int(round(h)), W, H)
            for sp, val in ((self.spin_x, ex), (self.spin_y, ey), (self.spin_w, ew), (self.spin_h, eh)):
                blk = sp.blockSignals(True)
                sp.setValue(val)
                sp.blockSignals(blk)
            self._roi_on = True
            self._log(f"ROI drawn: x={ex}, y={ey}, w={ew}, h={eh}")
            self._on_roi_changed()
        else:
            ax, ay = int(round(x)), int(round(y))
            aw, ah = int(round(w)), int(round(h))
            self._anchor_full = (ax, ay, aw, ah)
            if self._anchor_roi_space() is None:
                self._anchor_full = None
                point_at(self.canvas, self.tr(
                    "The anchor must lie inside the green ROI box. Draw it again inside the box, "
                    "or clear the ROI."))
            else:
                self._log(f"Surface anchor drawn: x={ax}, y={ay}, w={aw}, h={ah} (full frame)")
            self.canvas.update()
            self._sync_all()
        self._uncheck_draw_tools()

    def _on_roi_changed(self, *_):
        # keep the numbers even (Bayer phase)
        if self.reader is not None:
            W, H = self._frame_size()
            vals = (self.spin_x.value(), self.spin_y.value(), self.spin_w.value(), self.spin_h.value())
            ev = _even_roi(*vals, W, H)
            if tuple(ev) != tuple(vals):
                for sp, val in zip((self.spin_x, self.spin_y, self.spin_w, self.spin_h), ev):
                    blk = sp.blockSignals(True)
                    sp.setValue(val)
                    sp.blockSignals(blk)
        self._recompute_com()
        self.canvas.update()
        self._sync_all()

    def _fit_roi_to_planet(self):
        if self.reader is None:
            return
        import cv2
        n = int(self.reader.meta.frames)
        W, H = self._frame_size()
        idx = sorted({int(round(t)) for t in np.linspace(0, max(0, n - 1), min(n, 7))})
        thr = float(self.spin_thresh.value())
        box = None
        used = 0
        for i in idx:
            try:
                img = self._read_frame(i)
            except Exception:
                continue
            m = img if img.ndim == 2 else img.mean(axis=2)
            m = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 2.0)
            top = float(np.percentile(m, 99.9))
            if top <= 0:
                continue
            mask = (m > max(thr, 0.1 * top)).astype(np.uint8)
            nlab, _lab, stats, _c = cv2.connectedComponentsWithStats(mask, connectivity=8)
            if nlab <= 1:
                continue
            j = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            x, y, w, h = (int(stats[j, cv2.CC_STAT_LEFT]), int(stats[j, cv2.CC_STAT_TOP]),
                          int(stats[j, cv2.CC_STAT_WIDTH]), int(stats[j, cv2.CC_STAT_HEIGHT]))
            b = (x, y, x + w, y + h)
            box = b if box is None else (min(box[0], b[0]), min(box[1], b[1]),
                                         max(box[2], b[2]), max(box[3], b[3]))
            used += 1
        if box is None:
            self._guide(self.spin_thresh, self.tr(
                "No planet was found above the threshold. Lower the Threshold, or draw the ROI "
                "yourself with Draw ROI."))
            return
        x0, y0, x1, y1 = box
        margin = max(24, int(0.3 * max(x1 - x0, y1 - y0)))
        ex, ey, ew, eh = _even_roi(x0 - margin, y0 - margin, (x1 - x0) + 2 * margin,
                                   (y1 - y0) + 2 * margin, W, H)
        for sp, val in ((self.spin_x, ex), (self.spin_y, ey), (self.spin_w, ew), (self.spin_h, eh)):
            blk = sp.blockSignals(True)
            sp.setValue(val)
            sp.blockSignals(blk)
        self._roi_on = True
        self._log(f"ROI fitted to the planet over {used} frames: x={ex}, y={ey}, w={ew}, h={eh}")
        self._on_roi_changed()
        if self._mode == "frames":
            self.canvas.zoom_to_rect(ex, ey, ew, eh, margin=0.15)

    # ── settings that change what is shown or analysed ──────────────────
    def _on_track_changed(self, *_):
        if self._track() != "surface":
            self._uncheck_draw_tools() if self.btn_draw_anchor.isChecked() else None
        self._recompute_com()
        self.canvas.update()
        self._sync_all()
        if (self._track() == "surface" and self.reader is not None and self._anchor_full is None
                and not getattr(self, "_loading", False) and self.isVisible()):
            point_at(self.btn_draw_anchor, self.tr(
                "Surface tracking follows a patch you mark: click Draw Anchor, then drag a box on "
                "the view around a crater rim or another sharp feature."))

    def _on_thresh_slider(self, v: int):
        blk = self.spin_thresh.blockSignals(True)
        self.spin_thresh.setValue(v / 100.0)
        self.spin_thresh.blockSignals(blk)
        self.spin_thresh.valueChanged.emit(self.spin_thresh.value())

    def _on_thresh_spin(self, v: float):
        blk = self.sld_thresh.blockSignals(True)
        self.sld_thresh.setValue(int(round(v * 100)))
        self.sld_thresh.blockSignals(blk)
        self._recompute_com()
        self.canvas.update()
        self._sync_all()

    def _on_settings_changed(self, *_):
        self._sync_all()

    def _on_source_display_changed(self, *_):
        self._frame_cache = None
        self._blink_cache = None
        self._render()
        self._sync_all()

    def _on_display_changed(self, *_):
        self._render()
        self._update_summaries()

    def _on_trim_changed(self, *_):
        a, b = int(self.spin_trim_start.value()), int(self.spin_trim_end.value())
        if a > b:
            blk = self.spin_trim_end.blockSignals(True)
            self.spin_trim_end.setValue(a)
            self.spin_trim_end.blockSignals(blk)
        self._update_summaries()

    def _on_log_toggled(self, on: bool):
        # the log grows the bottom pane when it opens and gives the room back
        # to the view when it closes
        sizes = self.split_v.sizes()
        if len(sizes) != 2:
            return
        total = sum(sizes)
        if on:
            self._log_prev_bottom = sizes[1]
            if sizes[1] < 260:
                grow = 260 - sizes[1]
                self.split_v.setSizes([max(200, sizes[0] - grow), sizes[1] + grow])
        else:
            prev = getattr(self, "_log_prev_bottom", None)
            self._log_prev_bottom = None
            if prev is not None and sizes[1] > prev:
                # after the layout has dropped the log's minimum height, or the
                # splitter stops at the old minimum
                def _shrink(prev=prev, total=total):
                    if not self.sec_log.is_expanded():
                        self.split_v.setSizes([total - prev, prev])
                QTimer.singleShot(0, _shrink)

    def _browse_flat(self):
        start = os.path.dirname(self._flat_path) if self._flat_path else self._last_open_dir()
        path, _ = QFileDialog.getOpenFileName(
            self, self.tr("Choose Master Flat"), start,
            self.tr("Flat files") + " (*.ser *.tif *.tiff *.fit *.fits *.fits.gz *.fz);;"
            "SER (*.ser);;TIFF (*.tif *.tiff);;FITS (*.fit *.fits *.fits.gz *.fz);;"
            + self.tr("All files") + " (*)")
        if not path:
            return
        self._flat_path = path
        self.ln_flat.setText(path)
        if not self.chk_flat.isChecked():
            self.chk_flat.setChecked(True)
        self._log(f"Master flat: {path}")
        self._sync_all()

    def _show_drizzle_info(self):
        QMessageBox.information(self, self.tr("Drizzle"), self.tr(
            "Drizzle stacks onto a finer output grid, 1.5 to 4 times as many pixels across. It can "
            "recover detail when the camera undersamples the planet (short focal ratios) and there "
            "are many good frames. When the image is already well sampled, or the seeing is poor, "
            "it mostly enlarges blur and noise.\n\n"
            "Time grows with the square of the scale: 1.5× takes about 2.25 times as long, 2× "
            "about 4 times, 3× about 9 times.\n\n"
            "Drop size (pixfrac) is how much of each input pixel lands on the output grid. Smaller "
            "is sharper but can leave gaps and noise. Start at 1.5× with 0.8; raise the drop size "
            "if the result looks speckled."))

    def _on_drizzle_scale_changed(self, *_):
        dz = self._drizzle_scale()
        pf = float(self.spin_pixfrac.value())
        if dz == 1.5 and abs(pf - 0.70) < 1e-6:
            self.spin_pixfrac.setValue(0.80)
        elif dz >= 2.0 and abs(pf - 0.80) < 1e-6:
            self.spin_pixfrac.setValue(0.70)
        self._sync_all()

    def _on_derot_toggled(self, on: bool):
        if on and not self.sec_derot.is_expanded():
            self.sec_derot.set_expanded(True)
        self.canvas.update()
        self._sync_all()

    def _on_planet_changed(self, *_):
        key = self._planet_key()
        if key and key != "Custom…":
            rate = float(_PLANET_ROT_PRESETS_DEG_PER_MIN.get(key, 0.0))
            blk = self.spin_rate.blockSignals(True)
            self.spin_rate.setValue(rate)
            self.spin_rate.blockSignals(blk)
            self._save_one("derot_rate", self.spin_rate)
        self._sync_all()

    # ── keep % and the graph ────────────────────────────────────────────
    def _on_keep_changed(self, *_):
        if self._analysis is not None and self._q_sorted is not None:
            self.graph.set_data(self._q_sorted, keep_k=self._keep_k())
        self._sync_blink_range()
        self._update_rank_label()
        self._sync_all()
        if self._mode == "blink":
            self._render_blink()

    def _on_graph_keep(self, k: int, total: int):
        total = max(1, int(total))
        k = max(1, min(total, int(k)))
        pct = 100.0 * float(k) / float(total)
        blk = self.spin_keep.blockSignals(True)
        self.spin_keep.setValue(pct)
        self.spin_keep.blockSignals(blk)
        self._save_one("keep", self.spin_keep)
        self._on_keep_changed()

    def _on_graph_frame(self, rank: int):
        an = self._analysis
        if an is None:
            return
        order = np.asarray(an.order, dtype=np.int64)
        if not (0 <= rank < order.size):
            return
        if self._mode == "blink" and rank < self._keep_k():
            self._blink_goto(rank)
        else:
            self._goto_frame(int(order[rank]))

    # ── alignment points ────────────────────────────────────────────────
    def _on_canvas_click(self, x: float, y: float, button: int):
        if self._mode != "aps" or self._analysis is None or self._is_busy():
            return
        if button == 1:
            self._add_ap(x, y)
        else:
            self._delete_ap(x, y)

    def _ap_array(self) -> np.ndarray:
        an = self._analysis
        if an is None or an.ap_centers is None:
            return np.zeros((0, 2), dtype=np.int32)
        return np.asarray(an.ap_centers, dtype=np.int32).reshape(-1, 2)

    def _add_ap(self, x: float, y: float):
        an = self._analysis
        H, W = an.ref_image.shape[:2]
        half = int(max(8, self.spin_ap_size.value())) // 2
        xi = int(max(half, min(W - 1 - half, round(x))))
        yi = int(max(half, min(H - 1 - half, round(y))))
        pts = self._ap_array()
        if pts.size and float(np.min((pts[:, 0] - xi) ** 2 + (pts[:, 1] - yi) ** 2)) < 4.0:
            return                      # the second click of a double-click
        an.ap_centers = np.vstack([pts, np.asarray([[xi, yi]], dtype=np.int32)])
        self._points_changed()

    def _delete_ap(self, x: float, y: float):
        pts = self._ap_array()
        if pts.size == 0:
            return
        d2 = (pts[:, 0] - float(x)) ** 2 + (pts[:, 1] - float(y)) ** 2
        j = int(np.argmin(d2))
        radius = max(10.0, float(self.spin_ap_size.value()) * 0.6)
        if float(d2[j]) <= radius * radius:
            self._analysis.ap_centers = np.delete(pts, j, axis=0)
            self._points_changed()

    def _clear_aps(self):
        if self._analysis is None:
            return
        self._analysis.ap_centers = np.zeros((0, 2), dtype=np.int32)
        self._points_changed()

    def _autoplace_aps_now(self):
        an = self._analysis
        if an is None:
            return
        from setiastro.saspro.ser_stacker import _autoplace_aps
        an.ap_centers = _autoplace_aps(an.ref_image, int(self.spin_ap_size.value()),
                                       int(self.spin_ap_spacing.value()), float(self.spin_ap_min.value()))
        self._points_changed()

    def _points_changed(self):
        self._aps_dirty = True
        self._update_ap_count()
        self.canvas.update()
        self._sync_all()

    def _on_ap_params_changed(self, *_):
        if self._analysis is not None:
            self._ap_timer.start()
        self.canvas.update()
        self._sync_all()

    def _on_ap_method_changed(self, *_):
        if self._analysis is not None:
            self._aps_dirty = True
        self._sync_all()

    # ── blink ───────────────────────────────────────────────────────────
    def _sync_blink_range(self):
        k = self._keepers()
        hi = max(0, int(k.size) - 1)
        self._blink_i = max(0, min(hi, self._blink_i))
        blk = self.sld_blink.blockSignals(True)
        self.sld_blink.setRange(0, hi)
        self.sld_blink.setValue(self._blink_i)
        self.sld_blink.blockSignals(blk)

    def _on_blink_slider(self, v: int):
        self._blink_i = int(v)
        if self._mode == "blink":
            self._render_blink()

    def _blink_goto(self, i: int):
        self._blink_i = int(i)
        self._sync_blink_range()
        if self._mode != "blink":
            self._set_mode("blink")
        else:
            self._render_blink()

    def _blink_step(self, d: int):
        k = self._keepers()
        if k.size == 0:
            return
        self._blink_goto(max(0, min(int(k.size) - 1, self._blink_i + int(d))))

    def _aligned_frame(self, fi: int) -> np.ndarray:
        """Frame `fi` as the stack sees it before the local warp: in the
        analysis's ROI, shifted and (field rotation) turned onto the reference."""
        import cv2
        from setiastro.saspro.ser_stacker import _conform_to_ref_shape, _shift_image
        an = self._analysis
        ctx = self._analysis_ctx or {}
        img = self.reader.get_frame(int(fi), roi=ctx.get("roi"), debayer=bool(ctx.get("debayer", True)),
                                    to_float01=True, force_rgb=False, bayer_pattern=ctx.get("bayer"))
        img = _conform_to_ref_shape(img.astype(np.float32, copy=False), an.ref_image.shape)
        # black (no data) where the shift leaves the frame's edge, as in the stack; the
        # default edge replication is for measuring, and shows as smeared stripes here
        img = _shift_image(img, float(an.dx[fi]), float(an.dy[fi]), fill=0.0)
        ang = float(an.ang[fi]) if getattr(an, "ang", None) is not None else 0.0
        if abs(ang) > 1e-6:
            H, W = img.shape[:2]
            if an.track_mode == "planetary":
                rc = (float(an.ref_cx or W * 0.5), float(an.ref_cy or H * 0.5))
            else:
                rc = (float(an.surface_anchor_rot_cx or W * 0.5), float(an.surface_anchor_rot_cy or H * 0.5))
            M = cv2.getRotationMatrix2D(rc, ang, 1.0)
            img = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return img

    def _render_blink(self):
        an = self._analysis
        k = self._keepers()
        if an is None or k.size == 0 or self.reader is None:
            return
        self._blink_i = max(0, min(int(k.size) - 1, self._blink_i))
        fi = int(k[self._blink_i])
        if self._blink_cache is None or self._blink_cache[0] != fi:
            try:
                self._blink_cache = (fi, self._aligned_frame(fi))
            except Exception as e:
                self._log(f"Blink: frame {fi} could not be read: {e}")
                return
        self.canvas.set_image(self._display_qimage(self._blink_cache[1]), "ref")
        rej = fi in self._rejected
        q = float(an.quality[fi]) if an.quality is not None else 0.0
        self.lbl_blink.setText(self.tr("{0} of {1} · frame {2} · quality {3:.4g}").format(
            self._blink_i + 1, int(k.size), fi, q))
        self.lbl_blink.setStyleSheet("color: #ff6464; font-weight: 600;" if rej else "")
        blk = self.btn_reject.blockSignals(True)
        self.btn_reject.setChecked(rej)
        self.btn_reject.setText(self.tr("Keep") if rej else self.tr("Reject"))
        self.btn_reject.blockSignals(blk)
        nrej = sum(1 for f in k.tolist() if f in self._rejected)
        self.lbl_rejected.setText(self.tr("{0} rejected").format(nrej) if nrej else "")
        self.graph.set_marks(self._blink_i, self._rejected_ranks())

    def _toggle_reject(self, advance: int = +1):
        k = self._keepers()
        if self._analysis is None or k.size == 0 or self._is_busy():
            return
        fi = int(k[max(0, min(int(k.size) - 1, self._blink_i))])
        if fi in self._rejected:
            self._rejected.discard(fi)
        else:
            self._rejected.add(fi)
        self._sync_all()
        nxt = max(0, min(int(k.size) - 1, self._blink_i + int(advance)))
        if nxt != self._blink_i:
            self._blink_goto(nxt)
        else:
            self._render_blink()
            self.canvas.update()

    def _keep_all(self):
        if not self._rejected:
            return
        self._rejected.clear()
        self._log("All frames rejected by hand were put back.")
        self._sync_all()
        self._render()

    # ── keys ────────────────────────────────────────────────────────────
    def _on_key(self, ev) -> bool:
        k = ev.key()
        if ev.modifiers() & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.AltModifier |
                             Qt.KeyboardModifier.MetaModifier):
            return False
        K = Qt.Key
        if self._mode == "blink":
            if k in (K.Key_Right, K.Key_Down, K.Key_PageDown):
                self._blink_step(+1)
                return True
            if k in (K.Key_Left, K.Key_Up, K.Key_PageUp):
                self._blink_step(-1)
                return True
            if k in (K.Key_R, K.Key_Space):
                self._toggle_reject(+1)
                return True
            if k == K.Key_Backspace:
                self._toggle_reject(-1)
                return True
            if k == K.Key_Home:
                self._blink_goto(0)
                return True
            if k == K.Key_End:
                self._blink_goto(max(0, int(self._keepers().size) - 1))
                return True
        elif self._mode == "frames" and self.reader is not None:
            n = int(self.reader.meta.frames)
            if k in (K.Key_Right, K.Key_PageDown):
                self._goto_frame(min(n - 1, self._cur + 1))
                return True
            if k in (K.Key_Left, K.Key_PageUp):
                self._goto_frame(max(0, self._cur - 1))
                return True
            if k == K.Key_Home:
                self._goto_frame(0)
                return True
            if k == K.Key_End:
                self._goto_frame(n - 1)
                return True
            if k == K.Key_Space:
                self._toggle_play()
                return True
        return False

    def keyPressEvent(self, ev):
        if ev.key() == Qt.Key.Key_Escape:
            ev.accept()
            if self._active_draw_tool():
                self._uncheck_draw_tools()
            elif self._esc_closes():
                self.close()
            return
        if self._on_key(ev):
            ev.accept()
            return
        super().keyPressEvent(ev)

    # ═════════════════════════════════════════════════════════════════════
    # runs
    # ═════════════════════════════════════════════════════════════════════
    def _make_cfg(self) -> SERStackConfig:
        track = self._track()
        planetary = track == "planetary"
        debayer = bool(self.chk_debayer.isChecked())
        disk = self._valid_disk()
        use_axis = disk is not None and self.chk_disk_axis.isChecked()
        cfg = SERStackConfig(
            source=self._source_spec,
            roi=self._roi_tuple(),
            track_mode=track,
            surface_anchor=self._anchor_roi_space(),
            keep_percent=float(self.spin_keep.value()),
            bayer_pattern=self._bayer_for_cfg(),
            keep_mask=self._keep_mask(),
            ap_size=int(self.spin_ap_size.value()),
            ap_spacing=int(self.spin_ap_spacing.value()),
            ap_min_mean=float(self.spin_ap_min.value()),
            ap_multiscale=(self.cmb_ap_scale.currentData() == "multi"),
            ssd_refine_bruteforce=bool(self.chk_brute.isChecked()),
            correct_field_rotation=bool(self.chk_field_rot.isChecked()),
            field_rotation_max_deg=float(self.spin_rot_max.value()),
            field_rotation_step_deg=0.5,
            correct_atm_dispersion=bool(planetary and debayer and self.chk_disp.isChecked()),
            planet_smooth_sigma=1.5,
            planet_simple_thresh=float(self.spin_thresh.value()),
            center_on_planet=bool(planetary and self.chk_center.isChecked()),
            auto_crop=bool(self.chk_auto_crop.isChecked()),
            derotate_enabled=bool(planetary and self.chk_derot.isChecked()),
            derotate_deg_per_min=float(self.spin_rate.value()),
            derotate_center=(float(disk["cx"]), float(disk["cy"])) if disk else None,
            derotate_radius=float(disk["r"]) if disk else None,
            derotate_axis_pa_deg=float(disk["axis_pa_deg"]) if use_axis else None,
            derotate_axis_tilt=float(disk["axis_tilt"]) if disk else None,
            derotate_fps=float(self.spin_fps.value()),
            derotate_planet=("" if self._planet_key() == "Custom…" else self._planet_key()),
            drizzle_scale=self._drizzle_scale(),
            drizzle_pixfrac=float(self.spin_pixfrac.value()),
            drizzle_kernel="gaussian",
            drizzle_sigma=float(self.spin_sigma.value()),
        )
        cfg.flat_enabled = bool(self.chk_flat.isChecked() and self._flat_path)
        cfg.flat_path = self._flat_path
        cfg.flat_stack_method = str(self.cmb_flat_method.currentData() or "median")
        return cfg

    def _check_ready(self) -> bool:
        if self.reader is None:
            point_at(self.btn_open, self.tr("Open a clip first: a SER or video file, or a set of images."))
            return False
        if self._track() == "surface" and self._anchor_roi_space() is None:
            self._set_mode("frames")
            self.btn_draw_anchor.setChecked(True)
            point_at(self.canvas, self.tr(
                "Surface tracking follows a patch you mark. Drag a box on the view around a "
                "distinctive feature, a crater rim or a sunspot group, away from the frame edge."))
            return False
        if self.chk_flat.isChecked() and not self._flat_path:
            self._guide(self.btn_flat, self.tr(
                "Apply master flat is ticked but no flat is chosen. Choose one, or untick it."))
            return False
        return True

    def _start_worker(self, w, label: str):
        self._busy = w
        self._alive.add(w)
        w.finished.connect(lambda ww=w: self._alive.discard(ww))
        w.progress.connect(self._on_progress)
        self.lbl_prog.setText(label)
        self.lbl_prog.setVisible(True)
        self.prog.setRange(0, 0)
        self.prog.setVisible(True)
        self._sync_all()
        w.start()

    def _end_worker(self):
        self._busy = None
        self.prog.setVisible(False)
        self.lbl_prog.setVisible(False)
        self._sync_all()

    def _on_progress(self, done: int, total: int, phase: str):
        total = max(1, int(total))
        done = max(0, min(total, int(done)))
        pct = int(round(100.0 * done / total))
        self.prog.setRange(0, 100)
        self.prog.setValue(pct)
        self.lbl_prog.setText(f"{phase}: {done}/{total} ({pct}%)")

    def _run_failed(self, what: str, msg: str):
        self._chain = []
        self._end_worker()
        self._log(f"{what} FAILED:")
        self._log(msg)
        if not self.sec_log.is_expanded():
            self.sec_log.set_expanded(True)
        point_at(self.sec_log.header, self.tr("The run stopped with an error; the log has the details."))

    def _continue_chain(self):
        if self._chain:
            step = self._chain.pop(0)
            QTimer.singleShot(0, lambda s=step: self._run_step(s))

    def _run_step(self, step: str):
        if step == "analyze":
            self._start_analyze()
        elif step == "realign":
            self._start_realign()
        elif step == "stack":
            self._start_stack()

    def _on_analyze_clicked(self):
        if self._is_busy() or not self._check_ready():
            return
        self._chain = []
        self._start_analyze()

    def _on_stack_clicked(self):
        if self._is_busy() or not self._check_ready():
            return
        steps = []
        if self._analysis is None:
            self._log("Stack: running Analyze first (no analysis yet).")
            steps.append("analyze")
        elif self._analysis_is_stale():
            self._log("Stack: running Analyze first (a setting it uses changed since the last one).")
            steps.append("analyze")
        elif self._aps_dirty:
            self._log("Stack: re-aligning first (the alignment points changed).")
            steps.append("realign")
        steps.append("stack")
        self._chain = steps[1:]
        self._run_step(steps[0])

    def _on_realign_clicked(self):
        if self._is_busy() or self._analysis is None:
            return
        self._chain = []
        self._start_realign()

    def _start_analyze(self):
        if not self._check_ready():
            self._chain = []
            return
        self._stop_play()
        cfg = self._make_cfg()
        ref_mode = str(self.cmb_ref.currentData() or "best_stack")
        ref_n = int(self.spin_refN.value()) if ref_mode == "best_stack" else 1
        self._pending_sig = self._analysis_signature()
        self._pending_ctx = dict(roi=cfg.roi, debayer=bool(self.chk_debayer.isChecked()),
                                 bayer=cfg.bayer_pattern)
        self._log(f"Analyze: tracking {cfg.track_mode}, ROI {cfg.roi if cfg.roi else 'full frame'}, "
                  f"reference {ref_mode} (N={ref_n}), AP {cfg.ap_size}/{cfg.ap_spacing} px")
        w = _AnalyzeWorker(cfg, debayer=bool(self.chk_debayer.isChecked()), to_rgb=False,
                           ref_mode=ref_mode, ref_count=ref_n)
        w.log_msg.connect(self._log)
        w.finished_ok.connect(self._on_analyze_ok)
        w.failed.connect(lambda msg: self._run_failed("ANALYZE", msg))
        self._start_worker(w, self.tr("Analyzing…"))

    def _on_analyze_ok(self, ar: AnalyzeResult):
        self._analysis = ar
        self._analysis_sig = self._pending_sig
        self._analysis_ctx = self._pending_ctx
        self._aps_dirty = False
        self._blink_cache = None
        n = int(ar.frames_total)
        order = np.asarray(ar.order, dtype=np.int64)
        self._rank_of = np.empty((n,), dtype=np.int64)
        self._rank_of[order] = np.arange(n, dtype=np.int64)
        self._q_sorted = np.asarray(ar.quality, dtype=np.float32)[order]
        self.graph.set_data(self._q_sorted, keep_k=self._keep_k())
        # a hand-set disk belongs to the ROI it was set in
        if self._derot_disk is not None and tuple(self._derot_disk.get("roi") or ()) != tuple(ar.roi_used or ()):
            self._derot_disk = None
            self._log("The derotation disk set by hand was for another ROI: it is measured again.")
        failed = int(np.count_nonzero(ar.align_failed)) if getattr(ar, "align_failed", None) is not None else 0
        naps = int(self._ap_array().shape[0])
        self._log(f"Analyze done: {n} frames, tracking {ar.track_mode}, reference {ar.ref_mode} "
                  f"(N={ar.ref_count}), {naps} alignment points"
                  + (f", {failed} frames where the alignment failed (never stacked)" if failed else ""))
        self._end_worker()
        self._update_rank_label()
        if self._mode in ("aps", "blink"):
            self._render()
        self._continue_chain()

    def _start_realign(self):
        if self._analysis is None:
            self._chain = []
            return
        cfg = self._make_cfg()
        self._log(f"Re-align with {int(self._ap_array().shape[0])} alignment points "
                  f"(size {cfg.ap_size} px).")
        ctx = self._analysis_ctx or {}
        w = _ReAlignWorker(cfg, self._analysis, debayer=bool(ctx.get("debayer", True)), to_rgb=False)
        w.finished_ok.connect(self._on_realign_ok)
        w.failed.connect(lambda msg: self._run_failed("RE-ALIGN", msg))
        self._start_worker(w, self.tr("Re-aligning…"))

    def _on_realign_ok(self, ar: AnalyzeResult):
        self._analysis = ar
        self._aps_dirty = False
        self._blink_cache = None
        self._log("Re-align done.")
        self._end_worker()
        if self._mode in ("aps", "blink"):
            self._render()
        self._continue_chain()

    def _start_stack(self):
        if self._analysis is None:
            self._chain = []
            return
        if self._kept_count() < 1:
            self._chain = []
            self._set_mode("blink")
            point_at(self.btn_keep_all, self.tr(
                "Every frame inside Keep % is rejected. Put some back, or raise Keep %."))
            return
        cfg = self._make_cfg()
        ctx = self._analysis_ctx or {}
        if cfg.derotate_enabled:
            self._log(f"Planet rotation: {self.cmb_planet.currentData()}, {cfg.derotate_deg_per_min:+.5f} deg/min"
                      + ("; disk set by hand" if cfg.derotate_radius else "; disk measured from the clip"))
        elif self.chk_derot.isChecked():
            self._log("Planet rotation is ticked but tracking is not Planetary: not used.")
        self._log(f"Stacking {self._kept_count()} of {int(self._analysis.frames_total)} frames"
                  + (f", drizzle {cfg.drizzle_scale:g}x" if cfg.drizzle_scale > 1.0 else "") + "…")
        w = _StackWorker(cfg, analysis=self._analysis, debayer=bool(ctx.get("debayer", True)), to_rgb=False)
        w.finished_ok.connect(self._on_stack_ok)
        w.failed.connect(lambda msg: self._run_failed("STACK", msg))
        self._start_worker(w, self.tr("Stacking…"))

    def _on_stack_ok(self, out, diag):
        diag = diag if isinstance(diag, dict) else {}
        self._result = (out, diag)
        self._result_doc = None
        self._log(f"Done. Kept {diag.get('frames_kept')} / {diag.get('frames_total')}; "
                  f"tracking {diag.get('track_mode')}; ROI {diag.get('roi_used')}")
        line = auto_crop_log_line(diag)
        if line:
            self._log(line)
        for ln in diag.get("derotation_notes", ()) or ():
            self._log(ln)
        for ln in (diag.get("observation") or {}).get("notes", ()) or ():
            self._log(ln)
        self._end_worker()
        if self.chk_auto_open.isChecked():
            self._open_result_as_image()
        self._sync_all()
        self._set_mode("result")

    def _open_result_as_image(self):
        if self._result is None:
            return
        out, diag = self._result
        newdoc = _push_as_new_doc(self._main, None, out, title_suffix="_stack",
                                  source="Planetary Stacker", source_path=self._source_spec, diag=diag)
        if newdoc is not None:
            self._result_doc = weakref.ref(newdoc)
            try:
                md = getattr(newdoc, "metadata", None)
                if md is None:
                    md = {}
                    setattr(newdoc, "metadata", md)
                md["ser_stack_diag"] = diag
            except Exception:
                pass
            self._log("Stack opened as a new image.")
        else:
            self._log("The stack could not be opened as a new image (no document manager).")

    def _result_is_planet(self) -> bool:
        """Planetary Ephemeris and Maps knows the planets and the Sun, not the Moon or a
        close-up without the whole disk."""
        if self._result is None:
            return False
        diag = self._result[1]
        target = str((diag.get("observation") or {}).get("object") or "").strip().lower()
        return diag.get("track_mode") != "surface" and target not in ("moon", "lunar", "luna")

    def _result_to_maps(self):
        if self._result is None:
            return
        from setiastro.saspro.planet_maps_dialog import open_planet_maps
        out, diag = self._result
        doc = self._result_doc() if self._result_doc is not None else None
        open_planet_maps(self._main, [stack_for_planet_maps(self._main, doc, out, self._source_spec, diag)],
                         planet=str(self.cmb_planet.currentData() or "") if diag.get("derotated") else "")

    # ── export aligned SER ──────────────────────────────────────────────
    def _export_aligned(self):
        an = self._analysis
        if an is None or self._analysis_is_stale():
            point_at(self.btn_analyze, self.tr(
                "Run Analyze first: the export uses the alignment it measures."))
            return
        n = int(an.frames_total)
        keep_idx = np.asarray([f for f in self._keepers().tolist() if f not in self._rejected], dtype=np.int64)

        dlg = QDialog(self)
        dlg.setWindowTitle(self.tr("Export Aligned SER"))
        vl = QVBoxLayout(dlg)
        rb_all = QRadioButton(self.tr("All frames ({0})").format(n), dlg)
        rb_keep = QRadioButton(self.tr("Kept frames only ({0})").format(int(keep_idx.size)), dlg)
        rb_keep.setToolTip(self.tr("Only the frames inside Keep %, minus those rejected in Blink."))
        rb_keep.setEnabled(keep_idx.size > 0)
        rb_all.setChecked(True)
        chk_rot = QCheckBox(self.tr("Apply the field rotation correction"), dlg)
        chk_rot.setChecked(bool(self.chk_field_rot.isChecked()))
        chk_rot.setToolTip(self.tr("Write each frame with its measured field rotation undone."))
        chk_derot = QCheckBox(self.tr("Undo the planet's rotation"), dlg)
        chk_derot.setChecked(bool(self.chk_derot.isChecked() and self._track() == "planetary"))
        chk_derot.setEnabled(self._track() == "planetary")
        chk_derot.setToolTip(self.tr("Turn every frame back to the reference instant, with the "
                                     "Planet rotation settings."))
        chk_warp = QCheckBox(self.tr("Apply the local warp"), dlg)
        chk_warp.setChecked(True)
        chk_warp.setToolTip(self.tr(
            "Also apply each frame's local warp measured at the alignment points (local seeing "
            "distortion), not only the overall shift."))
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, dlg)
        bb.button(QDialogButtonBox.StandardButton.Ok).setText(self.tr("Export…"))
        bb.button(QDialogButtonBox.StandardButton.Cancel).setText(self.tr("Cancel"))
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        for w in (rb_all, rb_keep, chk_rot, chk_derot, chk_warp, bb):
            vl.addWidget(w)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return

        src = self._source_spec
        if isinstance(src, str) and src:
            default = os.path.join(os.path.dirname(src),
                                   os.path.splitext(os.path.basename(src))[0] + "_aligned.ser")
        else:
            default = os.path.join(self._last_open_dir(), "aligned.ser")
        out_path, _ = QFileDialog.getSaveFileName(self, self.tr("Save Aligned SER"), default, "SER (*.ser)")
        if not out_path:
            return
        if not out_path.lower().endswith(".ser"):
            out_path += ".ser"
        cfg = self._make_cfg()
        if not chk_derot.isChecked():
            cfg.derotate_enabled = False
        ctx = self._analysis_ctx or {}
        self._log(f"Exporting aligned SER -> {os.path.basename(out_path)}")
        w = _ExportAlignedWorker(
            cfg, an, out_path, debayer=bool(ctx.get("debayer", True)),
            frame_indices=(keep_idx.tolist() if rb_keep.isChecked() else None),
            apply_field_rotation=bool(chk_rot.isChecked()),
            apply_planet_derotation=bool(chk_derot.isChecked()),
            apply_local_warp=bool(chk_warp.isChecked()))
        w.log_msg.connect(self._log)
        w.finished_ok.connect(self._on_export_ok)
        w.failed.connect(lambda msg: self._run_failed("EXPORT", msg))
        self._chain = []
        self._start_worker(w, self.tr("Exporting aligned SER…"))

    def _on_export_ok(self, out_path: str):
        self._end_worker()
        self._log(f"Export done: {out_path}")
        QMessageBox.information(self, self.tr("Export Aligned SER"), self.tr(
            "Saved the aligned SER:\n{0}\n\n"
            "To restack it quickly, open it here with Open Clip…, set Tracking to Off, then click "
            "Stack. The alignment is already in the frames; Analyze only scores them and places "
            "the points for the local warp.").format(out_path))

    # ── trim ────────────────────────────────────────────────────────────
    def _save_trimmed(self):
        if self.reader is None or self._is_busy():
            return
        start, end = int(self.spin_trim_start.value()), int(self.spin_trim_end.value())
        end = max(start, end)
        src = self._source_spec
        if isinstance(src, str) and src:
            base_dir, base = os.path.dirname(src), os.path.splitext(os.path.basename(src))[0]
        else:
            base_dir, base = (self._last_open_dir() or os.getcwd()), "trimmed"
        default = os.path.join(base_dir, f"{base}_trim_{start:05d}-{end:05d}.ser")
        out_path, _ = QFileDialog.getSaveFileName(self, self.tr("Save Trimmed SER"), default, "SER (*.ser)")
        if not out_path:
            return
        if not out_path.lower().endswith(".ser"):
            out_path += ".ser"
        total = end - start + 1
        self._stop_play()

        pd = QProgressDialog(self.tr("Exporting trimmed SER…"), self.tr("Cancel"), 0, total, self)
        pd.setWindowTitle(self.tr("Save Trimmed SER"))
        pd.setWindowModality(Qt.WindowModality.WindowModal)
        pd.setAutoClose(False)
        pd.setAutoReset(False)
        pd.setMinimumDuration(0)
        pd.setValue(0)
        pd.show()

        thread = QThread()
        worker = _TrimExportWorker(self.reader, out_path, start, end, bayer_pattern=self._bayer_for_cfg(),
                                   store_raw_mosaic_if_forced=True, progress_every=100)
        worker.moveToThread(thread)
        self._trim_thread, self._trim_worker = thread, worker
        self._sync_all()

        def _cancel():
            worker.request_cancel()
            pd.setLabelText(self.tr("Canceling… (finishing the current frame)"))
            pd.setEnabled(False)

        def _progress(done, tot):
            pd.setMaximum(int(tot))
            pd.setValue(int(done))
            pd.setLabelText(self.tr("Exporting trimmed SER… {0}/{1}").format(done, tot))

        def _done():
            pd.close()
            thread.quit()

        def _finished(path):
            _done()
            self._log(f"Trimmed SER saved: {path} (frames {start}-{end})")
            from setiastro.saspro.widgets.action_prompt import Action, ask_action
            choice = ask_action(self, self.tr("Trimmed SER Saved"), self.tr(
                "Saved frames {0} to {1} ({2} frames) to:\n{3}").format(start, end, total, path),
                [Action("open", self.tr("Open It Here"), "recommended",
                        self.tr("Replaces the clip open now with the trimmed one."))],
                icon="info", cancel_label=self.tr("Not Now"))
            if choice == "open":
                QTimer.singleShot(0, lambda: self._open_files([path]))

        def _failed(err):
            _done()
            self._log(f"Trim FAILED: {err}")
            QMessageBox.critical(self, self.tr("Save Trimmed SER"), self.tr(
                "Could not save the trimmed SER:\n{0}").format(err))

        def _canceled():
            _done()
            self._log("Trim canceled.")

        def _thread_done():
            self._trim_thread = None
            self._trim_worker = None
            self._sync_all()

        pd.canceled.connect(_cancel)
        worker.progress.connect(_progress)
        worker.finished.connect(_finished)
        worker.failed.connect(_failed)
        worker.canceled.connect(_canceled)
        thread.finished.connect(_thread_done)
        thread.started.connect(worker.run)
        thread.start()

    # ── batch ───────────────────────────────────────────────────────────
    def _open_batch(self):
        from setiastro.saspro.ser_batch_dialog import SERBatchDialog
        cfg = self._make_cfg()
        kw = dict(
            keep_percent=cfg.keep_percent, ap_size=cfg.ap_size, ap_spacing=cfg.ap_spacing,
            ap_min_mean=cfg.ap_min_mean, ap_multiscale=cfg.ap_multiscale,
            ssd_refine_bruteforce=cfg.ssd_refine_bruteforce, planet_smooth_sigma=1.5,
            planet_simple_thresh=cfg.planet_simple_thresh,
            correct_field_rotation=cfg.correct_field_rotation,
            field_rotation_max_deg=cfg.field_rotation_max_deg,
            correct_atm_dispersion=cfg.correct_atm_dispersion, center_on_planet=cfg.center_on_planet,
            drizzle_scale=1.0, drizzle_pixfrac=cfg.drizzle_pixfrac, drizzle_kernel="gaussian",
            drizzle_sigma=cfg.drizzle_sigma,
            # planet rotation as set here; the disk is fitted to each file's own reference
            derotate_enabled=cfg.derotate_enabled, derotate_deg_per_min=cfg.derotate_deg_per_min,
            derotate_center=None, derotate_radius=None, derotate_axis_pa_deg=None,
            derotate_axis_tilt=None, derotate_fps=cfg.derotate_fps, derotate_planet=cfg.derotate_planet,
            derotate_overlay_mode="none", derotate_rings=None,
        )
        initial = []
        src = self._source_spec
        if isinstance(src, str) and src.lower().endswith((".ser", ".avi", ".mp4", ".mov", ".mkv")):
            initial = [src]
        # parented to the main window: this window is deleted on close, and a
        # batch still running would take its QThread down with it
        dlg = SERBatchDialog(parent=self._main or self, main=self._main or self, initial_files=initial,
                             base_cfg_kwargs=kw, debayer=bool(self.chk_debayer.isChecked()),
                             track_mode=self._track(), roi=self._roi_tuple(),
                             surface_anchor=self._anchor_roi_space(), bayer_pattern=self._bayer_for_cfg(),
                             ref_mode=str(self.cmb_ref.currentData() or "best_stack"),
                             ref_count=int(self.spin_refN.value()))
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()

    # ── planet rotation disk ────────────────────────────────────────────
    def _set_disk(self):
        an = self._analysis
        if an is None:
            point_at(self.btn_analyze, self.tr("Run Analyze first: the disk is marked on its reference image."))
            return
        try:
            from setiastro.saspro.planetprojection import pick_planet_disk_params
            ref = np.asarray(an.ref_image, dtype=np.float32)
            if ref.ndim == 2:
                ref_rgb = np.dstack([ref, ref, ref])
            elif ref.shape[2] == 1:
                ref_rgb = np.dstack([ref[..., 0]] * 3)
            else:
                ref_rgb = ref[..., :3]
            seed = dict(self._valid_disk() or {})
            if not seed:
                try:
                    from setiastro.saspro.ser_stacker import auto_derotation_disk
                    a = auto_derotation_disk(ref, planet=self._planet_key())
                    if a is not None:
                        seed = dict(cx=a[0], cy=a[1], r=a[2], axis_pa_deg=a[3], axis_tilt=0.0)
                except Exception:
                    seed = {}
            # the dialog's PA runs -180..180; the equator line is the same at
            # PA + 180 (and the stack tries both spin directions)
            pa0 = float(seed.get("axis_pa_deg", 0.0) or 0.0)
            pa0 = ((pa0 + 180.0) % 360.0) - 180.0
            res = pick_planet_disk_params(
                self, ref_rgb, cx=seed.get("cx"), cy=seed.get("cy"), r=seed.get("r"),
                overlay_mode="planet", ring_pa=pa0,
                ring_tilt=float(seed.get("axis_tilt", 0.0) or 0.0))
            if res is None:
                return
            self._derot_disk = dict(cx=float(res["cx"]), cy=float(res["cy"]), r=float(res["r"]),
                                    axis_pa_deg=float(res["axis_pa_deg"]), axis_tilt=float(res["axis_tilt"]),
                                    roi=tuple(an.roi_used) if an.roi_used is not None else None)
            self._log(f"Derotation disk set by hand: center ({res['cx']:.1f}, {res['cy']:.1f}), radius "
                      f"{res['r']:.1f} px, axis PA {res['axis_pa_deg']:.1f} deg, tilt {res['axis_tilt']:.2f}")
            self.canvas.update()
            self._sync_all()
        except Exception as e:
            self._log(f"Set Disk failed: {e}\n{traceback.format_exc()}")

    def _disk_automatic(self):
        if self._derot_disk is not None:
            self._derot_disk = None
            self._log("Derotation disk: measured from the clip again.")
            self.canvas.update()
            self._sync_all()

    # ═════════════════════════════════════════════════════════════════════
    # closing
    # ═════════════════════════════════════════════════════════════════════
    def _esc_closes(self) -> bool:
        """Esc is easily pressed by accident: with a video open it asks first."""
        if self.reader is None or any(w.isRunning() for w in list(self._alive)) or (
                self._trim_thread is not None and self._trim_thread.isRunning()):
            return True                       # nothing to lose, or close() asks about the run
        from setiastro.saspro.widgets.action_prompt import Action, ask_action
        return ask_action(
            self, self.tr("Planetary Stacker"),
            self.tr("Close the Planetary Stacker? Rejected frames, points and a result you have not opened or saved are lost."),
            [Action("close", self.tr("Close"), "risky")], cancel_label=self.tr("Keep Working")) == "close"

    def reject(self):
        # QDialog.reject() skips closeEvent (Qt >= 6.3): go through close()
        self.close()

    def closeEvent(self, ev):
        running = [w for w in list(self._alive) if w.isRunning()]
        trim = self._trim_thread is not None and self._trim_thread.isRunning()
        if running or trim:
            from setiastro.saspro.widgets.action_prompt import Action, ask_action
            choice = ask_action(self, self.tr("A Run Is Still Going"), self.tr(
                "If you close now, the run keeps going in the background until it ends, "
                "and its result is dropped."),
                [Action("close", self.tr("Close Anyway"), "risky",
                        self.tr("The run ends on its own; nothing is opened or saved from it."))],
                cancel_label=self.tr("Keep Working"))
            if choice != "close":
                ev.ignore()
                return
            for w in running:
                for sig in ("progress", "finished_ok", "failed", "log_msg"):
                    try:
                        getattr(w, sig).disconnect()
                    except Exception:
                        pass
                _park(w)
            if trim:
                try:
                    self._trim_worker.request_cancel()
                    for sig in ("progress", "finished", "failed", "canceled"):
                        try:
                            getattr(self._trim_worker, sig).disconnect()
                        except Exception:
                            pass
                    self._trim_worker.finished.connect(self._trim_thread.quit)
                    self._trim_worker.failed.connect(self._trim_thread.quit)
                    self._trim_worker.canceled.connect(self._trim_thread.quit)
                    try:
                        self._trim_thread.finished.disconnect()
                    except Exception:
                        pass
                    _park(self._trim_thread)
                    _ORPHANS.add(self._trim_worker)
                    self._trim_thread.finished.connect(lambda w=self._trim_worker: _ORPHANS.discard(w))
                except Exception:
                    pass
            self._busy = None
            self._trim_thread = None
        self._stop_play()
        self._ap_timer.stop()
        self._save_layout()
        if self.reader is not None and not (running or trim):
            try:
                self.reader.close()
            except Exception:
                pass
        # not super(): QDialog's goes back through reject(), and with that calling
        # close() the window then refused Esc and close()
        ev.accept()

    def _sync_zoom_mode(self):
        self.zoom_bar._fit_mode = self.canvas.is_fit()
