# src/setiastro/saspro/ser_stacker_dialog.py
"""
Parts of the planetary stacker shared by its windows: the background workers
(analyze, re-align, stack, export aligned SER), the quality graph, the planet
rotation presets and the hand-off of a stack to a new image. The window
itself is planetary_stacker.PlanetaryStacker; ser_batch_dialog and
mosaic_master use pieces from here too.
"""
from __future__ import annotations
import os
import traceback
import numpy as np

from typing import Union, Sequence

SourceSpec = Union[str, Sequence[str]]

from PyQt6.QtCore import Qt, QThread, pyqtSignal, QT_TRANSLATE_NOOP
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QPushButton, QFormLayout, QSizePolicy,
)

from PyQt6.QtGui import QPainter, QPen, QColor

from setiastro.saspro.ser_stack_config import SERStackConfig

from setiastro.saspro.ser_stacker import (
    stack_ser, analyze_ser, AnalyzeResult, derotation_kwargs)
import platform as _platform
_IS_MAC = (_platform.system() == "Darwin")
# Wheel zoom checks ControlModifier, which is the Command key on macOS.
ZOOM_GESTURE = (QT_TRANSLATE_NOOP("SerStackerDialog", "⌘+scroll") if _IS_MAC
                else QT_TRANSLATE_NOOP("SerStackerDialog", "Ctrl+wheel"))

# ---------------------------------------------------------------------------
# CollapsibleGroup
# ---------------------------------------------------------------------------

class CollapsibleGroup(QWidget):
    """
    A collapsible section widget that mimics QGroupBox but with a clickable
    header showing ▶ (collapsed) / ▼ (expanded) toggle arrows.

    Usage:
        grp = CollapsibleGroup("Drizzle", parent, collapsed=True)
        layout = grp.content_layout()   # QFormLayout pre-installed
        layout.addRow(...)
        # or: grp.set_content_widget(my_widget)
    """

    def __init__(self, title: str, parent=None, *, collapsed: bool = True):
        super().__init__(parent)
        self._collapsed = bool(collapsed)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # --- header ---
        self._header = QPushButton(self)
        self._header.setFlat(True)
        self._header.setCheckable(False)
        self._header.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._header.setStyleSheet("""
            QPushButton {
                text-align: left;
                padding: 4px 6px;
                font-weight: bold;
                background: #2a2a2a;
                border: 1px solid #3a3a3a;
                border-radius: 3px;
                color: #ccc;
            }
            QPushButton:hover {
                background: #333;
            }
        """)
        self._title = title
        self._update_header_text()
        self._header.setToolTip(self.tr("Click to show or hide these settings."))
        self._header.clicked.connect(self.toggle)
        outer.addWidget(self._header)

        # --- content container ---
        self._container = QWidget(self)
        self._container.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)

        # border/indent styling
        self._container.setStyleSheet("""
            QWidget {
                border: 1px solid #3a3a3a;
                border-top: none;
                border-radius: 0 0 3px 3px;
            }
        """)

        self._form = QFormLayout(self._container)
        self._form.setContentsMargins(8, 6, 8, 6)
        self._form.setSpacing(4)

        outer.addWidget(self._container)

        self._container.setVisible(not self._collapsed)

    # ------------------------------------------------------------------
    def _update_header_text(self):
        arrow = "▶" if self._collapsed else "▼"
        self._header.setText(f"  {arrow}  {self._title}")

    def toggle(self):
        self._collapsed = not self._collapsed
        self._container.setVisible(not self._collapsed)
        self._update_header_text()
        # Walk up to find a QDialog/QWidget and ask it to adjust size
        p = self.parent()
        while p is not None:
            if hasattr(p, "adjustSize"):
                p.adjustSize()
                break
            p = p.parent() if hasattr(p, "parent") else None

    def set_collapsed(self, collapsed: bool):
        if self._collapsed != bool(collapsed):
            self.toggle()

    def is_collapsed(self) -> bool:
        return self._collapsed

    def content_layout(self) -> QFormLayout:
        """Return the QFormLayout inside the content area."""
        return self._form

    def content_widget(self) -> QWidget:
        return self._container

    def set_content_widget(self, widget: QWidget):
        """Replace the default form layout container with a custom widget."""
        old = self._container
        layout = self.layout()
        layout.replaceWidget(old, widget)
        old.deleteLater()
        self._container = widget
        self._container.setVisible(not self._collapsed)


# ---------------------------------------------------------------------------

def _deg_per_min_from_period(*, days: float | None = None, hours: float | None = None) -> float:
    if days is not None:
        minutes = float(days) * 24.0 * 60.0
    elif hours is not None:
        minutes = float(hours) * 60.0
    else:
        raise ValueError("Provide days or hours.")
    return 360.0 / max(1e-9, minutes)

# Sidereal rotation periods (common reference values)
# - Jupiter: ~9.925 h (System III ~9h55m29s)
# - Saturn:  ~10.656 h
# - Mars:    ~24.623 h
# - Venus:   ~243.025 d (retrograde)
# - Mercury: ~58.646 d
# - Moon:    ~27.321661 d
# - Uranus:  ~17.24 h (retrograde)
# - Neptune: ~16.11 h
_PLANET_ROT_PRESETS_DEG_PER_MIN: dict[str, float] = {
    "Custom…": 0.0,
    "Jupiter (System III)": _deg_per_min_from_period(hours=9.925),
    "Saturn": _deg_per_min_from_period(hours=10.656),
    "Mars": _deg_per_min_from_period(hours=24.623),
    "Venus (retrograde)": -_deg_per_min_from_period(days=243.025),
    "Mercury": _deg_per_min_from_period(days=58.646),
    "Moon": _deg_per_min_from_period(days=27.321661),
    "Uranus (retrograde)": -_deg_per_min_from_period(hours=17.24),
    "Neptune": _deg_per_min_from_period(hours=16.11),
}


def _source_basename_from_source(source: SourceSpec | None) -> str:
    try:
        if isinstance(source, str) and source.strip():
            p = source.strip()
            base = os.path.basename(p)
            stem, _ = os.path.splitext(base)
            return stem.strip()
        if isinstance(source, (list, tuple)) and len(source) > 0:
            first = source[0]
            if isinstance(first, str) and first.strip():
                base = os.path.basename(first.strip())
                stem, _ = os.path.splitext(base)
                return stem.strip()
    except Exception:
        pass
    return ""


def _derive_view_base_title(main, doc) -> str:
    try:
        if hasattr(main, "_subwindow_for_document"):
            sw = main._subwindow_for_document(doc)
            if sw:
                w = sw.widget() if hasattr(sw, "widget") else sw
                if hasattr(w, "_effective_title"):
                    t = w._effective_title() or ""
                else:
                    t = sw.windowTitle() if hasattr(sw, "windowTitle") else ""
                if hasattr(w, "_strip_decorations"):
                    t, _ = w._strip_decorations(t)
                if t.strip():
                    return t.strip()
    except Exception:
        pass

    try:
        mdi = (getattr(main, "mdi_area", None)
               or getattr(main, "mdiArea", None)
               or getattr(main, "mdi", None))
        if mdi and hasattr(mdi, "subWindowList"):
            for sw in mdi.subWindowList():
                w = sw.widget()
                if getattr(w, "document", None) is doc:
                    t = sw.windowTitle() if hasattr(sw, "windowTitle") else ""
                    if hasattr(w, "_strip_decorations"):
                        t, _ = w._strip_decorations(t)
                    if t.strip():
                        return t.strip()
    except Exception:
        pass

    try:
        if hasattr(doc, "display_name"):
            t = doc.display_name()
            if t and t.strip():
                return t.strip()
    except Exception:
        pass

    return (getattr(doc, "name", "") or "Image").strip()


def stack_document(arr: np.ndarray, base: str, title_suffix: str, source: str, diag: dict | None) -> tuple:
    """(image, metadata, title) a finished stack becomes a document with"""
    from setiastro.saspro.planetary_metadata import stack_header, stack_title

    # WinJUPOS-stamped when the capture time is known (see planetary_metadata)
    observation = diag.get("observation") if isinstance(diag, dict) else None
    title = stack_title(observation, base, title_suffix or "")

    x = np.asarray(arr)
    if x.ndim == 3 and x.shape[2] == 1:
        x = x[..., 0]
    x = x.astype(np.float32, copy=False)

    meta = {
        "bit_depth": "32-bit floating point",
        "is_mono": bool(x.ndim == 2),
        "source": source,
    }
    if isinstance(diag, dict):
        try:
            meta["original_header"] = stack_header(observation, diag)
        except Exception as e:
            print(f"[Planetary Stacker] stack header not built: {e}")
    return x, meta, title


def stack_for_planet_maps(main, doc, arr, source_path: SourceSpec | None, diag: dict | None) -> tuple:
    """(image, metadata, name, document or None) of a stack for open_planet_maps: the
    image it was opened as, as that is now (sharpened, for example), else the stack."""
    dm = getattr(main, "docman", None)
    if doc is not None and dm is not None and any(doc is d for d in dm.all_documents()) \
            and getattr(doc, "image", None) is not None:
        return doc.image, getattr(doc, "metadata", None) or {}, doc.display_name(), doc
    x, meta, title = stack_document(arr, _source_basename_from_source(source_path) or "Stack", "_stack",
                                    "Planetary Stacker", diag)
    return x, meta, title, None


def _push_as_new_doc(
    main,
    source_doc,
    arr: np.ndarray,
    *,
    title_suffix: str = "_stack",
    source: str = "Planetary Stacker",
    source_path: SourceSpec | None = None,
    diag: dict | None = None,
):
    dm = getattr(main, "docman", None)
    if not dm or not hasattr(dm, "open_array"):
        return None

    try:
        base = ""
        if source_doc is not None:
            base = _derive_view_base_title(main, source_doc) or ""
        if not base:
            base = _source_basename_from_source(source_path) or ""
        if not base:
            base = "Stack"

        x, meta, title = stack_document(arr, base, title_suffix, source, diag)
        newdoc = dm.open_array(x, metadata=meta, title=title)

        if hasattr(main, "_spawn_subwindow_for"):
            main._spawn_subwindow_for(newdoc)

        return newdoc
    except Exception:
        return None


class QualityGraph(QWidget):
    """
    AS-style quality plot (sorted curve expected):
    - Curve: q[0] best ... q[N-1] worst
    - Vertical cutoff line at keep_k
    - Midrange horizontal line (min/max midpoint)
    - True median horizontal line labeled 'Med'
    - Click / drag adjusts keep line and emits keepChanged(k, N)
    - Optional marks (set_marks): the frame on screen (cyan) and frames
      rejected by hand (red ticks); double-click emits frameRequested(rank)
    """
    keepChanged = pyqtSignal(int, int)  # keep_k, total_N
    frameRequested = pyqtSignal(int)    # rank (0 = best) under a double-click

    def __init__(self, parent=None):
        super().__init__(parent)
        self._q: np.ndarray | None = None
        self._keep_k: int | None = None
        self._cur_rank: int | None = None
        self._rej_ranks: np.ndarray | None = None
        self.setMinimumHeight(160)
        self.setMouseTracking(True)
        self._dragging = False

    def set_data(self, q: np.ndarray | None, keep_k: int | None = None):
        self._q = None if q is None else np.asarray(q, dtype=np.float32)
        self._keep_k = keep_k
        self.update()

    def set_marks(self, current_rank: int | None = None, rejected_ranks=None):
        self._cur_rank = None if current_rank is None else int(current_rank)
        self._rej_ranks = (None if rejected_ranks is None or len(rejected_ranks) == 0
                           else np.asarray(rejected_ranks, dtype=np.int64))
        self.update()

    def _x_to_rank(self, x: float) -> int | None:
        k = self._x_to_keep_k(x)
        return None if k is None else int(k - 1)

    def mouseDoubleClickEvent(self, ev):
        if ev.button() == Qt.MouseButton.LeftButton:
            r = self._x_to_rank(ev.position().x())
            if r is not None:
                # the double-click's first press moved the Keep line: put it back
                before = getattr(self, "_keep_before_press", None)
                if before is not None and before != self._keep_k and self._q is not None:
                    self._keep_k = int(before)
                    self.keepChanged.emit(int(before), int(self._q.size))
                self.frameRequested.emit(int(r))
                self.update()
                ev.accept()
                return
        super().mouseDoubleClickEvent(ev)

    def _plot_rect(self):
        return self.rect().adjusted(34, 10, -10, -22)

    def _x_to_keep_k(self, x: float) -> int | None:
        if self._q is None or self._q.size < 2:
            return None
        r = self._plot_rect()
        if r.width() <= 1:
            return None
        N = int(self._q.size)

        xx = max(float(r.left()), min(float(r.right()), float(x)))

        t = (xx - float(r.left())) / float(max(1, r.width()))
        i = int(round(t * float(N - 1)))
        i = max(0, min(N - 1, i))

        return int(i + 1)

    def mousePressEvent(self, ev):
        if ev.button() != Qt.MouseButton.LeftButton:
            return super().mousePressEvent(ev)
        self._dragging = True
        self._keep_before_press = self._keep_k
        k = self._x_to_keep_k(ev.position().x())
        if k is not None:
            self._keep_k = int(k)
            self.update()
            self.keepChanged.emit(int(k), int(self._q.size))  # type: ignore
        ev.accept()

    def mouseMoveEvent(self, ev):
        if not self._dragging:
            return super().mouseMoveEvent(ev)
        k = self._x_to_keep_k(ev.position().x())
        if k is not None:
            if self._keep_k != int(k):
                self._keep_k = int(k)
                self.update()
                self.keepChanged.emit(int(k), int(self._q.size))  # type: ignore
        ev.accept()

    def mouseReleaseEvent(self, ev):
        if ev.button() == Qt.MouseButton.LeftButton:
            self._dragging = False
            ev.accept()
            return
        return super().mouseReleaseEvent(ev)

    def paintEvent(self, e):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(20, 20, 20))
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        r = self._plot_rect()

        p.setPen(QPen(QColor(80, 80, 80), 1))
        p.drawRect(r)

        if self._q is None or self._q.size < 2:
            p.setPen(QPen(QColor(160, 160, 160), 1))
            p.drawText(r, Qt.AlignmentFlag.AlignCenter, self.tr("Analyze to see quality graph"))
            p.end()
            return

        q = self._q
        N = int(q.size)

        qmin = float(np.min(q))
        qmax = float(np.max(q))
        if qmax <= qmin + 1e-12:
            qmax = qmin + 1e-6

        def y_for(val: float) -> float:
            return r.bottom() - ((val - qmin) / (qmax - qmin)) * r.height()

        qmid = qmin + 0.5 * (qmax - qmin)
        ymid = y_for(qmid)
        pen_mid = QPen(QColor(120, 120, 120), 1)
        pen_mid.setStyle(Qt.PenStyle.DashLine)
        p.setPen(pen_mid)
        p.drawLine(int(r.left()), int(ymid), int(r.right()), int(ymid))

        qmed = float(np.median(q))
        ymed = y_for(qmed)
        pen_med = QPen(QColor(160, 160, 160), 1)
        pen_med.setStyle(Qt.PenStyle.DotLine)
        p.setPen(pen_med)
        p.drawLine(int(r.left()), int(ymed), int(r.right()), int(ymed))

        p.setPen(QPen(QColor(180, 180, 180), 1))
        p.drawText(int(r.right()) - 34, int(ymed) - 2, self.tr("Med"))

        p.setPen(QPen(QColor(0, 220, 0), 2))
        lastx = lasty = None
        for i in range(N):
            x = r.left() + (i / (N - 1)) * r.width()
            y = y_for(float(q[i]))
            if lastx is not None:
                p.drawLine(int(lastx), int(lasty), int(x), int(y))
            lastx, lasty = x, y

        if self._rej_ranks is not None and N > 1:
            p.setPen(QPen(QColor(255, 80, 80), 1))
            for rk in self._rej_ranks.tolist():
                if 0 <= rk < N:
                    xr = int(r.left() + (rk / (N - 1)) * r.width())
                    p.drawLine(xr, int(r.bottom()) - 7, xr, int(r.bottom()))

        if self._cur_rank is not None and N > 1 and 0 <= self._cur_rank < N:
            xc = r.left() + (self._cur_rank / (N - 1)) * r.width()
            pen_cur = QPen(QColor(0, 200, 255), 1)
            pen_cur.setStyle(Qt.PenStyle.DashLine)
            p.setPen(pen_cur)
            p.drawLine(int(xc), int(r.top()), int(xc), int(r.bottom()))

        if self._keep_k is not None and N > 1:
            k = int(max(1, min(N, int(self._keep_k))))
            xcut = r.left() + ((k - 1) / (N - 1)) * r.width()
            p.setPen(QPen(QColor(255, 220, 0), 2))
            p.drawLine(int(xcut), int(r.top()), int(xcut), int(r.bottom()))

        p.setPen(QPen(QColor(180, 180, 180), 1))
        p.drawText(
            self.rect().adjusted(6, 0, 0, 0),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignBottom,
            self.tr("Best"),
        )
        p.drawText(
            self.rect().adjusted(0, 0, -6, 0),
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignBottom,
            self.tr("Worst"),
        )

        p.drawText(4, int(r.top()) + 10, f"{qmax:.3g}")
        p.drawText(4, int(ymid) + 4,    f"{qmid:.3g}")
        p.drawText(4, int(ymed) + 4,    f"{qmed:.3g}")
        p.drawText(4, int(r.bottom()),  f"{qmin:.3g}")

        p.end()

class _AnalyzeWorker(QThread):
    progress = pyqtSignal(int, int, str)   # done, total, phase
    finished_ok = pyqtSignal(object)
    failed = pyqtSignal(str)
    log_msg = pyqtSignal(str) 

    def __init__(self, cfg: SERStackConfig, *, debayer: bool, to_rgb: bool, ref_mode: str, ref_count: int):
        super().__init__()
        self.cfg = cfg
        self.debayer = bool(debayer)
        self.to_rgb = bool(to_rgb)
        self.ref_mode = ref_mode
        self.ref_count = int(ref_count)
        self._cancel = False
        self._worker_realign: _ReAlignWorker | None = None

    def run(self):
        try:
            def cb(done: int, total: int, phase: str):
                self.progress.emit(int(done), int(total), str(phase))

            def log(msg: str):
                self.log_msg.emit(str(msg))

            ar = analyze_ser(
                self.cfg,
                debayer=self.debayer,
                to_rgb=self.to_rgb,
                bayer_pattern=getattr(self.cfg, "bayer_pattern", None),
                ref_mode=self.ref_mode,
                ref_count=self.ref_count,
                progress_cb=cb,
                log_cb=log,
            )
            self.finished_ok.emit(ar)
        except Exception as e:
            msg = f"{e}\n\n{traceback.format_exc()}"
            self.failed.emit(msg)

class _StackWorker(QThread):
    progress = pyqtSignal(int, int, str)
    finished_ok = pyqtSignal(object, object)    # out(np.ndarray), diag(dict)
    failed = pyqtSignal(str)

    def __init__(self, cfg: SERStackConfig, analysis: AnalyzeResult | None, *, debayer: bool, to_rgb: bool):
        super().__init__()
        self.cfg = cfg
        self.analysis = analysis
        self.debayer = bool(debayer)
        self.to_rgb = bool(to_rgb)

    def run(self):
        try:
            print(f"tracking mode = {getattr(self.cfg, 'track_mode', 'planetary')}")
            def cb(done: int, total: int, phase: str):
                self.progress.emit(int(done), int(total), str(phase))

            out, diag = stack_ser(
                self.cfg.source,
                roi=self.cfg.roi,
                debayer=self.debayer,
                to_rgb=self.to_rgb,
                bayer_pattern=getattr(self.cfg, "bayer_pattern", None),
                keep_percent=float(getattr(self.cfg, "keep_percent", 20.0)),
                track_mode=str(getattr(self.cfg, "track_mode", "planetary")),
                surface_anchor=getattr(self.cfg, "surface_anchor", None),
                analysis=self.analysis,
                progress_cb=cb,
                drizzle_scale=float(getattr(self.cfg, "drizzle_scale", 1.0)),
                drizzle_pixfrac=float(getattr(self.cfg, "drizzle_pixfrac", 0.80)),
                drizzle_kernel=str(getattr(self.cfg, "drizzle_kernel", "gaussian")),
                drizzle_sigma=float(getattr(self.cfg, "drizzle_sigma", 0.0)),
                keep_mask=getattr(self.cfg, "keep_mask", None),
                center_planet=bool(getattr(self.cfg, "center_on_planet", False)),
                auto_crop=bool(getattr(self.cfg, "auto_crop", False)),
                **derotation_kwargs(self.cfg),
            )

            self.finished_ok.emit(out, diag)
        except Exception as e:
            msg = f"{e}\n\n{traceback.format_exc()}"
            self.failed.emit(msg)


class _ReAlignWorker(QThread):
    progress = pyqtSignal(int, int, str)   # done, total, phase
    finished_ok = pyqtSignal(object)       # updated AnalyzeResult
    failed = pyqtSignal(str)

    def __init__(self, cfg: SERStackConfig, analysis: AnalyzeResult, *, debayer: bool, to_rgb: bool):
        super().__init__()
        self.cfg = cfg
        self.analysis = analysis
        self.debayer = bool(debayer)
        self.to_rgb = bool(to_rgb)

    def run(self):
        try:
            def cb(done: int, total: int, phase: str):
                self.progress.emit(int(done), int(total), str(phase))

            from setiastro.saspro.ser_stacker import realign_ser
            out_analysis = realign_ser(
                self.cfg,
                self.analysis,
                debayer=self.debayer,
                to_rgb=self.to_rgb,
                bayer_pattern=getattr(self.cfg, "bayer_pattern", None),
                progress_cb=cb,
            )
            self.finished_ok.emit(out_analysis)
        except Exception as e:
            self.failed.emit(f"{e}\n\n{traceback.format_exc()}")

class _ExportAlignedWorker(QThread):
    progress = pyqtSignal(int, int, str)
    finished_ok = pyqtSignal(str)       # out_path
    failed = pyqtSignal(str)
    log_msg = pyqtSignal(str)

    def __init__(self, cfg: SERStackConfig, analysis: AnalyzeResult, out_path: str, *,
                 debayer: bool, frame_indices=None,
                 apply_field_rotation: bool = True,
                 apply_planet_derotation: bool = True,
                 apply_local_warp: bool = True):
        super().__init__()
        self.cfg = cfg
        self.analysis = analysis
        self.out_path = out_path
        self.debayer = bool(debayer)
        self.frame_indices = frame_indices
        self.apply_field_rotation = apply_field_rotation
        self.apply_planet_derotation = apply_planet_derotation
        self.apply_local_warp = apply_local_warp

    def run(self):
        try:
            from setiastro.saspro.ser_stacker import export_aligned_ser

            def cb(done: int, total: int, phase: str):
                self.progress.emit(int(done), int(total), str(phase))

            export_aligned_ser(
                self.cfg.source,
                self.out_path,
                self.analysis,
                roi=self.cfg.roi,
                debayer=self.debayer,
                to_rgb=False,
                bayer_pattern=getattr(self.cfg, "bayer_pattern", None),
                frame_indices=self.frame_indices,
                apply_field_rotation=self.apply_field_rotation,
                apply_planet_derotation=self.apply_planet_derotation,
                apply_local_warp=self.apply_local_warp,
                center_planet=bool(getattr(self.cfg, "center_on_planet", False)),
                progress_cb=cb,
                log_cb=lambda m: self.log_msg.emit(str(m)),
                **derotation_kwargs(self.cfg),
            )
            self.finished_ok.emit(self.out_path)
        except Exception as e:
            self.failed.emit(f"{e}\n\n{traceback.format_exc()}")
