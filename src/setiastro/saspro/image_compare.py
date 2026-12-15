# saspro/image_compare.py
#
# Copyright (c) Franklin Marek / SetiAstro (www.setiastro.com). GPLv3.
"""Image Compare — wipe two open images with a draggable before/after divider.

Pick any two open views (or drag a ⧉ tab onto either dropdown). Left of the red line
is Image A; right is Image B. Display-only: zoom, pan, and optional autostretch
never touch the pixel data.
"""
from __future__ import annotations

import numpy as np

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import (
    QComboBox, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget,
)

from setiastro.saspro.help_support import make_help_button
from setiastro.saspro.history_explorer import ComparisonSlider
from setiastro.saspro.view_drop import install_combo_view_drop, view_drop_hint
from setiastro.saspro.widgets.preview_zoom import PreviewZoomBar


def _doc_name(d) -> str:
    try:
        return d.display_name()
    except Exception:
        return "Untitled"


def _match_pair_for_display(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray, str | None]:
    """Return display arrays that share shape so ComparisonSlider can paint them.

    Same-size pairs pass through. Differing sizes are letterboxed onto a common
    canvas (centred, black fill) — display only. Differing channel counts are
    promoted to RGB when one side is mono.
    """
    a = np.asarray(a)
    b = np.asarray(b)
    note = None

    def _as_rgb(x: np.ndarray) -> np.ndarray:
        if x.ndim == 2:
            return np.stack([x, x, x], axis=-1)
        if x.ndim == 3 and x.shape[2] == 1:
            return np.repeat(x, 3, axis=2)
        return x

    if (a.ndim == 2) != (b.ndim == 2) or (
        a.ndim == 3 and b.ndim == 3 and a.shape[2] != b.shape[2]
    ):
        a, b = _as_rgb(a), _as_rgb(b)
        note = "channel"

    ha, wa = a.shape[:2]
    hb, wb = b.shape[:2]
    if (ha, wa) == (hb, wb):
        return a, b, note

    H, W = max(ha, hb), max(wa, wb)
    note = "size"

    def _pad(x: np.ndarray) -> np.ndarray:
        h, w = x.shape[:2]
        y0 = (H - h) // 2
        x0 = (W - w) // 2
        if x.ndim == 2:
            out = np.zeros((H, W), dtype=x.dtype)
            out[y0:y0 + h, x0:x0 + w] = x
        else:
            out = np.zeros((H, W, x.shape[2]), dtype=x.dtype)
            out[y0:y0 + h, x0:x0 + w] = x
        return out

    return _pad(a), _pad(b), note


class ImageCompareWindow(QWidget):
    """Standalone before/after wipe for any two open images."""

    def __init__(self, main_window, parent=None):
        super().__init__(parent or main_window)
        self.mw = main_window
        self.dm = (
            getattr(main_window, "doc_manager", None)
            or getattr(main_window, "docman", None)
            or getattr(main_window, "dm", None)
        )

        self.setWindowTitle(self.tr("Image Compare"))
        self.setWindowFlag(Qt.WindowType.Window, True)
        self.setMinimumSize(720, 520)
        self.resize(960, 700)

        root = QVBoxLayout(self)

        tip = QLabel(self.tr(
            "Left of the red line: Image A. Right: Image B.  •  "
            "Left-drag: move the line  •  "
            "Middle-drag or Space+left-drag: pan  •  "
            "Mouse wheel: zoom"
        ))
        tip.setWordWrap(True)
        root.addWidget(tip)

        pick = QHBoxLayout()
        self.cbA = QComboBox()
        self.cbB = QComboBox()
        tipA = self.tr("Image shown to the left of the divider. {0}").format(view_drop_hint())
        tipB = self.tr("Image shown to the right of the divider. {0}").format(view_drop_hint())
        self.cbA.setToolTip(tipA)
        self.cbB.setToolTip(tipB)
        self.cbA.setMinimumWidth(180)
        self.cbB.setMinimumWidth(180)
        pick.addWidget(QLabel(self.tr("Image A:")))
        pick.addWidget(self.cbA, 1)
        pick.addWidget(QLabel(self.tr("Image B:")))
        pick.addWidget(self.cbB, 1)

        self.btn_swap = QPushButton(self.tr("Swap A ↔ B"))
        self.btn_swap.setToolTip(self.tr("Exchange left and right images."))
        self.btn_swap.clicked.connect(self._swap)
        pick.addWidget(self.btn_swap)

        self.btn_refresh = QPushButton(self.tr("Refresh"))
        self.btn_refresh.setToolTip(self.tr(
            "Reload the pixel data from the selected views (after an edit in the main window)."))
        self.btn_refresh.clicked.connect(self._rebuild_compare)
        pick.addWidget(self.btn_refresh)
        root.addLayout(pick)

        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.status.setStyleSheet("color:#9a9a9a;")
        root.addWidget(self.status)

        # Placeholder until both images are chosen
        self._slider: ComparisonSlider | None = None
        self.zoom_bar: PreviewZoomBar | None = None
        self._slider_host = QVBoxLayout()
        root.addLayout(self._slider_host, 1)
        self._empty = QLabel(self.tr(
            "Open two images, then pick Image A and Image B above "
            "(or drag a view's ⧉ tab onto either dropdown)."))
        self._empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._empty.setWordWrap(True)
        self._slider_host.addWidget(self._empty, 1)

        self._controls = QHBoxLayout()
        b_st = QPushButton(self.tr("Toggle AutoStretch"))
        b_st.setToolTip(self.tr(
            "Brighten the display of both images. Display only; no pixels change."))
        b_st.clicked.connect(lambda: self._slider and self._slider.toggle_autostretch())
        self._controls.addStretch(1)
        self._controls.addWidget(b_st)
        root.addLayout(self._controls)

        from setiastro.saspro.shortcuts import ShortcutGrip
        grip_row = QHBoxLayout()
        grip_row.setContentsMargins(0, 0, 0, 0)
        grip_row.addWidget(ShortcutGrip("image_compare", self))
        grip_row.addStretch(1)
        grip_row.addWidget(make_help_button("image_compare", self))
        root.addLayout(grip_row)

        for cb in (self.cbA, self.cbB):
            install_combo_view_drop(cb, repopulate=self._refresh_docs)
            cb.currentIndexChanged.connect(self._rebuild_compare)

        self._docs_timer = QTimer(self)
        self._docs_timer.setSingleShot(True)
        self._docs_timer.setInterval(80)
        self._docs_timer.timeout.connect(self._refresh_docs)
        self._doc_hooks = None
        self._wire_doc_hooks()
        self._populate_docs()
        self._rebuild_compare()

    # ── documents ─────────────────────────────────────────────────────
    def _open_docs(self) -> list:
        if not self.dm:
            return []
        docs = []
        if hasattr(self.dm, "all_documents"):
            try:
                docs = list(self.dm.all_documents() or [])
            except Exception:
                docs = []
        if not docs:
            docs = list(getattr(self.dm, "_docs", []) or [])
        return [d for d in docs if getattr(d, "image", None) is not None]

    def _active_doc(self):
        if self.dm and hasattr(self.dm, "get_active_document"):
            try:
                return self.dm.get_active_document()
            except Exception:
                pass
        return None

    def _populate_docs(self):
        docs = self._open_docs()
        picks = {self.cbA: self.cbA.currentData(), self.cbB: self.cbB.currentData()}
        self.cbA.blockSignals(True)
        self.cbB.blockSignals(True)
        try:
            self.cbA.clear()
            self.cbB.clear()
            for d in docs:
                name = _doc_name(d)
                self.cbA.addItem(name, userData=d)
                self.cbB.addItem(name, userData=d)
        finally:
            self.cbA.blockSignals(False)
            self.cbB.blockSignals(False)

        # Restore previous picks when still open; else seed A=active, B=other.
        restored = False
        for cb, doc in picks.items():
            if doc is None:
                continue
            for i in range(cb.count()):
                if cb.itemData(i) is doc:
                    cb.blockSignals(True)
                    cb.setCurrentIndex(i)
                    cb.blockSignals(False)
                    restored = True
                    break
        if not restored and docs:
            act = self._active_doc()
            ia = docs.index(act) if act in docs else 0
            ib = 0 if len(docs) < 2 else (1 if ia == 0 else 0)
            self.cbA.blockSignals(True)
            self.cbB.blockSignals(True)
            self.cbA.setCurrentIndex(ia)
            self.cbB.setCurrentIndex(ib)
            self.cbA.blockSignals(False)
            self.cbB.blockSignals(False)

    def _refresh_docs(self, *_):
        self._populate_docs()
        self._rebuild_compare()

    def _schedule_docs_refresh(self, *_):
        self._docs_timer.start()

    def _wire_doc_hooks(self):
        if self.dm is None or self._doc_hooks is not None:
            return
        connected = False
        for sig_name in ("documentAdded", "documentRemoved"):
            sig = getattr(self.dm, sig_name, None)
            if sig is None:
                continue
            try:
                sig.connect(self._schedule_docs_refresh)
                connected = True
            except Exception:
                pass
        if connected:
            self._doc_hooks = self.dm
            self.destroyed.connect(self._drop_doc_hooks)

    def _drop_doc_hooks(self, *_):
        dm, self._doc_hooks = self._doc_hooks, None
        if dm is None:
            return
        self._docs_timer.stop()
        for sig_name in ("documentAdded", "documentRemoved"):
            sig = getattr(dm, sig_name, None)
            if sig is None:
                continue
            try:
                sig.disconnect(self._schedule_docs_refresh)
            except Exception:
                pass

    # ── compare ───────────────────────────────────────────────────────
    def _swap(self):
        ia, ib = self.cbA.currentIndex(), self.cbB.currentIndex()
        self.cbA.blockSignals(True)
        self.cbB.blockSignals(True)
        self.cbA.setCurrentIndex(ib)
        self.cbB.setCurrentIndex(ia)
        self.cbA.blockSignals(False)
        self.cbB.blockSignals(False)
        self._rebuild_compare()

    def _rebuild_compare(self, *_):
        A = self.cbA.currentData()
        B = self.cbB.currentData()
        imgA = getattr(A, "image", None) if A is not None else None
        imgB = getattr(B, "image", None) if B is not None else None

        if imgA is None or imgB is None:
            self.status.setText(self.tr("Pick two open images to compare."))
            self._show_empty()
            return

        if A is B:
            self.status.setText(self.tr(
                "Image A and Image B are the same view — pick two different images."))
            # Still show it; useful for checking stretch/display only.

        dispA, dispB, note = _match_pair_for_display(imgA, imgB)
        if note == "size":
            self.status.setText(self.tr(
                "A is {0}×{1} and B is {2}×{3} — letterboxed onto a common canvas for display only."
            ).format(imgA.shape[1], imgA.shape[0], imgB.shape[1], imgB.shape[0]))
        elif note == "channel":
            self.status.setText(self.tr(
                "One image is mono and the other is colour — both shown as RGB for comparison."))
        elif A is B:
            pass
        else:
            self.status.setText(self.tr(
                "Comparing {0} (left) with {1} (right)."
            ).format(_doc_name(A), _doc_name(B)))

        keep_stretch = bool(self._slider and self._slider.autostretch_on)
        keep_zoom = self._slider.zoom if self._slider else 1.0
        keep_pan = (self._slider.pan_x, self._slider.pan_y) if self._slider else (0.0, 0.0)
        keep_split = self._slider.slider_pos if self._slider else 0.5

        if self._slider is None:
            self._empty.hide()
            slider = self._slider = ComparisonSlider(dispA, dispB, parent=self)
            self._slider_host.addWidget(slider, 1)
            self.zoom_bar = PreviewZoomBar.insert(
                self, slider, position=(self._controls, 0), zoom_in=slider.zoom_in,
                zoom_out=slider.zoom_out, actual=lambda: slider.set_zoom(1.0),
                fit=slider.fit_to_view, scale=lambda: slider.zoom,
                pinch_zoom=lambda factor: slider.set_zoom(slider.zoom * factor),
                native_middle=True, auto_refit=False,
            )
        else:
            self._slider.set_images(dispA, dispB)

        self._slider.autostretch_on = keep_stretch
        if keep_stretch:
            self._slider._rebuild()
        self._slider.zoom = keep_zoom
        self._slider.pan_x, self._slider.pan_y = keep_pan
        self._slider.slider_pos = keep_split
        self._slider.update()
        self._slider.setFocus()

    def _show_empty(self):
        if self._slider is not None:
            self._controls.removeWidget(self.zoom_bar)
            self.zoom_bar.hide()
            self.zoom_bar.deleteLater()
            self.zoom_bar = None
            self._slider_host.removeWidget(self._slider)
            self._slider.hide()
            self._slider.deleteLater()
            self._slider = None
        self._empty.show()
