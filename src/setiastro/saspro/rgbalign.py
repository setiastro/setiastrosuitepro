#saspro/rgbalign.py
from __future__ import annotations

import os
import numpy as np

from PyQt6.QtCore import Qt, QThread, pyqtSignal, QEvent, QTimer, QCoreApplication
from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QComboBox, QCheckBox, QMessageBox, QProgressBar, QPlainTextEdit,
    QSpinBox, QDoubleSpinBox, QGridLayout, QWidget, QFileDialog
)
from PyQt6.QtGui import QImage, QPixmap, QMouseEvent, QCursor


from setiastro.saspro import astroalign
from setiastro.saspro.help_support import make_help_button
from setiastro.saspro.widgets.factory_reset import (
    make_reset_button, snapshot_controls, restore_controls)
from setiastro.saspro.thread_keeper import start_owned_thread, thread_running
from setiastro.saspro.widgets.action_prompt import Action, ask_action
from setiastro.saspro.sep_tiled import (
    ensure_pixstack, extract_small_first, waterfall_extract, STAR_LADDER,
)
import sep
sep.set_extract_pixstack(20000000)

import cv2

def _tr(text: str) -> str:
    return QCoreApplication.translate("RGBAlign", text)


from setiastro.saspro.tool_cores._rgb_align_engine import (   # noqa: E402
    RGBAligner, RGBAlignCancelled, _translate_channel, _planet_centroid, PolynomialTransform,
)


# ─────────────────────────────────────────────────────────────────────
# Worker
# ─────────────────────────────────────────────────────────────────────
class RGBAlignWorker(RGBAligner, QThread):
    """RGBAligner on a QThread, with signals for the dialog's progress UI."""
    progress = pyqtSignal(int, str)     # (percent, message)
    done = pyqtSignal(np.ndarray)       # aligned RGB image
    failed = pyqtSignal(str)
    cancelled = pyqtSignal()            # stopped on request; nothing to apply
    trial_done = pyqtSignal(str)        # Trial Detect report (trial=True runs)

    def __init__(self, img: np.ndarray, model: str, sep_sigma: float = 3.0,
                 planet_floor: float = 0.05, *, trial: bool = False):
        QThread.__init__(self)
        RGBAligner.__init__(self, img, model, sep_sigma, planet_floor, trial=trial)

    def _tr_progress(self, template: str) -> str:
        # literal tr() calls, so lupdate finds the strings (the engine passes the template)
        known = {
            "Preparing channels…": self.tr("Preparing channels…"),
            "Aligning Red → Green…": self.tr("Aligning Red → Green…"),
            "Red transform = {0}": self.tr("Red transform = {0}"),
            "Aligning Blue → Green…": self.tr("Aligning Blue → Green…"),
            "Blue transform = {0}": self.tr("Blue transform = {0}"),
            "Done.": self.tr("Done."),
            "Aligning {0} → Green: detecting stars at σ={1:g}…":
                self.tr("Aligning {0} → Green: detecting stars at σ={1:g}…"),
            "Aligning {0} → Green: detecting stars (SEP, σ waterfall to {1:g})…":
                self.tr("Aligning {0} → Green: detecting stars (SEP, σ waterfall to {1:g})…"),
        }
        return known.get(template, template)

    def _progress(self, pct: int, template: str, *args):
        msg = self._tr_progress(template)
        self.progress.emit(int(pct), msg.format(*args) if args else msg)

    def _interrupted(self) -> bool:
        return self.isInterruptionRequested()

    def run(self):
        if self.img is None or self.img.ndim != 3 or self.img.shape[2] < 3:
            self.failed.emit(self.tr("Image must be RGB (3 channels)."))
            return
        if astroalign is None and not self.trial:
            self.failed.emit(self.tr("astroalign is not available."))
            return

        try:
            if self.trial:
                self._progress(5, "Preparing channels…")
                R, G, B = self._channels()
                self._run_trial(R, G, B)
                return
            self.done.emit(self.align())
        except RGBAlignCancelled:
            self.cancelled.emit()
        except Exception as e:
            if self._cancel or self.isInterruptionRequested():
                self.cancelled.emit()
            else:
                self.failed.emit(str(e))


    def _run_trial(self, R, G, B):
        """Trial Detect: EDGE's star pairs for red and blue, reported, no warp."""
        H, W = G.shape[:2]
        self._stage_pct = 15
        self._pair_edge_points(R, G, (H, W), label="Red")
        self._check_cancel()
        self._stage_pct = 55
        self._pair_edge_points(B, G, (H, W), label="Blue")
        self.progress.emit(100, self.tr("Trial detect done."))
        self.trial_done.emit("\n".join(["[Trial detect: EDGE stars]"] + self.waterfall_lines()))

# Dialog
# ─────────────────────────────────────────────────────────────────────
class RGBAlignDialog(QDialog):
    def __init__(self, parent=None, document=None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("RGB Align"))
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
        self.parent = parent
        # document could be a view; try to unwrap
        self.doc_view = document
        self.doc = getattr(document, "document", document)
        self.image = getattr(self.doc, "image", None) if self.doc is not None else None

        lay = QVBoxLayout(self)
        lay.addWidget(QLabel(self.tr("Align R and B channels to G.\n"
                                     "Select model and run.")))

        hl = QHBoxLayout()
        lbl_model = QLabel(self.tr("Alignment model:"))
        hl.addWidget(lbl_model)
        self.model_combo = QComboBox()
        self.model_combo.addItems([
            "Planet Centroid (ADC)",   # NEW
            "EDGE",           # ← first, new default
            "Homography",
            "Affine",
            "Poly 3",
            "Poly 4",
        ])
        self.model_combo.setCurrentIndex(1)
        self.model_combo.setItemData(
            0,
            self.tr(
                "Planet Centroid (Atmospheric Dispersion)\n"
                "• Find planet disk in each channel\n"
                "• Compute centroid (moments)\n"
                "• Shift R and B so their centroids match G\n"
                "• Translation only (no warp), ideal for planets"
            ),
            Qt.ItemDataRole.ToolTipRole,
        )
        # tooltips for each mode
        self.model_combo.setItemData(
            1,
            self.tr(
                "EDGE (Edge-Detected Guided Estimator)\n"
                "• Find the same stars in both channels\n"
                "• Keep only outer-ring stars (ignore center)\n"
                "• Try homography first for corner CA\n"
                "• If homography fails → try affine\n"
                "• If that fails → fall back to astroalign"
            ),
            Qt.ItemDataRole.ToolTipRole,
        )
        self.model_combo.setItemData(
            2,
            self.tr("Standard homography from stars across the whole frame (good general-purpose choice)."),
            Qt.ItemDataRole.ToolTipRole,
        )
        self.model_combo.setItemData(
            3,
            self.tr("Affine (shift + scale + rotate + shear). Good when channels are mostly parallel."),
            Qt.ItemDataRole.ToolTipRole,
        )
        self.model_combo.setItemData(
            4,
            self.tr("Polynomial (order 3). Use when you have mild field distortion."),
            Qt.ItemDataRole.ToolTipRole,
        )
        self.model_combo.setItemData(
            5,
            self.tr("Polynomial (order 4). Use for stronger distortion, but needs more/better matches."),
            Qt.ItemDataRole.ToolTipRole,
        )
        model_tip = self.tr(
            "How Red and Blue are fitted onto Green. EDGE (default) fixes color fringes that are worst "
            "at the corners; Planet Centroid shifts a planet's disk. Open the list and hover an entry for details.")
        lbl_model.setToolTip(model_tip)
        self.model_combo.setToolTip(model_tip)
        hl.addWidget(self.model_combo)
        lay.addLayout(hl)

        # ── SEP controls ─────────────────────────
        sep_row = QHBoxLayout()
        lbl_sep = QLabel(self.tr("Lowest SEP sigma:"))
        sep_row.addWidget(lbl_sep)
        self.sep_spin = QSpinBox()
        self.sep_spin.setRange(1, 100)
        self.sep_spin.setValue(3)
        self.sep_spin.setToolTip(self.tr("Only matters when a frame has too few clean stars (under 40 pairs).\n"
                                         "EDGE then searches at σ = 100, 50, 20, 10, 5, 3 in turn until it finds enough.\n"
                                         "This is the lowest σ it may go to; a value below 3 adds one last step."))
        lbl_sep.setToolTip(self.sep_spin.toolTip())
        sep_row.addWidget(self.sep_spin)
        self.btn_trial_sep = QPushButton(self.tr("Trial detect stars"))
        self.btn_trial_sep.setToolTip(self.tr("Find EDGE's star pairs for red and blue against green without aligning:\n"
                                              "how many there are and how well one fit explains them."))
        self.btn_trial_sep.clicked.connect(self._trial_sep_detect)
        sep_row.addWidget(self.btn_trial_sep)
        # wrap in a widget so we can show/hide the whole row including its label
        self.sep_row_widget = QWidget()
        self.sep_row_widget.setLayout(sep_row)
        lay.addWidget(self.sep_row_widget)

        # ── Planet controls (planet centroid mode) ────────────────────────────
        from PyQt6.QtWidgets import QDoubleSpinBox
        planet_row = QHBoxLayout()
        lbl_floor = QLabel(self.tr("Signal floor (0..1):"))
        planet_row.addWidget(lbl_floor)
        self.planet_floor_spin = QDoubleSpinBox()
        self.planet_floor_spin.setRange(0.01, 0.50)
        self.planet_floor_spin.setSingleStep(0.01)
        self.planet_floor_spin.setDecimals(2)
        self.planet_floor_spin.setValue(0.05)
        self.planet_floor_spin.setToolTip(self.tr(
            "Pixels with normalised brightness above this value are considered\n"
            "part of the planet disc for centroid calculation.\n"
            "Lower = include more of the disc (better for dim limbs).\n"
            "Higher = ignore faint halo/noise (better for bright planets)."
        ))
        lbl_floor.setToolTip(self.planet_floor_spin.toolTip())
        planet_row.addWidget(self.planet_floor_spin)
        planet_row.addStretch(1)
        self.planet_row_widget = QWidget()
        self.planet_row_widget.setLayout(planet_row)
        lay.addWidget(self.planet_row_widget)

        self.chk_new_doc = QCheckBox(self.tr("Create new document (keep original)"))
        self.chk_new_doc.setChecked(True)
        self.chk_new_doc.setToolTip(self.tr(
            "On: the aligned result opens as a new image and this one is left as it is. "
            "Off: the result replaces this image (Undo brings it back)."))
        lay.addWidget(self.chk_new_doc)

        #sasprogress
        self.progress_label = QLabel(self.tr("Idle."))
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        lay.addWidget(self.progress_label)
        lay.addWidget(self.progress_bar)

        self.summary_box = QPlainTextEdit()
        self.summary_box.setReadOnly(True)
        self.summary_box.setPlaceholderText(self.tr("Transform summary will appear here…"))
        self.summary_box.setMinimumHeight(140)
        # optional: monospace
        self.summary_box.setStyleSheet("font-family: Consolas, 'Courier New', monospace; font-size: 11px;")
        lay.addWidget(self.summary_box)

        btns = QHBoxLayout()
        self.btn_run = QPushButton(self.tr("Align"))
        self.btn_run.setToolTip(self.tr(
            "Measure how far Red and Blue sit from Green with the chosen model, and warp them onto it. "
            "The transforms are listed in the box above."))

        self.btn_manual = QPushButton(self.tr("Manual…"))
        self.btn_manual.setToolTip(self.tr(
            "Line Red and Blue up with Green by hand, 1 pixel at a time, with a live preview. Good for a "
            "final touch-up or for a planet."))

        self.btn_manual.clicked.connect(self._open_manual)

        self.btn_cancel = QPushButton(self.tr("Cancel"))
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.setToolTip(self.tr("Stop the running alignment or trial detect. Nothing is applied."))
        self.btn_close = QPushButton(self.tr("Close"))
        self.btn_reset = make_reset_button(self)
        btns.addWidget(self.btn_run)
        btns.addWidget(self.btn_cancel)
        btns.addWidget(self.btn_manual)
        btns.addWidget(self.btn_reset)
        btns.addWidget(self.btn_close)
        btns.addStretch(1)
        lay.addLayout(btns)
        # Grip + help: their own row at the bottom
        from setiastro.saspro.shortcuts import ShortcutGrip
        grip_row = QHBoxLayout()
        grip_row.setContentsMargins(0, 0, 0, 0)
        grip_row.addWidget(ShortcutGrip("rgb_align", self))
        grip_row.addStretch(1)
        grip_row.addWidget(make_help_button("rgb_align", self))
        lay.addLayout(grip_row)

        self.btn_run.clicked.connect(self._start_align)
        self.btn_cancel.clicked.connect(self._cancel_align)
        self.btn_close.clicked.connect(self.close)
        self.btn_reset.clicked.connect(self._reset_to_factory)
        self.model_combo.currentIndexChanged.connect(self._update_mode_ui)
        self._update_mode_ui()   # set initial state

        self.worker: RGBAlignWorker | None = None
        self._closing_after_cancel = False
        self._cancel_requested = False
        self._factory = snapshot_controls(self)

    def _reset_to_factory(self):
        if self._busy():
            return
        restore_controls(self._factory)

    def _ensure_color_image(self) -> bool:
        """True when there is a color image to align. If not, offer the open
        color images (or one from disk) and switch this window to the one
        picked, so the step the user asked for carries on."""
        img = self.image
        if img is not None and img.ndim == 3 and img.shape[2] >= 3:
            return True
        colors = []                                     # (window title, view)
        mdi = getattr(self.parent, "mdi", None)
        if mdi is not None:
            for sw in mdi.subWindowList():
                view = sw.widget()
                im = getattr(getattr(view, "document", None), "image", None)
                if im is not None and getattr(im, "ndim", 0) == 3 and im.shape[2] >= 3:
                    colors.append((sw.windowTitle(), view))
        colors = colors[:6]
        text = (self.tr("RGB Align needs a color (3-channel) image, and this one has a "
                        "single channel.") if img is not None
                else self.tr("RGB Align has no image to work on: its image is no longer open."))
        actions = [Action(f"view{i}", self.tr("Use “{0}”").format(title),
                          "recommended" if len(colors) == 1 else "neutral",
                          self.tr("Switches RGB Align to this open color image, then carries on."))
                   for i, (title, _view) in enumerate(colors)]
        dm = getattr(self.parent, "docman", None) or getattr(self.parent, "doc_manager", None)
        if dm is not None and hasattr(dm, "open_path"):
            actions.append(Action(
                "open", self.tr("Open a Color Image…"), "neutral" if colors else "recommended",
                self.tr("Opens a color image from disk in SASpro and switches RGB Align to it.")))
        if not actions:
            QMessageBox.warning(self, self.tr("RGB Align"), text)
            return False
        choice = ask_action(self, self.tr("RGB Align"), text, actions, icon="info")
        if choice is None:
            return False
        if choice == "open":
            path, _ = QFileDialog.getOpenFileName(
                self, self.tr("Open a Color Image"), "",
                self.tr("Images (*.fits *.fit *.fts *.xisf *.tif *.tiff *.png *.jpg *.jpeg *.webp);;"
                        "All Files (*)"))
            if not path:
                return False
            try:
                target = dm.open_path(path)
            except Exception as e:
                QMessageBox.warning(self, self.tr("RGB Align"),
                                    self.tr("Could not open {0}:\n{1}").format(os.path.basename(path), e))
                return False
        else:
            target = colors[int(choice[4:])][1]
        self.doc_view = target
        self.doc = getattr(target, "document", target)
        self.image = getattr(self.doc, "image", None) if self.doc is not None else None
        return self._ensure_color_image()

    def _open_manual(self):
        if not self._ensure_color_image():
            return

        dlg = RGBAlignManualDialog(self, self.image, planet_roi=("planet" in self.model_combo.currentText().lower()))

        if dlg.exec() != QDialog.DialogCode.Accepted:
            return

        rdx, rdy, bdx, bdy = dlg.result_offsets()
        self.summary_box.setPlainText(self.tr(
            "[Manual Planetary]\n"
            "R shift: dx={0}, dy={1}\n"
            "B shift: dx={2}, dy={3}\n"
        ).format(rdx, rdy, bdx, bdy))

        # apply full-res
        img = self.image
        R = img[..., 0].astype(np.float32, copy=False)
        G = img[..., 1].astype(np.float32, copy=False)
        B = img[..., 2].astype(np.float32, copy=False)

        R2 = _translate_channel(R, rdx, rdy)
        B2 = _translate_channel(B, bdx, bdy)

        out = np.stack([R2, G, B2], axis=2)
        if out.dtype != img.dtype:
            out = out.astype(img.dtype, copy=False)

        # same create-new-doc logic you already use
        try:
            if self.chk_new_doc.isChecked():
                dm = getattr(self.parent, "docman", None)
                if dm is not None:
                    dm.open_array(out, {"display_name": "RGB Aligned (Manual)"}, title="RGB Aligned (Manual)")
                else:
                    if hasattr(self.doc, "apply_edit"):
                        self.doc.apply_edit(out, {"step_name": "RGB Align (Manual)"}, step_name="RGB Align (Manual)")
                    else:
                        self.doc.image = out
            else:
                if hasattr(self.doc, "apply_edit"):
                    self.doc.apply_edit(out, {"step_name": "RGB Align (Manual)"}, step_name="RGB Align (Manual)")
                else:
                    self.doc.image = out
        except Exception as e:
            QMessageBox.warning(self, self.tr("RGB Align"), self.tr("Manual aligned image created, but applying failed:\n{0}").format(e))

    def _update_mode_ui(self):
        """Show SEP controls for star-based modes, planet floor for planet mode."""
        is_planet = "planet" in self.model_combo.currentText().lower() \
                    or "centroid" in self.model_combo.currentText().lower() \
                    or "adc" in self.model_combo.currentText().lower()
 
        self.sep_row_widget.setVisible(not is_planet)
        self.planet_row_widget.setVisible(is_planet)


    def _trial_sep_detect(self):
        if self._busy():
            return
        if not self._ensure_color_image():
            return
        if sep is None:
            QMessageBox.warning(self, self.tr("RGB Align"), self.tr("python-sep is not available."))
            return
        # Same detection as Align, on a worker: it used to run on the GUI thread.
        self._launch(
            RGBAlignWorker(self.image, "edge-sep", sep_sigma=float(self.sep_spin.value()), trial=True),
            self.tr("Trial detection in progress…"),
        )

    # ---- run lifecycle (align and trial share it) ----
    def _busy(self) -> bool:
        return thread_running(self.worker)

    def _set_busy(self, busy: bool):
        for b in (self.btn_run, self.btn_trial_sep, self.btn_manual):
            b.setEnabled(not busy)
        self.btn_cancel.setEnabled(busy)
        self.btn_cancel.setText(self.tr("Cancel"))

    def _launch(self, worker: RGBAlignWorker, label: str):
        """Start a worker this dialog does not own (thread_keeper does), so closing
        or deleting the dialog mid-run can never destroy a running QThread."""
        self._cancel_requested = False
        self.progress_label.setText(label)
        self.progress_bar.setValue(0)
        worker.progress.connect(self._on_worker_progress)
        worker.done.connect(self._on_worker_done)
        worker.failed.connect(self._on_worker_failed)
        worker.cancelled.connect(self._on_worker_cancelled)
        worker.trial_done.connect(self._on_trial_done)
        worker.finished.connect(self._on_worker_finished)
        self.worker = worker
        self._set_busy(True)
        start_owned_thread(worker)

    def _cancel_align(self):
        w = self.worker
        if not thread_running(w):
            return
        self._cancel_requested = True
        try:
            w.cancel()
            w.requestInterruption()
        except RuntimeError:
            pass
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.setText(self.tr("Cancelling…"))
        self.progress_label.setText(self.tr("Cancelling…"))

    def _on_worker_cancelled(self):
        self.progress_bar.setValue(0)
        self.progress_label.setText(self.tr("Cancelled. Nothing was applied."))

    def _on_trial_done(self, report: str):
        self.summary_box.setPlainText(report)
        self.progress_label.setText(self.tr("Trial detect done: see the summary below."))

    def _on_worker_finished(self):
        self._set_busy(False)
        if self._closing_after_cancel:
            self._closing_after_cancel = False
            QTimer.singleShot(0, self.close)

    def closeEvent(self, e):
        if self._busy():
            # Stop the worker first; the window closes itself once it has stopped.
            self._closing_after_cancel = True
            self._cancel_align()
            e.ignore()
            return
        super().closeEvent(e)

    def reject(self):
        # Esc behaves like closing the window.
        if self._busy():
            self._closing_after_cancel = True
            self._cancel_align()
            return
        super().reject()


    def _start_align(self):
        if self._busy():
            return
        if not self._ensure_color_image():
            return
        if astroalign is None:
            QMessageBox.warning(self, self.tr("RGB Align"), self.tr("astroalign is not available."))
            return

        model = self._selected_model()
        sep_sigma = float(self.sep_spin.value())
        self.progress_label.setText(self.tr("Starting…"))
        self.progress_bar.setValue(0)
        is_planet = "planet" in self.model_combo.currentText().lower() \
                    or "centroid" in self.model_combo.currentText().lower() \
                    or "adc" in self.model_combo.currentText().lower()
        planet_floor = float(self.planet_floor_spin.value()) if is_planet else 0.05
        self._launch(RGBAlignWorker(
            self.image, model,
            sep_sigma=sep_sigma,
            planet_floor=planet_floor,
        ), self.tr("Starting…"))

    def _selected_model(self) -> str:
        txt = self.model_combo.currentText().lower()
        if "planet" in txt or "centroid" in txt or "adc" in txt:
            return "planet-centroid"
        if "edge" in txt:
            return "edge-sep"
        if "affine" in txt:
            return "affine"
        if "poly 3" in txt:
            return "poly3"
        if "poly 4" in txt:
            return "poly4"
        if "homography" in txt:
            return "homography"
        return "edge-sep"

    # slots
    def _on_worker_progress(self, pct: int, msg: str):
        self.progress_bar.setValue(pct)
        self.progress_label.setText(msg)

    def _on_worker_failed(self, err: str):
        self.btn_run.setEnabled(True)
        self.progress_bar.setValue(0)
        self.progress_label.setText(self.tr("Failed."))
        QMessageBox.critical(self, self.tr("RGB Align"), err)

    def _on_worker_done(self, out: np.ndarray):
        if self._cancel_requested:
            # Cancel was pressed after the last step: cancel still wins.
            self._on_worker_cancelled()
            return
        self.btn_run.setEnabled(True)
        self.progress_bar.setValue(100)
        self.progress_label.setText(self.tr("Applying…"))

        summary_lines = []
        w = self.worker  # type: ignore

        if w is not None:
            def _fmt_mat(M):
                return "\n".join(
                    ["    " + "  ".join(f"{v: .6f}" for v in row) for row in M]
                )

            def _spread_stats(pts, shape):
                if pts is None:
                    return "  points: 0"
                pts = np.asarray(pts, dtype=float)
                if pts.size == 0:
                    return "  points: 0"
                h, w_ = shape[:2]
                cx, cy = w_ * 0.5, h * 0.5
                if pts.ndim != 2 or pts.shape[1] != 2:
                    return f"  points: {len(pts)} (unusual shape {pts.shape})"
                r = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
                rmax = np.hypot(cx, cy)
                edge = r > (RGBAlignWorker.EDGE_FRAC * rmax)
                return (
                    f"  points: {len(pts)} "
                    f"(edge: {edge.sum()} ≥{RGBAlignWorker.EDGE_FRAC*100:.0f}%Rmax)"
                )

            h_img, w_img = self.image.shape[:2]

            # ── R → G ──
            if w.r_xform is not None:
                kind, X = w.r_xform
                summary_lines.append("Red → Green:")
                if w.r_pairs is not None and len(w.r_pairs) == 2:
                    summary_lines.append(_spread_stats(w.r_pairs[1], (h_img, w_img)))
                summary_lines.append(f"  model: {kind}")
                if kind == "translate":
                    dx, dy = X
                    summary_lines.append(f"  shift: dx={dx:.3f}, dy={dy:.3f}")                
                elif kind == "affine":
                    A = np.asarray(X, dtype=float).reshape(2, 3)
                    M = np.vstack([A, [0, 0, 1]])
                    summary_lines.append(_fmt_mat(M))
                elif kind == "homography":
                    Hm = np.asarray(X, dtype=float).reshape(3, 3)
                    summary_lines.append(_fmt_mat(Hm))
                else:
                    summary_lines.append("  (non-matrix; warp callable)")

            # ── B → G ──
            if w.b_xform is not None:
                kind, X = w.b_xform
                summary_lines.append("")
                summary_lines.append("Blue → Green:")
                if w.b_pairs is not None and len(w.b_pairs) == 2:
                    summary_lines.append(_spread_stats(w.b_pairs[1], (h_img, w_img)))
                summary_lines.append(f"  model: {kind}")
                if kind == "translate":
                    dx, dy = X
                    summary_lines.append(f"  shift: dx={dx:.3f}, dy={dy:.3f}")                
                elif kind == "affine":
                    A = np.asarray(X, dtype=float).reshape(2, 3)
                    M = np.vstack([A, [0, 0, 1]])
                    summary_lines.append(_fmt_mat(M))
                elif kind == "homography":
                    Hm = np.asarray(X, dtype=float).reshape(3, 3)
                    summary_lines.append(_fmt_mat(Hm))
                else:
                    summary_lines.append("  (non-matrix; warp callable)")

        found = list(w.waterfall_lines()) if w is not None else []
        if found:
            summary_lines = found + ([""] if summary_lines else []) + summary_lines
        summary_text = "\n".join(summary_lines) if summary_lines else "No transform info."
        self.summary_box.setPlainText(summary_text)

        if self.parent is not None and hasattr(self.parent, "_log") and callable(self.parent._log):
            self.parent._log("[RGB Align]\n" + summary_text)

        params = {"model": getattr(w, "model", "edge"), "sep_sigma": getattr(w, "sep_sigma", 3.0)}
        try:
            if self.chk_new_doc.isChecked():
                dm = getattr(self.parent, "docman", None)
                if dm is not None:
                    dm.open_array(out, {"display_name": "RGB Aligned"}, title="RGB Aligned")
                else:
                    _commit_in_place(self.doc, out, params)
            else:
                _commit_in_place(self.doc, out, params)

            self.progress_label.setText(self.tr("Done."))
        except Exception as e:
            self.progress_label.setText(self.tr("Apply failed."))
            QMessageBox.warning(self, self.tr("RGB Align"), self.tr("Aligned image created, but applying failed:\n{0}").format(e))





def align_rgb_array(img: np.ndarray, model: str = "edge-sep", sep_sigma: float = 3.0) -> np.ndarray:
    """
    Headless core: returns a new RGB image with R,B aligned to G.
    Raises RuntimeError on problems (the tool core raises ToolFailed, a RuntimeError).
    """
    from setiastro.saspro.tool_cores.rgb_align import core
    from setiastro.saspro.ops.tool_registry import ToolContext
    return core(img, {"model": model, "sep_sigma": sep_sigma}, ToolContext())


def _translate_progress(template: str) -> str:
    """The status-bar progress text in the worker's translation context (the strings are
    the literal tr() calls of RGBAlignWorker._tr_progress)."""
    from PyQt6.QtCore import QCoreApplication
    return QCoreApplication.translate("RGBAlignWorker", template)


class _CoreThread(QThread):
    """Runs a plain function off the GUI thread; `status` carries its progress text back."""
    status = pyqtSignal(str)

    def __init__(self, fn):
        super().__init__()
        self._fn = fn
        self.out = None
        self.err = None

    def run(self):
        try:
            self.out = self._fn(self.status.emit)
        except BaseException as e:      # noqa: BLE001 - reported to the waiting caller
            self.err = str(e) or type(e).__name__


def _align_rgb_off_gui(img: np.ndarray, model: str, sep_sigma: float, status=None) -> np.ndarray:
    """The RGB Align core on a worker thread, waited for with a local event loop.

    Shortcut and Function Bundle callers expect the result on return, but on the
    GUI thread SEP froze the window for the whole detection. Without a running
    QApplication (or off the GUI thread) this is a plain call of the core."""
    from PyQt6.QtCore import QCoreApplication, QEventLoop
    from setiastro.saspro.ops.tool_registry import ToolContext
    from setiastro.saspro.tool_cores.rgb_align import core

    preset = {"model": model, "sep_sigma": sep_sigma}
    app = QCoreApplication.instance()
    if app is None or QThread.currentThread() is not app.thread():
        return core(img, preset, ToolContext())
    if img is None or img.ndim != 3 or img.shape[2] < 3:
        raise RuntimeError("Image must be RGB (3 channels).")
    thread = _CoreThread(lambda emit: core(img, preset, ToolContext(
        settings={"status": emit, "translate": _translate_progress})))
    loop = QEventLoop()
    if callable(status):
        thread.status.connect(status)
    thread.finished.connect(loop.quit)
    start_owned_thread(thread)
    loop.exec()
    if thread.out is not None:
        return thread.out
    raise RuntimeError(thread.err or "RGB Align did not complete.")


def _commit_in_place(doc, out: np.ndarray, params: dict | None = None) -> None:
    """Replace the document's image with the aligned one: one undo step, "RGB Align"."""
    if hasattr(doc, "apply_edit"):
        from setiastro.saspro.ops.apply_result import apply_result
        from setiastro.saspro.tool_cores.rgb_align import SPEC, resolve_params
        # the edit carried only its step name before: no command_id / preset replay marker
        apply_result(doc, out, spec=SPEC, params=resolve_params(params), masked=False,
                     metadata={"step_name": "RGB Align"})
    else:
        doc.image = out


def run_rgb_align_headless(main_window, document, preset: dict | None = None, *, raise_errors: bool = False):
    """Align `document` in place. A failure shows a message box, or is raised with
    `raise_errors` (a script has to know that its step did not run)."""
    if document is None:
        from setiastro.saspro.widgets.action_prompt import offer_open_image
        offer_open_image(main_window, _tr("RGB Align"))
        return

    img = np.asarray(document.image)
    p = dict(preset or {})
    model = p.get("model", "edge").lower()
    sep_sigma = float(p.get("sep_sigma", 3.0))
    create_new = bool(p.get("new_doc", False))

    sb = getattr(main_window, "statusBar", None)
    if callable(sb):
        sb().showMessage(_tr("RGB Align ({0})…").format(model), 3000)

    try:
        out = _align_rgb_off_gui(
            img, model=model if model != "edge" else "edge-sep", sep_sigma=sep_sigma,
            status=(lambda m: sb().showMessage(_tr("RGB Align: {0}").format(m))) if callable(sb) else None,
        )
    except Exception as e:
        if raise_errors:
            raise
        QMessageBox.critical(main_window, _tr("RGB Align (headless)"), str(e))
        return

    params = {"model": model, "sep_sigma": sep_sigma}
    if create_new:
        dm = getattr(main_window, "docman", None)
        if dm is not None:
            dm.open_array(out, {"display_name": "RGB Aligned"}, title="RGB Aligned")
        else:
            # fallback to replace if we can't create new
            try:
                _commit_in_place(document, out, params)
            except Exception:
                document.image = out
    else:
        _commit_in_place(document, out, params)

    if callable(sb):
        sb().showMessage(_tr("RGB Align done."), 3000)



class RGBAlignManualDialog(QDialog):
    """
    Manual channel translation for ADC / dispersion.
    Adjust R and B offsets relative to G with 1px steps and live preview.
    """
    def __init__(self, parent=None, image: np.ndarray | None = None, planet_roi: bool = False):
        super().__init__(parent)
        self.setWindowTitle(self.tr("RGB Align — Manual (Planetary)"))
        self.setModal(True)

        self.image = np.asarray(image) if image is not None else None
        self._timer = None
        self._result = None  # (r_dx, r_dy, b_dx, b_dy)

        # offsets
        self.r_dx = 0
        self.r_dy = 0
        self.b_dx = 0
        self.b_dy = 0

        lay = QVBoxLayout(self)

        self.lbl = QLabel(self.tr("Nudge Red and Blue so they line up with Green (1 px steps)."))
        lay.addWidget(self.lbl)

        # preview label
        self.preview = QLabel()
        self.preview.setMinimumSize(420, 320)
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setStyleSheet("background:#111; border:1px solid #333;")
        lay.addWidget(self.preview)

        # controls grid
        row = QHBoxLayout()
        lay.addLayout(row)

        # controls
        row = QHBoxLayout()
        lay.addLayout(row)

        self.red_pad = OffsetPad(self.tr("Red offset (relative to Green):"))
        self.blue_pad = OffsetPad(self.tr("Blue offset (relative to Green):"))

        self.red_pad.changed.connect(self._on_change)
        self.blue_pad.changed.connect(self._on_change)

        row.addWidget(self.red_pad)
        row.addWidget(self.blue_pad)


        # buttons
        btns = QHBoxLayout()
        self.btn_reset = QPushButton(self.tr("Reset"))
        self.btn_apply = QPushButton(self.tr("Apply"))
        self.btn_close = QPushButton(self.tr("Close"))
        btns.addWidget(self.btn_reset)
        btns.addStretch(1)
        btns.addWidget(self.btn_apply)
        btns.addWidget(self.btn_close)
        lay.addLayout(btns)
        self.btn_reset.setToolTip(self.tr("Set both offsets back to 0."))
        self.btn_apply.setToolTip(self.tr(
            "Shift Red and Blue in the full image by these offsets. Create new document in the RGB Align "
            "window decides whether the original is kept."))

        self.btn_reset.clicked.connect(self._reset)
        self.btn_apply.clicked.connect(self._apply)
        self.btn_close.clicked.connect(self.reject)

        # build a reasonable ROI for preview (center crop)
        self._roi = None
        if self.image is not None and self.image.ndim == 3 and self.image.shape[2] >= 3:
            H, W = self.image.shape[:2]

            if planet_roi:
                # Use green channel to find the planet (most stable)
                c = _planet_centroid(self.image[..., 1])
                if c is not None:
                    cx, cy, area = c
                    # Estimate radius from area, then choose a padded ROI
                    r = max(32.0, np.sqrt(area / np.pi))
                    s = int(np.clip(r * 3.2, 160, 900))  # ROI size = ~3.2x radius
                    cx_i, cy_i = int(round(cx)), int(round(cy))
                else:
                    cx_i, cy_i = W // 2, H // 2
                    s = int(np.clip(min(H, W) * 0.45, 160, 900))
            else:
                cx_i, cy_i = W // 2, H // 2
                s = int(np.clip(min(H, W) * 0.45, 160, 900))

            x0 = max(0, cx_i - s // 2)
            y0 = max(0, cy_i - s // 2)
            x1 = min(W, x0 + s)
            y1 = min(H, y0 + s)
            self._roi = (x0, y0, x1, y1)


        # debounce timer
        from PyQt6.QtCore import QTimer
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._render_preview)
        if self._roi is not None:
            x0,y0,x1,y1 = self._roi
            self.lbl.setText(self.lbl.text() + self.tr("\nPreview ROI: x={0}:{1}, y={2}:{3}").format(x0, x1, y0, y1))
        self._render_preview()

    def result_offsets(self):
        return self._result

    def _on_change(self, *_):
        self._timer.start(60)

    def _reset(self):
        self.red_pad.reset()
        self.blue_pad.reset()

    def _apply(self):
        rdx, rdy = self.red_pad.offsets()
        bdx, bdy = self.blue_pad.offsets()
        self._result = (int(rdx), int(rdy), int(bdx), int(bdy))
        self.accept()

    def _render_preview(self):
        if self.image is None or self.image.ndim != 3 or self.image.shape[2] < 3:
            self.preview.setText(self.tr("No RGB image."))
            return

        x0, y0, x1, y1 = self._roi if self._roi is not None else (0, 0, self.image.shape[1], self.image.shape[0])
        crop = self.image[y0:y1, x0:x1, :3]

        R = crop[..., 0].astype(np.float32, copy=False)
        G = crop[..., 1].astype(np.float32, copy=False)
        B = crop[..., 2].astype(np.float32, copy=False)

        rdx, rdy = self.red_pad.offsets()
        bdx, bdy = self.blue_pad.offsets()

        R2 = _translate_channel(R, rdx, rdy)
        B2 = _translate_channel(B, bdx, bdy)

        out = np.stack([R2, G, B2], axis=2)

        # display: robust scale to uint8
        out8 = self._to_u8_preview(out)
        qimg = QImage(out8.data, out8.shape[1], out8.shape[0], out8.strides[0], QImage.Format.Format_RGB888)
        pix = QPixmap.fromImage(qimg).scaled(
            self.preview.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.preview.setPixmap(pix)

    @staticmethod
    def _to_u8_preview(rgb: np.ndarray) -> np.ndarray:
        x = rgb.astype(np.float32, copy=False)
        # percentile stretch per-channel, simple + robust
        out = np.empty_like(x, dtype=np.uint8)
        for c in range(3):
            ch = x[..., c]
            p1 = float(np.percentile(ch, 1.0))
            p99 = float(np.percentile(ch, 99.5))
            if p99 <= p1:
                out[..., c] = 0
            else:
                y = (ch - p1) * (255.0 / (p99 - p1))
                out[..., c] = np.clip(y, 0, 255).astype(np.uint8)
        return out

class OffsetPad(QWidget):
    changed = pyqtSignal(int, int)  # dx, dy

    def __init__(self, title: str, parent=None):
        super().__init__(parent)
        self._dx = 0
        self._dy = 0

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(4)

        hdr = QLabel(title)
        hdr.setStyleSheet("font-weight:600;")
        outer.addWidget(hdr)

        self.lbl = QLabel("dx=0  dy=0")
        self.lbl.setStyleSheet("color:#bbb;")
        outer.addWidget(self.lbl)

        grid = QGridLayout()
        grid.setSpacing(2)

        self.btn_up = QPushButton("↑")
        self.btn_dn = QPushButton("↓")
        self.btn_lt = QPushButton("←")
        self.btn_rt = QPushButton("→")
        self.btn_mid = QPushButton("⟲")  # reset

        for b in (self.btn_up, self.btn_dn, self.btn_lt, self.btn_rt, self.btn_mid):
            b.setFixedSize(34, 34)
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_up.setToolTip(self.tr("Move this channel up 1 pixel."))
        self.btn_dn.setToolTip(self.tr("Move this channel down 1 pixel."))
        self.btn_lt.setToolTip(self.tr("Move this channel left 1 pixel."))
        self.btn_rt.setToolTip(self.tr("Move this channel right 1 pixel."))
        self.btn_mid.setToolTip(self.tr("Set this channel's offset back to 0."))

        grid.addWidget(self.btn_up, 0, 1)
        grid.addWidget(self.btn_lt, 1, 0)
        grid.addWidget(self.btn_mid, 1, 1)
        grid.addWidget(self.btn_rt, 1, 2)
        grid.addWidget(self.btn_dn, 2, 1)

        outer.addLayout(grid)

        # connections
        self.btn_up.clicked.connect(lambda: self.nudge(0, -1))
        self.btn_dn.clicked.connect(lambda: self.nudge(0, +1))
        self.btn_lt.clicked.connect(lambda: self.nudge(-1, 0))
        self.btn_rt.clicked.connect(lambda: self.nudge(+1, 0))
        self.btn_mid.clicked.connect(self.reset)

    def set_offsets(self, dx: int, dy: int):
        self._dx = int(dx)
        self._dy = int(dy)
        self._update_label()
        self.changed.emit(self._dx, self._dy)

    def offsets(self):
        return (self._dx, self._dy)

    def reset(self):
        self.set_offsets(0, 0)

    def nudge(self, ddx: int, ddy: int, step: int = 1):
        self._dx += int(ddx) * int(step)
        self._dy += int(ddy) * int(step)
        self._update_label()
        self.changed.emit(self._dx, self._dy)

    def _update_label(self):
        self.lbl.setText(f"dx={self._dx:+d}  dy={self._dy:+d}")
