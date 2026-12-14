#saspro/abe.py — SASpro Automatic (Dynamic) Background Extraction (ADBE)
# -----------------------------------------------------------------------------
# This module migrates the SASv2 ABE functionality into SASpro with:
#   • Polynomial background model (degree 1–6)
#   • Optional RBF refinement stage (multiquadric) with smoothing
#   • Smart sample-point generation (borders, corners, quartiles) with
#     gradient-descent-to-dim-spot and bright-region avoidance
#   • User-drawn exclusion polygons directly on the preview (image-space)
#   • Non‑destructive preview, commit with undo, optional background doc
#   • Mono and RGB float workflows (expects [0..1] float domain internally)
# -----------------------------------------------------------------------------
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

# ---------------------------------------------------------------------------
# DEBUG: when True, an ADBE run with Multiscale Gradient Refinement enabled
# also pushes the raw median+k*MAD signal-protection mask to a new document,
# so you can eyeball exactly what the threshold is protecting (tune protect_k
# against it). Flip to False for normal use. Only affects the multiscale path.
# ---------------------------------------------------------------------------
DEBUG = False

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None

from PyQt6.QtCore import (Qt, QSize, QEvent, QPointF, QTimer, QSettings, QByteArray, QObject,
                          QThread, pyqtSignal)
from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QFormLayout, QGridLayout, QLabel, QSpinBox,
    QCheckBox, QPushButton, QScrollArea, QWidget, QMessageBox, QComboBox,
    QGroupBox, QApplication, QToolBar, QToolButton, QRadioButton, QDoubleSpinBox,
    QSlider, QProgressBar, QButtonGroup, QSplitter, QSizePolicy
)
from PyQt6.QtGui import QImage, QPixmap, QPainter, QColor, QPen, QIcon
from PyQt6 import sip

from scipy.interpolate import RBFInterpolator

from .doc_manager import ImageDocument
from setiastro.saspro.legacy.numba_utils import build_poly_terms, evaluate_polynomial
from .autostretch import autostretch as hard_autostretch
from .widgets.hold_preview import HoldPreview
from setiastro.saspro.color_space_manager import tag_qimage_with_working_color_space
from setiastro.saspro.widgets.themed_buttons import themed_toolbtn
from setiastro.saspro.abe_multiscale_gradient import multiscale_gradient_correct
from setiastro.saspro.thread_keeper import start_owned_thread
from setiastro.saspro.widgets.theme_colors import soft_text
from setiastro.saspro.widgets.guide_hint import point_at
from PyQt6.QtCore import QCoreApplication


def _tr(text: str) -> str:
    return QCoreApplication.translate("ABE", text)


# =============================================================================
#                         Headless ABE Core (poly + RBF)
# =============================================================================

from setiastro.saspro.abe_engine import (  # noqa: E402,F401  (moved: the Qt-free engine)
    _downsample_area, _MEDIAN_FAST_MIN, _MEDIAN_CHUNK, _abe_threads, _median_exact, _channel_planes, _stack_planes, _upscale_bg, _fit_poly_on_small, _divide_into_quartiles, _exclude_bright_regions, _to_luminance, _gradient_descent_to_dim_spot, _patch_p25_scores, _descend_seeds_lockstep, _generate_sample_points, _fit_rbf_on_small, _stretch_plane, _unstretch_plane, _legacy_stretch_unlinked, _legacy_unstretch_unlinked, _anchor_median_linear_rescale, _build_nodata_mask, abe_run, _scale_points_to_small,
)



def mtf_style_autostretch(image: np.ndarray, sigma: float = 3.0) -> np.ndarray:
    def stretch_channel(c):
        med = np.median(c); mad = np.median(np.abs(c - med))
        mad_std = mad * 1.4826
        mn, mx = float(c.min()), float(c.max())
        bp = max(mn, med - sigma * mad_std)
        wp = min(mx, med + 0.5*sigma * mad_std)
        if wp - bp <= 1e-8:
            return np.zeros_like(c, dtype=np.float32)
        out = (c - bp) / (wp - bp)
        return np.clip(out, 0.0, 1.0).astype(np.float32)

    if image.ndim == 2:
        return stretch_channel(image.astype(np.float32, copy=False))
    if image.ndim == 3 and image.shape[2] == 3:
        return np.stack([stretch_channel(image[..., i].astype(np.float32, copy=False))
                         for i in range(3)], axis=-1)
    raise ValueError("Unsupported image format for autostretch.")

# =============================================================================
#                                   UI Dialog
# =============================================================================

def _asfloat32(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x)                  # zero-copy view when possible
    return a if a.dtype == np.float32 else a.astype(np.float32, copy=False)


# -----------------------------------------------------------------------------
# Dialog work that runs on a worker thread. Everything here reads a snapshot
# taken on the GUI thread (no widget access), so Preview / Apply / the preview
# stretch never block the window. Results are identical to the old
# synchronous code -- the same calls in the same order.
# -----------------------------------------------------------------------------

def _source_float(src) -> np.ndarray | None:
    """ABEDialog._get_source_float on a captured image array."""
    src = np.asarray(src)
    if src is None or src.size == 0:
        return None
    if np.issubdtype(src.dtype, np.integer):
        scale = float(np.iinfo(src.dtype).max)
        return src.astype(np.float32) / scale
    # float path: preserve full range; abe_run() will normalize internally if needed
    return src.astype(np.float32, copy=False)


# ABE's mask blend (clipped to [0, 1]) lives in the tool core, shared with the headless run.
from setiastro.saspro.tool_cores.abe import _blend_mask_float   # noqa: E402


def _prescale_qimage(qimg: QImage, scale):
    """((sw, sh), scaled QImage) exactly as ABEDialog._update_preview_scaled
    would make it at `scale`, or None. Done on the worker so the GUI thread
    only turns it into a QPixmap."""
    if scale is None or qimg is None or qimg.isNull():
        return None
    sw = max(1, int(qimg.width() * scale))
    sh = max(1, int(qimg.height() * scale))
    scaled = qimg.scaled(sw, sh, Qt.AspectRatioMode.KeepAspectRatio,
                         Qt.TransformationMode.SmoothTransformation)
    return None if scaled.isNull() else ((sw, sh), scaled)


def _render_display_u8(src: np.ndarray, stretch: bool):
    """
    Float preview -> (uint8 backing buffer, tagged QImage). QImage is
    reentrant, so this runs on the worker; only the QPixmap is made on the GUI
    thread. Same autostretch call as before. Values are clipped to [0, 1]
    before the 8-bit cast, so out-of-range pixels no longer wrap around.
    """
    if stretch:
        disp = hard_autostretch(src, target_median=0.5, sigma=2,
                                linked=False, use_24bit=True)
        disp = np.asarray(disp, dtype=np.float32)
    else:
        disp = src

    if disp.ndim == 2 or (disp.ndim == 3 and disp.shape[2] == 1):
        mono = disp if disp.ndim == 2 else disp[..., 0]
        buf = np.ascontiguousarray((np.clip(mono, 0.0, 1.0) * 255.0).astype(np.uint8))
        h, w = buf.shape
        qimg = QImage(buf.data, w, h, w, QImage.Format.Format_Grayscale8)
    else:
        buf = np.ascontiguousarray((np.clip(disp, 0.0, 1.0) * 255.0).astype(np.uint8))
        h, w, _ = buf.shape
        qimg = QImage(buf.data, w, h, buf.strides[0], QImage.Format.Format_RGB888)
    qimg = tag_qimage_with_working_color_space(qimg)
    return buf, qimg


def _render_comparison(result, original, stretch):
    """(After, Before) display renders. Before is the original with its own
    display stretch, exactly as the preview showed it before processing."""
    after = _render_display_u8(result, stretch)
    if original is None:
        return after, None
    return after, _render_display_u8(np.clip(original, 0.0, 1.0), stretch)


def _abe_dialog_compute(imgf: np.ndarray, job: dict, progress=None, status=None,
                        log=None, cancelled=None):
    """
    The dialog's background run: tool_cores.abe.abe_compute (the same function the
    headless core is) with the job's settings, the exclusion mask and the structure /
    MAD outputs switched on. Only UI plumbing lives here: the settings come from `job`
    (a GUI-thread snapshot), status text goes to `status`, debug/log lines go to
    `log(kind, msg)`, and a cancelled job stops at the next checkpoint.

    progress -- status line used when `status` is None (a sync caller's checkpoint)
    status   -- status line that never raises (the job thread cancels through `cancelled`)

    Returns (corrected, bg, structure_map, mad_mask).
    """
    from setiastro.saspro.ops.tool_registry import ToolContext
    from setiastro.saspro.tool_cores.abe import abe_compute

    if status is None:
        status = progress
    p = job["abe"]
    params = {
        "degree": p["degree"], "samples": p["num_samples"], "downsample": p["downsample"],
        "patch": p["patch_size"], "rbf": p["use_rbf"], "rbf_smooth": p["rbf_smooth"],
        "correction_mode": p["correction_mode"], "seed": int(p["seed"]),
        "manual_points": p["manual_points"],
    }
    ms = job.get("ms")
    if ms is not None:
        params["multiscale"] = {
            "band_lo": ms["band_lo"], "band_hi": ms["band_hi"],
            "strength": float(ms["strength_pct"]) / 100.0,
            "disable_protect": bool(ms["disable_protect"]),
            "protect_k": ms["protect_k"], "protect_grow": ms["protect_grow"],
            "sigblur_px": ms["sigblur"], "smooth_px": ms["smooth"],
            "feather_pct": ms["feather_pct"], "include_residual": ms["residual"],
            "darkstar": ms["darkstar"], "channels": ms["channels"],
        }

    settings = {}
    if status is not None:
        settings["status"] = status
    if log is not None and job.get("dbg", False):
        settings["dbg_log"] = lambda msg: log("dbg", msg)
    tc = ToolContext(
        log=(lambda msg: log("log", msg)) if log is not None else (lambda msg: None),
        progress=lambda done, total: not (cancelled is not None and cancelled()),
        settings=settings,
        # The run's numbers, for the process console on Apply (_finish_apply).
        info={"pc_info": {}},
    )
    job["_info"] = tc.info["pc_info"]
    corrected = abe_compute(
        imgf, params, tc, exclusion_mask=job.get("excl"),
        want_structure=bool(job.get("want_structure", False)), want_debug=bool(DEBUG))
    return corrected, tc.info.get("background"), tc.info.get("structure_map"), tc.info.get("mad_mask")


from setiastro.saspro.console_lines import _describe_abe   # noqa: F401  (Qt-free, shared with the tool core)


def _abe_dialog_job(job: dict, progress, status, log, cancelled) -> dict:
    """One worker-thread job: 'display' (stretch the preview), 'preview' or 'apply'."""
    kind = job["kind"]
    if kind == "display":
        src = job["src"]
        if job.get("clip_source"):
            # First render of a document: the old _populate_initial_preview.
            src = np.clip(_asfloat32(_source_float(src)), 0.0, 1.0)
        (buf, qimg), before = _render_comparison(src, job.get("original"), job["stretch"])
        return {"kind": kind, "job": job, "src": src, "buf": buf, "qimg": qimg,
                "before": before, "pre": _prescale_qimage(qimg, job.get("view_scale"))}

    imgf = _source_float(job["src"])
    res = {"kind": kind, "job": job, "corrected": None, "bg": None,
           "structure": None, "mad": None}
    if imgf is None:
        return res
    cached = job.get("cached")
    if cached is not None:
        # Apply right after a Preview with the same settings on the same image:
        # that preview IS this result (the run is deterministic).
        corrected, bg, structure_map, mad_mask = cached
        status(_tr("Using the preview result…"))
    else:
        corrected, bg, structure_map, mad_mask = _abe_dialog_compute(
            imgf, job, progress, status, log, cancelled)
    res.update(corrected=corrected, bg=bg, structure=structure_map, mad=mad_mask,
               info=job.get("_info"))
    if corrected is None:
        return res

    if kind == "preview":
        show = bg if job["preview_bg"] else corrected
        # If previewing the corrected image, honor the active mask
        if not job["preview_bg"]:
            show = _blend_mask_float(show, imgf, job["mask"])
        progress(_tr("Rendering preview…"))
        res["show"] = show
        # The background model is a diagnostic view, not a result to compare.
        res["original"] = None if job["preview_bg"] else imgf
        (res["buf"], res["qimg"]), res["before"] = _render_comparison(
            show, res["original"], job["stretch"])
        res["pre"] = _prescale_qimage(res["qimg"], job.get("view_scale"))
    else:
        out = corrected
        src_img = np.asarray(job["src"])
        if out.ndim == 3 and out.shape[2] == 3 and (src_img.ndim == 2 or (src_img.ndim == 3 and src_img.shape[2] == 1)):
            out = out[..., 0]
        out_masked = _blend_mask_float(out, imgf, job["mask"])
        if cached is not None and np.may_share_memory(out_masked, corrected):
            # The document gets its own array, not the dialog's preview buffer.
            out_masked = out_masked.copy()
        res["out_masked"] = out_masked
    return res


from setiastro.saspro.tool_cores.abe import ABECancelled as _ABECancelled   # raised by abe_compute's checkpoints


class _ABEJobThread(QThread):
    """
    Runs one dialog job off the GUI thread. No parent; started through
    thread_keeper.start_owned_thread so the dialog can close mid-run without
    a running QThread ever being destroyed. Does not shadow QThread.finished.
    """
    progress = pyqtSignal(str)
    log = pyqtSignal(str, str)
    result = pyqtSignal(object)
    failed = pyqtSignal(int, str, str)
    ended = pyqtSignal(int)         # always the last thing run() does

    def __init__(self, job: dict, seq: int = 0):
        super().__init__(None)
        self._job = job
        self._cancel = False
        # Lets the dialog ignore a late signal from a job it already replaced:
        # a thread reports isRunning() False before its queued signals land.
        self.seq = int(seq)

    def cancel(self) -> None:
        self._cancel = True
        try:
            self.requestInterruption()
        except RuntimeError:
            pass

    def is_cancelled(self) -> bool:
        return self._cancel

    def _checkpoint(self, msg) -> None:
        if self._cancel:
            raise _ABECancelled()
        self.progress.emit(str(msg))

    def _status(self, msg) -> None:
        if not self._cancel:
            self.progress.emit(str(msg))

    def run(self) -> None:
        job, self._job = self._job, None
        try:
            try:
                res = _abe_dialog_job(job, self._checkpoint, self._status,
                                      self.log.emit, self.is_cancelled)
            except _ABECancelled:
                return
            except Exception as e:
                import traceback
                self.failed.emit(self.seq, str(e), traceback.format_exc())
                return
            if not self._cancel:
                res["seq"] = self.seq
                self.result.emit(res)
        finally:
            self.ended.emit(self.seq)


class _ProtectPreviewDialog(QDialog):
    """
    Live preview of the median + k*MAD signal-protection mask.

    Shows an autostretched, downsampled copy of the image with the protected
    pixels tinted (red overlay) so the user can see exactly what each k value
    catches. The slider is debounced so dragging stays smooth; the mask is
    rebuilt on a short timer after the last movement. OK returns the chosen k.
    """
    def __init__(self, parent, img_small: np.ndarray, *, k_init=3.0,
                 grow=6, blur_px=8.0, exclusion_overlay=None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Protection mask preview (median + k·MAD)"))
        self.setModal(True)
        self._img = np.clip(np.asarray(img_small, dtype=np.float32), 0.0, 1.0)
        # Hand-drawn exclusion region (1 inside drawn polygons), same HxW as the
        # preview image, composited in green. None if no polygons were drawn.
        self._excl = None
        if exclusion_overlay is not None:
            try:
                eo = np.asarray(exclusion_overlay, dtype=np.float32)
                if eo.shape[:2] == self._img.shape[:2]:
                    self._excl = np.clip(eo, 0.0, 1.0)
            except Exception:
                self._excl = None
        self._grow = int(grow)
        self._blur_px = float(blur_px)
        self._k = float(k_init)

        # Luminance for the mask + an autostretched RGB base for display.
        if self._img.ndim == 2:
            self._luma = self._img
            base = self._img
        elif self._img.ndim == 3 and self._img.shape[2] == 1:
            self._luma = self._img[..., 0]
            base = self._img[..., 0]
        else:
            self._luma = (0.2126 * self._img[..., 0] + 0.7152 * self._img[..., 1]
                          + 0.0722 * self._img[..., 2]).astype(np.float32)
            base = self._img
        try:
            disp = hard_autostretch(base, target_median=0.5, sigma=2,
                                    linked=False, use_24bit=True)
            disp = np.asarray(disp, dtype=np.float32)
        except Exception:
            disp = np.clip(base, 0.0, 1.0)
        if disp.ndim == 2:
            disp = np.repeat(disp[..., None], 3, axis=2)
        elif disp.ndim == 3 and disp.shape[2] == 1:
            disp = np.repeat(disp, 3, axis=2)
        self._disp8 = np.ascontiguousarray((np.clip(disp, 0, 1) * 255).astype(np.uint8))

        v = QVBoxLayout(self)
        self.lbl_img = QLabel(alignment=Qt.AlignmentFlag.AlignCenter)
        self.lbl_img.setMinimumSize(QSize(420, 300))
        v.addWidget(self.lbl_img, 1)

        row = QHBoxLayout()
        lbl_sld = QLabel(self.tr("Protect k (MAD):"))
        row.addWidget(lbl_sld)
        self.sld = QSlider(Qt.Orientation.Horizontal)
        tip = self.tr(
            "Pixels brighter than median + k × MAD (a noise measure) are protected, shown "
            "in red. Lower k protects more; higher k protects only the brightest cores. "
            "Range 1 to 20.")
        lbl_sld.setToolTip(tip)
        self.sld.setToolTip(tip)
        # 1.0 .. 20.0 in 0.1 steps. The ceiling was raised from 5.0 for
        # halo-dominated frames: when bright reflections stay well above the
        # sky even at k=5, raising k further is what lets protection respond.
        # Beyond ~20 the MAD-sigma framing stops being meaningful; use the
        # "Disable signal protection" switch in the main dialog instead.
        self.sld.setRange(10, 200)
        self.sld.setValue(int(round(self._k * 10)))
        self.sld.setSingleStep(1)
        self.sld.setPageStep(5)
        row.addWidget(self.sld, 1)
        self.lbl_k = QLabel(f"{self._k:.1f}")
        self.lbl_k.setMinimumWidth(32)
        row.addWidget(self.lbl_k)
        v.addLayout(row)

        self.lbl_stat = QLabel("")
        self.lbl_stat.setStyleSheet("color:#888; font-size:11px;")
        v.addWidget(self.lbl_stat)

        btns = QHBoxLayout()
        btns.addStretch(1)
        self.btn_ok = QPushButton(self.tr("Use this k"))
        self.btn_ok.setToolTip(self.tr(
            "Copy this k into Protect k in the ADBE window and close this preview."))
        self.btn_cancel = QPushButton(self.tr("Cancel"))
        self.btn_ok.clicked.connect(self.accept)
        self.btn_cancel.clicked.connect(self.reject)
        btns.addWidget(self.btn_ok); btns.addWidget(self.btn_cancel)
        v.addLayout(btns)

        # Debounce: rebuild the mask ~120 ms after the last slider movement.
        self._debounce = QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(120)
        self._debounce.timeout.connect(self._rebuild_mask)
        self.sld.valueChanged.connect(self._on_slider)

        self.resize(560, 460)
        self._rebuild_mask()   # initial render

    def selected_k(self) -> float:
        return self.sld.value() / 10.0

    def _on_slider(self, v):
        self.lbl_k.setText(f"{v/10.0:.1f}")
        self._debounce.start()   # restart the debounce window

    # ---- preview tunables (tweak these two) --------------------------------
    # How much lower than the chosen k the DISPLAYED threshold is drawn. The
    # applied mask is dilated+blurred so it covers more than the bare threshold;
    # showing k - this makes the red footprint read closer to reality. Does NOT
    # change the committed k (slider value / selected_k stay honest).
    PREVIEW_K_FUDGE = 1
    # Opacity of the red protection overlay, 0..1. ~0.9 = near-opaque.
    PREVIEW_OVERLAY_ALPHA = 0.90
    # ------------------------------------------------------------------------

    def _rebuild_mask(self):
        k = self.sld.value() / 10.0
        # Show the RAW median+k*MAD threshold (no dilate/blur): that's the part
        # k actually controls, so moving the slider gives obvious visual
        # feedback. The run-time dilate+blur is a fixed post-process and would
        # only wash out the k response here. The DISPLAYED threshold is nudged
        # down by PREVIEW_K_FUDGE so the footprint approximates the applied,
        # dilated+blurred coverage. Slider value / selected_k() stay honest.
        k_show = max(1.0, k - self.PREVIEW_K_FUDGE)
        med = float(np.median(self._luma))
        mad = float(np.median(np.abs(self._luma - med))) * 1.4826
        if mad <= 0:
            mad = 1e-6
        m = (self._luma > (med + k_show * mad)).astype(np.float32)
        m = np.clip(m, 0.0, 1.0)

        # Composite: base image with a near-opaque red tint where the MAD mask
        # is, then a green tint where the hand-drawn exclusion zones are (both
        # get protected at apply time; green distinguishes the drawn regions).
        out = self._disp8.astype(np.float32)
        alpha = float(self.PREVIEW_OVERLAY_ALPHA)
        a = m[..., None] * alpha
        red = np.array([230.0, 60.0, 60.0], dtype=np.float32)
        out = out * (1.0 - a) + red * a
        if self._excl is not None:
            ag = self._excl[..., None] * alpha
            green = np.array([60.0, 200.0, 90.0], dtype=np.float32)
            out = out * (1.0 - ag) + green * ag
        out = np.ascontiguousarray(np.clip(out, 0, 255).astype(np.uint8))

        h, w, _ = out.shape
        qimg = QImage(out.data, w, h, out.strides[0], QImage.Format.Format_RGB888)
        self._comp8 = out  # keep ref alive
        pm = QPixmap.fromImage(qimg)
        # fit to the label
        target = self.lbl_img.size()
        pm = pm.scaled(target, Qt.AspectRatioMode.KeepAspectRatio,
                       Qt.TransformationMode.SmoothTransformation)
        self.lbl_img.setPixmap(pm)

        frac = float(m.mean()) * 100.0
        if self._excl is not None:
            self.lbl_stat.setText(
                self.tr("k = {0:.1f}  →  {1:.1f}% protected by MAD (red). Drawn exclusions shown in green. Lower k protects more.").format(k, frac)
            )
        else:
            self.lbl_stat.setText(
                self.tr("k = {0:.1f}  →  {1:.1f}% of pixels protected (shown in red). Lower k protects more; higher k protects only the brightest cores.").format(k, frac)
            )

    def resizeEvent(self, e):
        super().resizeEvent(e)
        # Re-fit the current composite to the new label size.
        try:
            if getattr(self, "_comp8", None) is not None:
                out = self._comp8
                h, w, _ = out.shape
                qimg = QImage(out.data, w, h, out.strides[0], QImage.Format.Format_RGB888)
                pm = QPixmap.fromImage(qimg).scaled(
                    self.lbl_img.size(), Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation)
                self.lbl_img.setPixmap(pm)
        except Exception:
            pass


class ABEDialog(QDialog):
    """
    Non-destructive preview with polygon exclusions and optional RBF stage.
    Apply commits to the document image with undo. Optionally spawns a
    background document containing the extracted gradient.
    """
    def _make_collapsible(self, box: "QGroupBox", collapsed: bool = False,
                          settings_key: str | None = None):
        """
        Turn a QGroupBox into a collapsible section whose TITLE carries a
        disclosure triangle (▾ open / ▸ collapsed). Clicking the title bar
        toggles it; collapsing reclaims all of the group's vertical space so
        the controls column fits an HD monitor.

        Deliberately NOT a checkable groupbox — a checkbox would read as an
        enable/disable switch and mislead users into thinking they can turn
        the whole section off by unchecking it. A disclosure triangle is the
        universal "this only folds" affordance. The group's actual behaviour
        is never gated on fold state (Multiscale has its own 'Enable' box).

        settings_key: if given, the expanded/collapsed state is persisted to
        QSettings under "abe/collapse/<key>" and restored here, so the user's
        folding choices survive closing and reopening the dialog. `collapsed`
        is only the default used when no saved state exists yet.
        """
        # Remember the plain title; we prefix an arrow glyph that we flip.
        base_title = box.title()
        box._base_title = base_title           # stash for the toggler
        box._collapse_key = settings_key

        # Restore saved fold state if we have a key; else use the default.
        expanded_default = not collapsed
        if settings_key:
            saved = QSettings().value(f"abe/collapse/{settings_key}", None)
            if saved is not None:
                try:
                    expanded_default = (str(saved).lower() in ("1", "true", "yes"))
                except Exception:
                    pass
        box._expanded = expanded_default

        def _set_layout_visible(lay, visible):
            if lay is None:
                return
            for i in range(lay.count()):
                it = lay.itemAt(i)
                w = it.widget()
                if w is not None:
                    w.setVisible(visible)
                else:
                    _set_layout_visible(it.layout(), visible)

        def _apply(_box=box):
            exp = bool(_box._expanded)
            arrow = "\u25be " if exp else "\u25b8 "   # ▾ / ▸
            _box.setTitle(arrow + _box._base_title)
            _set_layout_visible(_box.layout(), exp)
            # Shrink to just the title bar when collapsed.
            _box.setMaximumHeight(16777215 if exp else _box.fontMetrics().height() + 18)

        def _toggle(_box=box):
            _box._expanded = not _box._expanded
            _apply(_box)
            key = getattr(_box, "_collapse_key", None)
            if key:
                try:
                    QSettings().setValue(f"abe/collapse/{key}", bool(_box._expanded))
                except Exception:
                    pass

        box._toggle_collapse = _toggle   # exposed for the event filter

        # Click anywhere in the title strip (top ~title-height band) toggles.
        class _TitleClickFilter(QObject):
            def __init__(self, gb):
                super().__init__(gb); self._gb = gb
            def eventFilter(self, obj, ev):
                if ev.type() == QEvent.Type.MouseButtonRelease:
                    # Only the title strip, so clicks on controls still work
                    # even though contents are hidden when collapsed.
                    title_h = self._gb.fontMetrics().height() + 10
                    try:
                        y = ev.position().toPoint().y()
                    except Exception:
                        y = ev.pos().y()
                    if y <= title_h:
                        self._gb._toggle_collapse()
                        return True
                return False

        filt = _TitleClickFilter(box)
        box.installEventFilter(filt)
        box._collapse_filter = filt   # retain against GC
        box.setCursor(Qt.CursorShape.PointingHandCursor)

        _apply(box)
        return box

    def __init__(self, parent, document: ImageDocument):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Automatic (Dynamic) Background Extraction (ADBE)"))

        # IMPORTANT: avoid “attached modal sheet” behavior on some Linux WMs
        self.setWindowFlag(Qt.WindowType.Window, True)
        import platform
        if platform.system() == "Darwin":
            self.setWindowFlag(Qt.WindowType.Tool, True)  
        # Non-modal: allow user to switch between images while dialog is open
        self.setWindowModality(Qt.WindowModality.NonModal)
        self.setModal(False)
        try:
            self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        except Exception:
            pass  # older PyQt6 versions

        self._main = parent
        self.doc = document
        self._manual_points: list[QPointF] = []
        # Points to seed on first show (set by open_abe_with_preset before show()).
        # Kept separate from _manual_points so _on_active_doc_changed's clear,
        # which can fire during the show sequence, cannot wipe them pre-seed.
        self._pending_manual_points = None

        self._connected_current_doc_changed = False
        if hasattr(self._main, "currentDocumentChanged"):
            try:
                self._main.currentDocumentChanged.connect(self._on_active_doc_changed)
                self._connected_current_doc_changed = True
            except Exception:
                self._connected_current_doc_changed = False

        self._preview_scale = 1.0
        self._preview_qimg = None
        self._last_preview = None  # backing ndarray for QImage lifetime
        self._overlay = None


        # image-space polygons: list[list[QPointF]] in ORIGINAL IMAGE COORDS
        self._polygons: list[list[QPointF]] = []
        self._drawing_poly: list[QPointF] | None = None
        # Loud exclusion-zone tracing (see _dbg). On while chasing the
        # intermittent "exclusion ignored" bug; flip to False to silence
        # all [ABE-EXCL] lines in one place.
        self._EXCL_DEBUG = False
        self._panning = False
        self._pan_last = None

        # Background jobs (see _ABEJobThread). Preview / Apply run one at a
        # time; a request made while one runs is queued, never dropped.
        self._job_thr = None            # running preview/apply thread
        self._job_kind = None           # "preview" | "apply"
        self._job_seq = 0               # seq of the current preview/apply job
        self._disp_seq = 0              # seq of the current display job
        self._thr_seq = 0
        self._pending_preview = False   # Preview clicked during a run
        self._pending_apply = None      # Apply snapshot waiting for a run
        self._abe_cache = None          # last preview result (Apply reuses it)
        self._disp_thr = None           # running preview-stretch thread
        self._disp_pending = False      # stretch requested while one ran
        self._src_gen = 0               # bumps whenever the preview source changes
        self._initial_src = None        # document image awaiting its first render
        self._comparison_source = None  # source of the most recent processed preview
        self._before_preview = None
        self._fitted_once = False
        self._preview_source_f01 = None 

        # ---------------- Controls ----------------
        self.sp_degree = QSpinBox(); self.sp_degree.setRange(0, 6); self.sp_degree.setValue(2)
        self.sp_samples = QSpinBox(); self.sp_samples.setRange(20, 10000); self.sp_samples.setSingleStep(20); self.sp_samples.setValue(120)
        self.sp_down = QSpinBox()
        self.sp_down.setRange(4, 32)  # minimum 2, not 1
        self.sp_down.setValue(8)
        self.sp_down.setToolTip(
            self.tr("The background is fitted on a copy of the image shrunk by this factor. "
            "Higher = faster; lower uses more memory and time, especially with RBF on. "
            "Default 8.")
        )
        self.sp_patch = QSpinBox(); self.sp_patch.setRange(5, 151); self.sp_patch.setSingleStep(2); self.sp_patch.setValue(15)
        self.chk_use_rbf = QCheckBox(self.tr("Enable RBF refinement (after polynomial)")); self.chk_use_rbf.setChecked(True)
        self.sp_rbf = QSpinBox(); self.sp_rbf.setRange(0, 1000); self.sp_rbf.setValue(100)  # shown as ×0.01 below
        self.sp_degree.setToolTip(self.tr(
            "Order of the smooth background surface. Higher follows more complex gradients "
            "but can absorb real nebulosity. 2 suits most images; 0 skips the polynomial "
            "and uses RBF only."))
        self.sp_samples.setToolTip(self.tr(
            "How many background sample points Auto mode places. More points follow the "
            "gradient more closely; fewer are faster. Not used in Manual mode."))
        self.sp_patch.setToolTip(self.tr(
            "Size of the square measured around each sample point (its median), in pixels "
            "of the shrunk copy. Larger ignores noise and faint stars better. Default 15."))
        self.chk_use_rbf.setToolTip(self.tr(
            "After the polynomial, fit a flexible surface to what is left, to remove "
            "irregular gradients a polynomial cannot follow. Slower. Turned on for you at "
            "degree 0."))
        self.sp_rbf.setToolTip(self.tr(
            "How loosely the RBF surface follows the sample points, in hundredths "
            "(100 = 1.0). Higher = smoother; lower follows local changes more closely. "
            "Default 100."))
        corr_box = QGroupBox(self.tr("Correction Mode"))
        corr_layout = QHBoxLayout(corr_box)
        self.radio_subtract = QRadioButton(self.tr("Subtract"))
        self.radio_divide   = QRadioButton(self.tr("Divide"))
        self.radio_subtract.setChecked(True)
        self.radio_subtract.setToolTip(
            self.tr("Subtract the background model from the image.\n"
            "Standard approach for most deep-sky data.")
        )
        self.radio_divide.setToolTip(
            self.tr("Divide the image by the background model (normalized to 1).\n"
            "Better for images with strong vignetting or multiplicative gradients.")
        )
        corr_layout.addWidget(self.radio_subtract)
        corr_layout.addWidget(self.radio_divide)
        corr_layout.addStretch(1)
        # --- Multiscale multiplicative-gradient refinement (dust motes,
        #     reflections, filter-edge shadows — things poly/RBF can't model) ---
        ms_box = QGroupBox(self.tr("Multiscale Gradient Refinement"))
        ms_layout = QFormLayout(ms_box)

        self.chk_ms_enable = QCheckBox(self.tr("Enable multiscale refinement"))
        self.chk_ms_enable.setChecked(False)
        self.chk_ms_enable.setToolTip(
            self.tr("After the normal background removal, run an extra pass that models\n"
            "SHARP-EDGED MULTIPLICATIVE defects — dust motes, internal reflections,\n"
            "filter-edge shadows — that polynomial/RBF fits cannot represent.\n\n"
            "Removes stars first (DarkStar) so they don't pollute the estimate,\n"
            "decomposes in log space, extracts the selected scale band as the\n"
            "gradient, and divides it out. Best run with Subtract mode above.")
        )
        ms_layout.addRow(self.chk_ms_enable)

        self.chk_ms_darkstar = QCheckBox(self.tr("Remove stars first (DarkStar)"))
        self.chk_ms_darkstar.setChecked(True)
        self.chk_ms_darkstar.setToolTip(
            self.tr("Run CosmicClarity DarkStar to get a starless image for estimating\n"
            "the gradient. Stars are kept in the final output — they just don't\n"
            "contaminate the gradient model. Strongly recommended.")
        )
        ms_layout.addRow(self.chk_ms_darkstar)

        # "Nuclear" escape hatch for frames the signal mask can't handle no
        # matter where k is set — bright halos / reflections / scatter that
        # out-sigma any reasonable threshold. When checked, protection is
        # bypassed entirely (equivalent to passing k = infinity): no pixels
        # are masked, no dilation, no inpaint, no blur. The gradient model
        # sees every pixel, including bright signal, so this will flatten
        # real nebulosity as well as the halos. Only use it when there is
        # no faint extended signal worth preserving — or when a drawn
        # exclusion region protects what you care about at apply time.
        self.chk_ms_disable_protect = QCheckBox(
            self.tr("Disable signal protection (treat all pixels as gradient)")
        )
        self.chk_ms_disable_protect.setChecked(False)
        self.chk_ms_disable_protect.setToolTip(
            self.tr("Bypass the median + k·MAD signal protection entirely. The gradient\n"
            "model then sees every pixel — stars, nebulosity, halos — and\n"
            "divides them all out.\n\n"
            "Use for halo-dominated frames where even Protect k = 20 can't catch\n"
            "the bright reflections, or when you've drawn exclusion polygons\n"
            "around anything you want preserved.\n\n"
            "WARNING: this WILL flatten real nebulosity and faint IFN. Draw\n"
            "exclusion polygons around any extended signal you want to keep,\n"
            "or leave this off and raise Protect k instead.")
        )
        ms_layout.addRow(self.chk_ms_disable_protect)

        self.sp_ms_band_lo = QSpinBox(); self.sp_ms_band_lo.setRange(0, 11); self.sp_ms_band_lo.setValue(6)
        self.sp_ms_band_hi = QSpinBox(); self.sp_ms_band_hi.setRange(0, 11); self.sp_ms_band_hi.setValue(8)
        self.sp_ms_band_lo.setToolTip(
            self.tr("First detail layer treated as gradient. Lower = finer structure.\n"
            "Dust motes / reflections / filter edges live in the mid-to-coarse\n"
            "layers. On a full-res frame, 6-8 is a good starting band; if your\n"
            "image is downscaled, shift the band 1-2 lower.")
        )
        self.sp_ms_band_hi.setToolTip(
            self.tr("Last detail layer (inclusive) treated as gradient. Higher = coarser.\n"
            "Raise toward 9-10 to also catch very broad filter-edge darkening.")
        )
        self.sp_ms_band_lo.setMaximumWidth(56)
        self.sp_ms_band_hi.setMaximumWidth(56)
        band_row = QHBoxLayout()
        band_row.setContentsMargins(0, 0, 0, 0)
        band_row.addWidget(self.sp_ms_band_lo)
        band_row.addWidget(QLabel(self.tr("to")))
        band_row.addWidget(self.sp_ms_band_hi)
        band_row.addStretch(1)
        band_wrap = QWidget(); band_wrap.setLayout(band_row)
        ms_layout.addRow(self.tr("Scale band:"), band_wrap)
        _lbl = ms_layout.labelForField(band_wrap)
        if _lbl is not None:
            _lbl.setToolTip(self.tr(
                "Which detail layers count as gradient, from the first number to the second. "
                "6 to 8 suits dust motes and reflections on a full-size image."))

        self.chk_ms_residual = QCheckBox(self.tr("Include coarsest residual"))
        self.chk_ms_residual.setChecked(False)
        self.chk_ms_residual.setToolTip(
            self.tr("Fold the coarsest (smooth) residual into the gradient too.\n"
            "Usually leave OFF — the smooth background is already handled by\n"
            "the poly/RBF stage above, and including it here risks double-\n"
            "correcting. Turn ON only if a broad multiplicative falloff remains.")
        )
        ms_layout.addRow(self.chk_ms_residual)

        self.sp_ms_strength = QSpinBox(); self.sp_ms_strength.setRange(0, 100); self.sp_ms_strength.setValue(100)
        self.sp_ms_strength.setSuffix(" %")
        self.sp_ms_strength.setMaximumWidth(80)
        self.sp_ms_strength.setToolTip(
            self.tr("Blend strength of the multiplicative correction.\n"
            "100% applies it fully; lower values ease it in if the full\n"
            "correction over-flattens real large-scale structure.")
        )

        self.sp_ms_protect = QDoubleSpinBox()
        # Ceiling raised from 5.0 → 20.0 for halo-dominated frames: bright
        # reflections can sit 20-30σ above the sky, where even k=5 still
        #sasprotects (and dilates+blurs) a huge disk around them. Values above
        # ~20 stop being meaningful in MAD-sigma units — use the "Disable
        # signal protection" checkbox above for that nuclear case.
        self.sp_ms_protect.setRange(1.0, 20.0)
        self.sp_ms_protect.setSingleStep(0.5)
        self.sp_ms_protect.setDecimals(1)
        self.sp_ms_protect.setValue(3.0)
        self.sp_ms_protect.setMaximumWidth(80)
        self.sp_ms_protect.setToolTip(
            self.tr("Signal-protection threshold: pixels brighter than\n"
            "    median + k · MAD\n"
            "are treated as signal (galaxies, nebulosity), masked out and\n"
            "inpainted so they are NOT modeled as gradient.\n\n"
            "k is in MAD-sigma units:\n"
            "  k = 1-2    protects aggressively — safest for faint signal\n"
            "  k = 3      balanced default\n"
            "  k = 4-5    protects only the brightest cores — lets more\n"
            "             extended structure into the gradient estimate\n"
            "  k = 6-20   needed on halo-dominated frames where bright\n"
            "             reflections stay above the sky at k = 5\n\n"
            "If even k = 20 still protects the halos you want removed,\n"
            "use the 'Disable signal protection' checkbox above.")
        )

        # Primary controls: Strength and Protect-k, two per row.
        ms_grid = QGridLayout()
        ms_grid.setContentsMargins(0, 0, 0, 0)
        ms_grid.setHorizontalSpacing(8)
        ms_grid.addWidget(QLabel(self.tr("Strength:")),     0, 0)
        ms_grid.addWidget(self.sp_ms_strength,              0, 1)
        ms_grid.addWidget(QLabel(self.tr("Protect k:")),    0, 2)
        ms_grid.addWidget(self.sp_ms_protect,               0, 3)
        ms_grid.setColumnStretch(4, 1)
        for _col, _w in ((0, self.sp_ms_strength), (2, self.sp_ms_protect)):
            _it = ms_grid.itemAtPosition(0, _col)
            if _it is not None and _it.widget() is not None:
                _it.widget().setToolTip(_w.toolTip())
        ms_grid_wrap = QWidget(); ms_grid_wrap.setLayout(ms_grid)
        ms_layout.addRow(ms_grid_wrap)

        self.btn_ms_preview_k = QPushButton(self.tr("Preview protection…"))
        self.btn_ms_preview_k.setToolTip(
            self.tr("Open a live preview of the median + k·MAD protection mask overlaid\n"
            "on a downsampled copy of the image. Drag the slider to see exactly\n"
            "what each k value protects, then apply it back to Protect k.")
        )
        self.btn_ms_preview_k.clicked.connect(self._open_protect_preview)
        ms_layout.addRow(self.btn_ms_preview_k)

        # --- Advanced (collapsed): the three blur knobs most users never touch.
        #     They act on three DIFFERENT things at three different stages:
        #       1. Signal mask blur  -> the median+k*MAD mask, before estimate
        #       2. Smooth gradient map -> the structure map, before dividing
        #       3. Exclusion feather -> the drawn exclusion mask, final composite
        self.sp_ms_sigblur = QSpinBox()
        self.sp_ms_sigblur.setRange(0, 50)
        self.sp_ms_sigblur.setValue(8)
        self.sp_ms_sigblur.setSuffix(" px")
        self.sp_ms_sigblur.setMaximumWidth(90)
        self.sp_ms_sigblur.setToolTip(
            self.tr("Blur applied to the median+k·MAD SIGNAL mask (after dilation),\n"
            "before the gradient is estimated. Softens the hard-edged detections\n"
            "so each star's full footprint is protected (not just its bright\n"
            "core) and the mask edges don't make the inpaint + pyramid ring into\n"
            "fake gradient.\n\n"
            "0 = off (hard mask). 8 px is a good default; raise it to spread the\n"
            "protection further around bright sources.")
        )

        self.sp_ms_smooth = QSpinBox()
        self.sp_ms_smooth.setRange(0, 10)
        self.sp_ms_smooth.setValue(2)
        self.sp_ms_smooth.setSuffix(" px")
        self.sp_ms_smooth.setMaximumWidth(90)
        self.sp_ms_smooth.setToolTip(
            self.tr("Blur applied to the gradient MAP (not the image) before it's\n"
            "divided out. A gradient is smooth by definition, so smoothing the\n"
            "map removes per-pixel noise the band picked up — which gets worse\n"
            "as the lower band number drops toward the fine, noise-dominated\n"
            "layers (3 and below). This strips noise from the correction while\n"
            "leaving your image's own detail untouched.\n\n"
            "0 = off. 2-3 px is a good default; raise it if a low band makes the\n"
            "background look smoothed or the exclusion area look noisy.")
        )

        self.sp_ms_feather = QSpinBox()
        self.sp_ms_feather.setRange(0, 50)
        self.sp_ms_feather.setValue(10)
        self.sp_ms_feather.setSuffix(" %")
        self.sp_ms_feather.setSpecialValueText(self.tr("Off (hard edge)"))
        self.sp_ms_feather.setMaximumWidth(140)
        self.sp_ms_feather.setToolTip(
            self.tr("Feather width for the EXCLUSION-AREA edge, as a PERCENTAGE of the\n"
            "image's short side — the Gaussian blur applied to the protect mask\n"
            "so a drawn exclusion dissolves into the corrected background with\n"
            "no hard line.\n\n"
            "Because it's a percentage, it feathers the same visual amount at\n"
            "any image size (10% ≈ 300 px on a 4500×3000 frame, ≈88 px on an\n"
            "880 px frame). 10% is a good default; lower for a tighter edge.\n"
            "0 = off (hard edge).")
        )

        # How many pixels each threshold hit is dilated out before blurring.
        # Lives here, not above, because it mostly matters for troubleshooting
        # halo-dominated frames: the previous hard-coded 6 iterations grew
        # each red blob ~6 px past where k alone caught it, so raising k
        # chased a target that `grow` kept enlarging. Dropping grow to 1-2
        # often fixes halo frames at a reasonable k; 0 uses the raw threshold.
        # Default stays at 6 for compatibility with the IFN-protecting case.
        self.sp_ms_grow = QSpinBox()
        self.sp_ms_grow.setRange(0, 50)
        self.sp_ms_grow.setValue(6)
        self.sp_ms_grow.setSuffix(" px")
        self.sp_ms_grow.setMaximumWidth(90)
        self.sp_ms_grow.setToolTip(
            self.tr("How far each threshold hit is DILATED outward (in pixels) before\n"
            "the signal mask is blurred. Dilation grows each star / signal\n"
            "detection to cover its full footprint — faint wings, not just the\n"
            "bright core.\n\n"
            "  0     use the raw median+k·MAD threshold with no growth\n"
            "  1-2   tight — good for halo-dominated frames where the mask\n"
            "        is otherwise too generous\n"
            "  6     default — covers typical star footprints\n"
            "  10+   very generous — protect extended structure around hits\n\n"
            "If raising Protect k isn't shrinking the protected region as\n"
            "much as you expect, this is why: each hit still grows outward\n"
            "by this many pixels regardless of k. Lower this first.")
        )

        # Opt-out from per-channel RGB gradient refinement. Default is Full
        # RGB (the fix for colour-selective gradients like bright-blue star
        # halos). Luma Only is the pre-fix behaviour: estimate the gradient
        # once from Rec.709 luminance and divide the same 2D map into R, G
        # and B. Keep it for the cases where per-channel is actually a step
        # backwards:
        #   1. Narrowband (SHO, HOO) where one channel is near-empty — the
        #      log of near-noise is unstable and per-channel can divide
        #      noise structure back into the result.
        #   2. Known-achromatic defects — dust motes, filter-edge shadows,
        #      baffle reflections. The gradient genuinely is wavelength-
        #      independent; luma makes one map with sqrt(3) better SNR.
        #   3. Speed-sensitive previews on huge frames (per-channel is 3x
        #      the inpaint + decompose cost).
        # The two sit next to each other in the Advanced section so the
        # choice is visible without crowding the main controls.
        self.radio_ms_rgb = QRadioButton(self.tr("Full RGB (per-channel)"))
        self.radio_ms_luma = QRadioButton(self.tr("Luma only"))
        self.radio_ms_rgb.setChecked(True)
        self.radio_ms_rgb.setToolTip(
            self.tr("Estimate the multiscale gradient per channel (R, G, B).\n"
            "Required to remove any colour-selective gradient — bright-blue\n"
            "star halos, red light-pollution cast, one-channel filter leaks.")
        )
        self.radio_ms_luma.setToolTip(
            self.tr("Estimate the gradient once from Rec.709 luminance and divide\n"
            "the same 2D map into R, G and B.\n\n"
            "Use for:\n"
            "  • narrowband data (SHO, HOO) where a near-empty channel\n"
            "    would amplify noise in per-channel mode\n"
            "  • achromatic defects (dust motes, filter edges, baffles) —\n"
            "    the gradient is the same shape in all three channels\n"
            "  • faster previews on very large frames (per-channel is 3x\n"
            "    the inpaint + decompose cost)\n\n"
            "Cannot remove colour-selective gradients — those need Full RGB.")
        )
        self._ms_channels_group = QButtonGroup(self)
        self._ms_channels_group.addButton(self.radio_ms_rgb)
        self._ms_channels_group.addButton(self.radio_ms_luma)

        ms_adv_grid = QGridLayout()
        ms_adv_grid.setContentsMargins(0, 0, 0, 0)
        ms_adv_grid.setHorizontalSpacing(8)
        #sasprotect grow sits at the top because it's the first thing to try when
        # k alone isn't shrinking the protected region (halo-dominated frames).
        ms_adv_grid.addWidget(QLabel(self.tr("Protect grow:")),        0, 0)
        ms_adv_grid.addWidget(self.sp_ms_grow,                         0, 1)
        ms_adv_grid.addWidget(QLabel(self.tr("Signal mask blur:")),    1, 0)
        ms_adv_grid.addWidget(self.sp_ms_sigblur,                      1, 1)
        ms_adv_grid.addWidget(QLabel(self.tr("Smooth gradient map:")), 2, 0)
        ms_adv_grid.addWidget(self.sp_ms_smooth,                       2, 1)
        ms_adv_grid.addWidget(QLabel(self.tr("Exclusion feather:")),   3, 0)
        ms_adv_grid.addWidget(self.sp_ms_feather,                      3, 1)
        # Refine mode goes last — this is the opt-out from per-channel RGB.
        # Default is Full RGB; narrowband + achromatic-defect users flip to
        # Luma. Two radios share one row via an HBox so the Advanced grid
        # stays two columns wide and the label aligns with the others.
        _ms_channels_row = QHBoxLayout()
        _ms_channels_row.setContentsMargins(0, 0, 0, 0)
        _ms_channels_row.setSpacing(10)
        _ms_channels_row.addWidget(self.radio_ms_rgb)
        _ms_channels_row.addWidget(self.radio_ms_luma)
        _ms_channels_row.addStretch(1)
        _ms_channels_wrap = QWidget(); _ms_channels_wrap.setLayout(_ms_channels_row)
        ms_adv_grid.addWidget(QLabel(self.tr("Refine mode:")),         4, 0)
        ms_adv_grid.addWidget(_ms_channels_wrap,                       4, 1)
        ms_adv_grid.setColumnStretch(2, 1)
        for _row, _tip in (
            (0, self.sp_ms_grow.toolTip()),
            (1, self.sp_ms_sigblur.toolTip()),
            (2, self.sp_ms_smooth.toolTip()),
            (3, self.sp_ms_feather.toolTip()),
            (4, self.tr("Full RGB estimates the gradient per channel, needed for colored "
                        "gradients. Luma only uses one map for all three channels: for "
                        "narrowband data, dust motes, or speed.")),
        ):
            _it = ms_adv_grid.itemAtPosition(_row, 0)
            if _it is not None and _it.widget() is not None:
                _it.widget().setToolTip(_tip)

        self._ms_adv_box = QGroupBox(self.tr("Advanced"))
        _ms_adv_lay = QVBoxLayout(self._ms_adv_box)
        _ms_adv_lay.setContentsMargins(8, 4, 8, 4)
        _ms_adv_wrap = QWidget(); _ms_adv_wrap.setLayout(ms_adv_grid)
        _ms_adv_lay.addWidget(_ms_adv_wrap)
        ms_layout.addRow(self._ms_adv_box)

        self.chk_make_bg_doc = QCheckBox(self.tr("Create background document")); self.chk_make_bg_doc.setChecked(False)
        self.chk_preview_bg   = QCheckBox(self.tr("Preview background instead of corrected")); self.chk_preview_bg.setChecked(False)
        self.chk_make_bg_doc.setToolTip(self.tr(
            "On Apply, also open the removed background model as a new image."))
        self.chk_preview_bg.setToolTip(self.tr(
            "Show the background model in the preview instead of the corrected image. "
            "Display only; Apply still corrects the image."))
        self.chk_make_structure_doc = QCheckBox(self.tr("Create multiscale structure document"))
        self.chk_make_structure_doc.setChecked(False)
        self.chk_make_structure_doc.setToolTip(
            self.tr("When Multiscale Gradient Refinement is on, also open the multiplicative\n"
            "STRUCTURE map it divided out (the mote/reflection/filter-edge gradient\n"
            "only — not the smooth poly/RBF background). Useful for troubleshooting:\n"
            "it shows exactly what the multiscale stage thinks the defect is. The\n"
            "regular 'Create background document' still gives the full combined\n"
            "background from the poly/RBF stage.")
        )
        self.cmb_sample_mode = QComboBox()
        self.cmb_sample_mode.addItems(["Auto", "Manual"])

        self.sp_seed = QSpinBox()
        self.sp_seed.setRange(-1, 99999)
        self.sp_seed.setValue(42)
        self.sp_seed.setSpecialValueText(self.tr("Random (no seed)"))
        self.sp_seed.setToolTip(
            self.tr("Random seed for sample point placement.\n"
            "-1 = non-deterministic (different each run).\n"
            "Any other value = fully reproducible results.")
        )

        # ── Place Points group ──────────────────────────────────────────
        gb_place = QGroupBox(self.tr("Place Sample Points"))
        place_layout = QVBoxLayout(gb_place)

        # Grid row
        grid_row = QHBoxLayout()
        self.btn_place_grid = QPushButton(self.tr("Place Grid"))
        self.btn_place_grid.setToolTip(
            self.tr("Fill the image with a regular N×N grid of sample points.\n"
            "Switches to Manual mode so you can add/remove points before running.")
        )
        self.sp_grid_size = QSpinBox()
        self.sp_grid_size.setRange(2, 50)
        self.sp_grid_size.setValue(10)
        self.sp_grid_size.setPrefix(self.tr("Grid: "))
        self.sp_grid_size.setSuffix("×" + str(self.sp_grid_size.value()))
        self.sp_grid_size.setToolTip(self.tr("Number of grid points along each axis (N×N total)"))
        self.sp_grid_size.valueChanged.connect(
            lambda v: self.sp_grid_size.setSuffix(f"×{v}")
        )
        self._grid_size_factory = self.sp_grid_size.value()   # for Reset to Defaults
        grid_row.addWidget(self.btn_place_grid)
        grid_row.addWidget(self.sp_grid_size)
        grid_row.addStretch(1)

        # Auto points row
        self.btn_place_auto = QPushButton(self.tr("Show Auto Points"))
        self.btn_place_auto.setToolTip(
            self.tr("Show the sample points Auto mode would pick, as editable points. "
            "Switches to Manual mode so you can add (left-click) or remove (right-click) "
            "points on the preview before running.")
        )

        place_layout.addLayout(grid_row)
        place_layout.addWidget(self.btn_place_auto)

        self.btn_clear_samples = QPushButton(self.tr("Clear Sample Points"))
        self.btn_clear_samples.clicked.connect(self._clear_manual_samples)

        self.btn_place_grid.clicked.connect(self._place_grid_points)
        self.btn_place_auto.clicked.connect(self._place_auto_points)

        # Preview area
        self.preview_label = QLabel(alignment=Qt.AlignmentFlag.AlignCenter)
        self.preview_label.setMinimumSize(QSize(480, 360))
        self.preview_label.setScaledContents(False)
        self.preview_label.setToolTip(self.tr("Hold Space to compare after rendering a preview."))
        self.preview_scroll = QScrollArea()
        self.preview_scroll.setWidgetResizable(False)
        self.preview_scroll.setWidget(self.preview_label)
        self.preview_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.preview_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)

        # Buttons
        self.btn_preview = QPushButton(self.tr("Preview"))
        self.btn_apply   = QPushButton(self.tr("Apply"))
        self.btn_close   = QPushButton(self.tr("Close"))
        self.btn_clear   = QPushButton(self.tr("Clear Exclusions"))
        # Reset all controls to their shipped defaults. Lives on the same row
        # as Clear Exclusions because both are destructive-ish housekeeping
        # buttons the user reaches for occasionally, not every run — keeping
        # them side-by-side and away from Preview/Apply reduces the chance of
        # a mis-click clobbering tuned settings mid-session.
        self.btn_reset   = QPushButton(self.tr("Reset to Defaults"))
        self.btn_reset.setToolTip(
            self.tr("Restore every ADBE control to its shipped default value "
            "(polynomial degree, sample count, multiscale refinement\n"
            "parameters, output options — everything on this dialog).\n"
            "Does NOT clear your drawn exclusion polygons; use "
            "'Clear Exclusions' for that.")
        )
        self.btn_preview.setToolTip(self.tr(
            "Compute the correction and show it in the preview without changing the image. "
            "Apply reuses this result if the settings have not changed."))
        self.btn_apply.setToolTip(self.tr(
            "Remove the background from the image as an undoable step, then close this window."))
        self.btn_clear.setToolTip(self.tr(
            "Remove every exclusion area (green outline) drawn on the preview."))
        self.btn_preview.clicked.connect(self._do_preview)
        self.btn_apply.clicked.connect(self._do_apply)
        self.btn_close.clicked.connect(self.close)
        self.btn_clear.clicked.connect(self._clear_polys)
        self.btn_reset.clicked.connect(self._reset_to_defaults)

        # Layout
        params = QFormLayout()
        params.addRow(self.tr("Polynomial degree:"), self.sp_degree)
        params.addRow(self.tr("# sample points:"),   self.sp_samples)
        params.addRow(self.tr("Downsample factor:"), self.sp_down)
        params.addRow(self.tr("Patch size (px):"),   self.sp_patch)
        params.addRow(self.tr("Sample mode:"), self.cmb_sample_mode)
        params.addRow(self.tr("Random seed:"), self.sp_seed)
        # ── Workflow note ───────────────────────────────────────────────
        note_lbl = QLabel(
            self.tr("💡 Tip: For best results with RGB data, combine R/G/B channels "
            "before running ADBE. Running ADBE on individual mono channels "
            "separately can cause color artifacts at saturated stars after combining.")
        )
        note_lbl.setWordWrap(True)
        note_lbl.setStyleSheet(
            "font-size: 10px; color: palette(window-text); "
            "background: palette(base); "
            "border: 1px solid palette(mid); "
            "border-radius: 3px; padding: 4px;"
        )

        rbf_box = QGroupBox(self.tr("RBF Refinement"))
        rbf_form = QFormLayout()
        rbf_form.addRow(self.chk_use_rbf)
        rbf_form.addRow(self.tr("Smooth (x0.01):"), self.sp_rbf)
        _lbl = rbf_form.labelForField(self.sp_rbf)
        if _lbl is not None:
            _lbl.setToolTip(self.sp_rbf.toolTip())
        rbf_box.setLayout(rbf_form)

        # Collapsible optional sections — folding these reclaims the vertical
        # space that was pushing the dialog past an HD monitor's height. The
        # two advanced/optional stages start collapsed; RBF (on by default)
        # starts expanded. The groups are also wrapped in a scroll area below
        # as a hard safety net.
        self._make_collapsible(gb_place, collapsed=False, settings_key="place")
        self._make_collapsible(rbf_box,  collapsed=False, settings_key="rbf")
        self._make_collapsible(corr_box, collapsed=True,  settings_key="correction")
        self._make_collapsible(ms_box,   collapsed=True,  settings_key="multiscale")
        if hasattr(self, "_ms_adv_box"):
            self._make_collapsible(self._ms_adv_box, collapsed=True,
                                   settings_key="multiscale_advanced")

        opts = QVBoxLayout()
        opts.addLayout(params)          # degree, samples, downsample, patch, sample mode
        opts.addWidget(note_lbl)
        opts.addWidget(gb_place)        # Place Grid / Show Auto Points — part of sampling setup
        opts.addWidget(self.btn_clear_samples)
        opts.addWidget(rbf_box)         # RBF refinement
        opts.addWidget(corr_box)
        opts.addWidget(ms_box)
        opts.addWidget(self.chk_make_bg_doc)
        opts.addWidget(self.chk_make_structure_doc)
        opts.addWidget(self.chk_preview_bg)

        # Housekeeping row — Clear Exclusions + Reset to Defaults — sits
        # ABOVE Preview/Apply by request. The common run flow is scroll down
        # → Preview → Apply, so Preview/Apply want to be the LAST buttons the
        # eye lands on; Clear/Reset are rarer and shouldn't be between
        # inspection controls and the fire button.
        housekeeping_row = QHBoxLayout()
        housekeeping_row.addWidget(self.btn_clear)
        housekeeping_row.addWidget(self.btn_reset)
        housekeeping_row.addStretch(1)
        opts.addLayout(housekeeping_row)

        # Preview / Apply — the "do the thing" row, kept together and placed
        # directly above the status label so progress/completion messages
        # appear right under the buttons that triggered them.
        action_row = QHBoxLayout()
        action_row.addWidget(self.btn_preview)
        action_row.addWidget(self.btn_apply)
        action_row.addStretch(1)
        opts.addLayout(action_row)

        # ▼ New status label
        self.status_label = QLabel(self.tr("Ready"))
        self.status_label.setWordWrap(True)
        opts.addWidget(self.status_label)

        opts.addStretch(1)

        # ── Drag-to-canvas grip (PI-style "new instance") ────────────────
        # After the final opts.addStretch(1) → pins to the lower-left corner.
        # Deferred import avoids an abe.py <-> shortcuts.py import cycle.
        from setiastro.saspro.shortcuts import PresetDragHandle
        from setiastro.saspro.help_support import make_help_button
        try:
            from setiastro.saspro.resources import abeicon_path
            _icon = QIcon(abeicon_path)
        except Exception:
            _icon = QIcon()

        drag_row = QHBoxLayout()
        drag_row.setContentsMargins(0, 0, 0, 0)
        self.preset_drag_handle = PresetDragHandle(
            "abe",
            self._abe_params,
            icon=_icon,
            tooltip=self.tr(
                "Drag to the canvas to create an ADBE shortcut\n"
                "with these exact settings.\n"
                "Drop directly on an image to apply them headlessly."
            ),
            parent=self,
        )
        drag_row.addWidget(self.preset_drag_handle)
        drag_row.addStretch(1)
        self.btn_help = make_help_button("abe", self)
        drag_row.addWidget(self.btn_help)
        opts.addLayout(drag_row)

        # ⬇️ Right-side stack: toolbar row ABOVE the preview. Wrapped in its
        # own QWidget so the main QSplitter below can treat it as one pane.
        right_container = QWidget()
        right = QVBoxLayout(right_container)
        right.setContentsMargins(0, 0, 0, 0)
        right.addLayout(self._build_toolbar())      # Zoom In / Out / Fit / Autostretch
        right.addWidget(self.preview_scroll, 1)     # Preview below the buttons
        # How to use the mouse on the preview; the text follows the sample
        # mode (set in _sample_mode_changed).
        self.lbl_preview_hint = QLabel()
        self.lbl_preview_hint.setWordWrap(True)
        soft_text(self.lbl_preview_hint)
        right.addWidget(self.lbl_preview_hint)

        # Wrap the controls column in a scroll area so that even fully expanded
        # it can never exceed the window height on a small display — the user
        # scrolls the controls instead of the dialog growing off-screen.
        opts_container = QWidget()
        opts_container.setLayout(opts)
        self._opts_scroll = QScrollArea()
        self._opts_scroll.setWidgetResizable(True)
        self._opts_scroll.setWidget(opts_container)
        self._opts_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        # Horizontal scroll bar needs to be ALLOWED now that the user can
        # drag the controls column NARROWER than the inner form. Previously
        # the column was fixed between 320-380 px so no horizontal overflow
        # was possible; with the splitter the user can go anywhere above the
        # minimum, and a long tooltip-driven row could still clip.
        self._opts_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self._opts_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        # Keep a sane minimum (narrower than 320 would clip spinboxes) but
        # DROP the hard maximum — that was the whole reason the user asked
        # for a splitter: when the vertical scrollbar appears it eats enough
        # width to cut off text in the collapsed-header labels and tooltips.
        # The splitter below starts the pane at the previous ~360 px width
        # so existing users see no immediate change, but can drag outward.
        self._opts_scroll.setMinimumWidth(280)

        # Replace the fixed QHBoxLayout with a QSplitter so the user can
        # drag the boundary between the controls column and the preview.
        # Rationale: when deeply-nested collapsibles expand, the controls
        # column grows a vertical scrollbar; that scrollbar steals pixels
        # from the inner form width and clips tooltips / long labels. With
        # a splitter the user can give the column a few more pixels on
        # demand instead of being stuck at the old 380 px ceiling.
        self._main_splitter = QSplitter(Qt.Orientation.Horizontal, self)
        self._main_splitter.addWidget(self._opts_scroll)
        self._main_splitter.addWidget(right_container)
        # Collapse-prevention: the preview pane can shrink to its minimum
        # but not vanish entirely (nobody wants a one-pixel preview column
        # from an accidental drag). The controls pane is already protected
        # by its own minimum width above.
        self._main_splitter.setCollapsible(0, False)
        self._main_splitter.setCollapsible(1, False)
        # Stretch factors: when the WINDOW is resized, the preview grows
        # and the controls stay roughly their current width. The user's
        # explicit drag is what moves the boundary.
        self._main_splitter.setStretchFactor(0, 0)
        self._main_splitter.setStretchFactor(1, 1)
        # Initial sizes match the pre-splitter default (~360 px controls,
        # the rest preview). Qt scales these to the actual window width,
        # so the ratio is what matters, not the absolute numbers.
        self._main_splitter.setSizes([360, 1000])
        # Make the handle visibly draggable — the default 1-px line is
        # almost invisible, and users typically don't discover splitters
        # they can't see. 6 px is wide enough for a comfortable grab.
        self._main_splitter.setHandleWidth(6)

        main = QHBoxLayout(self)
        main.setContentsMargins(0, 0, 0, 0)
        main.addWidget(self._main_splitter)

        self._load_settings()
        # the toolbar was built before the settings load: show the real state
        self.btn_autostr.setChecked(self._autostretch_on)
        if self._autostretch_on:
            self.btn_autostr.setToolTip(self.tr(
                "The preview is stretched (on). Click to turn it off. Display only; "
                "it does not change what is processed."))

        self._base_pixmap = None  # clean, scaled image with no overlays
        self.preview_scroll.viewport().installEventFilter(self)
        self.preview_label.installEventFilter(self)
        self._install_zoom_filters()
        self._comparison = HoldPreview(
            self, self.preview_scroll, self._show_before,
            lambda: self._before_preview is not None,
            surfaces=(self.preview_label,),
        )
        self._populate_initial_preview()
        self.sp_degree.valueChanged.connect(self._degree_changed) 
        self.sp_degree.valueChanged.connect(self._save_settings)
        self.sp_samples.valueChanged.connect(self._save_settings)
        self.sp_down.valueChanged.connect(self._save_settings)
        self.sp_patch.valueChanged.connect(self._save_settings)
        # The yellow sample squares are drawn at patch × downsample.
        self.sp_down.valueChanged.connect(lambda _v: self._redraw_overlay())
        self.sp_patch.valueChanged.connect(lambda _v: self._redraw_overlay())
        self.sp_seed.valueChanged.connect(self._save_settings)
        self.chk_use_rbf.toggled.connect(self._save_settings)
        self.sp_rbf.valueChanged.connect(self._save_settings)
        self.radio_subtract.toggled.connect(self._save_settings)
        self.radio_divide.toggled.connect(self._save_settings)
        self.chk_make_bg_doc.toggled.connect(self._save_settings)
        self.chk_make_structure_doc.toggled.connect(self._save_settings)
        self.chk_preview_bg.toggled.connect(self._save_settings)

        self._sample_mode_changed(self.cmb_sample_mode.currentText())
        # The form's row labels carry their field's tooltip too.
        for _w in (self.sp_degree, self.sp_samples, self.sp_down, self.sp_patch,
                   self.cmb_sample_mode, self.sp_seed):
            _lbl = params.labelForField(_w)
            if _lbl is not None:
                _lbl.setToolTip(_w.toolTip())

        self.cmb_sample_mode.currentTextChanged.connect(self._sample_mode_changed)
        self.cmb_sample_mode.currentTextChanged.connect(self._save_settings)

        # Multiscale refinement controls — persist on change
        if hasattr(self, "chk_ms_enable"):
            self.chk_ms_enable.toggled.connect(self._save_settings)
            self.chk_ms_darkstar.toggled.connect(self._save_settings)
            self.chk_ms_disable_protect.toggled.connect(self._save_settings)
            self.chk_ms_disable_protect.toggled.connect(self._protect_disabled_changed)
            self.sp_ms_band_lo.valueChanged.connect(self._save_settings)
            self.sp_ms_band_hi.valueChanged.connect(self._save_settings)
            self.chk_ms_residual.toggled.connect(self._save_settings)
            self.sp_ms_strength.valueChanged.connect(self._save_settings)
            self.sp_ms_protect.valueChanged.connect(self._save_settings)
            self.sp_ms_grow.valueChanged.connect(self._save_settings)
            self.sp_ms_smooth.valueChanged.connect(self._save_settings)
            self.sp_ms_feather.valueChanged.connect(self._save_settings)
            self.sp_ms_sigblur.valueChanged.connect(self._save_settings)
            # Refine mode (per-channel RGB vs luma-only). Only one radio
            # needs its signal connected — the two share a QButtonGroup, so
            # the other one's state is always the complement.
            self.radio_ms_rgb.toggled.connect(self._save_settings)

        # Apply initial enabled-state for protection controls (reflects
        # whatever _load_settings restored for chk_ms_disable_protect).
        if hasattr(self, "chk_ms_disable_protect"):
            self._protect_disabled_changed(self.chk_ms_disable_protect.isChecked())

    def _reset_to_defaults(self):
        """
        Restore every control on the dialog to its shipped default. The
        defaults mirror what _load_settings falls back to when a key is
        missing from QSettings — they are the authoritative "fresh install"
        values, not whatever happens to be in the user's registry right
        now.

        Approach: wipe every ``abe/…`` key out of QSettings and then call
        _load_settings. The getters there already encode every default; a
        second source of truth here would just drift. Confirms with the
        user first because this clobbers tuned multiscale params that may
        have taken a while to dial in.

        Does NOT clear drawn exclusion polygons (that is Clear Exclusions'
        job) or touch window geometry, so a reset doesn't yank the dialog
        back to a tiny default size while the user is working.

        Also left alone: manual sample points (user input -- with points
        placed, Sample mode stays Manual, since switching to Auto discards
        them), the preview autostretch and the sections' fold state (view
        preferences, not processing settings).
        """
        if self._job_kind == "apply" or self._pending_apply is not None:
            return                      # an Apply is running on these settings
        from setiastro.saspro.widgets.action_prompt import Action, ask_action
        reply = ask_action(
            self, self.tr("Reset ADBE to defaults?"),
            self.tr(
                "Reset every control on this dialog to its default value?\n\n"
                "This affects polynomial degree, sample count, RBF settings, "
                "correction mode, multiscale refinement, and output options.\n\n"
                "Your drawn exclusion polygons will NOT be cleared "
                "(use 'Clear Exclusions' for that), and the preview "
                "window size is unchanged."
            ),
            [Action("reset", self.tr("Reset to Defaults"), "risky",
                    self.tr("Your current settings are not kept."))],
            icon="question",
        )
        if reply != "reset":
            return

        s = QSettings()
        # Enumerate every abe/… key and remove it, so missing-key fallbacks
        # in _load_settings become the only source of values. Using remove()
        # on the group prefix clears nested keys in one shot.
        s.beginGroup("abe")
        for k in s.allKeys():
            if not k.startswith("collapse/"):   # fold state is a view preference
                s.remove(k)
        s.endGroup()
        s.sync()
        keep_stretch = getattr(self, "_autostretch_on", None)
        keep_manual = self._manual_mode() and bool(self._manual_points)
        manual_text = self.cmb_sample_mode.currentText()

        # Block the per-widget valueChanged/toggled signals during the
        # reload so we don't fire _save_settings 20 times (each write would
        # repopulate the key we just cleared with the DEFAULT, which is
        # harmless but wasteful) and so _protect_disabled_changed sees the
        # final state exactly once at the end.
        widgets_to_block = [
            getattr(self, name, None) for name in (
                "sp_degree", "sp_samples", "sp_down", "sp_patch",
                "cmb_sample_mode", "sp_seed",
                "chk_use_rbf", "sp_rbf",
                "radio_subtract", "radio_divide",
                "chk_make_bg_doc", "chk_make_structure_doc", "chk_preview_bg",
                "chk_ms_enable", "chk_ms_darkstar", "chk_ms_disable_protect",
                "sp_ms_band_lo", "sp_ms_band_hi", "chk_ms_residual",
                "sp_ms_strength", "sp_ms_protect", "sp_ms_grow",
                "sp_ms_smooth", "sp_ms_feather", "sp_ms_sigblur",
                "radio_ms_rgb", "radio_ms_luma",
            )
        ]
        prev_blocked = []
        for w in widgets_to_block:
            if w is None:
                continue
            try:
                prev_blocked.append((w, w.blockSignals(True)))
            except Exception:
                pass
        try:
            self._load_settings()
            if keep_stretch is not None:
                self._autostretch_on = keep_stretch
            if keep_manual:
                self.cmb_sample_mode.setCurrentText(manual_text)
            self.sp_grid_size.setValue(self._grid_size_factory)   # not persisted
            # Re-apply the sample-mode-dependent UI gating (clears or
            # restores manual points vs auto, etc.) that
            # _sample_mode_changed normally runs on text-changed.
            try:
                self._sample_mode_changed(self.cmb_sample_mode.currentText())
            except Exception:
                pass
            # Re-apply the protection-disabled greyout state based on the
            # just-reloaded (default: unchecked) checkbox.
            if hasattr(self, "_protect_disabled_changed") and \
                    hasattr(self, "chk_ms_disable_protect"):
                try:
                    self._protect_disabled_changed(
                        self.chk_ms_disable_protect.isChecked())
                except Exception:
                    pass
        finally:
            for w, was in prev_blocked:
                try:
                    w.blockSignals(was)
                except Exception:
                    pass

        # One canonical save at the end so the cleared keys get rewritten
        # with their default values and the next session loads them without
        # waiting for the first change.
        try:
            self._save_settings()
        except Exception:
            pass

        self._set_status(self.tr("Reset to defaults."))

    def _load_settings(self):
        s = QSettings()

        # Core ABE params
        self.sp_degree.setValue(int(s.value("abe/degree", 2)))
        self.sp_samples.setValue(int(s.value("abe/samples", 120)))
        self.sp_down.setValue(int(s.value("abe/downsample", 4)))
        self.sp_patch.setValue(int(s.value("abe/patch_size", 15)))
        sample_mode = str(s.value("abe/sample_mode", "Auto"))
        if self.cmb_sample_mode.findText(sample_mode) >= 0:
            self.cmb_sample_mode.setCurrentText(sample_mode)
        # RBF
        self.chk_use_rbf.setChecked(bool(s.value("abe/use_rbf", True, type=bool)))
        self.sp_rbf.setValue(int(s.value("abe/rbf_smooth_x100", 100)))
        divide = bool(s.value("abe/correction_divide", False, type=bool))
        if hasattr(self, "radio_divide"):
            self.radio_divide.setChecked(divide)
            self.radio_subtract.setChecked(not divide)

        if hasattr(self, "chk_ms_enable"):
            self.chk_ms_enable.setChecked(s.value("abe/ms_enable", False, type=bool))
            self.chk_ms_darkstar.setChecked(s.value("abe/ms_darkstar", True, type=bool))
            # Nuclear "disable protection" default is OFF — a user who turned
            # it on for one halo frame shouldn't quietly inherit it next
            # session on normal data, but if they explicitly saved it on, we
            # honour that.
            self.chk_ms_disable_protect.setChecked(
                s.value("abe/ms_disable_protect", False, type=bool)
            )
            self.sp_ms_band_lo.setValue(int(s.value("abe/ms_band_lo", 6)))
            self.sp_ms_band_hi.setValue(int(s.value("abe/ms_band_hi", 8)))
            self.chk_ms_residual.setChecked(s.value("abe/ms_residual", False, type=bool))
            self.sp_ms_strength.setValue(int(s.value("abe/ms_strength", 100)))
            self.sp_ms_protect.setValue(float(s.value("abe/ms_protect", 3.0)))
            #sasprotect_grow was previously hard-coded to 6. Default to that so
            # existing users see no behavioural change on upgrade.
            self.sp_ms_grow.setValue(int(s.value("abe/ms_grow", 6)))
            self.sp_ms_smooth.setValue(int(s.value("abe/ms_smooth", 2)))
            self.sp_ms_feather.setValue(int(s.value("abe/ms_feather", 10)))
            self.sp_ms_sigblur.setValue(int(s.value("abe/ms_sigblur", 8)))
            # Refine mode: "rgb" (default — per-channel, catches colour-
            # selective gradients) or "luma" (opt-out for narrowband and
            # achromatic defects). Stored as a string so the preset JSON
            # stays readable rather than a boolean nobody can decode later.
            _ms_ch = str(s.value("abe/ms_channels", "rgb")).strip().lower()
            if _ms_ch == "luma":
                self.radio_ms_luma.setChecked(True)
            else:
                self.radio_ms_rgb.setChecked(True)
        
        # Options
        self.chk_make_bg_doc.setChecked(bool(s.value("abe/make_bg_doc", False, type=bool)))
        self.chk_make_structure_doc.setChecked(bool(s.value("abe/make_structure_doc", False, type=bool)))
        self.chk_preview_bg.setChecked(bool(s.value("abe/preview_bg", False, type=bool)))
        self.sp_seed.setValue(int(s.value("abe/seed", 42)))

        # Optional preview prefs
        self._autostretch_on = bool(s.value("abe/preview_autostretch", True, type=bool))


    def _save_settings(self):
        s = QSettings()

        s.setValue("abe/degree", self.sp_degree.value())
        s.setValue("abe/samples", self.sp_samples.value())
        s.setValue("abe/downsample", self.sp_down.value())
        s.setValue("abe/patch_size", self.sp_patch.value())
        s.setValue("abe/sample_mode", self.cmb_sample_mode.currentText())
        s.setValue("abe/correction_divide", self.radio_divide.isChecked())
        if hasattr(self, "chk_ms_enable"):
            s.setValue("abe/ms_enable", self.chk_ms_enable.isChecked())
            s.setValue("abe/ms_darkstar", self.chk_ms_darkstar.isChecked())
            s.setValue("abe/ms_disable_protect", self.chk_ms_disable_protect.isChecked())
            s.setValue("abe/ms_band_lo", self.sp_ms_band_lo.value())
            s.setValue("abe/ms_band_hi", self.sp_ms_band_hi.value())
            s.setValue("abe/ms_residual", self.chk_ms_residual.isChecked())
            s.setValue("abe/ms_strength", self.sp_ms_strength.value())
            s.setValue("abe/ms_protect", self.sp_ms_protect.value())
            s.setValue("abe/ms_grow", self.sp_ms_grow.value())
            s.setValue("abe/ms_smooth", self.sp_ms_smooth.value())
            s.setValue("abe/ms_feather", self.sp_ms_feather.value())
            s.setValue("abe/ms_sigblur", self.sp_ms_sigblur.value())
            s.setValue("abe/ms_channels",
                       "luma" if self.radio_ms_luma.isChecked() else "rgb")
        s.setValue("abe/use_rbf", self.chk_use_rbf.isChecked())
        s.setValue("abe/rbf_smooth_x100", self.sp_rbf.value())
        s.setValue("abe/seed", self.sp_seed.value())
        s.setValue("abe/make_bg_doc", self.chk_make_bg_doc.isChecked())
        s.setValue("abe/make_structure_doc", self.chk_make_structure_doc.isChecked())
        s.setValue("abe/preview_bg", self.chk_preview_bg.isChecked())

        s.setValue("abe/preview_autostretch", bool(getattr(self, "_autostretch_on", False)))

    def _protect_disabled_changed(self, disabled: bool):
        """
        React to the "Disable signal protection" checkbox: grey out every
        control that only makes sense when the median+k·MAD mask is active,
        so the user is not left dragging a slider that silently does nothing.

        The disabled widgets keep their last values — the UI just reflects
        that _run_abe() is going to pass protect_k=inf, protect_grow=0 and
        protect_blur_px=0 instead of the UI values until the box is cleared
        again. The preview button is also disabled: with no mask, there is
        nothing to preview.
        """
        active = not bool(disabled)
        for w in (
            getattr(self, "sp_ms_protect", None),
            getattr(self, "sp_ms_grow", None),
            getattr(self, "sp_ms_sigblur", None),
            getattr(self, "btn_ms_preview_k", None),
        ):
            if w is not None:
                try:
                    w.setEnabled(active)
                except Exception:
                    pass
        # Give the user a line in the status strip so the state is obvious
        # even though three controls are now greyed. Only call when the
        # status label exists (not during __init__ before it is built).
        if hasattr(self, "status_label") and self.status_label is not None:
            if disabled:
                self._set_status(
                    self.tr("Signal protection DISABLED — all pixels, including stars "
                    "and nebulosity, will be treated as gradient.")
                )
            else:
                self._set_status(self.tr("Ready"))

    def _manual_mode(self) -> bool:
        return self.cmb_sample_mode.currentText().lower() == "manual"


    def _sample_mode_changed(self, _text: str):
        manual = self._manual_mode()

        if manual:
            # Switching to Manual: do NOT clear exclusion polygons. They are
            # apply-time protection (the drawn region is composited back from
            # the original in BOTH the polynomial and multiscale stages) and
            # stay valid no matter which sampling mode is active — the sampler
            # mode only governs how background sample POINTS are chosen, which
            # is orthogonal. The only things that should ever drop exclusions
            # are the explicit "Clear Exclusions" button and loading a
            # genuinely different image. Commit any half-drawn polygon first so
            # it isn't stranded, since in Manual mode left-click now places
            # sample points instead of extending the in-progress polygon.
            self._commit_pending_polygon()

        else:
            # Switching to Auto — clear manual sample points (Auto generates
            # its own). Exclusion polygons are left untouched.
            if self._manual_points:
                _log = getattr(self._main, "_log", None)
                if callable(_log):
                    _log(f"[ABE] _sample_mode_changed(Auto): CLEARING {len(self._manual_points)} pts")
                self._manual_points.clear()

        # In manual mode, # sample points is not used for fitting
        self.sp_samples.setEnabled(not manual)

        tip = self.tr(
            "Auto: ADBE places the sample points; draw exclusion areas on the preview to "
            "keep them off objects.\n"
            "Manual: you place them. Left-click the preview to add a point, right-click to "
            "remove the nearest one. Switching back to Auto discards them."
        )
        self.cmb_sample_mode.setToolTip(tip)
        if manual:
            hint = self.tr(
                "Manual sample mode: left-click on empty sky in the preview to add a sample "
                "point, right-click to remove the nearest one. Exclusion areas are drawn in "
                "Auto mode. Wheel zooms; middle-drag or Ctrl+left-drag pans.")
        else:
            hint = self.tr(
                "Left-drag on the preview to draw an exclusion area around a galaxy or nebula "
                "so no sample points land there; it closes when you release. Wheel zooms; "
                "middle-drag or Ctrl+left-drag pans.")
        if getattr(self, "lbl_preview_hint", None) is not None:
            self.lbl_preview_hint.setText(hint)
        self.preview_label.setToolTip(hint)
        self.btn_clear_samples.setEnabled(manual and len(self._manual_points) > 0)

        self._redraw_overlay()


    def _clear_manual_samples(self):
        self._manual_points.clear()
        self.btn_clear_samples.setEnabled(False)
        self._redraw_overlay()


    def _confirm_manual_points(self) -> bool:
        """
        Manual mode with no sample points: abe_run would quietly sample
        automatically instead. Say so and let the user choose. True = run
        (after switching to Auto); False = stop so points can be placed.
        """
        if not self._manual_mode() or self._manual_points:
            return True
        if getattr(self, "_pending_manual_points", None) is not None:
            return True             # a preset's points land in _snapshot_job
        from setiastro.saspro.widgets.action_prompt import Action, ask_action
        choice = ask_action(
            self, self.tr("No sample points"),
            self.tr("Sample mode is Manual, but no sample points are placed, so there is "
                    "nothing to fit the background to."),
            [Action("auto", self.tr("Switch to Auto and Run"), "recommended",
                    self.tr("ADBE places the sample points itself, then runs.")),
             Action("place", self.tr("Place Points"), "neutral",
                    self.tr("Shows where to click on the preview."))],
            icon="info")
        if choice == "auto":
            self.cmb_sample_mode.setCurrentText("Auto")
            return True
        if choice == "place":
            point_at(self.preview_scroll, self.tr(
                "Left-click empty sky in this preview to add a sample point; right-click "
                "removes the nearest one. Then click Preview or Apply again."))
        return False

    def _manual_points_array(self) -> np.ndarray | None:
        if not self._manual_points:
            return None
        pts = np.array([[int(round(p.x())), int(round(p.y()))] for p in self._manual_points], dtype=np.int32)
        return pts

    def seed_manual_points(self, pts) -> None:
        """
        Public: load manual sample points (full-image pixel coords) into the
        dialog, switch to Manual mode, and redraw so the yellow squares appear.

        Called from _after_show (step 5), AFTER render+fit have built the base
        pixmap. Robust to point shape: accepts [[x,y],...], [(x,y),...], an
        (N,2) array, or a flat [x0,y0,x1,y1,...]. Logs what it seeds instead of
        silently swallowing — a bare except here previously hid every failure.
        """
        log = getattr(self._main, "_log", None)
        try:
            if sip.isdeleted(self):
                return
        except Exception:
            return

        norm = []
        try:
            arr = np.asarray(pts, dtype=float)
            if arr.ndim == 2 and arr.shape[1] == 2:
                norm = [(float(x), float(y)) for x, y in arr]
            elif arr.ndim == 1 and arr.size >= 2 and arr.size % 2 == 0:
                arr = arr.reshape(-1, 2)
                norm = [(float(x), float(y)) for x, y in arr]
        except Exception as e:
            if callable(log):
                log(f"[ABE] seed_manual_points: could not parse points: {e!r}")
            norm = []

        if callable(log):
            log(f"[ABE] seed_manual_points: seeding {len(norm)} point(s)")

        if not norm:
            return

        self._manual_points = [QPointF(x, y) for x, y in norm]

        # Flip to Manual WITHOUT emitting currentTextChanged. Otherwise the
        # connected _sample_mode_changed slot runs against the freshly-seeded
        # list: its Auto branch clears _manual_points outright, and its Manual
        # branch clears polygons — either way it stomps the seed we just set.
        # blockSignals lets us set the combo silently; we then set sp_samples'
        # enabled state by hand (the one side effect we still want).
        if self.cmb_sample_mode.findText("Manual") >= 0:
            _blocked = self.cmb_sample_mode.blockSignals(True)
            try:
                self.cmb_sample_mode.setCurrentText("Manual")
            finally:
                self.cmb_sample_mode.blockSignals(_blocked)
            self.sp_samples.setEnabled(False)   # manual mode → # samples unused

        self.btn_clear_samples.setEnabled(len(self._manual_points) > 0)
        self._redraw_overlay()

    def _find_nearest_manual_point_index(self, img_pt: QPointF, max_dist_px: float = 20.0) -> int:
        if not self._manual_points:
            return -1

        best_idx = -1
        best_d2 = float("inf")
        x0, y0 = float(img_pt.x()), float(img_pt.y())

        for i, p in enumerate(self._manual_points):
            dx = float(p.x()) - x0
            dy = float(p.y()) - y0
            d2 = dx * dx + dy * dy
            if d2 < best_d2:
                best_d2 = d2
                best_idx = i

        if best_idx < 0:
            return -1

        return best_idx if best_d2 <= (max_dist_px * max_dist_px) else -1

    def _place_grid_points(self):
        """Generate a regular grid of sample points and switch to manual mode."""
        src = self._get_source_float()
        if src is None:
            return

        H, W = src.shape[:2]
        n = int(self.sp_grid_size.value())
        border = int(self.sp_patch.value()) // 2 + 2

        excl = self._build_exclusion_mask()

        xs = np.linspace(border, W - border - 1, n, dtype=int)
        ys = np.linspace(border, H - border - 1, n, dtype=int)

        new_pts = []
        for y in ys:
            for x in xs:
                # Skip points inside exclusion polygons
                if excl is not None and not excl[int(y), int(x)]:
                    continue
                new_pts.append(QPointF(float(x), float(y)))

        self._manual_points.clear()
        self._manual_points.extend(new_pts)

        # Switch to manual so user can edit
        self.cmb_sample_mode.setCurrentText("Manual")
        self.btn_clear_samples.setEnabled(len(self._manual_points) > 0)
        self._redraw_overlay()
        self._set_status(self.tr("Placed {0} grid points ({1}×{2}). Edit as needed.").format(len(new_pts), n, n))


    def _place_auto_points(self):
        """Run auto gradient-descent sampling and push results into manual points."""
        src = self._get_source_float()
        if src is None:
            return

        self._set_status(self.tr("Running auto sampling with gradient descent…"))
        QApplication.processEvents()

        dwn   = int(self.sp_down.value())
        npts  = int(self.sp_samples.value())
        patch = int(self.sp_patch.value())

        excl = self._build_exclusion_mask()

        # Downsample for speed (same as abe_run does)
        small = _downsample_area(src, dwn)
        mask_small = None
        if excl is not None:
            mask_small = _downsample_area(excl.astype(np.float32), dwn) >= 0.5

        # Run the same auto sampler used internally
        seed = int(self.sp_seed.value())
        rng = np.random.default_rng(seed if seed >= 0 else None)

        pts_small = _generate_sample_points(
            small,
            num_points=npts,
            exclusion_mask=mask_small,
            patch_size=patch,
            rng=rng,
        )

        if pts_small is None or len(pts_small) == 0:
            self._set_status(self.tr("Auto sampling found no valid points."))
            return

        # Scale back up to full image coords
        H, W = src.shape[:2]
        sh, sw = small.shape[:2]
        sx = W / max(1, sw)
        sy = H / max(1, sh)

        self._manual_points.clear()
        for x, y in pts_small:
            fx = float(np.clip(x * sx, 0, W - 1))
            fy = float(np.clip(y * sy, 0, H - 1))
            self._manual_points.append(QPointF(fx, fy))

        # Switch to manual so user can edit
        self.cmb_sample_mode.setCurrentText("Manual")
        self.btn_clear_samples.setEnabled(len(self._manual_points) > 0)
        self._redraw_overlay()
        self._set_status(
            self.tr("Placed {0} auto-sampled points. Right-click to remove, left-click to add.").format(len(self._manual_points))
        )

    def _post_init_fit_and_stretch(self) -> None:
        # No longer used — sequence moved entirely into showEvent
        pass

    def _dbg(self, msg: str) -> None:
        """
        Loud debug trace for the exclusion-zone pipeline. Writes to BOTH:
          - stdout (print, flushed) so it shows in the terminal/console the
            app was launched from, and
          - the main window's log panel (if present),
        so the message is visible no matter where the user is looking.

        Prefixed [ABE-EXCL] so the whole exclusion path can be grepped out of
        a busy log. Kept deliberately chatty while we chase the intermittent
        "exclusion ignored" bug; gate on _EXCL_DEBUG so it can be silenced
        later with one flag instead of deleting call sites.
        """
        if not getattr(self, "_EXCL_DEBUG", True):
            return
        line = f"[ABE-EXCL] {msg}"
        try:
            print(line, flush=True)
        except Exception:
            pass
        try:
            _log = getattr(self._main, "_log", None)
            if callable(_log):
                _log(line)
        except Exception:
            pass

    def _set_status(self, text: str) -> None:
        try:
            lbl = getattr(self, "status_label", None)
            if lbl is None:
                return
            # Guard against wrapped C++ object deleted (dialog partially destroyed)
            from PyQt6 import sip
            if sip.isdeleted(lbl):
                return
            lbl.setText(text)
            # Paint just the label. The old processEvents() here re-entered
            # the event loop from inside a running slot; the heavy work is on
            # worker threads now, so there is nothing left to pump for.
            lbl.repaint()
        except RuntimeError:
            pass

    def _build_toolbar(self):
        """
        Toolbar row: Zoom In, Zoom Out, Fit, Autostretch.
        """
        bar = QHBoxLayout()
        bar.setContentsMargins(0, 0, 0, 0)
        bar.setSpacing(6)

        self.btn_zoom_in  = themed_toolbtn("zoom-in", self.tr("Zoom In"))
        self.btn_zoom_out = themed_toolbtn("zoom-out", self.tr("Zoom Out"))
        self.btn_fit      = themed_toolbtn("zoom-fit-best", self.tr("Fit to Preview"))

        # Use a plain QToolButton so it is always visible even if the theme icon is missing.
        self.btn_autostr = QToolButton(self)
        self.btn_autostr.setText(self.tr("AutoStretch"))
        self.btn_autostr.setCheckable(True)
        self.btn_autostr.setChecked(bool(getattr(self, "_autostretch_on", False)))
        self.btn_autostr.setToolTip(self.tr(
            "Stretch the preview so faint gradients are visible. Display only; it does "
            "not change what is processed."))
        self.btn_autostr.setMinimumHeight(24)
        self.btn_autostr.setMinimumWidth(44)

        self.btn_zoom_in.clicked.connect(self.zoom_in)
        self.btn_zoom_out.clicked.connect(self.zoom_out)
        self.btn_fit.clicked.connect(self.fit_to_preview)
        self.btn_autostr.clicked.connect(self.autostretch_preview)

        # Keep all toolbar buttons together on the left
        bar.addWidget(self.btn_zoom_in)
        bar.addWidget(self.btn_zoom_out)
        bar.addWidget(self.btn_fit)
        bar.addWidget(self.btn_autostr)
        bar.addStretch(1)

        return bar

    # ----- active document change -----
    def _on_active_doc_changed(self, doc):
        if doc is None or getattr(doc, "image", None) is None:
            return

        # CRITICAL: only reset drawn state when the active document actually
        # changes to a DIFFERENT one. The main window re-emits
        # currentDocumentChanged on window activation / focus churn — notably
        # when a modal child dialog opens and then closes (the protection
        # preview and its "computing…" splash) — carrying the SAME document.
        # Without this guard that spurious re-fire wiped the user's exclusion
        # polygons between drawing them and pressing Apply: the exact
        # "draw zones → open protection preview → close it → Apply → zones
        # ignored" bug. Re-activating the current document must be a no-op so
        # drawn exclusions and manual sample points survive.
        if doc is self.doc:
            self._dbg("_on_active_doc_changed: SAME document re-activated "
                      "(likely modal preview closing) — keeping "
                      f"{len(self._polygons)} exclusion polygon(s) and "
                      f"{len(self._manual_points)} sample point(s).")
            return

        _log = getattr(self._main, "_log", None)
        if callable(_log):
            _log(f"[ABE] _on_active_doc_changed: NEW doc — clearing "
                 f"{len(self._polygons)} polygon(s), {len(self._manual_points)} pt(s)")
        self._dbg(f"_on_active_doc_changed: NEW document — clearing "
                  f"{len(self._polygons)} exclusion polygon(s) and "
                  f"{len(self._manual_points)} sample point(s).")
        self._reset_comparison()
        self.doc = doc
        self._polygons.clear()
        self._drawing_poly = None
        self._manual_points.clear()
        self._preview_source_f01 = None
        # A result for the previous document is of no use any more.
        self._abe_cache = None
        self._pending_preview = False
        if self._job_kind == "preview" and self._job_thr is not None:
            self._job_thr.cancel()
        self._populate_initial_preview()
        self._request_display()

    # ----- data helpers -----
    def _get_source_float(self) -> np.ndarray | None:
        src = np.asarray(self.doc.image)
        if src is None or src.size == 0:
            return None

        if np.issubdtype(src.dtype, np.integer):
            scale = float(np.iinfo(src.dtype).max)
            return src.astype(np.float32) / scale

        # float path: preserve full range; abe_run() will normalize internally if needed
        return src.astype(np.float32, copy=False)

    # ----- preview/applier -----
    def _run_abe(self, excl_mask: np.ndarray | None, progress=None):
        """
        Synchronous run on the current settings (scripts / tests). The dialog
        itself runs this work on a worker thread: see _snapshot_job and
        _abe_dialog_compute, which hold the former body of this method.
        """
        # Cleared each run; set only when multiscale + structure-doc are on.
        self._last_structure_map = None
        self._last_mad_mask = None
        job = self._snapshot_job("preview", excl=excl_mask)
        imgf = _source_float(job["src"]) if job is not None else None
        if imgf is None:
            return None, None
        corrected, bg, self._last_structure_map, self._last_mad_mask = _abe_dialog_compute(
            imgf, job, progress, progress, self._on_job_log)
        return corrected, bg

    # ----- background jobs: snapshot -> worker thread -> result slots -----
    def _snapshot_job(self, kind: str, excl="build") -> dict | None:
        """Everything a preview/apply run needs, read from the widgets now."""
        # A preset's manual points normally land with the first render; if the
        # user runs before that render arrives, seed them now so the run uses them.
        if getattr(self, "_pending_manual_points", None) is not None:
            pts = self._pending_manual_points
            self._pending_manual_points = None
            self.seed_manual_points(pts)
        if isinstance(excl, str):
            self._set_status(self.tr("Building exclusion mask…"))
            excl = self._build_exclusion_mask()
        img = getattr(self.doc, "image", None) if self.doc is not None else None
        if img is None or np.asarray(img).size == 0:
            return None
        abe = {
            "degree": int(self.sp_degree.value()),
            "num_samples": int(self.sp_samples.value()),
            "downsample": int(self.sp_down.value()),
            "patch_size": int(self.sp_patch.value()),
            "use_rbf": bool(self.chk_use_rbf.isChecked()),
            "rbf_smooth": float(self.sp_rbf.value()) * 0.01,
            "seed": int(self.sp_seed.value()),
            "manual_points": self._manual_points_array() if self._manual_mode() else None,
            "correction_mode": "divide" if self.radio_divide.isChecked() else "subtract",
        }
        ms = None
        if getattr(self, "chk_ms_enable", None) is not None and self.chk_ms_enable.isChecked():
            ms = {
                "band_lo": int(self.sp_ms_band_lo.value()),
                "band_hi": int(self.sp_ms_band_hi.value()),
                "strength_pct": float(self.sp_ms_strength.value()),
                "disable_protect": bool(self.chk_ms_disable_protect.isChecked()),
                "protect_k": float(self.sp_ms_protect.value()),
                "protect_grow": int(self.sp_ms_grow.value()),
                "sigblur": float(self.sp_ms_sigblur.value()),
                "smooth": float(self.sp_ms_smooth.value()),
                "feather_pct": float(self.sp_ms_feather.value()),
                "residual": bool(self.chk_ms_residual.isChecked()),
                "darkstar": bool(self.chk_ms_darkstar.isChecked()),
                "channels": "luma" if self.radio_ms_luma.isChecked() else "rgb",
            }
        mask, mid, mname = self._active_mask_layer()
        job = {
            "kind": kind,
            "doc": self.doc,
            "src": img,
            "excl": excl,
            "abe": abe,
            "ms": ms,
            "want_structure": bool(getattr(self, "chk_make_structure_doc", None)
                                   and self.chk_make_structure_doc.isChecked()),
            "dbg": bool(getattr(self, "_EXCL_DEBUG", False)),
            "mask": mask,
            "mask_meta": (mid, mname),
            "preview_bg": bool(self.chk_preview_bg.isChecked()),
            "stretch": bool(getattr(self, "_autostretch_on", False)),
            "view_scale": self._expected_view_scale(np.asarray(img).shape) if kind == "preview" else None,
        }
        if kind == "apply":
            job["make_bg_doc"] = bool(self.chk_make_bg_doc.isChecked())
            job["replay_params"] = self._apply_replay_params()
        job["cached"] = self._cached_result_for(job)
        return job

    def _apply_replay_params(self) -> dict:
        """The replay/metadata params dict of an Apply, read at click time."""
        deg        = int(self.sp_degree.value())
        npts       = int(self.sp_samples.value())
        dwn        = int(self.sp_down.value())
        patch      = int(self.sp_patch.value())
        use_rbf    = bool(self.chk_use_rbf.isChecked())
        rbf_smooth = float(self.sp_rbf.value()) * 0.01
        make_bg_doc = bool(self.chk_make_bg_doc.isChecked())

        params = {
            "degree": deg, "samples": npts, "downsample": dwn,
            "patch": patch, "rbf": use_rbf, "rbf_smooth": rbf_smooth,
            "make_background_doc": make_bg_doc,
            "sample_mode": self.cmb_sample_mode.currentText().lower(),
            "manual_sample_count": len(self._manual_points),
        }

        # Multiscale refinement params (only when enabled, so existing
        # presets stay byte-identical when the feature is off).
        if getattr(self, "chk_ms_enable", None) is not None and self.chk_ms_enable.isChecked():
            ms_params = {
                "enabled": True,
                "darkstar": bool(self.chk_ms_darkstar.isChecked()),
                "band_lo": int(self.sp_ms_band_lo.value()),
                "band_hi": int(self.sp_ms_band_hi.value()),
                "include_residual": bool(self.chk_ms_residual.isChecked()),
                "strength": float(self.sp_ms_strength.value()) / 100.0,
                "protect_k": float(self.sp_ms_protect.value()),
                "protect_grow": int(self.sp_ms_grow.value()),
                "smooth_px": float(self.sp_ms_smooth.value()),
                "feather_pct": float(self.sp_ms_feather.value()),
                "sigblur_px": float(self.sp_ms_sigblur.value()),
            }
            if bool(self.chk_ms_disable_protect.isChecked()):
                ms_params["disable_protect"] = True
            if self.radio_ms_luma.isChecked():
                ms_params["channels"] = "luma"
            params["multiscale"] = ms_params
        return params

    def _cached_result_for(self, job: dict):
        """The last preview's (corrected, bg, structure, mad) if `job` would
        recompute exactly that: same document image object, same settings,
        same exclusion mask. Otherwise None."""
        c = getattr(self, "_abe_cache", None)
        if c is None:
            return None
        try:
            if c["doc"] is not job["doc"] or c["src"] is not job["src"]:
                return None
            if c["ms"] != job["ms"] or c["want_structure"] != job["want_structure"]:
                return None
            a, b = c["abe"], job["abe"]
            for k in a:
                if k == "manual_points":
                    pa, pb = a[k], b[k]
                    if (pa is None) != (pb is None):
                        return None
                    if pa is not None and not np.array_equal(pa, pb):
                        return None
                elif a[k] != b[k]:
                    return None
            ea, eb = c["excl"], job["excl"]
            if (ea is None) != (eb is None):
                return None
            if ea is not None and (ea.shape != eb.shape or not np.array_equal(ea, eb)):
                return None
        except Exception:
            return None
        return (c["corrected"], c["bg"], c["structure"], c["mad"])

    def _start_job_thread(self, job: dict, on_result, on_ended, on_failed) -> "_ABEJobThread":
        self._thr_seq += 1
        thr = _ABEJobThread(job, self._thr_seq)
        thr.progress.connect(self._on_job_progress)
        thr.log.connect(self._on_job_log)
        thr.failed.connect(on_failed)
        thr.result.connect(on_result)
        thr.ended.connect(on_ended)
        start_owned_thread(thr)
        return thr

    def _start_compute(self, kind: str, job: dict | None = None) -> None:
        if job is None:
            job = self._snapshot_job(kind)
        if job is None:
            from setiastro.saspro.widgets.action_prompt import offer_open_image
            offer_open_image(self, self.tr("No image"))
            self._set_status(self.tr("Ready"))
            return
        self._dbg(f"_do_{kind}: excl mask is "
                  f"{'None (NO exclusions)' if job['excl'] is None else 'present'}")
        self._job_kind = kind
        self._set_status(self.tr("Running ABE preview…") if kind == "preview" else self.tr("Running ABE (apply)…"))
        self._job_thr = self._start_job_thread(
            job, self._on_compute_result, self._on_compute_ended,
            self._on_compute_failed)
        self._job_seq = self._job_thr.seq
        self._update_busy_ui()

    def _update_busy_ui(self) -> None:
        try:
            applying = (self._job_kind == "apply") or (self._pending_apply is not None)
            self.btn_apply.setEnabled(not applying)
            self.btn_preview.setEnabled(not applying)
            self.btn_reset.setEnabled(not applying)
        except RuntimeError:
            pass

    def _on_job_progress(self, msg: str) -> None:
        if getattr(self, "_closing", False):
            return
        self._set_status(msg)

    def _on_job_log(self, kind: str, msg: str) -> None:
        if kind == "dbg":
            self._dbg(msg)
            return
        mw = self.parent()
        if mw is not None and hasattr(mw, "_log"):
            try:
                mw._log(msg)
            except Exception:
                pass

    def _on_compute_failed(self, seq: int, msg: str, tb: str) -> None:
        kind = self._job_kind
        self._on_job_log("log", f"[ABE] {kind or 'run'} failed: {msg}\n{tb}")
        if getattr(self, "_closing", False) or seq != self._job_seq:
            return
        self._pending_apply = None
        try:
            self._set_status(self.tr("Error"))
            if kind == "apply":
                QMessageBox.critical(self, self.tr("Apply failed"), msg)
            else:
                QMessageBox.warning(self, self.tr("Preview failed"), msg)
        except RuntimeError:
            pass

    def _on_compute_result(self, res: dict) -> None:
        if getattr(self, "_closing", False) or res.get("seq") != self._job_seq:
            return
        job = res["job"]
        if res.get("corrected") is None:
            self._pending_apply = None
            from setiastro.saspro.widgets.action_prompt import offer_open_image
            offer_open_image(self, self.tr("No image"))
            self._set_status(self.tr("Ready"))
            return
        if job["kind"] == "apply":
            self._finish_apply(res)
            return
        if job["doc"] is not self.doc:
            return          # the user switched documents during the run
        self._last_structure_map = res["structure"]
        self._last_mad_mask = res["mad"]
        self._abe_cache = {
            "doc": job["doc"], "src": job["src"], "abe": job["abe"], "ms": job["ms"],
            "want_structure": job["want_structure"], "excl": job["excl"],
            "corrected": res["corrected"], "bg": res["bg"],
            "structure": res["structure"], "mad": res["mad"],
            "info": res.get("info"),
        }
        self._preview_source_f01 = res["show"]
        self._comparison_source = res["original"]
        self._src_gen += 1
        self._initial_src = None
        if job["stretch"] == bool(getattr(self, "_autostretch_on", False)):
            self._install_display(res["buf"], res["qimg"], res.get("pre"), before=res["before"])
        else:
            self._request_display()     # stretch was toggled during the run
        if not self._pending_preview and self._pending_apply is None:
            self._set_status(self.tr("Ready"))

    def _on_compute_ended(self, seq: int) -> None:
        if seq != self._job_seq:
            return              # a job this dialog already replaced
        self._job_thr = None
        self._job_kind = None
        if getattr(self, "_closing", False):
            return
        if self._pending_apply is not None:
            job = self._pending_apply
            self._pending_apply = None
            # The preview that just landed may be exactly this Apply.
            job["cached"] = self._cached_result_for(job)
            self._start_compute("apply", job)
        elif self._pending_preview:
            self._pending_preview = False
            self._start_compute("preview")
        self._update_busy_ui()

    # ----- preview display (stretch + 8-bit) on a worker -----
    def _request_display(self) -> None:
        """Re-render the preview with the current autostretch state, off the
        GUI thread. While one render runs, the newest request waits for it."""
        if getattr(self, "_closing", False):
            return
        if self._disp_thr is not None:
            self._disp_pending = True
            return
        self._disp_pending = False
        if self._preview_source_f01 is not None:
            job = {"kind": "display", "src": self._preview_source_f01, "clip_source": False,
                   "original": self._comparison_source}
        elif self._initial_src is not None:
            job = {"kind": "display", "src": self._initial_src, "clip_source": True}
        else:
            return
        job["stretch"] = bool(getattr(self, "_autostretch_on", False))
        job["gen"] = self._src_gen
        job["view_scale"] = self._expected_view_scale(np.asarray(job["src"]).shape)
        self._disp_thr = self._start_job_thread(
            job, self._on_display_result, self._on_display_ended,
            self._on_display_failed)
        self._disp_seq = self._disp_thr.seq

    def _on_display_result(self, res: dict) -> None:
        if getattr(self, "_closing", False) or res.get("seq") != self._disp_seq:
            return
        job = res["job"]
        if job["gen"] != self._src_gen:
            return                      # a newer preview replaced the source
        if job.get("clip_source"):
            self._preview_source_f01 = res["src"]
            self._initial_src = None
        if job["stretch"] != bool(getattr(self, "_autostretch_on", False)):
            self._disp_pending = True   # toggled meanwhile: render again
            return
        self._install_display(res["buf"], res["qimg"], res.get("pre"), before=res["before"])

    def _on_display_failed(self, seq: int, msg: str, tb: str) -> None:
        self._on_job_log("log", f"[ABE] preview render failed: {msg}\n{tb}")
        if not getattr(self, "_closing", False) and seq == self._disp_seq:
            self._set_status(self.tr("Error"))

    def _on_display_ended(self, seq: int) -> None:
        if seq != self._disp_seq:
            return
        self._disp_thr = None
        if self._disp_pending and not getattr(self, "_closing", False):
            self._request_display()

    def _expected_view_scale(self, shape) -> float | None:
        """The scale an image of `shape` will be shown at when it lands:
        the fit scale for the first image, else the current zoom."""
        try:
            if self._fitted_once:
                return float(self._preview_scale)
            ih, iw = int(shape[0]), int(shape[1])
            vp = self.preview_scroll.viewport()
            vw, vh = max(1, vp.width()), max(1, vp.height())
            if iw == 0 or ih == 0:
                return None
            return max(0.05, min(min(vw / iw, vh / ih), 8.0))
        except Exception:
            return None

    def _install_display(self, buf: np.ndarray, qimg: QImage, pre=None, *, before=None) -> None:
        """Show a rendered preview (GUI thread: only the QPixmap is made here).
        `pre` is the worker's pre-scaled copy, used if the scale still matches."""
        try:
            if sip.isdeleted(self) or sip.isdeleted(self.preview_label):
                return
        except Exception:
            return
        self._before_preview = before
        self._last_preview = buf        # backing ndarray for QImage lifetime
        self._preview_qimg = qimg
        if not self._fitted_once:
            # First image: fit to the viewport (this builds the pixmap), then
            # seed preset manual points onto the real preview.
            self._fitted_once = True
            self.fit_to_preview(_prescaled=pre)
            if self._pending_manual_points is not None:
                pts = self._pending_manual_points
                self._pending_manual_points = None
                self.seed_manual_points(pts)
            return
        self._update_preview_scaled(_prescaled=pre)
        self._redraw_overlay()

    def _abe_params(self) -> dict:
        """
        Serialize the live UI into the exact schema apply_abe_via_preset() reads.
        Single source of truth = the headless consumer in abe_preset.py.

        Traps mirrored here:
          • rbf_smooth — sp_rbf is an integer spinbox shown as "×0.01"; the
            consumer wants the already-scaled float (100 -> 1.0), exactly as
            _run_abe()/_do_apply() compute it. Raw widget value inflates 100x.
          • correction_mode — read the radio pair; abe_run() branches
            subtract vs divide on this string.
          • manual_points — mode-dependent key. Only Manual mode with points
            contributes, captured in FULL-IMAGE pixel coords (Nx2), matching
            what _run_abe() hands abe_run(). Absent/empty => headless
            auto-samples, exactly like the dialog. JSON round-trips as
            [[x,y],...]; consumer coerces.
        """
        params = {
            "degree":              int(self.sp_degree.value()),
            "samples":             int(self.sp_samples.value()),
            "downsample":          int(self.sp_down.value()),
            "patch":               int(self.sp_patch.value()),
            "rbf":                 bool(self.chk_use_rbf.isChecked()),
            "rbf_smooth":          float(self.sp_rbf.value()) * 0.01,   # ×0.01 trap
            "seed":                int(self.sp_seed.value()),
            "make_background_doc": bool(self.chk_make_bg_doc.isChecked()),
            "correction_mode":     "divide" if self.radio_divide.isChecked() else "subtract",
        }

        # Mode-dependent: mirror _run_abe()'s gate exactly.
        mp = self._manual_points_array() if self._manual_mode() else None
        if mp is not None and len(mp) > 0:
            params["manual_points"] = mp.tolist()   # [[x,y],...] JSON-safe ints

        # Multiscale refinement — only emitted when enabled, so a preset made
        # with the feature off stays byte-identical to the legacy schema.
        if getattr(self, "chk_ms_enable", None) is not None and self.chk_ms_enable.isChecked():
            ms = {
                "enabled": True,
                "darkstar": bool(self.chk_ms_darkstar.isChecked()),
                "band_lo": int(self.sp_ms_band_lo.value()),
                "band_hi": int(self.sp_ms_band_hi.value()),
                "include_residual": bool(self.chk_ms_residual.isChecked()),
                "strength": float(self.sp_ms_strength.value()) / 100.0,
                "protect_k": float(self.sp_ms_protect.value()),
                "protect_grow": int(self.sp_ms_grow.value()),
                "smooth_px": float(self.sp_ms_smooth.value()),
                "feather_pct": float(self.sp_ms_feather.value()),
                "sigblur_px": float(self.sp_ms_sigblur.value()),
            }
            # Only emit the disable-protection flag when it's actually set,
            # so a preset made the normal way stays schema-compatible with
            # the pre-upgrade consumer. Headless side should treat a missing
            # key as False.
            if bool(self.chk_ms_disable_protect.isChecked()):
                ms["disable_protect"] = True
            # Likewise for the Luma opt-out: emit "channels" only when it
            # differs from the default so a preset built with the normal
            # (per-channel RGB) refinement stays byte-identical to one made
            # on the previous version. Headless side should treat a missing
            # key as "rgb".
            if self.radio_ms_luma.isChecked():
                ms["channels"] = "luma"
            params["multiscale"] = ms

        return params

    def _open_protect_preview(self):
        """
        Open the live median+k*MAD protection-mask preview.

        Mirrors the real pipeline: the mask runs on the ADBE-flattened image,
        so we run the normal background removal FIRST on a downsampled copy and
        build the preview on that result. Previewing on the raw image would show
        the mask protecting the bright side of the still-present large gradient
        instead of the actual stars and signal.

        On OK the chosen k is written back into the Protect-k control.
        """
        # Defence in depth: the button is already greyed when protection is
        # disabled, but a keyboard shortcut or programmatic click could still
        # land here. Previewing a mask that will never be applied would just
        # confuse the user.
        if getattr(self, "chk_ms_disable_protect", None) is not None \
                and self.chk_ms_disable_protect.isChecked():
            point_at(self.chk_ms_disable_protect, self.tr(
                "Signal protection is off, so there is no mask to preview. "
                "Uncheck this box first, then click Preview protection again."))
            return

        src = self._get_source_float()
        if src is None:
            from setiastro.saspro.widgets.action_prompt import offer_open_image
            offer_open_image(self, self.tr("Preview protection"))
            return

        # Downsample for responsiveness (cap the long side ~900 px).
        try:
            h, w = src.shape[:2]
            scale = max(1, int(np.ceil(max(h, w) / 900.0)))
            small = _downsample_area(src, scale) if scale > 1 else src
        except Exception:
            small = src
            scale = 1

        # Hand-drawn exclusion polygons are ALSO protected at apply time (they
        # composite back from the original), so overlay them in the preview too
        # — shown in green to distinguish from the red MAD mask. Downsample the
        # excluded region (~excl mask) to match the preview image.
        excl_overlay = None
        try:
            excl = self._build_exclusion_mask()   # True=sample / False=excluded
            if excl is not None:
                drawn = (~excl).astype(np.float32)  # 1 inside the drawn polygons
                if scale > 1:
                    drawn = _downsample_area(drawn, scale)
                drawn = (drawn >= 0.5).astype(np.float32)
                if drawn.any():
                    excl_overlay = drawn
        except Exception:
            excl_overlay = None

        # Run the SAME ADBE the user has configured, on the small copy, so the
        # preview mask sees the flattened background the real mask will see.
        self._set_status(self.tr("Preview: running ADBE for protection preview…"))

        # Small modal splash — the ADBE pass runs synchronously on the GUI
        # thread and can take a few seconds, so show a "computing" dialog first
        # (and force it to paint) so the UI doesn't look frozen.
        splash = QDialog(self)
        splash.setWindowTitle(self.tr("Protection preview"))
        splash.setModal(True)
        try:
            splash.setWindowFlag(Qt.WindowType.FramelessWindowHint, True)
        except Exception:
            pass
        _sv = QVBoxLayout(splash)
        _sv.setContentsMargins(20, 18, 20, 18)
        _lbl = QLabel(self.tr("Computing protection preview…\nRunning background extraction."))
        _lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        _sv.addWidget(_lbl)
        _pb = QProgressBar()
        _pb.setRange(0, 0)   # indeterminate "busy" bar
        _pb.setTextVisible(False)
        _sv.addWidget(_pb)
        splash.setFixedWidth(300)
        splash.show()
        splash.raise_()
        # Force the splash to actually paint before the blocking compute.
        QApplication.processEvents()
        QApplication.processEvents()

        flattened = small
        try:
            deg        = int(self.sp_degree.value())
            npts       = int(self.sp_samples.value())
            dwn        = int(self.sp_down.value())
            patch      = int(self.sp_patch.value())
            use_rbf    = bool(self.chk_use_rbf.isChecked())
            rbf_smooth = float(self.sp_rbf.value()) * 0.01
            seed       = int(self.sp_seed.value())
            correction_mode = "divide" if self.radio_divide.isChecked() else "subtract"
            rng = np.random.default_rng(seed if seed >= 0 else None)
            # The small image is already downsampled; use a light internal
            # downsample so the fit stays quick but valid.
            flattened = abe_run(
                small,
                degree=deg, num_samples=npts, downsample=max(2, min(dwn, 4)),
                patch_size=patch, use_rbf=use_rbf, rbf_smooth=rbf_smooth,
                exclusion_mask=None, return_background=False,
                correction_mode=correction_mode, rng=rng,
            )
        except Exception as e:
            if hasattr(self._main, "_log"):
                self._main._log(f"[Protect preview] ADBE pass failed ({e}); "
                                f"previewing on raw image.")
            flattened = small
        finally:
            try:
                splash.close()
                splash.deleteLater()
            except Exception:
                pass
            self._set_status(self.tr("Ready"))
            QApplication.processEvents()

        # Pass through the UI's current grow (previously hard-coded to 6).
        # The preview itself still displays the raw threshold with a small
        # fudge for dilation (see _ProtectPreviewDialog.PREVIEW_K_FUDGE), but
        # the dialog records the value for completeness.
        dlg = _ProtectPreviewDialog(self, flattened, k_init=float(self.sp_ms_protect.value()),
                                    grow=int(self.sp_ms_grow.value()),
                                    blur_px=float(self.sp_ms_sigblur.value()),
                                    exclusion_overlay=excl_overlay)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            k = dlg.selected_k()
            # Clamp to the Protect-k spin's current range (1.0..20.0 after the
            # halo-frame bump). The old 5.0 ceiling here silently discarded any
            # higher k the user had chosen in the preview slider.
            k = max(1.0, min(20.0, float(k)))
            self.sp_ms_protect.setValue(k)

    def _degree_changed(self, v: int):
        # Make it clear what 0 means, and default RBF on (can still be unchecked)
        if v == 0:
            self.chk_use_rbf.setChecked(True)
            if hasattr(self, "_set_status"):
                self._set_status(self.tr("Polynomial disabled (degree 0) → RBF-only."))
        else:
            if hasattr(self, "_set_status"):
                self._set_status(self.tr("Ready"))

    def _populate_initial_preview(self):
        """Don't render anything yet — just remember the source. showEvent
        (or a document switch) renders it on a worker via _request_display."""
        img = getattr(self.doc, "image", None) if self.doc is not None else None
        if img is None or np.asarray(img).size == 0:
            return
        self._initial_src = img
        self._src_gen += 1
        # Leave _preview_qimg as None — placeholder shown in showEvent


    def _show_placeholder(self):
        if getattr(self, "_closing", False):
            return
        """Show a 'Computing preview…' message in the preview area while we work."""
        vp = self.preview_scroll.viewport()
        w, h = max(480, vp.width()), max(360, vp.height())

        # Dark background with centered text — matches the typical dark theme
        pm = QPixmap(w, h)
        pm.fill(QColor(30, 30, 30))

        painter = QPainter(pm)
        painter.setPen(QColor(180, 180, 180))
        font = painter.font()
        font.setPointSize(12)
        painter.setFont(font)
        painter.drawText(
            pm.rect(),
            Qt.AlignmentFlag.AlignCenter,
            self.tr("Computing preview…")
        )
        painter.end()

        self.preview_label.setPixmap(pm)
        self.preview_label.resize(pm.size())
        QApplication.processEvents()

    def _render_preview_from_source(self, stretch: bool = True):
        """
        Render self._preview_source_f01 into QImage/pixmap.
        stretch=True applies autostretch. Called after geometry is known.
        """
        src = getattr(self, "_preview_source_f01", None)
        if src is None:
            return

        if stretch and getattr(self, "_autostretch_on", False):
            disp = hard_autostretch(src, target_median=0.5, sigma=2,
                                    linked=False, use_24bit=True)
            disp = np.asarray(disp, dtype=np.float32)
        else:
            disp = np.clip(src, 0.0, 1.0).astype(np.float32)

        if disp.ndim == 2 or (disp.ndim == 3 and disp.shape[2] == 1):
            mono = disp if disp.ndim == 2 else disp[..., 0]
            buf8 = np.ascontiguousarray((mono * 255.0).astype(np.uint8))
            self._last_preview = np.ascontiguousarray(np.stack([buf8] * 3, axis=-1))
            h, w = buf8.shape
            self._preview_qimg = QImage(buf8.data, w, h, w,
                                        QImage.Format.Format_Grayscale8)
        else:
            buf8 = np.ascontiguousarray((disp * 255.0).astype(np.uint8))
            self._last_preview = buf8
            h, w, _ = buf8.shape
            self._preview_qimg = QImage(buf8.data, w, h, buf8.strides[0],
                                        QImage.Format.Format_RGB888)

        self._preview_qimg = tag_qimage_with_working_color_space(self._preview_qimg)

        self._update_preview_scaled()
        self._redraw_overlay()

    def _do_preview(self):
        try:
            from PyQt6 import sip
            if sip.isdeleted(self) or getattr(self, "_closing", False):
                return
            # Commit any polygon the user just finished drawing but whose
            # mouse-release landed off the label (see
            # _commit_pending_polygon). Done before mask-build so the overlay
            # repaints it as a committed zone and the mask includes it.
            self._dbg(f"_do_preview: ENTER — _polygons={len(self._polygons)}, "
                      f"sample_mode={self.cmb_sample_mode.currentText()}")
            self._commit_pending_polygon()
            if self._job_kind == "apply" or self._pending_apply is not None:
                return          # Apply is on its way; the dialog closes after it
            if not self._confirm_manual_points():
                return
            if self._job_thr is not None:
                # Settings changed mid-run: stop the running preview at its next
                # checkpoint and run again on the settings as they are now.
                self._pending_preview = True
                if self._job_kind == "preview":
                    self._job_thr.cancel()
                self._set_status(self.tr("Preview will restart with the current settings…"))
                return
            self._start_compute("preview")
        except Exception as e:
            self._set_status(self.tr("Error"))
            QMessageBox.warning(self, self.tr("Preview failed"), str(e))

    def _do_apply(self):
        try:
            if getattr(self, "_closing", False):
                return
            # Commit a finished-but-uncommitted polygon first (mouse-release
            # off the label), so Apply never silently runs on the whole frame
            # when the user clearly drew an exclusion. See
            # _commit_pending_polygon.
            self._dbg(f"_do_apply: ENTER — _polygons={len(self._polygons)}, "
                      f"sample_mode={self.cmb_sample_mode.currentText()}")
            self._commit_pending_polygon()
            if self._job_kind == "apply" or self._pending_apply is not None:
                return
            if not self._confirm_manual_points():
                return
            job = self._snapshot_job("apply")
            if job is None:
                from setiastro.saspro.widgets.action_prompt import offer_open_image
                offer_open_image(self, self.tr("No image"))
                self._set_status(self.tr("Ready"))
                return
            if self._job_thr is not None:
                # A preview is running: Apply waits for it (and reuses it when
                # the settings match), instead of being dropped.
                self._pending_apply = job
                self._pending_preview = False
                self._set_status(self.tr("Apply queued — waiting for the running preview…"))
                self._update_busy_ui()
                return
            self._start_compute("apply", job)
        except Exception as e:
            self._set_status(self.tr("Error"))
            QMessageBox.critical(self, self.tr("Apply failed"), str(e))

    def _finish_apply(self, res: dict):
        """GUI-thread tail of Apply: commit the worker's result to the document."""
        try:
            job = res["job"]
            doc = job["doc"]
            bg = res["bg"]
            out_masked = res["out_masked"]
            params = job["replay_params"]
            make_bg_doc = bool(job["make_bg_doc"])

            step_name = (
                f"ABE (deg={params['degree']}, samples={params['samples']}, "
                f"ds={params['downsample']}, patch={params['patch']}, "
                f"rbf={'on' if params['rbf'] else 'off'}, s={params['rbf_smooth']:.3f})"
            )

            # Remember for replay — do this before any close
            mw = self.parent()
            try:
                remember = getattr(mw, "remember_last_headless_command", None)
                if remember is None:
                    remember = getattr(mw, "_remember_last_headless_command", None)
                if callable(remember):
                    remember("abe", params, description="Automatic Background Extraction")
                    if hasattr(mw, "_log"):
                        mw._log(f"[Replay] ABE UI apply stored: command_id='abe', preset_keys={list(params.keys())}")
            except Exception:
                pass

            mid, mname = job["mask_meta"]
            meta = {
                "step_name": "ABE",
                "abe": dict(params),
                "masked": bool(mid),
                "mask_id": mid,
                "mask_name": mname,
                "mask_blend": "m*out + (1-m)*src",
            }

            self._set_status(self.tr("Committing edit…"))
            from setiastro.saspro.ops.apply_result import apply_result
            from setiastro.saspro.tool_cores.abe import SPEC as _ABE_SPEC
            from setiastro.saspro.ops.tool_registry import ToolContext
            _tc = ToolContext(info={"undo_name": step_name})
            # The dialog's edit has always carried its own metadata (no command_id/preset,
            # its own `abe` dict), and does its own replay, log and describe below.
            apply_result(doc, out_masked, spec=_ABE_SPEC, params=params, tc=_tc, main=None,
                         masked=bool(mid), describe=False, metadata=meta)
            try:
                info = res.get("info")
                if info is None:        # Apply reused the preview: its numbers
                    c = getattr(self, "_abe_cache", None)
                    if c is not None and c.get("corrected") is res.get("corrected"):
                        info = c.get("info")
                if info:
                    _describe_abe(info, bg, job, job.get("mask") is not None)
            except Exception:
                pass

            # Background doc — do before close
            if make_bg_doc and bg is not None:
                self._set_status(self.tr("Creating background document…"))
                dm = getattr(mw, "docman", None)
                if dm is not None:
                    base = os.path.splitext(doc.display_name())[0]
                    bg_meta = {
                        "bit_depth": "32-bit floating point",
                        "is_mono": (bg.ndim == 2),
                        "source": "ABE background",
                        "original_header": doc.metadata.get("original_header"),
                    }
                    doc_bg = dm.open_array(bg.astype(np.float32, copy=False), metadata=bg_meta, title=f"{base}_ABE_BG")
                    if hasattr(mw, "_spawn_subwindow_for"):
                        mw._spawn_subwindow_for(doc_bg)

            # Multiscale STRUCTURE document — the multiplicative gradient map the
            # multiscale stage divided out (mote/reflection/filter-edge only).
            # Separate from the full poly/RBF background above; for troubleshooting.
            struct = res["structure"]
            if job["want_structure"] and struct is not None:
                self._set_status(self.tr("Creating multiscale structure document…"))
                dm = getattr(mw, "docman", None)
                if dm is not None:
                    base = os.path.splitext(doc.display_name())[0]
                    # The structure map is a MULTIPLICATIVE gradient with median
                    # ~1.0, so ~half its values exceed 1.0 (and a strong defect
                    # spikes well past it). Dumped as-is, everything above 1.0
                    # clips to white and the bright-side structure is lost. Scale
                    # by its own max into [0,1] purely for viewing — this is a
                    # troubleshooting view, not photometric data, so a display
                    # normalization is exactly right.
                    s_view = np.asarray(struct, dtype=np.float32)
                    s_view = np.nan_to_num(s_view, nan=0.0, posinf=0.0, neginf=0.0)
                    s_max = float(s_view.max()) if s_view.size else 0.0
                    if s_max > 0.0:
                        s_view = s_view / s_max
                    s_view = np.clip(s_view, 0.0, 1.0).astype(np.float32, copy=False)
                    # The normalized map sits jammed against 1.0 (a gradient is
                    # ~flat, so after /max nearly everything is a hair below 1).
                    # Drop it halfway down the histogram so it lands mid-range
                    # and the viewer's autostretch has room on both sides — this
                    # only repositions (keeps the spread), it does not stretch.
                    s_min = float(s_view.min()) if s_view.size else 0.0
                    s_view = (s_view - 0.5 * s_min).astype(np.float32, copy=False)
                    s_meta = {
                        "bit_depth": "32-bit floating point",
                        "is_mono": (s_view.ndim == 2),
                        "source": "ABE multiscale structure (gradient map, "
                                  "normalized to max and offset for display)",
                        "original_header": doc.metadata.get("original_header"),
                    }
                    doc_s = dm.open_array(s_view,
                                          metadata=s_meta, title=f"{base}_ABE_Structure")
                    if hasattr(mw, "_spawn_subwindow_for"):
                        mw._spawn_subwindow_for(doc_s)

            # DEBUG: push the raw median+k*MAD signal-protection mask so you can
            # eyeball what the threshold caught. Controlled by the module-level
            # DEBUG flag; only present when the multiscale stage ran.
            mad = res["mad"]
            if DEBUG and mad is not None:
                self._set_status(self.tr("Creating DEBUG MAD mask document…"))
                dm = getattr(mw, "docman", None)
                if dm is not None:
                    base = os.path.splitext(doc.display_name())[0]
                    mad_view = np.clip(np.nan_to_num(np.asarray(mad, dtype=np.float32)),
                                       0.0, 1.0).astype(np.float32, copy=False)
                    mad_meta = {
                        "bit_depth": "32-bit floating point",
                        "is_mono": (mad_view.ndim == 2),
                        "source": "ABE DEBUG median+k*MAD signal-protection mask",
                        "original_header": doc.metadata.get("original_header"),
                    }
                    doc_mad = dm.open_array(mad_view, metadata=mad_meta,
                                            title=f"{base}_ABE_DEBUG_MADmask")
                    if hasattr(mw, "_spawn_subwindow_for"):
                        mw._spawn_subwindow_for(doc_mad)

            # Restore autostretch on the active view
            prev_autostretch = False
            view = None
            try:
                if hasattr(mw, "mdi") and mw.mdi.activeSubWindow():
                    view = mw.mdi.activeSubWindow().widget()
                    prev_autostretch = bool(getattr(view, "autostretch_enabled", False))
            except Exception:
                pass

            if hasattr(mw, "_log"):
                mw._log(step_name)

            try:
                if view is not None and hasattr(view, "set_autostretch") and callable(view.set_autostretch):
                    view.set_autostretch(prev_autostretch)
            except Exception:
                pass

            # All work is done — set flag so closeEvent knows it's a clean close
            # then defer the actual close so this stack frame fully unwinds first
            self._closing = True
            QTimer.singleShot(0, self.close)

        except Exception as e:
            # Guard: dialog may be partially torn down on some platforms
            try:
                from PyQt6 import sip
                if not sip.isdeleted(self):
                    self._set_status(self.tr("Error"))
                    QMessageBox.critical(self, self.tr("Apply failed"), str(e))
            except Exception:
                pass

    def closeEvent(self, ev):
        self._close_teardown()
        super().closeEvent(ev)

    def done(self, r):
        # Esc ends a QDialog through done(), which never delivers closeEvent:
        # without this it skipped the job cancel, the active-view unhook and
        # the release, and the dialog kept its image until collected.
        self._close_teardown()
        super().done(r)

    def _close_teardown(self):
        if getattr(self, "_close_torn_down", False):
            return
        self._close_torn_down = True
        self._closing = True
        # Stop background jobs. thread_keeper owns the threads, so this window
        # may go away while one is still unwinding; its result is dropped.
        self._pending_apply = None
        self._pending_preview = False
        for _thr in (getattr(self, "_job_thr", None), getattr(self, "_disp_thr", None)):
            if _thr is not None:
                try:
                    _thr.cancel()
                except RuntimeError:
                    pass
        # Release any mouse grab still held from an in-progress polygon drag
        # so it can't outlive the dialog (Qt usually auto-releases on hide,
        # but be explicit).
        try:
            self.preview_label.releaseMouse()
        except Exception:
            pass
        try:
            if self._connected_current_doc_changed and hasattr(self._main, "currentDocumentChanged"):
                self._main.currentDocumentChanged.disconnect(self._on_active_doc_changed)
        except Exception:
            pass
        self._connected_current_doc_changed = False
        try:
            self._save_window_geometry()
        except Exception:
            pass
        try:
            if getattr(self, "_worker", None) is not None:
                try:
                    self._worker.requestInterruption()
                except Exception:
                    pass
            if getattr(self, "_thread", None) is not None:
                self._thread.quit()
                self._thread.wait(500)
        except Exception:
            pass
        try:
            self._release_memory()
        except Exception:
            pass

    def _release_memory(self):
        """Drop preview source / QImage backing buffers on close."""
        if getattr(self, "_memory_released", False):
            return
        self._reset_comparison()
        self._memory_released = True

        self._preview_source_f01 = None
        self._last_preview = None
        self._preview_qimg = None
        self._overlay = None
        self._base_pixmap = None
        self._abe_cache = None
        self._initial_src = None
        self.doc = None
        self._main = None
        try:
            self.preview_label.clear()
        except Exception:
            pass

        try:
            from setiastro.saspro.free_torch_memory import trim_process_memory
            trim_process_memory()
        except Exception:
            pass

    def _refresh_document_from_active(self):
        """
        Refresh the dialog's document reference to the currently active document.
        This allows reusing the same dialog on different images.
        """
        try:
            main = self.parent()
            if main and hasattr(main, "_active_doc"):
                new_doc = main._active_doc()
                if new_doc is not None and new_doc is not self.doc:
                    self.doc = new_doc
                    # Reset preview state for new document
                    self._preview_source_f01 = None
                    self._last_preview = None
                    self._preview_qimg = None
                    # Clear polygons since they were for old image
                    self._clear_polys()
                    self._manual_points.clear()
        except Exception:
            pass


    # ----- exclusion polygons & mask -----
    def _clear_polys(self):
        self._polygons.clear()
        self._drawing_poly = None
        # ✅ redraw from the clean base
        self._redraw_overlay()

    def _commit_pending_polygon(self) -> bool:
        """
        Fold any in-progress polygon (``_drawing_poly``) into the committed
        list if it has enough points to be a real region (>= 3 vertices).

        This closes the intermittent "my exclusion zone was ignored" bug.
        A polygon only ever reached ``_polygons`` from inside the
        ``obj is self.preview_label`` branch of the event filter (on
        right-click or left-button *release*). If the cursor drifted off the
        label before the button came up — a fast drag that ended past the
        image edge, a release over a scrollbar, a flick that left the widget
        — that release was delivered to a different widget and the commit
        never ran. The polygon then sat in ``_drawing_poly`` forever: still
        PAINTED (as a dashed outline, so the user saw it) but invisible to
        ``_build_exclusion_mask``, which only read ``_polygons``. Result:
        ~1 run in 4, the mask came back empty and refinement ran on the
        whole frame.

        Calling this at mask-build time (and at the top of Preview/Apply)
        guarantees a finished-but-uncommitted polygon is honoured. A
        sub-3-point scrap is discarded, matching the release handler.

        Returns True if a polygon was committed.
        """
        dp = self._drawing_poly
        if dp is not None and len(dp) >= 3:
            # Hand the live list off to _polygons, then null the pending slot
            # so a second call is a no-op and the list isn't aliased/mutated.
            self._polygons.append(dp)
            self._drawing_poly = None
            self._dbg(f"_commit_pending_polygon: committed a pending {len(dp)}-pt "
                      f"polygon; _polygons now has {len(self._polygons)}.")
            try:
                self._redraw_overlay()   # repaint so it shows as committed
            except Exception:
                pass
            return True
        if dp is not None:
            self._dbg(f"_commit_pending_polygon: pending polygon had only "
                      f"{len(dp)} pt(s) (<3) — discarding, NOT committing.")
        return False

    def _image_shape(self) -> tuple[int, int]:
        src = np.asarray(self.doc.image)
        if src.ndim == 2:
            return src.shape[0], src.shape[1]
        return src.shape[0], src.shape[1]

    def _build_exclusion_mask(self) -> np.ndarray | None:
        # Safety net: fold a finished-but-uncommitted polygon in before we
        # read _polygons, so a release that landed off the label can never
        # silently drop the user's last-drawn zone (see
        # _commit_pending_polygon for the full rationale).
        self._commit_pending_polygon()

        self._dbg(f"_build_exclusion_mask: ENTER — _polygons={len(self._polygons)}, "
                  f"_drawing_poly={'None' if self._drawing_poly is None else len(self._drawing_poly)}")

        if not self._polygons:
            self._dbg("_build_exclusion_mask: no committed polygons → "
                      "returning None (NO exclusions).")
            return None

        H, W = self._image_shape()
        self._dbg(f"_build_exclusion_mask: image shape H={H} W={W} "
                  f"(from self.doc.image); cv2={'present' if cv2 is not None else 'MISSING'}")

        # Normalise every stored polygon into an int32 (N,2) array, dropping
        # any that are degenerate (fewer than 3 distinct vertices). QPointF
        # coords are in ORIGINAL IMAGE space; cv2.fillPoly clips to the mask
        # bounds on its own, but we validate here so one bad polygon can't
        # wipe out the whole mask or raise mid-fill.
        valid_polys = []
        for i, poly in enumerate(self._polygons):
            n = 0 if poly is None else len(poly)
            if poly is None or n < 3:
                self._dbg(f"  poly[{i}]: {n} pt(s) (<3) → SKIP")
                continue
            try:
                pts = np.array([[int(round(p.x())), int(round(p.y()))]
                                for p in poly], dtype=np.int32)
            except Exception as e:
                self._dbg(f"  poly[{i}]: coord conversion FAILED ({e}) → SKIP")
                continue
            uniq = np.unique(pts, axis=0).shape[0]
            xmin, ymin = int(pts[:, 0].min()), int(pts[:, 1].min())
            xmax, ymax = int(pts[:, 0].max()), int(pts[:, 1].max())
            in_bounds = (xmax >= 0 and ymax >= 0 and xmin < W and ymin < H)
            self._dbg(f"  poly[{i}]: {n} pts, {uniq} unique, "
                      f"bbox=({xmin},{ymin})-({xmax},{ymax}), "
                      f"in_bounds={in_bounds}")
            # Need at least 3 UNIQUE points or it has zero area and fillPoly
            # paints nothing — treat that as not-a-region rather than a
            # silent no-op.
            if uniq < 3:
                self._dbg(f"  poly[{i}]: <3 unique vertices → SKIP (degenerate)")
                continue
            valid_polys.append(pts)

        if not valid_polys:
            # Polygons existed but none were real regions. Return None (the
            # documented "no exclusions" sentinel) and log it, so a future
            # recurrence is visible instead of silently processing the whole
            # frame as if nothing was drawn.
            self._dbg(f"_build_exclusion_mask: {len(self._polygons)} polygon(s) "
                      f"stored but NONE had >=3 unique vertices → returning None "
                      f"(NO exclusions). This is the bug symptom if you drew real zones.")
            return None

        mask = np.ones((H, W), dtype=np.uint8)
        if cv2 is None:
            # Pure-numpy fallback (expect OpenCV in SASpro). Coarse: fills the
            # polygon's bounding box rather than the exact winding region.
            self._dbg("_build_exclusion_mask: cv2 MISSING — using coarse "
                      "bounding-box fallback fill.")
            for pts in valid_polys:
                minx, maxx = np.clip([pts[:, 0].min(), pts[:, 0].max()], 0, W - 1)
                miny, maxy = np.clip([pts[:, 1].min(), pts[:, 1].max()], 0, H - 1)
                mask[miny:maxy + 1, minx:maxx + 1] = 0
        else:
            # Fill each polygon in its OWN fillPoly call — NOT one call with the
            # whole list. cv2.fillPoly applies an even-odd rule across all
            # polygons passed in a single call, so where two zones OVERLAP the
            # region is covered twice and toggles back to UN-filled — a hole.
            # That silently un-protected exactly the overlap the user drew to
            # be extra-safe (e.g. a second zone over a galaxy core already
            # inside a bigger zone). Filling one at a time makes the result a
            # true UNION: overlaps are set to 0 twice (idempotent), never
            # cancelled. See the overlap test in commit notes.
            for i, pts in enumerate(valid_polys):
                cv2.fillPoly(mask, [pts], 0)  # 0 = excluded; one poly per call

        excluded_px = int((mask == 0).sum())
        pct = 100.0 * excluded_px / float(max(1, H * W))
        self._dbg(f"_build_exclusion_mask: filled {len(valid_polys)} zone(s) → "
                  f"{excluded_px} px excluded ({pct:.2f}%). "
                  f"Convention: True=sample/keep, False=excluded-inside-polygon.")

        # Final guard: if, despite valid polygons, nothing actually got
        # excluded (e.g. every polygon fell entirely outside the image),
        # report None so downstream treats it as "no mask" consistently.
        if excluded_px == 0:
            self._dbg("_build_exclusion_mask: 0 px excluded despite valid "
                      "polygons → returning None. (Polygons likely fell outside "
                      "the image, or coords are in the wrong space.)")
            return None
        self._dbg("_build_exclusion_mask: RETURNING bool mask with "
                  f"{excluded_px} excluded px.")
        return mask.astype(bool)

    # ----- preview rendering helpers -----

    def _set_preview_pixmap(self, arr: np.ndarray):
        if arr is None or arr.size == 0:
            self.preview_label.clear(); self._overlay = None; self._preview_source_f01 = None
            return

        # keep the float source for autostretch toggling (no re-normalization).
        # Synchronous; the dialog's own Preview renders on a worker instead.
        a = _asfloat32(arr)
        self._preview_source_f01 = a  # ← no np.clip here
        self._src_gen += 1
        self._initial_src = None
        buf, qimg = _render_display_u8(a, bool(getattr(self, "_autostretch_on", False)))
        self._install_display(buf, qimg)



    def _reset_comparison(self):
        self._comparison.release()
        self._comparison_source = None
        self._before_preview = None

    def _show_before(self, before):
        self._update_preview_scaled()
        if not before:
            self._redraw_overlay()

    def _update_preview_scaled(self, *, _prescaled=None):
        try:
            if sip.isdeleted(self) or sip.isdeleted(self.preview_label):
                return
        except Exception:
            return

        if self._preview_qimg is None:
            self.preview_label.clear()
            return

        sw = max(1, int(self._preview_qimg.width()  * self._preview_scale))
        sh = max(1, int(self._preview_qimg.height() * self._preview_scale))

        if _prescaled is not None and _prescaled[0] == (sw, sh):
            scaled = _prescaled[1]      # same scaled() call, done on the worker
        else:
            scaled = self._preview_qimg.scaled(
                sw, sh,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation
            )

        if scaled.isNull():
            return

        self._base_pixmap = QPixmap.fromImage(scaled)
        if self._base_pixmap.isNull():
            return

        try:
            if not sip.isdeleted(self.preview_label):
                shown = self._base_pixmap
                if self._comparison.held and self._before_preview is not None:
                    before = _prescale_qimage(self._before_preview[1], self._preview_scale)
                    if before is not None:
                        shown = QPixmap.fromImage(before[1])
                self.preview_label.setPixmap(shown)
                self.preview_label.resize(self._base_pixmap.size())
        except Exception:
            pass

    def _redraw_overlay(self):
        if self._comparison.held:
            return
        # Guard against being called during/after close
        try:
            if sip.isdeleted(self) or sip.isdeleted(self.preview_label):
                return
        except Exception:
            return

        pm_base = self._base_pixmap or self.preview_label.pixmap()
        if pm_base is None or pm_base.isNull():
            return

        # start from a fresh copy of the clean base
        composed = QPixmap(pm_base)
        if composed.isNull():
            return

        overlay = QPixmap(pm_base.size())
        if overlay.isNull():
            return
        overlay.fill(Qt.GlobalColor.transparent)

        painter = QPainter(overlay)
        if not painter.isActive():
            return  # paint device invalid — widget being destroyed

        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        # map image-space polys to label-space
        img_w = self._preview_qimg.width() if self._preview_qimg else 1
        img_h = self._preview_qimg.height() if self._preview_qimg else 1
        # Map image-space -> overlay-canvas space. The overlay is pm_base-sized
        # (the SCALED pixmap), so use the preview scale, NOT the label size:
        # when the scaled image is smaller than the label's 480x360 minimum it
        # gets centered, the label is wider than the pixmap, and lab_w/img_w
        # overshoots — which is exactly why drawn polygons drift from the cursor
        # once the image leaves the viewport edge. _label_to_image_coords divides
        # by this same scale (and subtracts the centering offset), so this makes
        # the draw and the hit-test exact inverses at every zoom level.
        sx = float(self._preview_scale)
        sy = float(self._preview_scale)

        # finalized polygons (green, semi-transparent)
        pen = QPen(QColor(0, 255, 0), 2)
        brush = QColor(0, 255, 0, 60)
        painter.setPen(pen)
        painter.setBrush(brush)
        for poly in self._polygons:
            if len(poly) >= 3:
                mapped = [QPointF(p.x() * sx, p.y() * sy) for p in poly]
                painter.drawPolygon(*mapped)

        # in-progress poly (red dashed)
        if self._drawing_poly and len(self._drawing_poly) >= 2:
            pen2 = QPen(QColor(255, 0, 0), 2, Qt.PenStyle.DashLine)
            painter.setPen(pen2)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            mapped = [QPointF(p.x() * sx, p.y() * sy) for p in self._drawing_poly]
            painter.drawPolyline(*mapped)

        # manual sample squares (yellow outlines)
        if self._manual_points:
            # The fit takes each patch on the copy shrunk by the downsample
            # factor, as (patch // 2) * 2 + 1 pixels there, so in image pixels
            # the square it measures is that times the factor.
            patch = ((int(max(1, self.sp_patch.value())) // 2) * 2 + 1) \
                * int(max(1, self.sp_down.value()))
            # On-screen half-size from the patch, but never below a visible
            # floor. At fit-scale on a large image (this file: ~4500px in a
            # ~480px viewport, scale ≈ 0.1) patch*scale collapses to ~0.8px and
            # the squares disappear — which is exactly why preset-seeded points
            # rendered but were invisible while zoomed-in manual placement showed
            # fine. Clamp so points are always visible regardless of zoom.
            MIN_HALF_PX = 4.0
            hx = max(0.5 * patch * sx, MIN_HALF_PX)
            hy = max(0.5 * patch * sy, MIN_HALF_PX)

            pen3 = QPen(QColor(255, 220, 0), 2)
            painter.setPen(pen3)
            painter.setBrush(Qt.BrushStyle.NoBrush)

            for p in self._manual_points:
                cx = p.x() * sx
                cy = p.y() * sy
                painter.drawRect(
                    int(round(cx - hx)),
                    int(round(cy - hy)),
                    int(round(2 * hx)),
                    int(round(2 * hy)),
                )


        painter.end()

        p = QPainter(composed)
        if not p.isActive():
            return
        p.drawPixmap(0, 0, overlay)
        p.end()

        try:
            if not sip.isdeleted(self.preview_label):
                self.preview_label.setPixmap(composed)
        except Exception:
            pass

    # ----- zoom/pan + polygon drawing -----
    def eventFilter(self, obj, ev):
        # ---- Mouse wheel zoom handling (Qt6-friendly) ----
        if ev.type() == QEvent.Type.Wheel and (
            obj is self.preview_label
            or obj is self.preview_scroll
            or obj is self.preview_scroll.viewport()
            or obj is self.preview_scroll.horizontalScrollBar()
            or obj is self.preview_scroll.verticalScrollBar()
        ):
            # Always stop the wheel from scrolling the scrollbars/scroll area.
            ev.accept()

            # Anchor at the mouse position in the viewport
            # (even if the event came from a scrollbar)
            vp = self.preview_scroll.viewport()
            anchor_vp = vp.mapFromGlobal(ev.globalPosition().toPoint())

            # Clamp to viewport rect (robust if the event originated on scrollbars)
            r = vp.rect()
            if not r.contains(anchor_vp):
                anchor_vp.setX(max(r.left(),  min(r.right(),  anchor_vp.x())))
                anchor_vp.setY(max(r.top(),   min(r.bottom(), anchor_vp.y())))

            # Smooth trackpad support first, then mouse wheel fallback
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
                    return True

                ctrl_down = bool(ev.modifiers() & Qt.KeyboardModifier.ControlModifier)
                step = 1.25 if ctrl_down else 1.15
                factor = step if dy > 0 else 1.0 / step

            self._zoom_at(factor, anchor_vp)
            return True

        # ---- Existing polygon drawing on the label ----
        if obj is self.preview_label:
            if ev.type() == QEvent.Type.MouseButtonPress:
                # panning still works the same in either mode
                if ev.buttons() & Qt.MouseButton.MiddleButton or (
                    ev.buttons() & Qt.MouseButton.LeftButton and (ev.modifiers() & Qt.KeyboardModifier.ControlModifier)
                ):
                    self._panning = True
                    self._pan_last = ev.position().toPoint()
                    self.preview_label.setCursor(Qt.CursorShape.ClosedHandCursor)
                    return True

                # manual sample-point mode
                if self._manual_mode():
                    if ev.button() == Qt.MouseButton.LeftButton:
                        img_pt = self._label_to_image_coords(ev.position())
                        if img_pt is not None:
                            self._manual_points.append(img_pt)
                            self.btn_clear_samples.setEnabled(True)
                            self._redraw_overlay()
                            return True

                    if ev.button() == Qt.MouseButton.RightButton:
                        img_pt = self._label_to_image_coords(ev.position())
                        if img_pt is not None:
                            idx = self._find_nearest_manual_point_index(img_pt)
                            if idx >= 0:
                                self._manual_points.pop(idx)
                                self.btn_clear_samples.setEnabled(
                                    self._manual_mode() and len(self._manual_points) > 0
                                )
                                self._redraw_overlay()
                            return True

                # existing polygon mode
                if ev.buttons() & Qt.MouseButton.RightButton:
                    if self._drawing_poly and len(self._drawing_poly) >= 3:
                        self._polygons.append(self._drawing_poly)
                    self._drawing_poly = None
                    self._redraw_overlay()
                    return True

                if ev.buttons() & Qt.MouseButton.LeftButton:
                    # clamp=True: polygon drawing clamps out-of-bounds mouse
                    # positions to the image edge instead of ignoring them.
                    # Fixes the "my corner polygon missed the corner" bug —
                    # see _label_to_image_coords docstring for the full story.
                    img_pt = self._label_to_image_coords(ev.position(), clamp=True)
                    if img_pt is not None:
                        if self._drawing_poly is None:
                            self._drawing_poly = [img_pt]
                            # Grab the mouse for the duration of the freehand
                            # drag so the eventual MouseButtonRelease is
                            # ALWAYS delivered back to preview_label — even if
                            # the cursor leaves the widget (off the image
                            # edge, over a scrollbar, off the window). Without
                            # this, a release outside the label never ran the
                            # commit branch and the finished polygon was
                            # stranded in _drawing_poly (the intermittent
                            # "exclusion ignored" bug). _commit_pending_polygon
                            # is the safety net; this is the root-cause fix.
                            try:
                                self.preview_label.grabMouse()
                            except Exception:
                                pass
                        else:
                            self._drawing_poly.append(img_pt)
                        self._redraw_overlay()
                        return True

            elif ev.type() == QEvent.Type.MouseMove:
                if getattr(self, "_panning", False):
                    pos = ev.position().toPoint()
                    delta = pos - (self._pan_last or pos)
                    self._pan_last = pos
                    hsb = self.preview_scroll.horizontalScrollBar()
                    vsb = self.preview_scroll.verticalScrollBar()
                    hsb.setValue(hsb.value() - delta.x())
                    vsb.setValue(vsb.value() - delta.y())
                    return True
                if (not self._manual_mode()) and self._drawing_poly is not None and (ev.buttons() & Qt.MouseButton.LeftButton):
                    # clamp=True: the drag of a freehand polygon follows
                    # the image edge when the cursor wanders outside, so
                    # dragging around a corner encloses the corner instead
                    # of cutting it off at the re-entry point.
                    img_pt = self._label_to_image_coords(ev.position(), clamp=True)
                    if img_pt is not None:
                        self._drawing_poly.append(img_pt)
                        self._redraw_overlay()
                        return True

            elif ev.type() == QEvent.Type.MouseButtonRelease:
                # Always release any mouse grab we took when drawing started,
                # before anything else — grabbing is a global state and must
                # not outlive the drag no matter which branch handles release.
                try:
                    self.preview_label.releaseMouse()
                except Exception:
                    pass

                # finish panning
                if getattr(self, "_panning", False):
                    self._panning = False
                    self._pan_last = None
                    self.preview_label.unsetCursor()
                    return True

                # Close polygon on LEFT mouse release
                if (not self._manual_mode()) and ev.button() == Qt.MouseButton.LeftButton and self._drawing_poly is not None:
                    if len(self._drawing_poly) >= 3:
                        self._polygons.append(self._drawing_poly)
                    self._drawing_poly = None
                    self._redraw_overlay()
                    return True

        return super().eventFilter(obj, ev)

    def _ensure_scale_state(self):
        # internal guard so _zoom_at can be called even if _scale hasn't been set
        if not hasattr(self, "_scale"):
            self._scale = float(self.view.transform().m11()) if not self.view.transform().isIdentity() else 1.0

    def _zoom_at(self, factor: float, anchor_vp) -> None:
        """
        Zoom the preview by 'factor', keeping the content point under 'anchor_vp'
        (a QPoint in viewport coordinates) stationary.
        """
        old_scale = float(self._preview_scale)
        new_scale = max(0.05, min(old_scale * factor, 8.0))
        if abs(new_scale - old_scale) < 1e-6:
            return
        factor = new_scale / old_scale

        # content coordinates (relative to the QLabel) under the cursor BEFORE scaling
        hsb = self.preview_scroll.horizontalScrollBar()
        vsb = self.preview_scroll.verticalScrollBar()
        old_x = hsb.value() + anchor_vp.x()
        old_y = vsb.value() + anchor_vp.y()

        # apply scale
        self._preview_scale = new_scale
        self._update_preview_scaled()
        self._redraw_overlay()

        # desired scroll so the same content point stays under the cursor
        new_x = int(old_x * factor - anchor_vp.x())
        new_y = int(old_y * factor - anchor_vp.y())

        # clamp to valid range
        hsb.setValue(max(hsb.minimum(), min(new_x, hsb.maximum())))
        vsb.setValue(max(vsb.minimum(), min(new_y, vsb.maximum())))


    def zoom_in(self) -> None:
        vp = self.preview_scroll.viewport()
        self._zoom_at(1.25, vp.rect().center())

    def zoom_out(self) -> None:
        vp = self.preview_scroll.viewport()
        self._zoom_at(0.8, vp.rect().center())

    def fit_to_preview(self, *, _prescaled=None) -> None:
        """Set scale so the image fits inside the viewport (keeps aspect)."""
        if self._preview_qimg is None:
            return
        vp = self.preview_scroll.viewport()
        vw, vh = max(1, vp.width()), max(1, vp.height())
        iw, ih = self._preview_qimg.width(), self._preview_qimg.height()
        if iw == 0 or ih == 0:
            return
        scale = min(vw / iw, vh / ih)
        self._preview_scale = max(0.05, min(scale, 8.0))
        self._update_preview_scaled(_prescaled=_prescaled)
        self._redraw_overlay()

        # center after fit
        hsb = self.preview_scroll.horizontalScrollBar()
        vsb = self.preview_scroll.verticalScrollBar()
        hsb.setValue((hsb.maximum() - hsb.minimum()) // 2)
        vsb.setValue((vsb.maximum() - vsb.minimum()) // 2)

    def _label_to_image_coords(self, posf, clamp: bool = False) -> QPointF | None:
        """
        Convert a mouse position in the preview label into image-space
        coordinates.

        By default, returns None when the position is outside the drawn
        pixmap area — the correct behaviour for click events (a user
        clicking in the empty area beside the image should not be treated
        as clicking on the image edge).

        When `clamp=True`, out-of-bounds positions are snapped to the
        nearest pixmap edge instead of dropped. This is what the
        exclusion-polygon drawing paths want: when the user drags the
        mouse past a corner of the image, we want the polygon to follow
        the IMAGE corner (so a dragged "arc around the corner" actually
        encloses the corner), not to be ignored until the cursor
        re-enters the image. The old drop-on-out-of-bounds behaviour was
        the cause of the "my corner polygon missed the corner" bug: Qt
        kept delivering MouseMove events as the cursor left the label,
        each one was dropped, and the first in-bounds re-entry event got
        appended as a straight-line jump from the last recorded point —
        cutting the corner off entirely.
        """
        if self._preview_qimg is None:
            return None

        img_w = self._preview_qimg.width()
        img_h = self._preview_qimg.height()

        # The scaled pixmap may be smaller than the label if zoomed out —
        # Qt centers it, so we must account for that margin before converting.
        pm = self.preview_label.pixmap()
        if pm is None or pm.isNull():
            return None

        pm_w = pm.width()
        pm_h = pm.height()
        lab_w = self.preview_label.width()
        lab_h = self.preview_label.height()

        off_x = max(0, (lab_w - pm_w) // 2)
        off_y = max(0, (lab_h - pm_h) // 2)

        # Position relative to the pixmap origin (not the label origin)
        px = float(posf.x()) - off_x
        py = float(posf.y()) - off_y

        if clamp:
            # Snap out-of-bounds positions to the nearest pixmap edge so
            # the caller still gets a usable image-space point. The final
            # clamp to [0, img_w-1] below belt-and-suspenders this.
            px = max(0.0, min(px, pm_w - 1.0))
            py = max(0.0, min(py, pm_h - 1.0))
        else:
            # Outside the drawn pixmap area — ignore. Click-style callers
            # (manual sample placement) rely on this to reject stray
            # clicks beside the image.
            if px < 0 or py < 0 or px >= pm_w or py >= pm_h:
                return None

        # Pixmap pixels → image pixels via the preview scale
        x_img = px / max(1e-12, self._preview_scale)
        y_img = py / max(1e-12, self._preview_scale)

        # Clamp to image bounds (also catches float rounding on the pm edge)
        x_img = max(0.0, min(x_img, img_w - 1.0))
        y_img = max(0.0, min(y_img, img_h - 1.0))

        return QPointF(x_img, y_img)

    def _install_zoom_filters(self):
        """Install event filters so Ctrl+Wheel works even when the cursor is over scrollbars."""
        self.preview_scroll.installEventFilter(self)
        self.preview_scroll.viewport().installEventFilter(self)
        self.preview_scroll.horizontalScrollBar().installEventFilter(self)
        self.preview_scroll.verticalScrollBar().installEventFilter(self)
        self.preview_label.installEventFilter(self)
        
    def _set_preview_from_float(self, arr: np.ndarray):
        if arr is None or arr.size == 0:
            return
        a = _asfloat32(arr)
        self._preview_source_f01 = a  # ← no np.clip

        src_to_show = (hard_autostretch(self._preview_source_f01, target_median=0.5, sigma=2,
                                        linked=False, use_24bit=True)
                    if getattr(self, "_autostretch_on", False) else self._preview_source_f01)

        if src_to_show.ndim == 2 or (src_to_show.ndim == 3 and src_to_show.shape[2] == 1):
            mono = src_to_show if src_to_show.ndim == 2 else src_to_show[..., 0]
            buf8_mono = (mono * 255.0).astype(np.uint8)               # ← no np.clip
            buf8_mono = np.ascontiguousarray(buf8_mono)
            self._last_preview = np.ascontiguousarray(np.stack([buf8_mono]*3, axis=-1))
            h, w = buf8_mono.shape
            qimg = QImage(buf8_mono.data, w, h, w, QImage.Format.Format_Grayscale8)
        else:
            buf8 = (src_to_show * 255.0).astype(np.uint8)             # ← no np.clip
            buf8 = np.ascontiguousarray(buf8)
            self._last_preview = buf8
            h, w, _ = buf8.shape
            qimg = QImage(buf8.data, w, h, buf8.strides[0], QImage.Format.Format_RGB888)

        qimg = tag_qimage_with_working_color_space(qimg)
        self._preview_qimg = qimg
        self._update_preview_scaled()
        self._redraw_overlay()

    # --- mask helpers ---------------------------------------------------
    def _active_mask_layer(self):
        """Return (mask_float01, mask_id, mask_name) or (None, None, None)."""
        mid = getattr(self.doc, "active_mask_id", None)
        if not mid: return None, None, None
        layer = getattr(self.doc, "masks", {}).get(mid)
        if layer is None: return None, None, None
        m = np.asarray(getattr(layer, "data", None))
        if m is None or m.size == 0: return None, None, None
        m = m.astype(np.float32, copy=False)
        if m.dtype.kind in "ui":
            m /= float(np.iinfo(m.dtype).max)
        else:
            mx = float(m.max()) if m.size else 1.0
            if mx > 1.0: m /= mx
        return np.clip(m, 0.0, 1.0), mid, getattr(layer, "name", "Mask")

    def _resample_mask_if_needed(self, mask: np.ndarray, out_hw: tuple[int,int]) -> np.ndarray:
        """Nearest-neighbor resize via integer indexing."""
        mh, mw = mask.shape[:2]
        th, tw = out_hw
        if (mh, mw) == (th, tw): return mask
        yi = np.linspace(0, mh - 1, th).astype(np.int32)
        xi = np.linspace(0, mw - 1, tw).astype(np.int32)
        return mask[yi][:, xi]

    def _blend_with_mask_float(self, processed: np.ndarray, src: np.ndarray | None = None) -> np.ndarray:
        """
        m*out + (1-m)*src in float [0..1], mono or RGB.
        If src is None, uses the current document image (float [0..1]).
        """
        mask, _mid, _mname = self._active_mask_layer()
        if mask is None:
            return processed
        if src is None:
            src = self._get_source_float()
        return _blend_mask_float(processed, src, mask)

    def autostretch_preview(self, checked: bool | None = None) -> None:
        """
        Toggle preview autostretch on/off and rebuild the viewport from the
        underlying float preview source (rendered on a worker thread).
        """
        if self._preview_source_f01 is None and self._initial_src is None:
            return

        current = bool(getattr(self, "_autostretch_on", False))
        new_state = (not current) if checked is None else bool(checked)
        self._autostretch_on = new_state

        self._request_display()

        if hasattr(self, "btn_autostr"):
            self.btn_autostr.setChecked(new_state)
            self.btn_autostr.setToolTip(
                self.tr("The preview is stretched (on). Click to turn it off. Display only; "
                        "it does not change what is processed.")
                if new_state else
                self.tr("Stretch the preview so faint gradients are visible. Display only; "
                        "it does not change what is processed.")
            )

        self._save_settings()

    def _apply_autostretch_inplace(self, sigma: float = 3.0):
        self.autostretch_preview(True)

    def _restore_window_geometry(self):
        try:
            s = QSettings()
            g = s.value("abe_ui/window_geometry", None)   # ✅ unique, NOT stat_stretch
            if g is not None:
                self.restoreGeometry(g)
        except Exception:
            pass

    def _save_window_geometry(self):
        try:
            s = QSettings()
            s.setValue("abe_ui/window_geometry", self.saveGeometry())
        except Exception:
            pass        

    def showEvent(self, ev):
        super().showEvent(ev)

        if not getattr(self, "_geom_restored", False):
            self._geom_restored = True

            def _after_show():
                # 1) Restore geometry first so viewport size is correct
                self._restore_window_geometry()
                QApplication.processEvents()

                # 2) Show placeholder so user sees something while we compute
                self._show_placeholder()

                # 3) Render (stretch + 8-bit) on a worker thread. When it lands,
                #    _install_display fits it to the now-correct viewport and
                #    seeds any preset manual points LAST, onto the real preview.
                self._request_display()

            QTimer.singleShot(0, _after_show)
            return

        # Already restored — just refit if shown again
        QTimer.singleShot(0, self.fit_to_preview)