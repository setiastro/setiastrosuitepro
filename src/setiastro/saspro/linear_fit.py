#saspro/linear_fit.py
from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from typing import Optional, Tuple, List

from PyQt6.QtCore import Qt, QThread, pyqtSignal, QCoreApplication
from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QComboBox, QDialogButtonBox,
    QPushButton, QGroupBox, QMessageBox, QGridLayout, QWidget, QProgressBar
)
from PyQt6.QtGui import QIcon
from setiastro.saspro.widgets.factory_reset import (
    make_reset_button, snapshot_controls, restore_controls)
from setiastro.saspro.widgets.guide_hint import point_at
from setiastro.saspro.view_drop import install_combo_view_drop


def _tr(text: str) -> str:
    return QCoreApplication.translate("LinearFit", text)


# --------------------------------------------------------------------------------------
# Preset editor (used by Shortcuts “Edit Preset…”). Import into shortcuts.py like:
#   from setiastro.saspro.linear_fit import _LinearFitPresetDialog
# and then store/load via your existing _load_preset/_save_preset helpers.
# --------------------------------------------------------------------------------------

class _LinearFitPresetDialog(QDialog):
    """
    Stores defaults for Linear Fit when run via shortcuts/DnD.
    For mono images the preset does not store a specific reference;
    we will ask the user if needed.
    """
    def __init__(self, parent=None, initial: dict | None = None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Linear Fit — Preset"))
        init = dict(initial or {})
        v = QVBoxLayout(self)

        gb = QGroupBox(self.tr("RGB strategy"), self)
        grid = QGridLayout(gb)
        self.combo_rgb_mode = QComboBox(self)
        self.combo_rgb_mode.addItems([
            self.tr("Match to Highest Median"),
            self.tr("Match to Lowest Median"),
            self.tr("Match to Red"),
            self.tr("Match to Green"),
            self.tr("Match to Blue"),
        ])
        self.combo_rgb_mode.setCurrentIndex(int(init.get("rgb_mode_idx", 0)))
        lbl_rgb = QLabel(self.tr("Target channel:"))
        tip = self.tr(
            "The channel whose median the other two are scaled to match. Highest Median "
            "brightens the weaker channels; Lowest Median dims the stronger ones.")
        lbl_rgb.setToolTip(tip)
        self.combo_rgb_mode.setToolTip(tip)
        grid.addWidget(lbl_rgb, 0, 0)
        grid.addWidget(self.combo_rgb_mode, 0, 1)
        v.addWidget(gb)

        gb2 = QGroupBox(self.tr("Out-of-range handling"), self)
        h2 = QHBoxLayout(gb2)
        self.combo_rescale = QComboBox(self)
        self.combo_rescale.addItems([
            self.tr("Clip to [0..1]"),
            self.tr("Normalize to [0..1] if needed"),
            self.tr("Leave values as-is"),
        ])
        self.combo_rescale.setCurrentIndex(int(init.get("rescale_mode_idx", 1)))
        lbl_mode = QLabel(self.tr("Mode:"))
        tip = self.tr(
            "What to do with values the scaling pushes outside 0-1. Normalize rescales "
            "the image only when that happens; Clip cuts them off; Leave as-is keeps them.")
        lbl_mode.setToolTip(tip)
        self.combo_rescale.setToolTip(tip)
        h2.addWidget(lbl_mode)
        h2.addWidget(self.combo_rescale, 1)
        v.addWidget(gb2)

        info = QLabel(self.tr("Mono images will be matched to a reference view's median.\n"
                      "If reference isn’t provided in the headless path, you'll be asked."))
        info.setWordWrap(True)
        v.addWidget(info)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, parent=self)
        btns.accepted.connect(self.accept); btns.rejected.connect(self.reject)
        v.addWidget(btns)

    def result_dict(self) -> dict:
        return {
            "rgb_mode_idx": int(self.combo_rgb_mode.currentIndex()),
            "rescale_mode_idx": int(self.combo_rescale.currentIndex()),
        }

# --------------------------------------------------------------------------------------
# Engine: pure NumPy Linear Fit helpers
# --------------------------------------------------------------------------------------

def _nanmedian(x: np.ndarray) -> float:
    try:
        m = float(np.nanmedian(x))
        if np.isfinite(m):
            return m
    except Exception:
        pass
    return 0.0

def _postprocess(arr: np.ndarray, rescale_mode_idx: int, info: dict | None = None) -> np.ndarray:
    """
    rescale_mode_idx:
      0 = clip to [0..1]
      1 = normalize to [0..1] if min<0 or max>1
      2 = leave values as-is
    info: optional dict; receives the normalization range when one is applied.
    """
    if rescale_mode_idx == 2:
        return arr
    if rescale_mode_idx == 0:
        return np.clip(arr, 0.0, 1.0)
    # normalize if needed
    a_min = float(np.nanmin(arr))
    a_max = float(np.nanmax(arr))
    if a_min >= 0.0 and a_max <= 1.0:
        return arr
    rng = max(a_max - a_min, 1e-12)
    if info is not None:
        info["norm"] = (a_min, a_max)
    return (arr - a_min) / rng


_RESCALE_TEXT = {0: "out of range: clip to [0, 1]",
                 1: "normalize to [0, 1] only if the result leaves it",
                 2: "out of range: values left as-is"}


def _describe_rescale(rescale_mode_idx: int, info: dict | None) -> str:
    norm = (info or {}).get("norm")
    if rescale_mode_idx == 1 and norm:
        lo, hi = norm
        return f"normalized: x'' = (x' − {lo:.5f}) / ({hi:.5f} − {lo:.5f})   (result left [0, 1])"
    if rescale_mode_idx == 1:
        return "result within [0, 1]: no normalization needed"
    return _RESCALE_TEXT.get(int(rescale_mode_idx), "")


def _describe_linear_fit_rgb(ref_idx: int, meds, scales, rgb_mode_idx: int,
                             rescale_mode_idx: int, info: dict | None = None) -> None:
    """Process-console lines for one RGB Apply."""
    try:
        from setiastro.saspro.process_console import detail
        names = ["R", "G", "B"]
        target = {0: "highest median", 1: "lowest median"}.get(int(rgb_mode_idx), "user's choice")
        lines = [f"C' = C × median({names[ref_idx]}) / median(C)   (reference {names[ref_idx]}: {target})",
                 "   ".join(f"{names[c]}: median {float(meds[c]):.5f} × {float(scales[c]):.5f}"
                            for c in range(3)),
                 _describe_rescale(rescale_mode_idx, info)]
        detail(*lines)
    except Exception:
        pass


def _describe_linear_fit_mono(m_src: float, m_ref: float, rescale_mode_idx: int,
                              info: dict | None = None, ref_name: str = "",
                              ref_rgb: bool = False) -> None:
    """Process-console lines for one mono Apply."""
    try:
        from setiastro.saspro.process_console import detail
        s = float(m_ref) / max(float(m_src), 1e-12)
        ref = f"'{ref_name}'" if ref_name else "reference"
        lines = ["x' = x × median(reference) / median(x)",
                 f"median(x) = {float(m_src):.5f}   median({ref}{', Rec.709 luma' if ref_rgb else ''})"
                 f" = {float(m_ref):.5f}   → × {s:.5f}",
                 _describe_rescale(rescale_mode_idx, info)]
        detail(*lines)
    except Exception:
        pass


def linear_fit_rgb(img: np.ndarray, rgb_mode_idx: int, rescale_mode_idx: int,
                   info: dict | None = None) -> Tuple[np.ndarray, int, List[float], List[float]]:
    """
    Fit each channel to a reference channel by median.
    Returns (out, ref_idx, medians_before, scales).
    """
    assert img.ndim == 3 and img.shape[2] >= 3, "RGB image expected"
    work = img.astype(np.float32, copy=False)
    meds = [_nanmedian(work[..., c]) for c in range(3)]
    eps = 1e-12

    if rgb_mode_idx == 0:      # Highest
        ref_idx = int(np.argmax(meds))
    elif rgb_mode_idx == 1:    # Lowest
        ref_idx = int(np.argmin(meds))
    elif rgb_mode_idx == 2:    # Red
        ref_idx = 0
    elif rgb_mode_idx == 3:    # Green
        ref_idx = 1
    else:                      # Blue
        ref_idx = 2

    m_ref = max(meds[ref_idx], eps)
    scales = []
    out = work.copy()
    for c in range(3):
        m_c = max(meds[c], eps)
        s = m_ref / m_c
        scales.append(float(s))
        out[..., c] *= float(s)

    out = _postprocess(out, rescale_mode_idx, info)
    return out, ref_idx, meds, scales

def linear_fit_mono_to_ref(mono: np.ndarray, ref: np.ndarray, rescale_mode_idx: int,
                           info: dict | None = None) -> Tuple[np.ndarray, float, float]:
    """
    Scale mono image median to the reference image median (RGB ref uses luminance proxy).
    Returns (out, m_src, m_ref).
    """
    mono = mono.astype(np.float32, copy=False)
    if ref.ndim == 3 and ref.shape[2] >= 3:
        ref_lum = 0.2126*ref[...,0] + 0.7152*ref[...,1] + 0.0722*ref[...,2]
        m_ref = _nanmedian(ref_lum)
    else:
        m_ref = _nanmedian(ref)

    m_src = _nanmedian(mono)
    eps = 1e-12
    s = (m_ref) / max(m_src, eps)
    out = mono * float(s)
    out = _postprocess(out, rescale_mode_idx, info)
    return out, m_src, m_ref

# --------------------------------------------------------------------------------------
# Worker
# --------------------------------------------------------------------------------------

@dataclass
class _Job:
    mode: str                         # "rgb" or "mono"
    rgb_mode_idx: int = 0
    rescale_mode_idx: int = 1
    src: Optional[np.ndarray] = None
    ref: Optional[np.ndarray] = None  # only for mono mode

class _LinearFitWorker(QThread):
    progress = pyqtSignal(int, str)
    failed = pyqtSignal(str)
    done = pyqtSignal(object, str)    # (np.ndarray, step_name)

    def __init__(self, job: _Job):
        super().__init__()
        self.job = job
        self.info: dict = {}     # numbers for the process console (read in _on_done)

    def run(self):
        try:
            j = self.job
            if j.src is None:
                raise RuntimeError("No source image")
            self.progress.emit(5, self.tr("Analyzing…"))

            if j.mode == "rgb":
                out, ref_idx, meds, scales = linear_fit_rgb(j.src, j.rgb_mode_idx, j.rescale_mode_idx,
                                                            self.info)
                self.info.update(ref_idx=ref_idx, meds=meds, scales=scales)
                names = ["R", "G", "B"]
                target = {
                    0: "highest median", 1: "lowest median",
                    2: "Red", 3: "Green", 4: "Blue"
                }.get(j.rgb_mode_idx, "highest median")
                step = f"Linear Fit (RGB → {names[ref_idx]} / {target})"
                self.progress.emit(100, self.tr("Done"))
                self.done.emit(out, step)
                return

            if j.mode == "mono":
                if j.ref is None:
                    raise RuntimeError("No reference image selected")
                out, m_src, m_ref = linear_fit_mono_to_ref(j.src, j.ref, j.rescale_mode_idx,
                                                           self.info)
                self.info.update(m_src=m_src, m_ref=m_ref)
                step = "Linear Fit (mono → reference median)"
                self.progress.emit(100, self.tr("Done"))
                self.done.emit(out, step)
                return

            raise RuntimeError("Unknown mode")

        except Exception as e:
            self.failed.emit(str(e))

# --------------------------------------------------------------------------------------
# Modal dialog to configure & run on the ACTIVE view
# --------------------------------------------------------------------------------------

class LinearFitDialog(QDialog):
    """
    One-shot UI: works on the active doc image.
    For RGB → choose target channel strategy.
    For mono → pick a reference view from doc_manager.
    Applies result back through doc_manager.apply_edit_to_active().
    """
    def __init__(self, parent, doc_manager, active_doc):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Linear Fit"))
        self.setWindowFlag(Qt.WindowType.Window, True)
        import platform
        if platform.system() == "Darwin":
            self.setWindowFlag(Qt.WindowType.Tool, True)  
        self.setWindowModality(Qt.WindowModality.NonModal)
        self.setModal(False)
        self.dm = doc_manager
        self.doc = active_doc
        self.worker: Optional[_LinearFitWorker] = None

        if active_doc is None or getattr(active_doc, "image", None) is None:
            raise RuntimeError("No active image/view")

        img = np.asarray(active_doc.image)
        self._src = img.astype(np.float32, copy=False)

        v = QVBoxLayout(self)

        # Determine mode
        is_rgb = (self._src.ndim == 3 and self._src.shape[2] >= 3)
        self.mode = "rgb" if is_rgb else "mono"

        if self.mode == "rgb":
            gb = QGroupBox(self.tr("RGB options"), self)
            g = QGridLayout(gb)
            self.combo_rgb = QComboBox(self)
            self.combo_rgb.addItems([
                self.tr("Match to Highest Median"),
                self.tr("Match to Lowest Median"),
                self.tr("Match to Red"),
                self.tr("Match to Green"),
                self.tr("Match to Blue"),
            ])
            self.combo_rgb.setCurrentIndex(0)
            lbl_rgb = QLabel(self.tr("Target channel:"))
            tip = self.tr(
                "The channel whose median the other two are scaled to match. Highest Median "
                "brightens the weaker channels; Lowest Median dims the stronger ones.")
            lbl_rgb.setToolTip(tip)
            self.combo_rgb.setToolTip(tip)
            g.addWidget(lbl_rgb, 0, 0)
            g.addWidget(self.combo_rgb, 0, 1)
            v.addWidget(gb)
        else:
            gb = QGroupBox(self.tr("Mono reference"), self)
            g = QGridLayout(gb)
            self.combo_ref = QComboBox(self)
            self._ref_docs: list = []
            self._rebuild_ref_list()
            # Images opened or closed while this window is up join or leave
            # the list. Disconnected in _drop_doc_hooks when the dialog ends.
            self._doc_hooks = None
            try:
                self.dm.documentAdded.connect(self._rebuild_ref_list)
                self.dm.documentRemoved.connect(self._rebuild_ref_list)
                self._doc_hooks = True
                self.finished.connect(self._drop_doc_hooks)
            except Exception:
                self._doc_hooks = None
            lbl_ref = QLabel(self.tr("Reference view:"))
            tip = self.tr(
                "Another open image. The active mono image is scaled so its median "
                "matches this image's median.")
            lbl_ref.setToolTip(tip)
            self.combo_ref.setToolTip(tip)
            # a view dragged by its ⧉ tab selects it (items carry the doc as data)
            install_combo_view_drop(self.combo_ref, repopulate=self._rebuild_ref_list)
            g.addWidget(lbl_ref, 0, 0)
            g.addWidget(self.combo_ref, 0, 1)
            note = QLabel(self.tr("If the reference is RGB, a luminance proxy is used to compute its median."))
            note.setWordWrap(True)
            g.addWidget(note, 1, 0, 1, 2)
            v.addWidget(gb)

        # Common: out-of-range handling
        gb2 = QGroupBox(self.tr("Out-of-range handling"), self)
        h2 = QHBoxLayout(gb2)
        self.combo_rescale = QComboBox(self)
        self.combo_rescale.addItems([
            self.tr("Clip to [0..1]"),
            self.tr("Normalize to [0..1] if needed"),
            self.tr("Leave values as-is"),
        ])
        self.combo_rescale.setCurrentIndex(1)
        lbl_mode = QLabel(self.tr("Mode:"))
        tip = self.tr(
            "What to do with values the scaling pushes outside 0-1. Normalize rescales "
            "the image only when that happens; Clip cuts them off; Leave as-is keeps them.")
        lbl_mode.setToolTip(tip)
        self.combo_rescale.setToolTip(tip)
        h2.addWidget(lbl_mode)
        h2.addWidget(self.combo_rescale, 1)
        v.addWidget(gb2)

        #sasprogress
        self.status = QLabel("")
        self.bar = QProgressBar(self); self.bar.setRange(0, 100)
        v.addWidget(self.status)
        v.addWidget(self.bar)

        # ── Drag-to-canvas grip (PI-style "new instance") ─────────────────
        # Deferred import: shortcuts.py imports this module at load time
        # (_LinearFitPresetDialog), so a top-level import here would cycle.
        from setiastro.saspro.shortcuts import PresetDragHandle
        from setiastro.saspro.help_support import make_help_button
        try:
            from setiastro.saspro.resources import linearfit_path
            _lf_icon = QIcon(linearfit_path)
        except Exception:
            _lf_icon = QIcon()

        drag_row = QHBoxLayout()
        drag_row.setContentsMargins(0, 0, 0, 0)
        self.preset_drag_handle = PresetDragHandle(
            "linear_fit",
            self._linear_fit_params,
            icon=_lf_icon,
            tooltip=self.tr(
                "Drag to the canvas to create a Linear Fit shortcut\n"
                "with these exact settings.\n"
                "Drop directly on an image to apply them headlessly."
            ),
            parent=self,
        )
        drag_row.addWidget(self.preset_drag_handle)
        drag_row.addStretch(1)
        self.btn_help = make_help_button("linear_fit", self)
        drag_row.addWidget(self.btn_help)

        # Buttons
        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, parent=self)
        btns.accepted.connect(self._go)
        btns.rejected.connect(self.reject)
        btn_reset = make_reset_button(self)
        btn_reset.clicked.connect(self._reset_to_factory)
        btns.addButton(btn_reset, QDialogButtonBox.ButtonRole.ResetRole)
        v.addWidget(btns)
        v.addLayout(drag_row)      # grip + help: the last row
        # Factory defaults for Reset; the mono reference view is left alone.
        self._factory = snapshot_controls(self, exclude=(getattr(self, "combo_ref", None),))

        # Small pre-read medians for info (non-blocking)
        try:
            if self.mode == "rgb":
                meds = [_nanmedian(self._src[...,i]) for i in range(3)]
                self.status.setText(self.tr("Channel medians R/G/B: {0:.4g} / {1:.4g} / {2:.4g}").format(meds[0], meds[1], meds[2]))
            else:
                self.status.setText(self.tr("Mono image selected. Choose a reference view."))
        except Exception:
            pass

    def _reset_to_factory(self):
        # the whole dialog is disabled while a fit runs, so no job guard needed
        restore_controls(self._factory)

    def _rebuild_ref_list(self, *_):
        """Fill the reference list from the open images, keeping the current
        pick when it is still open. Runs again whenever an image opens or
        closes."""
        try:
            from PyQt6 import sip
            if sip.isdeleted(self) or sip.isdeleted(self.combo_ref):
                return
        except Exception:
            pass
        idx = self.combo_ref.currentIndex()
        prev = self._ref_docs[idx] if 0 <= idx < len(self._ref_docs) else None
        docs = [d for d in self.dm.all_documents()
                if d is not self.doc and getattr(d, "image", None) is not None]
        self.combo_ref.blockSignals(True)
        try:
            self.combo_ref.clear()
            self._ref_docs = docs
            for d in docs:
                self.combo_ref.addItem(d.display_name(), d)
            if not docs:
                self.combo_ref.addItem(self.tr("(no other views open)"))
            else:
                keep = next((i for i, d in enumerate(docs) if d is prev), 0)
                self.combo_ref.setCurrentIndex(keep)
        finally:
            self.combo_ref.blockSignals(False)

    def _drop_doc_hooks(self, *_):
        if not getattr(self, "_doc_hooks", None):
            return
        self._doc_hooks = None
        for sig in (self.dm.documentAdded, self.dm.documentRemoved):
            try:
                sig.disconnect(self._rebuild_ref_list)
            except Exception:
                pass

    def _linear_fit_params(self) -> dict:
        """
        Canonical preset captured from the live UI. Mode-dependent, matching
        what _on_done records and what apply_linear_fit_via_preset consumes:
          • rescale_mode_idx always
          • rgb_mode_idx only in RGB mode (self.combo_rgb exists only then)
          • ref_name stashed in mono mode (informational; the headless mono
            path still prompts for a reference at drop time)
        """
        p: dict = {
            "mode": self.mode,
            "rescale_mode_idx": int(self.combo_rescale.currentIndex()),
        }
        if self.mode == "rgb":
            p["rgb_mode_idx"] = int(self.combo_rgb.currentIndex())
        else:
            try:
                if getattr(self, "_ref_docs", None):
                    idx = int(self.combo_ref.currentIndex())
                    if 0 <= idx < len(self._ref_docs):
                        p["ref_name"] = self._ref_docs[idx].display_name()
            except Exception:
                pass
        return p

    def seed_from_preset(self, p: dict | None) -> None:
        """
        Public: load a preset dict (same schema as _linear_fit_params) into the
        live controls, so a double-clicked shortcut opens the dialog seeded.

        Conditional-widget trap: combo_rgb exists ONLY in RGB mode, combo_ref
        ONLY in mono mode — __init__ builds one or the other from the ACTIVE
        image's shape. The preset's mode (captured on the source image) can
        disagree with self.mode (set by the image this dialog opened on), so we
        seed only the keys the current dialog actually has widgets for:
          • combo_rescale  — always present, seed unconditionally
          • combo_rgb      — RGB mode only, and only if preset carries rgb_mode_idx
                             (a mono-captured preset won't have it)
          • combo_ref      — mono mode only; best-effort match by ref_name, since
                             the preset only stores a name string and the actual
                             reference docs are resolved from currently-open views
        Both combos are plain index selects — no divisor transforms.
        """
        if not p:
            return

        try:
            ridx = int(p.get("rescale_mode_idx", 1))
            if 0 <= ridx < self.combo_rescale.count():
                self.combo_rescale.setCurrentIndex(ridx)
        except Exception:
            pass

        if self.mode == "rgb" and hasattr(self, "combo_rgb"):
            if "rgb_mode_idx" in p:
                try:
                    gidx = int(p.get("rgb_mode_idx", 0))
                    if 0 <= gidx < self.combo_rgb.count():
                        self.combo_rgb.setCurrentIndex(gidx)
                except Exception:
                    pass
        elif self.mode == "mono" and hasattr(self, "combo_ref"):
            # Best-effort: match the stored reference name against open views.
            ref_name = p.get("ref_name")
            if ref_name and getattr(self, "_ref_docs", None):
                try:
                    for i, d in enumerate(self._ref_docs):
                        if d.display_name() == ref_name:
                            self.combo_ref.setCurrentIndex(i)
                            break
                except Exception:
                    pass

    def _go(self):
        rescale_idx = int(self.combo_rescale.currentIndex())
        job = _Job(mode=self.mode, rescale_mode_idx=rescale_idx, src=self._src)

        if self.mode == "rgb":
            job.rgb_mode_idx = int(self.combo_rgb.currentIndex())
        else:
            if not self._ref_docs:
                point_at(self.combo_ref, self.tr(
                    "A mono image is matched to a second open image. Open the reference "
                    "image (File > Open, or drag a file onto SASpro): it appears in this "
                    "list."))
                return
            ref_doc = self._ref_docs[self.combo_ref.currentIndex()]
            job.ref = np.asarray(ref_doc.image).astype(np.float32, copy=False)
            try:
                self._job_ref_name = ref_doc.display_name()   # for the process console
            except Exception:
                self._job_ref_name = ""

        self._run(job)

    def _run(self, job: _Job):
        self.bar.setValue(0)
        self.status.setText(self.tr("Working…"))
        self.setEnabled(False)

        self.worker = _LinearFitWorker(job)
        self.worker.progress.connect(self._on_prog)
        self.worker.failed.connect(self._on_fail)
        self.worker.done.connect(self._on_done)
        self.worker.start()

    def _on_prog(self, pct: int, msg: str):
        self.bar.setValue(pct); self.status.setText(msg)

    def _on_fail(self, err: str):
        self.setEnabled(True)
        self.status.setText(self.tr("Failed."))
        QMessageBox.critical(self, self.tr("Linear Fit"), err)

    def _on_done(self, out_img: np.ndarray, step_name: str):
        self.setEnabled(True)
        self.status.setText(self.tr("Done."))

        # 1) Apply result via DocManager (ROI/full handled there)
        try:
            _preset = self._linear_fit_params()
            self.dm.apply_edit_to_active(
                out_img,
                step_name=step_name,
                metadata={"step_name": step_name,
                          "command_id": "linear_fit",
                          "preset": _preset},
            )
        except Exception as e:
            QMessageBox.warning(self, self.tr("Linear Fit"), self.tr("Applied, but could not update document:\n{0}").format(e))
        else:
            try:
                inf = getattr(self.worker, "info", None) or {}
                rescale_idx = int(self.combo_rescale.currentIndex())
                if self.mode == "rgb" and "meds" in inf:
                    _describe_linear_fit_rgb(inf["ref_idx"], inf["meds"], inf["scales"],
                                             int(self.combo_rgb.currentIndex()), rescale_idx, inf)
                elif "m_src" in inf:
                    ref = self.worker.job.ref
                    _describe_linear_fit_mono(
                        inf["m_src"], inf["m_ref"], rescale_idx, inf,
                        getattr(self, "_job_ref_name", ""),
                        ref is not None and ref.ndim == 3 and ref.shape[2] >= 3)
            except Exception:
                pass

        # 2) Remember this as the last headless-style command for Replay
        try:
            preset: dict = {
                "rescale_mode_idx": int(self.combo_rescale.currentIndex()),
                "mode": self.mode,
            }
            if self.mode == "rgb":
                preset["rgb_mode_idx"] = int(self.combo_rgb.currentIndex())
            else:
                # Mono: stash reference info for future enhancements
                if getattr(self, "_ref_docs", None):
                    idx = int(self.combo_ref.currentIndex())
                    if 0 <= idx < len(self._ref_docs):
                        ref_doc = self._ref_docs[idx]
                        ref_uid = getattr(ref_doc, "uid", None)
                        if ref_uid:
                            preset["ref_uid"] = ref_uid
                        preset["ref_name"] = ref_doc.display_name()

            # Walk up to a parent that knows how to remember headless commands
            mw = self.parent()
            while mw is not None and not hasattr(mw, "_remember_last_headless_command"):
                mw = mw.parent() if hasattr(mw, "parent") else None

            if mw is not None and hasattr(mw, "_remember_last_headless_command"):
                mw._remember_last_headless_command(
                    "linear_fit",
                    preset,
                    description=step_name or "Linear Fit",
                )
        except Exception:
            # Replay tracking should never break the dialog
            pass

        self.accept()


# --------------------------------------------------------------------------------------
# Public helpers for wiring into MainWindow
# --------------------------------------------------------------------------------------

def open_linear_fit_dialog(parent, doc_manager) -> None:
    """
    Bring up the Linear Fit dialog for the active view.
    Applies to active view via doc_manager on success.
    """
    doc = getattr(doc_manager, "get_active_document", lambda: None)()
    if doc is None or getattr(doc, "image", None) is None:
        from setiastro.saspro.widgets.action_prompt import offer_open_image
        offer_open_image(parent, _tr("Linear Fit"))
        return
    try:
        dlg = LinearFitDialog(parent, doc_manager, doc)
        dlg.exec()
    except Exception as e:
        QMessageBox.critical(parent, _tr("Linear Fit"), str(e))

def apply_linear_fit_via_preset(parent, doc_manager, active_doc, preset: dict | None) -> None:
    """
    Headless/DnD path: apply using a preset dict (from Shortcuts).
    If mono and no reference provided, asks the user to pick one.
    Expected preset keys:
        - rgb_mode_idx (int: 0..4)
        - rescale_mode_idx (int: 0..2)
    """
    preset = dict(preset or {})
    rescale_idx = int(preset.get("rescale_mode_idx", 1))

    img = np.asarray(active_doc.image)
    if img.ndim == 3 and img.shape[2] >= 3:
        rgb_idx = int(preset.get("rgb_mode_idx", 0))
        _info: dict = {}
        out, ref_idx, _meds, _scales = linear_fit_rgb(img, rgb_idx, rescale_idx, _info)
        names = ["R","G","B"]
        target = {0:"highest median", 1:"lowest median", 2:"Red", 3:"Green", 4:"Blue"}.get(rgb_idx, "highest median")
        step = f"Linear Fit (RGB → {names[ref_idx]} / {target})"
        # Onto active_doc itself, which a View Bundle's file run passes
        # without it ever being the active document.
        doc_manager.update_active_document(
            out, step_name=step, doc=active_doc,
            metadata={"step_name": step, "command_id": "linear_fit",
                      "preset": {"mode": "rgb",
                                 "rgb_mode_idx": rgb_idx,
                                 "rescale_mode_idx": rescale_idx}},
        )
        _describe_linear_fit_rgb(ref_idx, _meds, _scales, rgb_idx, rescale_idx, _info)
        return

    # MONO → prompt for reference
    # Enumerate other docs
    others = []
    for d in doc_manager.all_documents():
        if d is active_doc:
            continue
        if getattr(d, "image", None) is None:
            continue
        others.append(d)

    if not others:
        QMessageBox.information(parent, _tr("Linear Fit"), _tr(
            "Linear Fit on a mono image needs a second open image to match to.\n"
            "Open the reference image (File > Open, or drag a file onto SASpro), then try again."))
        return

    # small inline pick
    pick = QDialog(parent)
    pick.setWindowTitle(_tr("Choose Reference View"))
    vv = QVBoxLayout(pick)
    cb = QComboBox(pick)
    for d in others:
        cb.addItem(d.display_name())
    lbl_ref = QLabel(_tr("Reference view (median target):"))
    tip = _tr("The active mono image is scaled so its median matches this image's median.")
    lbl_ref.setToolTip(tip)
    cb.setToolTip(tip)
    vv.addWidget(lbl_ref)
    vv.addWidget(cb)
    bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, parent=pick)
    bb.accepted.connect(pick.accept); bb.rejected.connect(pick.reject)
    vv.addWidget(bb)
    if pick.exec() != QDialog.DialogCode.Accepted:
        return
    ref = np.asarray(others[cb.currentIndex()].image)

    _info: dict = {}
    out, _m_src, _m_ref = linear_fit_mono_to_ref(img, ref, rescale_idx, _info)
    step = f"Linear Fit (mono → {others[cb.currentIndex()].display_name()})"
    doc_manager.update_active_document(
        out, step_name=step, doc=active_doc,
        metadata={"step_name": step, "command_id": "linear_fit",
                  "preset": {"mode": "mono", "rescale_mode_idx": rescale_idx}},
    )
    _describe_linear_fit_mono(_m_src, _m_ref, rescale_idx, _info,
                              others[cb.currentIndex()].display_name(),
                              ref.ndim == 3 and ref.shape[2] >= 3)

def apply_linear_fit_to_doc(parent, target_doc, preset: dict | None) -> None:
    """
    Replay helper: apply Linear Fit to a specific ImageDocument
    (usually the *base* doc when 'Replay Last on Base' is used).

    Currently supports RGB images; mono replay-on-base will just
    show a friendly message so you don't get a silent no-op.
    """
    if target_doc is None or getattr(target_doc, "image", None) is None:
        QMessageBox.information(parent, _tr("Linear Fit"), _tr("No target image."))
        return

    preset = dict(preset or {})
    rescale_idx = int(preset.get("rescale_mode_idx", 1))

    img = np.asarray(target_doc.image)
    if img.ndim == 3 and img.shape[2] >= 3:
        rgb_idx = int(preset.get("rgb_mode_idx", 0))
        _info: dict = {}
        out, ref_idx, _meds, _scales = linear_fit_rgb(img, rgb_idx, rescale_idx, _info)

        names = ["R", "G", "B"]
        target = {
            0: "highest median",
            1: "lowest median",
            2: "Red",
            3: "Green",
            4: "Blue",
        }.get(rgb_idx, "highest median")

        step = f"Linear Fit (RGB → {names[ref_idx]} / {target})"
        meta = {"step_name": step, "bit_depth": "32-bit floating point"}
        try:
            target_doc.apply_edit(out.astype(np.float32, copy=False),
                                  metadata=meta,
                                  step_name=step)
            _describe_linear_fit_rgb(ref_idx, _meds, _scales, rgb_idx, rescale_idx, _info)
        except Exception as e:
            QMessageBox.warning(parent, _tr("Linear Fit"), _tr("Replay apply failed:\n{0}").format(e))
        return

    # Mono replay-on-base: we don't have the reference baked into the preset yet.
    QMessageBox.information(
        parent,
        _tr("Linear Fit"),
        _tr("Replay-on-base for mono Linear Fit is not implemented yet.\n"
        "Please re-run Linear Fit on this image via the dialog.")
    )

# -------- headless command runner (Scripts / Presets / Replay) ---------------
from setiastro.saspro.headless_utils import normalize_headless_main, unwrap_docproxy

def run_linear_fit_via_preset(main, preset=None, target_doc=None):
    from PyQt6.QtWidgets import QMessageBox
    from setiastro.saspro.linear_fit import apply_linear_fit_via_preset

    p = dict(preset or {})
    main, doc, dm = normalize_headless_main(main, target_doc)

    if dm is None:
        QMessageBox.warning(main or None, _tr("Linear Fit"), _tr("DocManager not available."))
        return
    if doc is None or getattr(doc, "image", None) is None:
        from setiastro.saspro.widgets.action_prompt import offer_open_image
        offer_open_image(main or None, _tr("Linear Fit"))
        return

    apply_linear_fit_via_preset(main, dm, doc, p)

def open_linear_fit_with_preset(main_window, preset: dict | None = None):
    """
    Open the live Linear Fit dialog seeded from a preset. Used by the
    double-click preset-open path (ShortcutManager.trigger_with_preset).

    Note: LinearFitDialog decides RGB-vs-mono from the ACTIVE image at
    construction, so the preset can only seed what the resulting dialog has
    widgets for (see seed_from_preset). Resolves the active doc from the active
    MDI subwindow first, matching how the other tools' openers resolve it.
    """
    doc = None
    try:
        sw = main_window.mdi.activeSubWindow()
        if sw is not None:
            w = sw.widget()
            doc = getattr(w, "document", None)
    except Exception:
        doc = None

    dm = getattr(main_window, "doc_manager", getattr(main_window, "docman", None))
    if doc is None and dm is not None:
        doc = (dm.get_active_document() if hasattr(dm, "get_active_document")
               else getattr(dm, "active_document", None))
    if doc is None or getattr(doc, "image", None) is None or dm is None:
        return

    try:
        dlg = LinearFitDialog(main_window, dm, doc)
    except Exception:
        return

    try:
        from setiastro.saspro.resources import linearfit_path
        dlg.setWindowIcon(QIcon(linearfit_path))
    except Exception:
        pass
    try:
        dlg.seed_from_preset(preset or {})
    except Exception:
        pass
    dlg.show(); dlg.raise_(); dlg.activateWindow()