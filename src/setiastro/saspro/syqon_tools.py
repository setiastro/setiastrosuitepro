# src/setiastro/saspro/syqon_tools.py
from __future__ import annotations

import os
from pathlib import Path
import numpy as np
from PyQt6.QtCore import Qt, QSettings, QUrl, QThread, QTimer, pyqtSignal, QCoreApplication
from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QComboBox,
    QStackedWidget, QWidget, QFormLayout, QGroupBox, QMessageBox,
    QCheckBox, QSpinBox, QDoubleSpinBox, QFileDialog, QProgressBar, QSlider
)
from PyQt6.QtGui import QIcon, QDesktopServices, QPixmap

from setiastro.saspro.resources import starnet_path

from setiastro.saspro.syqon_paths import syqon_prism_model_path
from setiastro.saspro.widgets.factory_reset import make_reset_button
from setiastro.saspro.widgets.guide_hint import point_at
from setiastro.saspro.widgets.image_utils import extract_mask_resized
from setiastro.saspro.denoise_engines.syqon_prism_engine import (
    prism_denoise_rgb01,
    clear_prism_models_cache,
)
from setiastro.saspro.starless_engines.syqon_nafnet_engine import (
    clear_axiom_models_cache,
)
from setiastro.saspro.remove_stars import (
    SyQonStarlessDialog,SyQonLivePreviewWindow, 
    _ProcDialog,
    _mtf_params_unlinked,
    _apply_mtf_unlinked_rgb,
    _invert_mtf_unlinked_rgb,
    _start_syqon_thread,
)
from setiastro.saspro.resources import starnet_path, get_icons


def _tr(text: str) -> str:
    return QCoreApplication.translate("SyQonTools", text)


def _set_tip(text: str, *widgets) -> None:
    """One tooltip on a control and the labels that name it (None is skipped)."""
    for w in widgets:
        if w is not None:
            w.setToolTip(text)


class _WorkerCloseGuardMixin:
    """
    Shared cancel/wait logic for pages that own a `proc_thr` QThread.

    `_safe_to_close()` returns True if it's safe to tear the widget down,
    False if the user chose to keep processing. Both the parent dialog's
    close paths and a page's own closeEvent route through this so a running
    GPU worker is never destroyed mid-run (which qFatal/aborts the process).
    """
    _WORKER_LABEL = "SyQon"

    def _stop_worker_blocking(self):
        thr = getattr(self, "proc_thr", None)
        if thr is not None and thr.isRunning():
            thr.cancel()
            # One tile of MPS inference can be slow to reach the cancel check.
            if not thr.wait(15000):
                thr.terminate()
                thr.wait(2000)
        self.proc_thr = None

    def _safe_to_close(self) -> bool:
        thr = getattr(self, "proc_thr", None)
        if thr is None or not thr.isRunning():
            return True
        from setiastro.saspro.widgets.action_prompt import Action, ask_action
        reply = ask_action(
            self,
            self.tr("{0} Running").format(self._WORKER_LABEL),
            self.tr("{0} is still processing.").format(self._WORKER_LABEL),
            [Action("keep", self.tr("Keep Processing"), "recommended",
                    self.tr("Leaves this window open until the run finishes.")),
             Action("stop", self.tr("Stop and Close"), "risky",
                    self.tr("Cancels the run (it may take a moment to finish the current "
                            "tile) and closes. This run's result is lost."))],
            icon="question",
        )
        if reply != "stop":
            return False
        self._stop_worker_blocking()
        return True


_SYQON_BUY_URL_PRISM_MINI = "https://github.com/setiastro/setiastrosuitepro/releases/download/benchmarkFIT/prism_mini"   # replace with exact URL when you have it
_SYQON_BUY_URL_PRISM_DEEP = "https://syqon.eu/prism"   # replace with exact URL when you have it

def _syqon_prism_buy_url_for(model_kind: str) -> str:
    mk = (model_kind or "prism_mini").lower().strip()
    return _SYQON_BUY_URL_PRISM_DEEP if mk == "prism_deep" else _SYQON_BUY_URL_PRISM_MINI

def _blend_result_with_mask(processed: np.ndarray, orig: np.ndarray, doc) -> np.ndarray:
    """
    Blend processed result with orig using doc's active mask.
    orig must already match the shape/dtype of processed.
    Returns processed unchanged if no mask is active or mask is invalid.
    The mask is read like every other SASpro tool reads it (shared helper):
    black protects, so an all-black mask leaves the image unchanged. No clip
    here: callers decide whether values beyond [0, 1] are kept.
    """
    oh, ow = processed.shape[:2]
    m = extract_mask_resized(doc, oh, ow)
    if m is None or m.size == 0:
        return processed

    out = processed.astype(np.float32)
    src = orig.astype(np.float32)

    if out.ndim == 3 and out.shape[2] >= 3:
        m = m[..., None]
        if src.ndim == 2:
            src = np.stack([src] * 3, axis=-1)
    elif out.ndim == 2:
        if src.ndim == 3:
            src = src[..., 0]

    result = m * out + (1.0 - m) * src
    if not np.isfinite(result).all():
        return processed  # safety net
    return result.astype(np.float32)

class SyQonToolsDialog(QDialog):
    def __init__(self, parent, docman, get_active_doc_callable, icon: QIcon | None = None):
        super().__init__(parent)
        self.docman = docman
        self.get_active_doc = get_active_doc_callable

        self.setWindowTitle(self.tr("SyQon Tools"))
        self.setMinimumSize(640, 520)
        if icon is not None:
            self.setWindowIcon(icon)

        self.settings = QSettings()

        lay = QVBoxLayout(self)

        top = QHBoxLayout()
        lbl_family = QLabel(self.tr("Tool family:"))
        top.addWidget(lbl_family)
        self.cmb_family = QComboBox(self)
        # Studio is the consolidated path (single SyQon neural CLI). The legacy
        # per-tool families below it are retained for backward compatibility.
        self.cmb_family.addItem(self.tr("Studio (all models)"), userData="studio")
        self.cmb_family.addItem(self.tr("Starless (legacy)"), userData="starless")
        self.cmb_family.addItem(self.tr("Denoise (legacy)"), userData="denoise")
        self.cmb_family.addItem(self.tr("Sharpening (legacy)"), userData="sharpening")
        _set_tip(self.tr(
            "Studio runs every SyQon model through the SyQon Studio app, which must be "
            "installed. The legacy entries run SyQon model files you install into SASpro yourself."),
            self.cmb_family, lbl_family)
        top.addWidget(self.cmb_family, 1)
        lay.addLayout(top)

        self.stack = QStackedWidget(self)
        lay.addWidget(self.stack, 1)

        # Lazy import avoids an import cycle (syqon_studio imports helpers from
        # this module at load time; this module must not import it at top level).
        from setiastro.saspro.syqon_studio import _SyQonStudioHubPage

        self.page_studio = _SyQonStudioHubPage(self)
        self.page_starless = _SyQonStarlessHubPage(self)
        self.page_denoise = _SyQonDenoiseHubPage(self)
        self.page_sharpen = _SyQonSharpenHubPage(self)

        self.stack.addWidget(self.page_studio)
        self.stack.addWidget(self.page_starless)
        self.stack.addWidget(self.page_denoise)
        self.stack.addWidget(self.page_sharpen)

        btns = QHBoxLayout()
        self.btn_launch = QPushButton(self.tr("Open Tool"), self)
        self.btn_launch.setToolTip(self.tr(
            "Runs the selected tool on the active image. The result replaces the image; "
            "Ctrl+Z undoes it."))
        self.btn_close = QPushButton(self.tr("Close"), self)
        self.btn_launch.clicked.connect(self._launch_selected_tool)
        self.btn_close.clicked.connect(self.reject)
        self.btn_reset = make_reset_button(self)
        self.btn_reset.clicked.connect(self._reset_to_factory)
        btns.addStretch(1)
        btns.addWidget(self.btn_launch)
        btns.addWidget(self.btn_reset)
        btns.addWidget(self.btn_close)
        lay.addLayout(btns)

        self.cmb_family.currentIndexChanged.connect(self._on_family_changed)

        # restore last-used family
        saved_family = str(self.settings.value("syqon/tools/last_family", "studio", type=str) or "studio")
        idx = self.cmb_family.findData(saved_family)
        if idx < 0:
            idx = self.cmb_family.findData("studio")
        if idx >= 0:
            self.cmb_family.setCurrentIndex(idx)

        self._sync_page()
        self.cmb_family.currentIndexChanged.connect(self._on_family_changed)
        self.cmb_family.currentIndexChanged.connect(self._maybe_embed_starless)
        self._sync_page()
        self._maybe_embed_starless()

        # ── follow the active view (same idiom as Statistical Stretch) ─────
        # Re-point the visible tool at the newly-active document on a view
        # switch instead of forcing a close/reopen. Released on close so it
        # never keeps firing after the dialog is gone.
        self._follow_conn = None
        _main = self.parent()
        if _main is not None and hasattr(_main, "currentDocumentChanged"):
            try:
                _main.currentDocumentChanged.connect(self._on_active_doc_changed)
                self._follow_conn = True
            except Exception:
                self._follow_conn = None
        # reject()/accept()/Esc emit finished; the window-X path goes through
        # closeEvent — both route to the same idempotent release.
        try:
            self.finished.connect(lambda *_: self._release_active_view_hook())
        except Exception:
            pass
        
    def _reset_to_factory(self):
        """Every page that knows its factory settings goes back to them. The
        tool-family choice is just which page is showing, so it stays."""
        emb = getattr(self.page_starless, "_embedded_dlg", None)
        pages = (self.page_studio, self.page_denoise, self.page_sharpen, emb)
        for page in pages:
            thr = getattr(page, "proc_thr", None)
            try:
                if thr is not None and thr.isRunning():
                    return
            except RuntimeError:
                pass
        for page in pages:
            fn = getattr(page, "_reset_to_factory", None)
            if callable(fn):
                fn()

    def _maybe_embed_starless(self, *_):
        if self.cmb_family.currentData() != "starless":
            return
        doc = self.get_active_doc()
        if doc is None or getattr(doc, "image", None) is None:
            return
        self.page_starless.ensure_embedded(self.parent(), doc)

    def _on_family_changed(self, *_):
        self.settings.setValue("syqon/tools/last_family", str(self.cmb_family.currentData() or "studio"))
        self._sync_page()

    def _sync_page(self):
        key = self.cmb_family.currentData()
        if key == "studio":
            self.stack.setCurrentWidget(self.page_studio)
            self.btn_launch.setVisible(True)
            self.btn_launch.setText(self.tr("Process"))
        elif key == "starless":
            self.stack.setCurrentWidget(self.page_starless)
            self.btn_launch.setVisible(False)
        elif key == "denoise":
            self.stack.setCurrentWidget(self.page_denoise)
            self.btn_launch.setVisible(True)
            self.btn_launch.setText(self.tr("Process"))
        else:
            self.stack.setCurrentWidget(self.page_sharpen)
            self.btn_launch.setVisible(True)
            self.btn_launch.setText(self.tr("Process"))

    def _launch_selected_tool(self):
        doc = self.get_active_doc()
        if doc is None or getattr(doc, "image", None) is None:
            # Offer File > Open (the main window's prompt); once an image is
            # open, process it.
            prompt = getattr(self.parent(), "_prompt_open_image", None)
            if callable(prompt):
                if not prompt("SyQon Tools"):
                    return
                doc = self.get_active_doc()
            if doc is None or getattr(doc, "image", None) is None:
                if not callable(prompt):
                    from setiastro.saspro.widgets.action_prompt import offer_open_image
                    offer_open_image(self, self.tr("SyQon Tools"))
                return

        key = self.cmb_family.currentData()

        if key == "studio":
            self.page_studio.process_document(doc, self.parent())
            return

        if key == "starless":
            # Already embedded — the Process button inside SyQonStarlessDialog handles it
            self.page_starless.ensure_embedded(self.parent(), doc)
            return

        if key == "denoise":
            self.page_denoise.process_document(doc, self.parent())
            return
        else:
            self.page_sharpen.process_document(doc, self.parent())

    def _on_active_doc_changed(self, doc=None):
        # Active view changed — re-point the currently visible tool page.
        if doc is None or getattr(doc, "image", None) is None:
            try:
                doc = self.get_active_doc()
            except Exception:
                doc = None
        if doc is None or getattr(doc, "image", None) is None:
            return

        current = self.stack.currentWidget()

        # Starless embeds a live dialog bound to a specific doc — rebuild it
        # against the new doc, but only while it's the visible page, already
        # embedded, and the doc actually changed (so a spurious re-activation
        # of the same view doesn't wipe in-progress settings).
        if current is self.page_starless:
            emb = getattr(self.page_starless, "_embedded_dlg", None)
            # emb is None: the page opened with no image and is still empty;
            # this is the first image to build it for.
            if emb is None or getattr(emb, "doc", None) is not doc:
                # Defer the rebuild. currentDocumentChanged can be emitted
                # synchronously from INSIDE the embedded dialog's own finished
                # handler (the Starless CLI import pushes its result as a new
                # document). Rebuilding here would setParent(None)/deleteLater
                # that very dialog while its callback is still on the stack ->
                # use-after-free / qFatal. Deferring lets the handler unwind,
                # and the rebuild is skipped if a worker is still running.
                self.page_starless.schedule_rebuild(self.parent(), doc)
            return

        # Denoise / Sharpen re-fetch the active doc at Process time; nothing to
        # rebuild, just keep any cached reference current for live preview.
        if hasattr(current, "doc"):
            try:
                current.doc = doc
            except Exception:
                pass

    def _release_active_view_hook(self):
        # Idempotent — safe to call from both `finished` and closeEvent.
        if getattr(self, "_follow_conn", None):
            try:
                _main = self.parent()
                if _main is not None and hasattr(_main, "currentDocumentChanged"):
                    _main.currentDocumentChanged.disconnect(self._on_active_doc_changed)
            except Exception:
                pass
            self._follow_conn = None

    def _all_pages_safe_to_close(self) -> bool:
        # Any hub page with a running worker gets a chance to veto the close.
        for attr in ("page_studio", "page_denoise", "page_sharpen"):
            page = getattr(self, attr, None)
            if page is not None and hasattr(page, "_safe_to_close"):
                if not page._safe_to_close():
                    return False
        return True

    def done(self, result):
        # reject() (Close button / Esc) and accept() both funnel through done()
        # WITHOUT calling closeEvent — guard here so a running worker isn't
        # destroyed when the widget tree is torn down.
        if not self._all_pages_safe_to_close():
            return
        super().done(result)

    def closeEvent(self, ev):
        # Window-X path. reject()/accept() go through done() above instead.
        if not self._all_pages_safe_to_close():
            ev.ignore()
            return
        self._release_active_view_hook()
        super().closeEvent(ev)

class _SyQonStarlessHubPage(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._embedded_dlg = None
        self._pending_rebuild = None
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self._lay = lay
        # Shown until an image is active; the Starless controls then replace it.
        self._lbl_no_image = QLabel(self.tr(
            "Open an image (File > Open), or click an image window, to use SyQon Starless "
            "here."), self)
        self._lbl_no_image.setWordWrap(True)
        self._lbl_no_image.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(self._lbl_no_image)

    def ensure_embedded(self, main, doc):
        """
        Called when the user switches to the Starless tab.
        Embeds SyQonStarlessDialog as a child widget (not shown as a dialog).
        Rebuilds it if the doc changed.
        """
        from setiastro.saspro.remove_stars import SyQonStarlessDialog

        if self._embedded_dlg is not None:
            # clear old one
            self._lay.removeWidget(self._embedded_dlg)
            self._embedded_dlg.setParent(None)
            self._embedded_dlg.deleteLater()
            self._embedded_dlg = None

        dlg = SyQonStarlessDialog(main, doc, parent=self)
        # Make it behave as an embedded widget, not a top-level dialog
        dlg.setWindowFlags(Qt.WindowType.Widget)
        dlg.setModal(False)

        # Hide the Close button since we're embedded — user closes via SyQon Tools
        try:
            dlg.btn_close.hide()
        except Exception:
            pass

        self._embedded_dlg = dlg
        self._lbl_no_image.hide()
        self._lay.addWidget(dlg)
        dlg.show()

    def schedule_rebuild(self, main, doc):
        """Defer + coalesce a rebuild of the embedded Starless dialog.

        Never rebuild synchronously from a doc-changed signal: that signal
        can fire from inside the embedded dialog's own finished handler (the
        standalone CLI import pushing its result as a new document), and
        tearing the dialog down mid-callback aborts the process.
        """
        self._pending_rebuild = (main, doc)
        QTimer.singleShot(0, self._do_pending_rebuild)

    def _do_pending_rebuild(self):
        pending = getattr(self, "_pending_rebuild", None)
        self._pending_rebuild = None
        if not pending:
            return
        main, doc = pending
        emb = self._embedded_dlg
        if emb is None:
            # Nothing embedded yet (no image when the page was shown): build it.
            try:
                self.ensure_embedded(main, doc)
            except Exception:
                pass
            return
        # Don't rip the dialog out from under a running worker (also a qFatal).
        thr = getattr(emb, "proc_thr", None)
        try:
            if thr is not None and thr.isRunning():
                return
        except Exception:
            pass
        # The active doc may have changed again while we waited; only rebuild
        # if the embedded dialog is still pointed at a different doc.
        if getattr(emb, "doc", None) is doc:
            return
        try:
            self.ensure_embedded(main, doc)
        except Exception:
            pass

class _SyQonDenoiseHubPage(_WorkerCloseGuardMixin, QWidget):
    _WORKER_LABEL = "SyQon Prism Denoise"
    # Factory settings: the fallbacks __init__ reads when nothing is saved,
    # in the get_preset / seed_from_preset keys.
    _FACTORY = {
        "prism_model_kind": "prism_mini", "prism_tile_size": 512,
        "prism_overlap": 64, "prism_pad": 64, "prism_strength": 0.85,
        "prism_use_mtf": True, "prism_mtf_target_median": 0.10,
        "prism_use_amp": False,
    }

    def __init__(self, parent=None):
        super().__init__(parent)

        self.proc_thr = None
        self.doc = None
        self.main = None
        self._scale_factor = 1.0
        self._orig_was_mono = False
        self._do_mtf = False
        self._mtf_params = None

        self.settings = QSettings()
        self.icons = get_icons()

        lay = QVBoxLayout(self)

        # --- Prism logo ---
        self.lbl_logo = QLabel(self)
        self.lbl_logo.setAlignment(Qt.AlignmentFlag.AlignCenter)
        try:
            pm = QPixmap(self.icons.SYQON_PRISM)
            if not pm.isNull():
                self.lbl_logo.setPixmap(
                    pm.scaledToWidth(260, Qt.TransformationMode.SmoothTransformation)
                )
                lay.addWidget(self.lbl_logo)
        except Exception:
            pass

        box = QGroupBox("SyQon Prism Denoise", self)
        form = QFormLayout(box)

        self.cmb_model = QComboBox(self)
        self.cmb_model.addItem(self.tr("Prism Mini (free)"), userData="prism_mini")
        self.cmb_model.addItem(self.tr("Prism Deep (paid)"), userData="prism_deep")
        self.cmb_model.currentIndexChanged.connect(self._on_model_changed)
        form.addRow(self.tr("Model:"), self.cmb_model)
        _set_tip(self.tr(
            "Which Prism denoise model to run. Mini is free; Deep is bought from SyQon. "
            "Install each one once with the buttons below."),
            self.cmb_model, form.labelForField(self.cmb_model))

        self.lbl_model_path = QLabel("", self)
        self.lbl_model_path.setWordWrap(True)
        form.addRow(self.tr("Installed model path:"), self.lbl_model_path)

        btn_row = QHBoxLayout()
        self.btn_buy = QPushButton(self.tr("Get Model Here..."), self)
        self.btn_install = QPushButton(self.tr("Install Downloaded Model..."), self)
        self.btn_remove = QPushButton(self.tr("Remove Model"), self)
        self.btn_clear_cache = QPushButton(self.tr("Clear AI Cache"), self)
        self.btn_buy.setToolTip(self.tr(
            "Opens the selected model's download page in your web browser (Prism Deep is "
            "bought from SyQon). Then click Install Downloaded Model... and pick the file."))
        self.btn_install.setToolTip(self.tr(
            "Pick the model file you downloaded; SASpro copies it into its own model folder. "
            "Prism Deep must be the file named prism_sas395.pt."))
        self.btn_remove.setToolTip(self.tr(
            "Deletes SASpro's installed copy of the selected model. The file you downloaded "
            "is not touched."))
        self.btn_clear_cache.setToolTip(self.tr(
            "Frees the Prism and Axiom models SASpro keeps loaded in memory. The next run "
            "loads them again, so it starts slower."))

        self.btn_buy.clicked.connect(self._open_buy_page)
        self.btn_install.clicked.connect(self._install_model)
        self.btn_remove.clicked.connect(self._remove_model)
        self.btn_clear_cache.clicked.connect(self._clear_ai_cache)

        btn_row.addWidget(self.btn_buy)
        btn_row.addWidget(self.btn_install)
        btn_row.addWidget(self.btn_remove)
        btn_row.addWidget(self.btn_clear_cache)
        self.chk_live_preview = QCheckBox(self.tr("Live tile preview (slower)"), self)
        self.chk_live_preview.setChecked(False)
        self.chk_live_preview.setToolTip(self.tr(
            "Opens a window that shows each tile as Prism finishes it, so you can watch "
            "the run. Makes processing slower."))
        lay.addWidget(self.chk_live_preview)

        self.preview_win = None
        self.chk_live_preview.toggled.connect(self._toggle_live_preview_window)
        btn_wrap = QWidget(self)
        btn_wrap.setLayout(btn_row)
        form.addRow("", btn_wrap)

        self.lbl_status = QLabel("", self)
        self.lbl_status.setWordWrap(True)
        form.addRow("", self.lbl_status)

        self.spin_tile = QSpinBox(self)
        self.spin_tile.setRange(128, 2048)
        self.spin_tile.setValue(int(self.settings.value("syqon/prism_tile_size", 512)))
        form.addRow(self.tr("Tile size:"), self.spin_tile)

        self.spin_overlap = QSpinBox(self)
        self.spin_overlap.setRange(16, 512)
        self.spin_overlap.setValue(int(self.settings.value("syqon/prism_overlap", 64)))
        form.addRow(self.tr("Overlap:"), self.spin_overlap)

        # --- NEW: edge padding (for tile context) ---
        self.spin_pad = QSpinBox(self)
        self.spin_pad.setRange(0, 2048)
        # default: at least overlap, with a little cushion (old behavior)
        default_pad = max(int(self.settings.value("syqon/prism_overlap", 64)), 32)
        self.spin_pad.setValue(int(self.settings.value("syqon/prism_pad", default_pad)))
        form.addRow(self.tr("Edge pad (px):"), self.spin_pad)
        _set_tip(self.tr(
            "The image is processed in square tiles of this size, in pixels. Larger tiles "
            "need more GPU memory; lower it if a run fails for lack of memory. Typical 512."),
            self.spin_tile, form.labelForField(self.spin_tile))
        _set_tip(self.tr(
            "Pixels each tile shares with its neighbors, blended to hide seams. "
            "Higher = smoother seams, slower. Typical 64."),
            self.spin_overlap, form.labelForField(self.spin_overlap))
        _set_tip(self.tr(
            "Mirrors this many pixels around the image border before tiling so edge tiles "
            "have context; they are cropped off afterward. 0 = no padding. Typical: same as Overlap."),
            self.spin_pad, form.labelForField(self.spin_pad))

        pad_help = QLabel(self.tr(
            "Pads edges before tiling (reflect) to prevent border artifacts.\n"
            "Typical: overlap or overlap+32. 0 disables padding."
        ))
        pad_help.setWordWrap(True)
        pad_help.setStyleSheet("color:#888;")
        form.addRow("", pad_help)

        self.chk_mtf = QCheckBox(self.tr("Apply temporary stretch for model (recommended)"), self)
        self.chk_mtf.setChecked(bool(self.settings.value("syqon/prism_use_mtf", True, type=bool)))
        form.addRow("", self.chk_mtf)

        self.spin_mtf_median = QDoubleSpinBox(self)
        self.spin_mtf_median.setRange(0.01, 0.50)
        self.spin_mtf_median.setSingleStep(0.01)
        self.spin_mtf_median.setDecimals(3)
        self.spin_mtf_median.setValue(float(self.settings.value("syqon/prism_mtf_target_median", 0.10)))
        form.addRow(self.tr("Temp stretch target median:"), self.spin_mtf_median)
        self.chk_mtf.setToolTip(self.tr(
            "Stretches a linear image before Prism sees it and undoes the stretch on the "
            "result, so the image stays linear. Turn off only if the image is already stretched."))
        _set_tip(self.tr(
            "Background brightness the temporary stretch aims for, on a 0-1 scale. "
            "Higher = brighter image fed to the model. Typical 0.10."),
            self.spin_mtf_median, form.labelForField(self.spin_mtf_median))
        saved_strength = float(self.settings.value("syqon/prism_strength", 0.85))

        self.sld_strength = QSlider(Qt.Orientation.Horizontal, self)
        self.sld_strength.setRange(0, 100)
        self.sld_strength.setSingleStep(1)
        self.sld_strength.setPageStep(5)
        self.sld_strength.setValue(int(round(saved_strength * 100.0)))

        self.spin_strength = QDoubleSpinBox(self)
        self.spin_strength.setRange(0.0, 1.0)
        self.spin_strength.setSingleStep(0.01)
        self.spin_strength.setDecimals(2)
        self.spin_strength.setValue(saved_strength)

        self._syncing_strength = False

        def _slider_to_spin(v: int):
            if self._syncing_strength:
                return
            self._syncing_strength = True
            self.spin_strength.setValue(v / 100.0)
            self._syncing_strength = False

        def _spin_to_slider(v: float):
            if self._syncing_strength:
                return
            self._syncing_strength = True
            self.sld_strength.setValue(int(round(v * 100.0)))
            self._syncing_strength = False

        self.sld_strength.valueChanged.connect(_slider_to_spin)
        self.spin_strength.valueChanged.connect(_spin_to_slider)

        strength_row = QWidget(self)
        strength_lay = QHBoxLayout(strength_row)
        strength_lay.setContentsMargins(0, 0, 0, 0)
        strength_lay.setSpacing(8)
        strength_lay.addWidget(self.sld_strength, 1)
        strength_lay.addWidget(self.spin_strength)

        form.addRow(self.tr("Strength:"), strength_row)
        _set_tip(self.tr(
            "Blend of the denoised result with the original: 1.00 = fully denoised, "
            "0 = unchanged. Lower keeps more of the original grain. Typical 0.85."),
            self.sld_strength, self.spin_strength, form.labelForField(strength_row))

        self.chk_mtf.toggled.connect(lambda on: self.spin_mtf_median.setEnabled(bool(on)))
        self.spin_mtf_median.setEnabled(self.chk_mtf.isChecked())
        self.chk_amp = QCheckBox(self.tr("Use AMP (mixed precision)"), self)
        self.chk_amp.setChecked(bool(self.settings.value("syqon/prism_use_amp", False, type=bool)))
        self.chk_amp.setToolTip(self.tr(
            "Runs the model at 16-bit precision on NVIDIA and Apple Silicon GPUs: faster "
            "and uses less GPU memory. Has no effect on other devices."))
        form.addRow("", self.chk_amp)

        lay.addWidget(box)
        self.pbar = QProgressBar(self)
        self.pbar.setRange(0, 100)
        self.pbar.setValue(0)
        self.pbar.setVisible(False)
        lay.addWidget(self.pbar)
        info = QLabel(self.tr(
            "Prism Mini and Prism Deep use SyQon’s denoise models. "
            "Install the downloaded model file here after obtaining it from SyQon."
        ))
        info.setWordWrap(True)
        lay.addWidget(info)
        lay.addStretch(1)
        self.btn_cancel = QPushButton(self.tr("Cancel"), self)
        self.btn_cancel.setVisible(False)
        self.btn_cancel.clicked.connect(self._cancel_processing)
        lay.addWidget(self.btn_cancel)
        saved_kind = str(self.settings.value("syqon/prism_model_kind", "prism_mini"))
        idx = self.cmb_model.findData(saved_kind)
        if idx >= 0:
            self.cmb_model.setCurrentIndex(idx)

        self._refresh_state()

        # --- preset drag handle (grip), pinned lower-left ---
        try:
            from setiastro.saspro.shortcuts import PresetDragHandle
            try:
                from setiastro.saspro.resources import syqon_path
                _grip_icon = QIcon(syqon_path)
            except Exception:
                _grip_icon = QIcon()
            drag_row = QHBoxLayout()
            drag_row.setContentsMargins(0, 0, 0, 0)
            self.preset_drag_handle = PresetDragHandle(
                "syqontools", self.get_preset, icon=_grip_icon,
                tooltip=self.tr("Drag to the canvas to create a SyQon Prism (Denoise) shortcut.\n"
                        "Drop directly on an image to apply it headlessly."),
                parent=self,
            )
            drag_row.addWidget(self.preset_drag_handle)
            drag_row.addStretch(1)
            self.layout().addLayout(drag_row)
        except Exception:
            pass

    # ── preset emit / seed (grip + double-click) ───────────────────────
    def get_preset(self) -> dict:
        """
        Emit the prism_* prefixed schema that run_syqon_tools_via_preset /
        _run_syqon_prism_headless read — NOT the unprefixed replay_last keys.
        Includes family so the shared consumer routes to denoise.
        """
        return {
            "family":                  "denoise",
            "prism_model_kind":        self.model_kind(),
            "prism_tile_size":         int(self.spin_tile.value()),
            "prism_overlap":           int(self.spin_overlap.value()),
            "prism_pad":               int(self.spin_pad.value()),
            "prism_strength":          float(self.spin_strength.value()),
            "prism_use_mtf":           bool(self.chk_mtf.isChecked()),
            "prism_mtf_target_median": float(self.spin_mtf_median.value()),
            "prism_use_amp":           bool(self.chk_amp.isChecked()),
        }

    def seed_from_preset(self, preset: dict | None):
        p = dict(preset or {})

        mk = str(p.get("prism_model_kind", self.model_kind())).lower()
        i = self.cmb_model.findData(mk)
        if i >= 0:
            self.cmb_model.blockSignals(True)
            try:
                self.cmb_model.setCurrentIndex(i)
            finally:
                self.cmb_model.blockSignals(False)

        def _seti(spin, key, lo, hi):
            if key in p:
                try:
                    spin.setValue(max(lo, min(hi, int(p[key]))))
                except (TypeError, ValueError):
                    pass

        _seti(self.spin_tile,    "prism_tile_size", 128, 2048)
        _seti(self.spin_overlap, "prism_overlap",    16,  512)
        _seti(self.spin_pad,     "prism_pad",         0, 2048)

        if "prism_strength" in p:
            try:
                self.spin_strength.setValue(max(0.0, min(1.0, float(p["prism_strength"]))))
            except (TypeError, ValueError):
                pass  # slider follows via its sync signal

        if "prism_use_mtf" in p:
            self.chk_mtf.setChecked(bool(p["prism_use_mtf"]))
        if "prism_mtf_target_median" in p:
            try:
                self.spin_mtf_median.setValue(max(0.01, min(0.50, float(p["prism_mtf_target_median"]))))
            except (TypeError, ValueError):
                pass
        if "prism_use_amp" in p:
            self.chk_amp.setChecked(bool(p["prism_use_amp"]))

        # chk_mtf drives spin_mtf_median enable-state via its toggled signal;
        # sync by hand in case setChecked didn't change state.
        self.spin_mtf_median.setEnabled(self.chk_mtf.isChecked())

        self._refresh_state()

    def _reset_to_factory(self):
        # Installed models and the live-preview toggle are left alone.
        if self.proc_thr is not None and self.proc_thr.isRunning():
            return
        self.seed_from_preset(self._FACTORY)
        self._save_settings()   # otherwise saved only on Process

    def _save_settings(self):
        self.settings.setValue("syqon/prism_tile_size", int(self.spin_tile.value()))
        self.settings.setValue("syqon/prism_overlap", int(self.spin_overlap.value()))
        self.settings.setValue("syqon/prism_use_amp", bool(self.chk_amp.isChecked()))
        self.settings.setValue("syqon/prism_use_mtf", bool(self.chk_mtf.isChecked()))
        self.settings.setValue("syqon/prism_pad", int(self.spin_pad.value()))
        self.settings.setValue("syqon/prism_strength", float(self.spin_strength.value()))
        self.settings.setValue("syqon/prism_mtf_target_median", float(self.spin_mtf_median.value()))
        self.settings.setValue("syqon/prism_model_kind", self.model_kind())

    def _toggle_live_preview_window(self, on: bool):
            on = bool(on)
            if not on:
                try:
                    if self.preview_win is not None:
                        self.preview_win.hide()
                except Exception:
                    pass
                return

            if self.preview_win is None:
                self.preview_win = SyQonLivePreviewWindow(
                    parent=self,
                    title=self.tr("SyQon Prism Live Preview"),
                    icon=self.window().windowIcon(),
                )
                self.preview_win.finished.connect(
                    lambda *_: self.chk_live_preview.setChecked(False)
                )

            self.preview_win.show()
            self.preview_win.raise_()
            self.preview_win.activateWindow()

    def _on_worker_preview(self, qimg):
        try:
            if not self.chk_live_preview.isChecked():
                return
            if qimg is None:
                return
            if self.preview_win is None:
                self._toggle_live_preview_window(True)
            if self.preview_win is not None and self.preview_win.isVisible():
                self.preview_win.set_frame(qimg)
        except Exception:
            pass

    def _cancel_processing(self):
        thr = getattr(self, "proc_thr", None)
        if thr is not None and thr.isRunning():
            thr.cancel()
            self.btn_cancel.setEnabled(False)
            self.lbl_status.setText(self.tr("Cancelling… finishing current tile."))

    def model_kind(self) -> str:
        return str(self.cmb_model.currentData() or "prism_mini")

    def _model_dst_path(self):
        return syqon_prism_model_path(self.model_kind())

    def _have_model(self) -> bool:
        try:
            return self._installed_model_path() is not None
        except Exception:
            return False

    def _point_at_install(self):
        """The selected model is missing: take the user to the install button."""
        point_at(self.btn_install, self.tr(
            "The selected Prism model is not installed. Click Get Model Here... to download "
            "it, then click Install Downloaded Model... and pick the downloaded file."))


    def _on_model_changed(self, *_):
        self.settings.setValue("syqon/prism_model_kind", self.model_kind())
        self._refresh_state()

    def _refresh_state(self):
        mk = self.model_kind()
        installed_path = self._installed_model_path()

        src_path = str(self.settings.value(self._src_model_settings_key(), "", type=str) or "")

        if installed_path is not None:
            self.lbl_model_path.setText(str(installed_path))
        else:
            self.lbl_model_path.setText(self.tr("Not installed"))
            self.settings.remove(self._installed_model_settings_key())

        if mk == "prism_deep":
            expected = self.tr("the Prism Deep model file named prism_sas395.pt")
        else:
            expected = self.tr("the Prism Mini model file")

        if installed_path is not None:
            msg = self.tr("Ready (Prism model installed).")
            if src_path:
                msg += self.tr("\nLast installed from: {0}").format(src_path)
            self.lbl_status.setText(msg)
            self.btn_remove.setEnabled(True)
        else:
            self.lbl_status.setText(self.tr(
                "Prism model is not installed.\n\n"
                "1) Click 'Get Model Here...' to obtain it from SyQon.\n"
                "2) Click 'Install Downloaded Model...' and select:\n"
                "   {0}").format(expected)
            )
            self.btn_remove.setEnabled(False)

        self.btn_buy.setEnabled(True)
        self.btn_install.setEnabled(True)


    def _model_base_dir(self) -> Path:
        return syqon_prism_model_path(self.model_kind()).parent

    def _installed_model_settings_key(self) -> str:
        return f"syqon/prism_model_installed_path/{self.model_kind()}"

    def _src_model_settings_key(self) -> str:
        return f"syqon/prism_model_src_path/{self.model_kind()}"

    def _installed_model_path(self) -> Path | None:
        # 1) prefer remembered installed path
        p = str(self.settings.value(self._installed_model_settings_key(), "", type=str) or "").strip()
        if p:
            pp = Path(p)
            if pp.exists() and pp.is_file():
                return pp

        # 2) fallback for older installs that used canonical path
        legacy = self._model_dst_path()
        if legacy.exists() and legacy.is_file():
            return legacy

        return None


    def _open_buy_page(self):
        url = _syqon_prism_buy_url_for(self.model_kind())
        if not url:
            QMessageBox.information(
                self,
                "SyQon Prism",
                self.tr("The purchase/download URL is not configured yet.")
            )
            return
        QDesktopServices.openUrl(QUrl(url))

    def _install_model(self):
        mk = self.model_kind()

        if mk == "prism_deep":
            dlg_title = self.tr("Select Prism Deep model file")
            required_name = "prism_sas395.pt"
        else:
            dlg_title = self.tr("Select Prism Mini model file")
            required_name = None

        src_path, _ = QFileDialog.getOpenFileName(
            self,
            dlg_title,
            "",
            "PyTorch model (*.pt);;All Files (*)"
        )
        if not src_path:
            return

        src = Path(src_path)
        if not src.exists():
            QMessageBox.warning(self, "SyQon Prism", self.tr("Selected file does not exist."))
            return

        # Prism Deep: only accept the exact required filename
        if required_name is not None and src.name != required_name:
            from setiastro.saspro.widgets.action_prompt import Action, ask_action
            if ask_action(
                self,
                "SyQon Prism",
                self.tr("Invalid Prism Deep model selected.\n\n"
                "Expected filename:\n{0}\n\n"
                "Selected filename:\n{1}").format(required_name, src.name),
                [Action("pick", self.tr("Choose Another File…"), "recommended",
                        self.tr("Pick {0} and install it.").format(required_name))],
            ) == "pick":
                self._install_model()
            return

        base_dir = self._model_base_dir()
        base_dir.mkdir(parents=True, exist_ok=True)
        dst = base_dir / src.name


        try:
            import shutil
            shutil.copy2(str(src), str(dst))
        except Exception as e:
            QMessageBox.critical(self, "SyQon Prism", self.tr("Failed to install model:\n{0}").format(e))
            self._refresh_state()
            return

        self.settings.setValue(self._src_model_settings_key(), str(src))
        self.settings.setValue(self._installed_model_settings_key(), str(dst))

        self._refresh_state()

    def _remove_model(self):
        mk = self.model_kind()
        dst = self._installed_model_path()
        if dst is None:
            self.settings.remove(self._src_model_settings_key())
            self.settings.remove(self._installed_model_settings_key())
            self._refresh_state()
            return


        from setiastro.saspro.widgets.action_prompt import Action, ask_action
        reply = ask_action(
            self,
            self.tr("Remove Model"),
            self.tr("Remove the installed Prism model from disk?"),
            [Action("keep", self.tr("Keep Model"), "recommended",
                    self.tr("Leaves the model installed.")),
             Action("remove", self.tr("Remove Model"), "risky",
                    self.tr("Deletes the installed model file. To use it again, install "
                            "it again from the file you downloaded."))],
            icon="question",
        )
        if reply != "remove":
            return

        try:
            dst.unlink(missing_ok=True)
        except Exception:
            try:
                if dst.exists():
                    os.remove(str(dst))
            except Exception:
                pass

        self.settings.remove(self._src_model_settings_key())
        self.settings.remove(self._installed_model_settings_key())

        self._refresh_state()
            
    
    def _set_busy(self, busy: bool):
        self.btn_buy.setEnabled(not busy)
        self.btn_install.setEnabled(not busy)
        self.btn_remove.setEnabled((not busy) and self._have_model())
        self.btn_clear_cache.setEnabled(not busy)

        self.cmb_model.setEnabled(not busy)
        self.spin_tile.setEnabled(not busy)
        self.spin_overlap.setEnabled(not busy)
        self.spin_pad.setEnabled(not busy)
        self.chk_mtf.setEnabled(not busy)
        self.spin_strength.setEnabled(not busy)
        self.spin_mtf_median.setEnabled((not busy) and self.chk_mtf.isChecked())
        self.chk_amp.setEnabled(not busy)
        self.chk_live_preview.setEnabled((not busy))
        self.pbar.setVisible(busy)
        self.btn_cancel.setVisible(busy)
        self.btn_cancel.setEnabled(busy)
        if busy:
            self.pbar.setRange(0, 100)
            self.pbar.setValue(0)


    def _on_worker_progress(self, pct: int, stage: str):
        self.pbar.setValue(int(pct))
        if stage:
            self.lbl_status.setText(stage)


    def _on_worker_finished(self, denoised_s, info: dict, err: str):
        # If proc_thr was cleared by closeEvent, we're already shutting down
        if getattr(self, "proc_thr", None) is None and err == "__cancelled__":
            return

        if err == "__cancelled__":
            self._set_busy(False)
            self.lbl_status.setText(self.tr("Cancelled."))
            self.proc_thr = None
            self._refresh_state()
            return
        try:
            if self.preview_win is not None:
                self.preview_win.hide()
        except Exception:
            pass
        if err:
            self._set_busy(False)
            self.proc_thr = None
            QMessageBox.critical(self, "SyQon Prism", err)
            self._refresh_state()
            return

        try:
            if hasattr(self.main, "_log"):
                self.main._log(
                    f"SyQon Prism backend: device={info.get('device')} "
                    f"torch={info.get('torch_version')} file={info.get('torch_file')}"
                )
        except Exception:
            pass

        scale_factor = self._scale_factor
        orig_was_mono = self._orig_was_mono
        do_mtf = bool(self._do_mtf)
        mtf_params = self._mtf_params

        if denoised_s.ndim == 2:
            denoised_s = np.stack([denoised_s] * 3, axis=-1)

        denoised_lin = denoised_s
        if do_mtf and mtf_params is not None:
            denoised_lin = _invert_mtf_unlinked_rgb(denoised_s, mtf_params)

        if scale_factor > 1.01:
            denoised_lin = np.clip(denoised_lin * scale_factor, 0.0, 1.0).astype(np.float32, copy=False)

        strength = float(np.clip(self.spin_strength.value(), 0.0, 1.0))

        orig = np.asarray(self.doc.image).astype(np.float32, copy=False)
        orig = np.nan_to_num(orig, nan=0.0, posinf=0.0, neginf=0.0)

        if orig_was_mono:
            if orig.ndim == 3:
                if orig.shape[2] == 1:
                    orig_base = orig[..., 0]
                else:
                    orig_base = orig.mean(axis=2)
            else:
                orig_base = orig

            den_base = denoised_lin.mean(axis=2).astype(np.float32, copy=False)
            final_to_apply = ((1.0 - strength) * orig_base + strength * den_base).astype(np.float32, copy=False)
            orig_for_mask = orig_base
        else:
            if orig.ndim == 2:
                orig_rgb = np.stack([orig] * 3, axis=-1)
            elif orig.ndim == 3 and orig.shape[2] == 1:
                orig_rgb = np.repeat(orig, 3, axis=2)
            else:
                orig_rgb = orig[..., :3]

            final_to_apply = ((1.0 - strength) * orig_rgb + strength * denoised_lin).astype(np.float32, copy=False)
            orig_for_mask = orig_rgb

        final_to_apply = np.clip(final_to_apply, 0.0, 1.0).astype(np.float32, copy=False)
        orig_for_mask = orig_base if orig_was_mono else orig_rgb
        final_to_apply = _blend_result_with_mask(final_to_apply, orig_for_mask, self.doc)

        meta = {
            "step_name": "Denoise (SyQon Prism)",
            "command_id": "syqontools",
            "preset": self.get_preset(),
            "bit_depth": "32-bit floating point",
            "is_mono": bool(orig_was_mono),
            "masked": bool(getattr(self.doc, "active_mask_id", None)),
            "mask_id": getattr(self.doc, "active_mask_id", None) or None,
            "mask_blend": "m*out+(1-m)*src",
            "replay_last": {
                "op": "syqon_prism",
                "params": {
                    "model_kind": self.model_kind(),
                    "tile_size": int(self.spin_tile.value()),
                    "overlap": int(self.spin_overlap.value()),
                    "pad": int(self.spin_pad.value()),
                    "strength": float(self.spin_strength.value()),
                    "model_path": str(self._model_dst_path()),
                    "use_mtf": bool(do_mtf),
                    "mtf_target_median": float(self.spin_mtf_median.value()),
                    "use_amp": bool(self.chk_amp.isChecked()),
                    "label": "Denoise (SyQon Prism)",
                }
            }
        }

        self.doc.apply_edit(final_to_apply, metadata=meta, step_name="Denoise (SyQon Prism)")

        try:
            self.main._last_headless_command = {
                "command_id": "syqontools",
                "preset": self.get_preset(),
            }
        except Exception:
            pass

        self.proc_thr = None
        self._set_busy(False)
        self.lbl_status.setText(self.tr("Complete!"))
        self._refresh_state()


    def process_document(self, doc, main):
        if doc is None or getattr(doc, "image", None) is None:
            from setiastro.saspro.widgets.action_prompt import offer_open_image
            offer_open_image(self, "SyQon Prism")
            return

        if not self._have_model():
            self._point_at_install()
            return

        self.doc = doc
        self.main = main

        self._save_settings()

        src = np.asarray(self.doc.image).astype(np.float32, copy=False)
        orig_was_mono = (src.ndim == 2) or (src.ndim == 3 and src.shape[2] == 1)

        x = np.nan_to_num(src, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)

        scale_factor = float(np.max(x)) if x.size else 1.0
        if scale_factor > 1.01:
            x01 = np.clip(x / scale_factor, 0.0, 1.0)
        else:
            x01 = np.clip(x, 0.0, 1.0)

        if x01.ndim == 2:
            xrgb = np.stack([x01] * 3, axis=-1)
        elif x01.ndim == 3 and x01.shape[2] == 1:
            xrgb = np.repeat(x01, 3, axis=2)
        else:
            xrgb = x01[..., :3]

        do_mtf = bool(self.chk_mtf.isChecked())
        if do_mtf:
            mtf_target = float(self.spin_mtf_median.value())
            mtf_params = _mtf_params_unlinked(xrgb, shadows_clipping=-2.8, targetbg=mtf_target)
            x_for_net = _apply_mtf_unlinked_rgb(xrgb, mtf_params)
        else:
            mtf_params = None
            x_for_net = xrgb

        self._scale_factor = scale_factor
        self._orig_was_mono = orig_was_mono
        self._do_mtf = do_mtf
        self._mtf_params = mtf_params

        installed = self._installed_model_path()
        if installed is None:
            self._set_busy(False)
            self._refresh_state()
            self._point_at_install()
            return

        ckpt_path = str(installed)


        self._set_busy(True)
        self.lbl_status.setText(self.tr("Processing..."))

        try:
            if self.proc_thr is not None and self.proc_thr.isRunning():
                self.proc_thr.cancel()
                self.proc_thr.wait(200)
        except Exception:
            pass

        self.proc_thr = _SyQonPrismProcessThread(
            x_for_net=x_for_net,
            ckpt_path=ckpt_path,
            model_kind=self.model_kind(),
            tile=int(self.spin_tile.value()),
            overlap=int(self.spin_overlap.value()),
            pad=int(self.spin_pad.value()),
            use_amp=bool(self.chk_amp.isChecked()),
            amp_dtype="fp16",
            live_preview=bool(self.chk_live_preview.isChecked()),           # ← ADD
            preview_src_rgb01=(x_for_net if self.chk_live_preview.isChecked() else None),  # ← ADD
            preview_max_dim=900,                                             # ← ADD
            preview_emit_ms=120,                                             # ← ADD
            parent=None,   # NOT parented into the widget tree: deleteChildren()
                           # must never reach a running QThread (qFatal/abort).
        )
        self.proc_thr.progress.connect(self._on_worker_progress)
        self.proc_thr.preview.connect(self._on_worker_preview)              # ← ADD
        self.proc_thr.result.connect(self._on_worker_finished)
        _start_syqon_thread(self.proc_thr)

    def _clear_ai_cache(self):
        errors = []

        try:
            clear_prism_models_cache(aggressive=True, status_cb=print)
        except Exception as e:
            errors.append(f"Prism: {type(e).__name__}: {e}")

        try:
            clear_axiom_models_cache(aggressive=True, status_cb=print)
        except Exception as e:
            errors.append(f"Axiom: {type(e).__name__}: {e}")

        if errors:
            QMessageBox.warning(
                self,
                self.tr("SyQon Tools"),
                self.tr("AI cache clear completed with some issues:\n\n{0}").format("\n".join(errors))
            )
            return

        QMessageBox.information(
            self,
            self.tr("SyQon Tools"),
            self.tr("AI cache cleared.\n\nNext Prism or Axiom run will take longer because models must reload.")
        )

    def closeEvent(self, ev):
        # Embedded pages rarely receive closeEvent (only top-level windows do),
        # so the real guard lives in the parent dialog's done()/closeEvent.
        # Kept here for the standalone case.
        if not self._safe_to_close():
            ev.ignore()
            return
        super().closeEvent(ev)


_SYQON_PARALLAX_BUY_URL = "https://syqon.eu/parallax"
 

class _SyQonSharpenHubPage(_WorkerCloseGuardMixin, QWidget):
    _WORKER_LABEL = "SyQon Parallax"
    # Factory settings: the fallbacks __init__ reads when nothing is saved,
    # in the get_preset / seed_from_preset keys.
    _FACTORY = {
        "parallax_mode": "classic", "parallax_correct": True,
        "parallax_star_level": 3, "parallax_sharpen_alpha": 0.7,
        "parallax_tile_size": 512, "parallax_overlap": 64, "parallax_pad": 96,
        "parallax_use_mtf": True, "parallax_mtf_target": 0.15,
        "parallax_mtf_linked": False, "parallax_batch_size": "Auto",
    }

    def __init__(self, parent=None):
        super().__init__(parent)
 
        self.proc_thr       = None
        self.doc            = None
        self.main           = None
        self._orig_was_mono = False
        self._scale_factor  = 1.0
        self._do_mtf        = False
        self._mtf_params    = None
        self._mtf_linked    = False
        self.settings       = QSettings()
 
        lay = QVBoxLayout(self)
 
        # ── Logo ──
        self.lbl_logo = QLabel(self)
        self.lbl_logo.setAlignment(Qt.AlignmentFlag.AlignCenter)
        try:
            from setiastro.saspro.resources import get_icons
            pm = QPixmap(get_icons().SYQON_PARALLAX)
            if not pm.isNull():
                self.lbl_logo.setPixmap(pm.scaledToWidth(260, Qt.TransformationMode.SmoothTransformation))
                lay.addWidget(self.lbl_logo)
        except Exception:
            pass
 
        # ── Single group box — mirrors Prism's "SyQon Prism Denoise" box ──
        box  = QGroupBox("SyQon Parallax", self)
        form = QFormLayout(box)
 
        # Mode selector — chooses which model triplet to use for processing
        self.cmb_mode = QComboBox(self)
        self.cmb_mode.addItem(self.tr("Natural"),    userData="classic")
        self.cmb_mode.addItem(self.tr("Defined"), userData="aesthetics")
        saved_mode = str(self.settings.value("syqon/parallax_mode", "classic", type=str) or "classic").lower()
        idx = self.cmb_mode.findData(saved_mode)
        if idx >= 0:
            self.cmb_mode.setCurrentIndex(idx)
        self.cmb_mode.currentIndexChanged.connect(
            lambda *_: self.settings.setValue("syqon/parallax_mode", self.mode())
        )
        form.addRow(self.tr("Mode:"), self.cmb_mode)
        _set_tip(self.tr(
            "Which Parallax model set to run. Natural and Defined are separate sets with "
            "different looks; each needs its own model files, installed in its column below."),
            self.cmb_mode, form.labelForField(self.cmb_mode))

        # Six install rows in a 2-column grid: Classic left, Aesthetics right
        from PyQt6.QtWidgets import QGridLayout

        models_wrap = QWidget(self)
        grid = QGridLayout(models_wrap)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(16)
        grid.setVerticalSpacing(4)

        def _hdr(text):
            l = QLabel(text, self)
            l.setStyleSheet("color:#8e8e93; font-size:10px; font-weight:bold;")
            return l

        self._install_btns = {}   # setting key -> its Install… button (for point_at)

        def _build_row(attr_lbl, row_label, setting_key, canonical_name):
            saved = str(self.settings.value(setting_key, "", type=str) or "")
            installed = bool(saved and Path(saved).exists())

            status_lbl = QLabel("✔  " + row_label if installed else "✘  " + row_label, self)
            status_lbl.setStyleSheet(
                "color: #2ed573; font-weight: bold;" if installed else "color: #ff6b6b; font-weight: bold;"
            )
            status_lbl.setToolTip(saved if installed else self.tr("Not installed"))
            setattr(self, attr_lbl, status_lbl)

            btn_i = QPushButton(self.tr("Install…"), self)
            btn_r = QPushButton(self.tr("Remove"), self)
            btn_i.setFixedWidth(72)
            btn_r.setFixedWidth(62)
            btn_i.setToolTip(self.tr(
                "Pick the downloaded {0} model file (.pth or .pt) for this model set. "
                "SASpro copies it into its own model folder.").format(row_label))
            btn_r.setToolTip(self.tr("Deletes SASpro's installed copy of this model."))
            self._install_btns[setting_key] = btn_i
            btn_i.clicked.connect(self._make_install_fn(setting_key, status_lbl, canonical_name))
            btn_r.clicked.connect(self._make_remove_fn(setting_key, status_lbl, row_label))

            row_w = QWidget(self)
            row_l = QHBoxLayout(row_w)
            row_l.setContentsMargins(0, 0, 0, 0)
            row_l.setSpacing(6)
            row_l.addWidget(status_lbl, 1)
            row_l.addWidget(btn_i)
            row_l.addWidget(btn_r)
            return row_w

        classic_rows = [
            ("_correction_lbl",       self.tr("Correction"),     "syqon/parallax_correction_path",             "parallax_correction.pth"),
            ("_star_reduce_lbl",      self.tr("Star reduction"), "syqon/parallax_star_reduce_path",            "parallax_star_reduction.pth"),
            ("_sharpen_lbl",          self.tr("Sharpen"),        "syqon/parallax_sharpen_path",                "parallax_sharpen.pth"),
        ]
        aesth_rows = [
            ("_correction_aesth_lbl", self.tr("Correction"),     "syqon/parallax_correction_aesthetics_path",  "parallax_correction_aesthetics.pth"),
            ("_star_reduce_aesth_lbl",self.tr("Star reduction"), "syqon/parallax_star_reduce_aesthetics_path", "parallax_star_reduction_aesthetics.pth"),
            ("_sharpen_aesth_lbl",    self.tr("Sharpen"),        "syqon/parallax_sharpen_aesthetics_path",     "parallax_sharpen_aesthetics.pth"),
        ]

        grid.addWidget(_hdr(self.tr("Natural models")),    0, 0)
        grid.addWidget(_hdr(self.tr("Defined models")), 0, 1)
        for i, (c, a) in enumerate(zip(classic_rows, aesth_rows), start=1):
            grid.addWidget(_build_row(*c), i, 0)
            grid.addWidget(_build_row(*a), i, 1)

        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)

        form.addRow(models_wrap)
 
        # Get Models Here + Clear AI Cache row
        ar = QHBoxLayout()
        self.btn_buy = QPushButton(self.tr("Get Models Here…"), self)
        self.btn_buy.clicked.connect(self._open_buy_page)
        self.btn_clear_cache = QPushButton(self.tr("Clear AI Cache"), self)
        self.btn_clear_cache.clicked.connect(self._clear_ai_cache)
        self.btn_buy.setToolTip(self.tr(
            "Opens SyQon's Parallax page in your web browser, where the model files are "
            "available. Then click Install… on each row to add them."))
        self.btn_clear_cache.setToolTip(self.tr(
            "Frees the Parallax models SASpro keeps loaded in memory. The next run loads "
            "them again, so it starts slower."))
        ar.addWidget(self.btn_buy)
        ar.addWidget(self.btn_clear_cache)
        ar.addStretch(1)
        aw = QWidget(self); aw.setLayout(ar)
        form.addRow("", aw)
 
        # Status label
        self.lbl_status = QLabel("", self)
        self.lbl_status.setWordWrap(True)
        form.addRow("", self.lbl_status)
 
        #sasprocessing stages — compact single row for correction + star reduction
        stages_row = QWidget(self)
        stages_lay = QHBoxLayout(stages_row)
        stages_lay.setContentsMargins(0, 0, 0, 0)
        stages_lay.setSpacing(16)
 
        self.chk_correction = QCheckBox(self.tr("Aberration correction"), self)
        self.chk_correction.setChecked(bool(self.settings.value("syqon/parallax_correct", True, type=bool)))
        self.chk_correction.setToolTip(self.tr(
            "Runs the Correction model first, which fixes star shapes distorted by the "
            "optics (aberrations). Needs the Correction model for the selected mode."))
        stages_lay.addWidget(self.chk_correction)

        star_lbl = QLabel(self.tr("Star reduction (0=off, 1–10):"), self)
        self.spin_star = QSpinBox(self)
        self.spin_star.setRange(0, 10)
        self.spin_star.setValue(int(self.settings.value("syqon/parallax_star_level", 3)))
        self.spin_star.setFixedWidth(60)
        _set_tip(self.tr(
            "How much to shrink stars. 0 = off; 1–6 set the model's strength; 7–10 run the "
            "model at 5 and then erode the star cores (10 = stars nearly removed). Typical 3."),
            self.spin_star, star_lbl)
        stages_lay.addWidget(star_lbl)
        stages_lay.addWidget(self.spin_star)
        stages_lay.addStretch(1)

        form.addRow(self.tr("Stages:"), stages_row)
 
        # Sharpen strength — slider + spinbox on same row like Prism's Strength
        saved_sharpen = float(self.settings.value("syqon/parallax_sharpen_alpha", 0.7))
 
        self.sld_sharpen = QSlider(Qt.Orientation.Horizontal, self)
        self.sld_sharpen.setRange(0, 200)
        self.sld_sharpen.setValue(int(round(saved_sharpen * 100.0)))

        self.spin_sharpen = QDoubleSpinBox(self)
        self.spin_sharpen.setRange(0.0, 2.0)
        self.spin_sharpen.setSingleStep(0.01)
        self.spin_sharpen.setDecimals(2)
        self.spin_sharpen.setValue(saved_sharpen)
        self.spin_sharpen.setFixedWidth(62)
 
        self._syncing_sharpen = False
 
        def _slider_to_spin(v):
            if self._syncing_sharpen: return
            self._syncing_sharpen = True
            self.spin_sharpen.setValue(v / 100.0)
            self._syncing_sharpen = False
 
        def _spin_to_slider(v):
            if self._syncing_sharpen: return
            self._syncing_sharpen = True
            self.sld_sharpen.setValue(int(round(v * 100.0)))
            self._syncing_sharpen = False
 
        self.sld_sharpen.valueChanged.connect(_slider_to_spin)
        self.spin_sharpen.valueChanged.connect(_spin_to_slider)
 
        sharpen_row = QWidget(self)
        sharpen_lay = QHBoxLayout(sharpen_row)
        sharpen_lay.setContentsMargins(0, 0, 0, 0)
        sharpen_lay.setSpacing(8)
        sharpen_lay.addWidget(self.sld_sharpen, 1)
        sharpen_lay.addWidget(self.spin_sharpen)
 
        form.addRow(self.tr("Sharpen strength:"), sharpen_row)
        _set_tip(self.tr(
            "How strongly the Sharpen model is applied: 0 = off, 1.00 = the model's full "
            "result, 2.00 = double. Above 1.00 can clip highlights and shadows or add halos. "
            "Typical 0.70."),
            self.sld_sharpen, self.spin_sharpen, form.labelForField(sharpen_row))

        # Tiling
        self.spin_tile = QSpinBox(self)
        self.spin_tile.setRange(128, 2048)
        self.spin_tile.setValue(int(self.settings.value("syqon/parallax_tile", 512)))
        form.addRow(self.tr("Tile size:"), self.spin_tile)

        self.spin_overlap = QSpinBox(self)
        self.spin_overlap.setRange(8, 512)
        self.spin_overlap.setValue(int(self.settings.value("syqon/parallax_overlap", 64)))
        form.addRow(self.tr("Overlap:"), self.spin_overlap)

        self.spin_pad = QSpinBox(self)
        self.spin_pad.setRange(0, 2048)
        self.spin_pad.setValue(int(self.settings.value("syqon/parallax_pad", 96)))
        form.addRow(self.tr("Edge pad (px):"), self.spin_pad)
        _set_tip(self.tr(
            "The image is processed in square tiles of this size, in pixels. Larger tiles "
            "need more GPU memory; lower it if a run fails for lack of memory. Typical 512."),
            self.spin_tile, form.labelForField(self.spin_tile))
        _set_tip(self.tr(
            "Pixels each tile shares with its neighbors, blended to hide seams. "
            "Higher = smoother seams, slower. Typical 64."),
            self.spin_overlap, form.labelForField(self.spin_overlap))
        _set_tip(self.tr(
            "Mirrors this many pixels around the image border before tiling so edge tiles "
            "have context; they are cropped off afterward. 0 = no padding. Typical: same as Overlap."),
            self.spin_pad, form.labelForField(self.spin_pad))

        self.cmb_batch = QComboBox(self)
        for label in ("Auto", "1", "2", "4", "8"):
            self.cmb_batch.addItem(self.tr("Auto") if label == "Auto" else label, userData=label)
        saved_batch = str(self.settings.value("syqon/parallax_batch_size", "Auto", type=str) or "Auto")
        bidx = self.cmb_batch.findData(saved_batch)
        if bidx >= 0:
            self.cmb_batch.setCurrentIndex(bidx)
        form.addRow(self.tr("Batch size:"), self.cmb_batch)
        _set_tip(self.tr(
            "How many tiles the GPU processes at once. Auto picks from the tile size and GPU "
            "memory. Higher can be faster on a GPU with plenty of memory but may run out of "
            "it. CPU always uses 1; DirectML at most 2."),
            self.cmb_batch, form.labelForField(self.cmb_batch))

        pad_help = QLabel(self.tr("Pads edges before tiling (reflect) to prevent border artifacts.\nTypical: overlap or overlap+32. 0 disables padding."))
        pad_help.setWordWrap(True)
        pad_help.setStyleSheet("color:#888;")
        form.addRow("", pad_help)

        # Stretch
        self.chk_mtf = QCheckBox(self.tr("Apply temporary stretch for model (recommended)"), self)
        self.chk_mtf.setChecked(bool(self.settings.value("syqon/parallax_use_mtf", True, type=bool)))
        form.addRow("", self.chk_mtf)

        self.spin_mtf = QDoubleSpinBox(self)
        self.spin_mtf.setRange(0.01, 0.50)
        self.spin_mtf.setSingleStep(0.01)
        self.spin_mtf.setDecimals(3)
        self.spin_mtf.setValue(float(self.settings.value("syqon/parallax_mtf_target", 0.15)))
        form.addRow(self.tr("Temp stretch target median:"), self.spin_mtf)
        self.chk_mtf.setToolTip(self.tr(
            "Stretches a linear image before Parallax sees it and undoes the stretch on the "
            "result, so the image stays linear. Turn off only if the image is already stretched."))
        _set_tip(self.tr(
            "Background brightness the temporary stretch aims for, on a 0-1 scale. "
            "Higher = brighter image fed to the model. Typical 0.15."),
            self.spin_mtf, form.labelForField(self.spin_mtf))

        self.chk_mtf_linked = QCheckBox(self.tr("Linked stretch (preserves star colors — use if already color calibrated)"), self)
        self.chk_mtf_linked.setChecked(bool(self.settings.value("syqon/parallax_mtf_linked", False, type=bool)))
        self.chk_mtf_linked.setToolTip(self.tr(
            "Unlinked stretch applies independent per-channel blackpoint which can shift star colors.\n"
            "Linked stretch uses one combined stretch for all channels, preserving star colors."
        ))
        form.addRow("", self.chk_mtf_linked)
 
        self.chk_mtf.toggled.connect(lambda on: (self.spin_mtf.setEnabled(bool(on)), self.chk_mtf_linked.setEnabled(bool(on))))
        self.spin_mtf.setEnabled(self.chk_mtf.isChecked())
        self.chk_mtf_linked.setEnabled(self.chk_mtf.isChecked())
 
        lay.addWidget(box)
 
        #sasprogress bar
        self.pbar = QProgressBar(self)
        self.pbar.setRange(0, 100)
        self.pbar.setVisible(False)
        lay.addWidget(self.pbar)
 
        lay.addStretch(1)
 
        # Cancel button
        self.btn_cancel = QPushButton(self.tr("Cancel"), self)
        self.btn_cancel.setVisible(False)
        self.btn_cancel.clicked.connect(self._cancel)
        lay.addWidget(self.btn_cancel)

        # --- preset drag handle (grip), pinned lower-left ---
        try:
            from setiastro.saspro.shortcuts import PresetDragHandle
            try:
                from setiastro.saspro.resources import syqon_path
                _grip_icon = QIcon(syqon_path)
            except Exception:
                _grip_icon = QIcon()
            drag_row = QHBoxLayout()
            drag_row.setContentsMargins(0, 0, 0, 0)
            self.preset_drag_handle = PresetDragHandle(
                "syqontools", self.get_preset, icon=_grip_icon,
                tooltip=self.tr("Drag to the canvas to create a SyQon Parallax (Sharpen) shortcut.\n"
                        "Drop directly on an image to apply it headlessly."),
                parent=self,
            )
            drag_row.addWidget(self.preset_drag_handle)
            drag_row.addStretch(1)
            lay.addLayout(drag_row)
        except Exception:
            pass
 
    # ── preset emit / seed (grip + double-click) ───────────────────────
    def get_preset(self) -> dict:
        """Emit the parallax_* prefixed schema _run_syqon_parallax_headless reads."""
        return {
            "family":                 "sharpening",
            "parallax_mode":          self.mode(),
            "parallax_correct":       bool(self.chk_correction.isChecked()),
            "parallax_star_level":    int(self.spin_star.value()),
            "parallax_sharpen_alpha": float(self.spin_sharpen.value()),
            "parallax_tile_size":     int(self.spin_tile.value()),
            "parallax_overlap":       int(self.spin_overlap.value()),
            "parallax_pad":           int(self.spin_pad.value()),
            "parallax_use_mtf":       bool(self.chk_mtf.isChecked()),
            "parallax_mtf_target":    float(self.spin_mtf.value()),
            "parallax_mtf_linked":    bool(self.chk_mtf_linked.isChecked()),
            "parallax_batch_size":    str(self.cmb_batch.currentData() or "Auto"),
        }

    def seed_from_preset(self, preset: dict | None):
        p = dict(preset or {})

        if "parallax_mode" in p:
            i = self.cmb_mode.findData(str(p["parallax_mode"]).lower())
            if i >= 0:
                self.cmb_mode.blockSignals(True)
                try:
                    self.cmb_mode.setCurrentIndex(i)
                finally:
                    self.cmb_mode.blockSignals(False)

        if "parallax_correct" in p:
            self.chk_correction.setChecked(bool(p["parallax_correct"]))
        if "parallax_star_level" in p:
            try:
                self.spin_star.setValue(max(0, min(10, int(p["parallax_star_level"]))))
            except (TypeError, ValueError):
                pass
        if "parallax_sharpen_alpha" in p:
            try:
                self.spin_sharpen.setValue(max(0.0, min(2.0, float(p["parallax_sharpen_alpha"]))))
            except (TypeError, ValueError):
                pass  # slider follows via sync signal

        def _seti(spin, key, lo, hi):
            if key in p:
                try:
                    spin.setValue(max(lo, min(hi, int(p[key]))))
                except (TypeError, ValueError):
                    pass

        _seti(self.spin_tile,    "parallax_tile_size", 128, 2048)
        _seti(self.spin_overlap, "parallax_overlap",     8,  512)
        _seti(self.spin_pad,     "parallax_pad",         0, 2048)

        if "parallax_use_mtf" in p:
            self.chk_mtf.setChecked(bool(p["parallax_use_mtf"]))
        if "parallax_mtf_target" in p:
            try:
                self.spin_mtf.setValue(max(0.01, min(0.50, float(p["parallax_mtf_target"]))))
            except (TypeError, ValueError):
                pass
        if "parallax_mtf_linked" in p:
            self.chk_mtf_linked.setChecked(bool(p["parallax_mtf_linked"]))
        if "parallax_batch_size" in p:
            j = self.cmb_batch.findData(str(p["parallax_batch_size"]))
            if j >= 0:
                self.cmb_batch.setCurrentIndex(j)

        # chk_mtf drives enable-state of spin_mtf + chk_mtf_linked via its toggled
        # signal; sync by hand after seeding.
        en = self.chk_mtf.isChecked()
        self.spin_mtf.setEnabled(en)
        self.chk_mtf_linked.setEnabled(en)

    def _reset_to_factory(self):
        # Installed models are left alone.
        if self.proc_thr is not None and self.proc_thr.isRunning():
            return
        self.seed_from_preset(self._FACTORY)
        self._save_settings()   # otherwise saved only on Process

    def _save_settings(self):
        s = self.settings
        s.setValue("syqon/parallax_correct",       bool(self.chk_correction.isChecked()))
        s.setValue("syqon/parallax_star_level",    int(self.spin_star.value()))
        s.setValue("syqon/parallax_sharpen_alpha", float(self.spin_sharpen.value()))
        s.setValue("syqon/parallax_tile",          int(self.spin_tile.value()))
        s.setValue("syqon/parallax_overlap",       int(self.spin_overlap.value()))
        s.setValue("syqon/parallax_pad",           int(self.spin_pad.value()))
        s.setValue("syqon/parallax_use_mtf",       bool(self.chk_mtf.isChecked()))
        s.setValue("syqon/parallax_mtf_target",    float(self.spin_mtf.value()))
        s.setValue("syqon/parallax_mtf_linked",    bool(self.chk_mtf_linked.isChecked()))
        s.setValue("syqon/parallax_mode",          self.mode())
        s.setValue("syqon/parallax_batch_size",    str(self.cmb_batch.currentData() or "Auto"))

    def mode(self) -> str:
        try:
            return str(self.cmb_mode.currentData() or "classic").lower()
        except Exception:
            return "classic"

    def _key_for(self, variant: str) -> str:
        base = {
            "correction":  "syqon/parallax_correction_path",
            "star_reduce": "syqon/parallax_star_reduce_path",
            "sharpen":     "syqon/parallax_sharpen_path",
        }[variant]
        if self.mode() == "aesthetics":
            return base.replace("_path", "_aesthetics_path")
        return base

    # ------------------------------------------------------------------
    # Install / remove
    # ------------------------------------------------------------------
 
    def _make_install_fn(self, setting_key: str, status_lbl: QLabel, canonical_name: str):
        # Derive display name from canonical_name for the label
        names = {
            "parallax_correction.pth":    self.tr("Correction model"),
            "parallax_star_reduction.pth":self.tr("Star reduction model"),
            "parallax_sharpen.pth":       self.tr("Sharpen model"),
        }
        display = names.get(canonical_name, canonical_name)

        def _fn():
            path, _ = QFileDialog.getOpenFileName(
                self, self.tr("Select Parallax Model File"), "",
                "PyTorch model (*.pth *.pt);;All Files (*)"
            )
            if not path:
                return
            src = Path(path)
            if not src.exists():
                QMessageBox.warning(self, "Parallax", self.tr("Selected file does not exist."))
                return
            from setiastro.saspro.syqon_paths import syqon_family_dir
            dst = syqon_family_dir("sharpen") / canonical_name
            try:
                import shutil
                shutil.copy2(str(src), str(dst))
            except Exception as e:
                QMessageBox.critical(self, "Parallax", self.tr("Failed to install model:\n{0}").format(e))
                return
            self.settings.setValue(setting_key, str(dst))
            status_lbl.setText("✔  " + display)
            status_lbl.setStyleSheet("color: #2ed573; font-weight: bold;")
            status_lbl.setToolTip(str(dst))
            self.lbl_status.setText(self.tr("{0} installed.").format(display))
        return _fn

    def _make_remove_fn(self, setting_key: str, status_lbl: QLabel, display: str):
        def _fn():
            p = str(self.settings.value(setting_key, "", type=str) or "")
            if not p:
                return
            from setiastro.saspro.widgets.action_prompt import Action, ask_action
            reply = ask_action(
                self, self.tr("Remove Model"), self.tr("Remove the installed {0} from disk?").format(display),
                [Action("keep", self.tr("Keep Model"), "recommended",
                        self.tr("Leaves the model installed.")),
                 Action("remove", self.tr("Remove Model"), "risky",
                        self.tr("Deletes the installed model file. To use it again, install "
                                "it again from the file you downloaded."))],
                icon="question",
            )
            if reply != "remove":
                return
            try:
                Path(p).unlink(missing_ok=True)
            except Exception:
                pass
            self.settings.remove(setting_key)
            status_lbl.setText("✘  " + display)
            status_lbl.setStyleSheet("color: #ff6b6b; font-weight: bold;")
            status_lbl.setToolTip(self.tr("Not installed"))
            self.lbl_status.setText(self.tr("{0} removed.").format(display))
        return _fn

    def _open_buy_page(self):
        QDesktopServices.openUrl(QUrl(_SYQON_PARALLAX_BUY_URL))

    def _clear_ai_cache(self):
        try:
            from setiastro.saspro.sharpen_engines.syqon_parallax_engine import clear_parallax_models_cache
            clear_parallax_models_cache(aggressive=True, status_cb=print)
        except Exception as e:
            QMessageBox.warning(self, "Parallax", self.tr("Cache clear issue:\n{0}").format(e))
            return
        QMessageBox.information(self, "Parallax", self.tr("AI cache cleared."))
 
    def _model_path(self, key: str) -> str | None:
        p = str(self.settings.value(key, "", type=str) or "")
        return p if (p and Path(p).exists()) else None
 
    def _point_at_install(self, variant: str, text: str):
        """A stage's model is missing: take the user to its Install… button."""
        btn = self._install_btns.get(self._key_for(variant)) or self.btn_buy
        point_at(btn, text)

    def correction_model_path(self)  -> str | None: return self._model_path(self._key_for("correction"))
    def star_reduce_model_path(self) -> str | None: return self._model_path(self._key_for("star_reduce"))
    def sharpen_model_path(self)     -> str | None: return self._model_path(self._key_for("sharpen"))
 
    # ------------------------------------------------------------------
    # Busy state
    # ------------------------------------------------------------------
 
    def _set_busy(self, busy: bool):
        for w in (self.btn_buy, self.btn_clear_cache, self.spin_tile, self.spin_overlap,
                  self.spin_pad, self.cmb_batch, self.chk_correction, self.spin_star,
                  self.spin_sharpen, self.chk_mtf):
            w.setEnabled(not busy)
        self.spin_mtf.setEnabled((not busy) and self.chk_mtf.isChecked())
        self.pbar.setVisible(busy)
        self.btn_cancel.setVisible(busy)
        self.btn_cancel.setEnabled(busy)
        if busy:
            self.pbar.setValue(0)
 
    def _cancel(self):
        thr = getattr(self, "proc_thr", None)
        if thr is not None and thr.isRunning():
            thr.cancel()
            self.btn_cancel.setEnabled(False)
            self.lbl_status.setText(self.tr("Cancelling…"))

    # ------------------------------------------------------------------
    # Callbacks
    # ------------------------------------------------------------------

    def _on_progress(self, pct: int, stage: str):
        self.pbar.setValue(int(pct))
        if stage:
            self.lbl_status.setText(stage)

    def _on_finished(self, result_s, info: dict, err: str):
        if err == "__cancelled__":
            self._set_busy(False)
            self.lbl_status.setText(self.tr("Cancelled."))
            self.proc_thr = None
            return
        if err:
            self._set_busy(False)
            self.proc_thr = None
            QMessageBox.critical(self, "SyQon Parallax", err)
            return
        try:
            from setiastro.saspro.remove_stars import _invert_mtf_unlinked_rgb
 
            result = np.asarray(result_s, dtype=np.float32)
            if result.ndim == 2:
                result = np.stack([result] * 3, axis=-1)
 
            if self._do_mtf and self._mtf_params is not None:
                from setiastro.saspro.remove_stars import (
                    _invert_mtf_unlinked_rgb, _invert_mtf_linked_rgb,
                )
                if getattr(self, "_mtf_linked", False):
                    result = _invert_mtf_linked_rgb(result, self._mtf_params)
                else:
                    result = _invert_mtf_unlinked_rgb(result, self._mtf_params)
 
            if self._scale_factor > 1.01:
                result = np.clip(result * self._scale_factor, 0.0, 1.0).astype(np.float32)
 
            if self._orig_was_mono:
                final = result.mean(axis=2).astype(np.float32)
            else:
                final = result[..., :3]
 
            final = np.clip(final, 0.0, 1.0).astype(np.float32)
 
            # mask-aware: blend only inside the doc's active mask, exactly like
            # the Denoise/Prism paths. self.doc.image is still the pre-edit
            # original here (apply_edit below is the first mutation).
            orig_for_mask = np.nan_to_num(
                np.asarray(self.doc.image).astype(np.float32, copy=False),
                nan=0.0, posinf=0.0, neginf=0.0,
            )
            if self._orig_was_mono:
                if orig_for_mask.ndim == 3:
                    orig_for_mask = (orig_for_mask[..., 0]
                                     if orig_for_mask.shape[2] == 1
                                     else orig_for_mask.mean(axis=2))
            else:
                if orig_for_mask.ndim == 2:
                    orig_for_mask = np.stack([orig_for_mask] * 3, axis=-1)
                elif orig_for_mask.ndim == 3 and orig_for_mask.shape[2] == 1:
                    orig_for_mask = np.repeat(orig_for_mask, 3, axis=2)
                else:
                    orig_for_mask = orig_for_mask[..., :3]
            final = _blend_result_with_mask(
                final, orig_for_mask.astype(np.float32, copy=False), self.doc
            )

            meta = {
                "step_name": "Sharpen (SyQon Parallax)",
                "command_id": "syqontools",
                "preset": self.get_preset(),
                "bit_depth": "32-bit floating point",
                "is_mono":   bool(self._orig_was_mono),
                "masked":    bool(getattr(self.doc, "active_mask_id", None)),
                "mask_id":   getattr(self.doc, "active_mask_id", None) or None,
                "mask_blend": "m*out+(1-m)*src",
                "replay_last": {
                    "op": "syqon_parallax",
                    "params": {
                        "correct":       bool(self.chk_correction.isChecked()),
                        "star_level":    int(self.spin_star.value()),
                        "sharpen_alpha": float(self.spin_sharpen.value()),
                        "tile":          int(self.spin_tile.value()),
                        "overlap":       int(self.spin_overlap.value()),
                        "pad":           int(self.spin_pad.value()),
                        "use_mtf":       bool(self.chk_mtf.isChecked()),
                        "mtf_target":    float(self.spin_mtf.value()),
                        "batch_size":    str(self.cmb_batch.currentData() or "Auto"),
                    }
                }
            }
            self.doc.apply_edit(final, metadata=meta, step_name="Sharpen (SyQon Parallax)")
            self.lbl_status.setText(self.tr("Complete!"))
        except Exception as e:
            QMessageBox.critical(self, "SyQon Parallax", self.tr("Failed to apply result:\n{0}").format(e))
        finally:
            self._set_busy(False)
            self.proc_thr = None

    # ------------------------------------------------------------------
    # Entry point
    # ------------------------------------------------------------------

    def process_document(self, doc, main):
        if doc is None or getattr(doc, "image", None) is None:
            from setiastro.saspro.widgets.action_prompt import offer_open_image
            offer_open_image(self, "SyQon Parallax")
            return

        do_correct    = bool(self.chk_correction.isChecked())
        star_level    = int(self.spin_star.value())
        sharpen_alpha = float(self.spin_sharpen.value())

        if not do_correct and star_level == 0 and sharpen_alpha <= 0.0:
            point_at(self.chk_correction, self.tr(
                "Turn on at least one stage: tick Aberration correction, set Star reduction "
                "above 0, or raise Sharpen strength above 0."))
            return
        if do_correct and self.correction_model_path() is None:
            self._point_at_install("correction", self.tr(
                "The Correction model for {0} mode is not installed. Click Get Models Here… to "
                "obtain it, then click Install… on its row, or untick Aberration correction."
            ).format(self.cmb_mode.currentText()))
            return
        if star_level > 0 and self.star_reduce_model_path() is None:
            self._point_at_install("star_reduce", self.tr(
                "The Star reduction model for {0} mode is not installed. Click Get Models Here… "
                "to obtain it, then click Install… on its row, or set Star reduction to 0."
            ).format(self.cmb_mode.currentText()))
            return
        if sharpen_alpha > 0.0 and self.sharpen_model_path() is None:
            self._point_at_install("sharpen", self.tr(
                "The Sharpen model for {0} mode is not installed. Click Get Models Here… to "
                "obtain it, then click Install… on its row, or set Sharpen strength to 0."
            ).format(self.cmb_mode.currentText()))
            return
 
        self.doc  = doc
        self.main = main
 
        self._save_settings()
        mode = self.mode()
        batch_size = str(self.cmb_batch.currentData() or "Auto")        
 
        src = np.asarray(doc.image, dtype=np.float32)
        self._orig_was_mono = (src.ndim == 2) or (src.ndim == 3 and src.shape[2] == 1)
        x = np.nan_to_num(src, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        self._scale_factor = float(np.max(x)) if x.size else 1.0
        x01 = np.clip(x / self._scale_factor if self._scale_factor > 1.01 else x, 0.0, 1.0)
 
        if x01.ndim == 2:
            xrgb = np.stack([x01] * 3, axis=-1)
        elif x01.ndim == 3 and x01.shape[2] == 1:
            xrgb = np.repeat(x01, 3, axis=2)
        else:
            xrgb = x01[..., :3]
 
        if bool(self.chk_mtf.isChecked()):
            from setiastro.saspro.remove_stars import (
                _mtf_params_unlinked, _apply_mtf_unlinked_rgb,
                _mtf_params_linked,   _apply_mtf_linked_rgb,
            )
            mtf_target  = float(self.spin_mtf.value())
            use_linked  = bool(self.chk_mtf_linked.isChecked())
            self.settings.setValue("syqon/parallax_mtf_linked", use_linked)
            if use_linked:
                self._mtf_params = _mtf_params_linked(xrgb, targetbg=mtf_target)
                x_for_net        = _apply_mtf_linked_rgb(xrgb, self._mtf_params)
            else:
                self._mtf_params = _mtf_params_unlinked(xrgb, targetbg=mtf_target)
                x_for_net        = _apply_mtf_unlinked_rgb(xrgb, self._mtf_params)
            self._mtf_linked = use_linked
            self._do_mtf     = True
        else:
            x_for_net        = xrgb
            self._do_mtf     = False
            self._mtf_params = None
            self._mtf_linked = False
 
        self._set_busy(True)
        self.lbl_status.setText(self.tr("Processing…"))

        if self.proc_thr is not None and self.proc_thr.isRunning():
            self.proc_thr.cancel()
            self.proc_thr.wait(200)
 
        self.proc_thr = _SyQonParallaxProcessThread(
            x_for_net       = x_for_net,
            do_correct      = do_correct,
            correction_path = self.correction_model_path() or "",
            star_level      = star_level,
            star_path       = self.star_reduce_model_path() or "",
            sharpen_alpha   = sharpen_alpha,
            sharpen_path    = self.sharpen_model_path() or "",
            tile            = int(self.spin_tile.value()),
            overlap         = int(self.spin_overlap.value()),
            pad             = int(self.spin_pad.value()),
            parent          = None,   # see Prism: keep worker out of widget tree
            mode            = mode,
            batch_size      = batch_size,
        )
        self.proc_thr.progress.connect(self._on_progress)
        self.proc_thr.result.connect(self._on_finished)
        _start_syqon_thread(self.proc_thr)
 
 
class _SyQonParallaxProcessThread(QThread):
    progress = pyqtSignal(int, str)
    result = pyqtSignal(object, dict, str)
 
    def __init__(self, x_for_net, *, do_correct, correction_path, star_level,
                 star_path, sharpen_alpha, sharpen_path, tile, overlap, pad,
                 parent=None, mode="classic", batch_size="Auto"):
        super().__init__(parent)
        self.x_for_net       = np.asarray(x_for_net, dtype=np.float32)
        self.do_correct      = bool(do_correct)
        self.correction_path = str(correction_path)
        self.star_level      = int(np.clip(star_level, 0, 10))
        self.star_path       = str(star_path)
        self.sharpen_alpha   = float(np.clip(sharpen_alpha, 0.0, 2.0))
        self.sharpen_path    = str(sharpen_path)
        self.tile            = int(tile)
        self.overlap         = int(overlap)
        self.pad             = int(pad)
        self._cancel         = False
        self.mode = str(mode or "classic").lower()
        self.batch_size = batch_size if batch_size is not None else "Auto"
 
    def cancel(self): self._cancel = True
 
    def run(self):
        from setiastro.saspro.sharpen_engines.syqon_parallax_engine import (
            parallax_correction_rgb01,
            parallax_star_reduce_rgb01,
            parallax_sharpen_rgb01,
        )
        info    = {}
        current = self.x_for_net.copy()
 
        try:
            n = ((1 if self.do_correct else 0) +
                 (1 if self.star_level > 0 else 0) +
                 (1 if self.sharpen_alpha > 0 else 0))
            s = 0
 
            def _cb(name):
                def _fn(done, total, detail):
                    if self._cancel:
                        raise InterruptedError("Cancelled")
                    self.progress.emit(int(100 * done / max(total, 1)),
                                       f"{name} — {detail}")
                return _fn
 
            if self.do_correct:
                s += 1
                current, inf = parallax_correction_rgb01(
                    current, self.correction_path,
                    tile=self.tile, overlap=self.overlap, pad=self.pad,
                    use_gpu=True, prefer_dml=True,
                    mode=self.mode,
                    batch_size=self.batch_size,
                    progress_cb=_cb(self.tr("[{0}/{1}] Aberration Correction").format(s, n)),
                )
                info["correction"] = inf
 
            if self.star_level > 0:
                s += 1
                current, inf = parallax_star_reduce_rgb01(
                    current, self.star_path, self.star_level,
                    tile=self.tile, overlap=self.overlap, pad=self.pad,
                    use_gpu=True, prefer_dml=True,
                    mode=self.mode,
                    batch_size=self.batch_size,
                    progress_cb=_cb(self.tr("[{0}/{1}] Star Reduction L{2}").format(s, n, self.star_level)),
                )
                info["star_reduce"] = inf
 
            if self.sharpen_alpha > 0.0:
                s += 1
                current, inf = parallax_sharpen_rgb01(
                    current, self.sharpen_path, self.sharpen_alpha,
                    tile=self.tile, overlap=self.overlap, pad=self.pad,
                    use_gpu=True, prefer_dml=True,
                    mode=self.mode,
                    batch_size=self.batch_size,
                    progress_cb=_cb(self.tr("[{0}/{1}] Sharpening α={2:.2f}").format(s, n, self.sharpen_alpha)),
                )
                info["sharpen"] = inf
 
            self.result.emit(current, info, "")
 
        except InterruptedError:
            self.result.emit(None, info, "__cancelled__")
        except Exception as e:
            import traceback
            info["traceback"] = traceback.format_exc()
            self.result.emit(None, info, str(e))


class _SyQonPrismProcessThread(QThread):
    progress = pyqtSignal(int, str)          # percent, stage
    preview  = pyqtSignal(object)            # QImage or None  ← ADD
    result = pyqtSignal(object, dict, str) # denoised, info, err

    def __init__(
        self,
        x_for_net: np.ndarray,
        ckpt_path: str,
        model_kind: str,
        tile: int,
        overlap: int,
        pad: int = 0,
        use_amp: bool = False,
        amp_dtype: str = "fp16",
        *,                                   # ← ADD everything below
        live_preview: bool = False,
        preview_src_rgb01: np.ndarray | None = None,
        preview_max_dim: int = 900,
        preview_emit_ms: int = 120,
        parent=None,
    ):
        super().__init__(parent)
        self.x_for_net = np.asarray(x_for_net, dtype=np.float32)
        self.ckpt_path = str(ckpt_path)
        self.tile = int(tile)
        self.overlap = int(overlap)
        self.use_amp = bool(use_amp)
        ad = (amp_dtype or "fp16").lower().strip()
        self.amp_dtype = ad if ad in ("fp16", "bf16") else "fp16"
        self._cancel = False
        self.model_kind = str(model_kind or "prism_mini")
        self.pad = int(pad)
        self.live_preview = bool(live_preview)           # ← ADD
        self.preview_src = preview_src_rgb01             # ← ADD
        self.preview_max_dim = int(preview_max_dim)      # ← ADD
        self.preview_emit_ms = int(preview_emit_ms)      # ← ADD

    def _pad_rgb_reflect(self, img_rgb01: np.ndarray, pad: int) -> tuple[np.ndarray, tuple[int, int]]:
        """
        Reflect-pad an RGB float image (H,W,3). Returns (padded, (h,w)).
        """
        x = np.asarray(img_rgb01, dtype=np.float32)
        if x.ndim != 3 or x.shape[2] != 3:
            raise ValueError(f"_pad_rgb_reflect expects (H,W,3), got {x.shape}")

        h, w = x.shape[:2]
        p = int(max(0, pad))
        if p == 0:
            return x, (h, w)

        # Reflect is usually best for astro edges; symmetric also works.
        padded = np.pad(x, ((p, p), (p, p), (0, 0)), mode="reflect")
        return padded.astype(np.float32, copy=False), (h, w)


    def _unpad_rgb(self, img_rgb01: np.ndarray, orig_hw: tuple[int, int], pad: int) -> np.ndarray:
        """
        Crop padded RGB back to original size.
        """
        x = np.asarray(img_rgb01, dtype=np.float32)
        h, w = (int(orig_hw[0]), int(orig_hw[1]))
        p = int(max(0, pad))
        if p == 0:
            return x[:h, :w, :]

        return x[p:p + h, p:p + w, :].astype(np.float32, copy=False)

    def cancel(self):
        self._cancel = True

    def run(self):
        import time
        info = {
            "engine": "syqon_prism",
            "use_amp_requested": bool(self.use_amp),
            "amp_dtype_requested": str(self.amp_dtype),
        }
        try:
            def _prog(done, total, stage):
                if self._cancel:
                    raise InterruptedError("Cancelled")
                pct = int(100.0 * float(done) / max(float(total), 1.0))
                self.progress.emit(pct, str(stage or ""))

            model_variant = "deep" if self.model_kind == "prism_deep" else "free"
            info["model_kind"] = self.model_kind
            info["model_variant_requested"] = model_variant

            pad = int(max(0, getattr(self, "pad", 0)))
            info["pad_px"] = pad

            x_in, orig_hw = self._pad_rgb_reflect(self.x_for_net, pad)

            # --- live preview setup ---
            preview_buf = None
            scale_x = scale_y = 1.0
            last_emit = 0.0

            if self.live_preview and self.preview_src is not None:
                try:
                    import cv2 as _cv2
                except ImportError:
                    _cv2 = None

                # Use x_in (padded) so tile coords match the preview buffer exactly
                src = np.asarray(x_in, dtype=np.float32)
                if src.ndim == 2:
                    src = np.stack([src] * 3, axis=-1)
                elif src.ndim == 3 and src.shape[2] == 1:
                    src = np.repeat(src, 3, axis=2)
                else:
                    src = src[..., :3]

                H, W = src.shape[:2]
                md = max(H, W)
                if md > self.preview_max_dim:
                    s = self.preview_max_dim / float(md)
                    Hd = max(1, int(round(H * s)))
                    Wd = max(1, int(round(W * s)))
                else:
                    Hd, Wd = H, W

                if _cv2 is not None and (Hd != H or Wd != W):
                    preview_buf = _cv2.resize(src, (Wd, Hd), interpolation=_cv2.INTER_AREA).astype(np.float32, copy=False)
                else:
                    preview_buf = src[:Hd, :Wd, :].copy()

                scale_x = float(preview_buf.shape[1]) / float(W)
                scale_y = float(preview_buf.shape[0]) / float(H)

                from setiastro.saspro.remove_stars import _rgb01_to_qimage
                self.preview.emit(_rgb01_to_qimage(preview_buf))
                last_emit = time.time()

            def _tile_cb(y0, x0, ph, pw, tile_rgb01):
                nonlocal preview_buf, last_emit
                if preview_buf is None:
                    return
                if self._cancel:
                    raise InterruptedError("Cancelled")

                try:
                    import cv2 as _cv2
                except ImportError:
                    _cv2 = None

                from setiastro.saspro.remove_stars import _rgb01_to_qimage

                dx0 = int(round(x0 * scale_x))
                dy0 = int(round(y0 * scale_y))
                dx1 = int(round((x0 + pw) * scale_x))
                dy1 = int(round((y0 + ph) * scale_y))
                dx1 = max(dx0 + 1, dx1)
                dy1 = max(dy0 + 1, dy1)

                dh = min(preview_buf.shape[0], dy1) - dy0
                dw = min(preview_buf.shape[1], dx1) - dx0
                if dh <= 0 or dw <= 0:
                    return

                if _cv2 is not None and (dw != pw or dh != ph):
                    tile_disp = _cv2.resize(tile_rgb01, (dw, dh), interpolation=_cv2.INTER_AREA)
                else:
                    tile_disp = tile_rgb01[:dh, :dw, :]

                preview_buf[dy0:dy0 + dh, dx0:dx0 + dw, :] = tile_disp.astype(np.float32, copy=False)

                now = time.time()
                if (now - last_emit) * 1000.0 >= float(self.preview_emit_ms):
                    self.preview.emit(_rgb01_to_qimage(preview_buf))
                    last_emit = now

            denoised_p, engine_info = prism_denoise_rgb01(
                x_in,
                ckpt_path=self.ckpt_path,
                tile=self.tile,
                overlap=self.overlap,
                use_gpu=True,
                prefer_dml=True,
                use_amp=self.use_amp,
                amp_dtype=self.amp_dtype,
                model_variant=model_variant,
                progress_cb=_prog,
                tile_cb=(_tile_cb if preview_buf is not None else None),
            )

            denoised = self._unpad_rgb(denoised_p, orig_hw, pad)

            if engine_info:
                try:
                    info.update(dict(engine_info))
                except Exception:
                    info["engine_info"] = engine_info

            self.result.emit(denoised, info, "")

        except InterruptedError:
            self.result.emit(None, info, "__cancelled__")
        except Exception as e:
            import traceback
            info["traceback"] = traceback.format_exc()
            self.result.emit(None, info, str(e))

def run_syqon_tools_via_preset(main, doc, preset: dict | None = None):
    """
    Public headless entrypoint for SyQon tools.
    Used by command-drop / shortcuts / bundles.
    """
    preset = dict(preset or {})
    family = str(preset.get("family", "denoise") or "denoise").strip().lower()

    if doc is None or getattr(doc, "image", None) is None:
        from setiastro.saspro.widgets.action_prompt import offer_open_image
        offer_open_image(main, _tr("SyQon Tools"))
        return

    if family == "studio":
        _run_syqon_studio_headless(main, doc, preset)
        return

    if family == "denoise":
        _run_syqon_prism_headless(main, doc, preset)
        return

    if family == "starless":
        # starless is owned by remove_stars_preset.py, not here
        from setiastro.saspro.remove_stars_preset import run_remove_stars_via_preset

        run_remove_stars_via_preset(main, doc, {
            "tool": "syqon",
            "model_kind": str(preset.get("starless_model_kind", "nadir") or "nadir"),
            "tile_size": int(preset.get("starless_tile_size", 512)),
            "overlap": int(preset.get("starless_overlap", 64)),
            "make_stars": bool(preset.get("starless_make_stars", True)),
            "pad_edges": bool(preset.get("starless_pad_edges", True)),
            "pad_pixels": int(preset.get("starless_pad_pixels", 128)),
            "stars_extract": str(preset.get("starless_stars_extract", "subtract")),
        })
        return

    _run_syqon_parallax_headless(main, doc, preset)         

def _run_syqon_parallax_headless(main, doc, preset: dict | None = None):
    """
    Headless Parallax runner — mirrors _run_syqon_prism_headless exactly.
    Called by run_syqon_tools_via_preset when family="sharpening".
    """
    import numpy as np
    from setiastro.saspro.remove_stars import (
        _mtf_params_unlinked, _apply_mtf_unlinked_rgb, _invert_mtf_unlinked_rgb,
    )
    from setiastro.saspro.sharpen_engines.syqon_parallax_engine import (
        parallax_correction_rgb01,
        parallax_star_reduce_rgb01,
        parallax_sharpen_rgb01,
    )
    #from setiastro.saspro.syqon_paths import (
    #    syqon_parallax_correction_model_path,
    #    syqon_parallax_star_reduction_model_path,
    #    syqon_parallax_sharpen_model_path,
    #)
 
    preset = dict(preset or {})
 
    do_correct    = bool(preset.get("parallax_correct",       True))
    star_level    = int(preset.get("parallax_star_level",     3))
    sharpen_alpha = float(preset.get("parallax_sharpen_alpha", 0.7))
    tile          = int(preset.get("parallax_tile_size",      512))
    overlap       = int(preset.get("parallax_overlap",        64))
    pad           = int(preset.get("parallax_pad",            96))
    use_mtf       = bool(preset.get("parallax_use_mtf",       True))
    mtf_target    = float(preset.get("parallax_mtf_target",   0.15))
    mtf_linked    = bool(preset.get("parallax_mtf_linked",    False))
    mode = str(preset.get("parallax_mode", "classic") or "classic").lower()
    batch_size = preset.get("parallax_batch_size", "Auto")
    settings = QSettings()
    _keys = {
        "correction":  "syqon/parallax_correction_path",
        "star_reduce": "syqon/parallax_star_reduce_path",
        "sharpen":     "syqon/parallax_sharpen_path",
    }
    if mode == "aesthetics":
        _keys = {k: v.replace("_path", "_aesthetics_path") for k, v in _keys.items()}

    def _installed(variant):
        p = str(settings.value(_keys[variant], "", type=str) or "")
        return p if (p and Path(p).exists()) else None
    # Validate model paths. The page calls the classic set "Natural" and the
    # aesthetics set "Defined".
    mode_name = _tr("Defined") if mode == "aesthetics" else _tr("Natural")
    if do_correct and _installed("correction") is None:
        QMessageBox.warning(main, "SyQon Parallax",
                            _tr("The Parallax Correction model for {0} mode is not installed. "
                                "Open Smart Tools > SyQon Tools, choose Sharpening (legacy) as "
                                "the tool family, and click Install… on its row.").format(mode_name))
        return
    if star_level > 0 and _installed("star_reduce") is None:
        QMessageBox.warning(main, "SyQon Parallax",
                            _tr("The Parallax Star reduction model for {0} mode is not installed. "
                                "Open Smart Tools > SyQon Tools, choose Sharpening (legacy) as "
                                "the tool family, and click Install… on its row.").format(mode_name))
        return
    if sharpen_alpha > 0.0 and _installed("sharpen") is None:
        QMessageBox.warning(main, "SyQon Parallax",
                            _tr("The Parallax Sharpen model for {0} mode is not installed. "
                                "Open Smart Tools > SyQon Tools, choose Sharpening (legacy) as "
                                "the tool family, and click Install… on its row.").format(mode_name))
        return

    if not do_correct and star_level == 0 and sharpen_alpha <= 0.0:
        QMessageBox.warning(main, "SyQon Parallax",
                            _tr("This preset has every Parallax stage turned off. Turn on at "
                                "least one stage in SyQon Tools and drag a new shortcut from there."))
        return
 
    # Prepare image
    src = np.asarray(doc.image, dtype=np.float32)
    orig_was_mono = (src.ndim == 2) or (src.ndim == 3 and src.shape[2] == 1)
 
    x = np.nan_to_num(src, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    scale_factor = float(np.max(x)) if x.size else 1.0
    x01 = np.clip(x / scale_factor if scale_factor > 1.01 else x, 0.0, 1.0)
 
    if x01.ndim == 2:
        xrgb = np.stack([x01] * 3, axis=-1)
    elif x01.ndim == 3 and x01.shape[2] == 1:
        xrgb = np.repeat(x01, 3, axis=2)
    else:
        xrgb = x01[..., :3]
 
    if use_mtf:
        if mtf_linked:
            from setiastro.saspro.remove_stars import (
                _mtf_params_linked, _apply_mtf_linked_rgb,
            )
            mtf_params = _mtf_params_linked(xrgb, targetbg=mtf_target)
            x_for_net  = _apply_mtf_linked_rgb(xrgb, mtf_params)
        else:
            mtf_params = _mtf_params_unlinked(xrgb, shadows_clipping=-2.8, targetbg=mtf_target)
            x_for_net  = _apply_mtf_unlinked_rgb(xrgb, mtf_params)
    else:
        mtf_params = None
        x_for_net  = xrgb
 
    dlg = _ProcDialog(main, title=_tr("SyQon Parallax Progress"))
    dlg.append_text("Starting SyQon Parallax…\\n")
 
    # Build thread
    from setiastro.saspro.syqon_tools import _SyQonParallaxProcessThread
    thr = _SyQonParallaxProcessThread(
        x_for_net       = x_for_net,
        do_correct      = do_correct,
        correction_path = _installed("correction") or "",
        star_level      = star_level,
        star_path       = _installed("star_reduce") or "",
        sharpen_alpha   = sharpen_alpha,
        sharpen_path    = _installed("sharpen") or "",
        tile            = tile,
        overlap         = overlap,
        pad             = pad,
        parent          = dlg,
        mode            = mode,
        batch_size      = batch_size,
    )
 
    def _on_prog(pct: int, stage: str):
        dlg.set_progress(pct, 100, stage)
 
    def _on_done(result_s, info: dict, err: str):
        if err:
            QMessageBox.critical(main, "SyQon Parallax", err)
            dlg.close()
            return
 
        result = np.asarray(result_s, dtype=np.float32)
        if result.ndim == 2:
            result = np.stack([result] * 3, axis=-1)
 
        if use_mtf and mtf_params is not None:
            if mtf_linked:
                from setiastro.saspro.remove_stars import _invert_mtf_linked_rgb
                result = _invert_mtf_linked_rgb(result, mtf_params)
            else:
                result = _invert_mtf_unlinked_rgb(result, mtf_params)
 
        if scale_factor > 1.01:
            result = np.clip(result * scale_factor, 0.0, 1.0).astype(np.float32)
 
        if orig_was_mono:
            final = result.mean(axis=2).astype(np.float32)
        else:
            final = result[..., :3]
 
        final = np.clip(final, 0.0, 1.0).astype(np.float32)
 
        # mask-aware: blend only inside the doc's active mask, matching the
        # Denoise/Prism paths. `src` is the captured pre-processing original.
        orig_for_mask = np.nan_to_num(
            np.asarray(src).astype(np.float32, copy=False),
            nan=0.0, posinf=0.0, neginf=0.0,
        )
        if orig_was_mono:
            if orig_for_mask.ndim == 3:
                orig_for_mask = (orig_for_mask[..., 0]
                                 if orig_for_mask.shape[2] == 1
                                 else orig_for_mask.mean(axis=2))
        else:
            if orig_for_mask.ndim == 2:
                orig_for_mask = np.stack([orig_for_mask] * 3, axis=-1)
            elif orig_for_mask.ndim == 3 and orig_for_mask.shape[2] == 1:
                orig_for_mask = np.repeat(orig_for_mask, 3, axis=2)
            else:
                orig_for_mask = orig_for_mask[..., :3]
        final = _blend_result_with_mask(
            final, orig_for_mask.astype(np.float32, copy=False), doc
        )

        meta = {
            "step_name": "Sharpen (SyQon Parallax)",
            "command_id": "syqontools",
            "preset": dict(preset or {}),
            "bit_depth": "32-bit floating point",
            "is_mono":   bool(orig_was_mono),
            "masked":    bool(getattr(doc, "active_mask_id", None)),
            "mask_id":   getattr(doc, "active_mask_id", None) or None,
            "mask_blend": "m*out+(1-m)*src",
            "replay_last": {
                "op": "syqon_parallax",
                "params": {
                    "correct":       do_correct,
                    "star_level":    star_level,
                    "sharpen_alpha": sharpen_alpha,
                    "tile":          tile,
                    "overlap":       overlap,
                    "pad":           pad,
                    "use_mtf":       use_mtf,
                    "mtf_target":    mtf_target,
                    "mtf_linked":    mtf_linked,
                    "batch_size":    str(batch_size),
                }
            }
        }
        doc.apply_edit(final, metadata=meta, step_name="Sharpen (SyQon Parallax)")
 
        try:
            if hasattr(main, "_log"):
                main._log("SyQon Parallax (headless)")
        except Exception:
            pass
 
        dlg.close()
 
    thr.progress.connect(_on_prog)
    thr.result.connect(_on_done)
    dlg.cancel_button.clicked.connect(lambda: thr.cancel())
    dlg.show()
    _start_syqon_thread(thr)
    dlg.exec()


def _run_syqon_studio_headless(main, doc, preset: dict | None = None):
    """
    Headless SyQon Studio CLI runner (drops / shortcuts / bundles).

    Mirrors the interactive Studio page but drives the worker under a small
    progress dialog instead of the hub. The result (and any stars-only /
    gradient side-product) is applied exactly as the page does.
    """
    import numpy as np
    from PyQt6.QtCore import QSettings as _QSettings
    from setiastro.saspro.syqon_studio import (
        _SyQonStudioCLIThread, find_studio_cli, studio_family_for,
        studio_input_headers, use_saved_button, pick_app_result,
        studio_mask_snapshot, studio_apply_mask,
    )
    from setiastro.saspro.remove_stars import _push_as_new_doc

    preset = dict(preset or {})
    mid = str(preset.get("studio_model", "prism-essential") or "prism-essential").strip()
    fam = studio_family_for(mid)

    settings = _QSettings()
    exe = str(preset.get("studio_cli_path", "") or "").strip()
    if not exe:
        exe = find_studio_cli(settings) or ""
    if not exe or not os.path.isfile(exe):
        QMessageBox.warning(main, "SyQon Studio",
                            _tr("SyQon Studio was not found. Install SyQon Studio and sign in, "
                                "then open Smart Tools > SyQon Tools, choose Studio (all models) "
                                "as the tool family, and click Locate… to select syqon-cli "
                                "(syqon-cli.exe on Windows)."))
        return

    # Parallax needs at least one stage.
    if fam == "parallax" and not any((
        bool(preset.get("studio_px_correct", True)),
        bool(preset.get("studio_px_reduce", True)),
        bool(preset.get("studio_px_deblur", True)),
    )):
        QMessageBox.warning(main, "SyQon Studio",
                            _tr("This preset has every Parallax stage turned off. Turn on at "
                                "least one stage in SyQon Tools and drag a new shortcut from there."))
        return

    # The image exactly as the document holds it, as the Studio page sends it:
    # no normalisation, no clipping, no mono-to-RGB.
    src = np.asarray(doc.image, dtype=np.float32)
    orig_was_mono = (src.ndim == 2) or (src.ndim == 3 and src.shape[2] == 1)
    x_in = src[:, :, 0] if (src.ndim == 3 and src.shape[2] == 1) else src
    try:
        doc_in_unit_range = bool(np.nanmin(src) >= 0.0 and np.nanmax(src) <= 1.0)
    except Exception:
        doc_in_unit_range = True
    # The mask as it is now: the result goes back through it (studio_apply_mask).
    run_mask, run_mask_id = studio_mask_snapshot(doc, src)

    opts = dict(
        domain=str(preset.get("studio_domain", "auto") or "auto"),
        tile=int(preset.get("studio_tile", 512)),
        overlap=int(preset.get("studio_overlap", 64)),
        application=float(preset.get("studio_application", 1.0)),
        parallax_family=str(preset.get("studio_px_family", "aesthetics") or "aesthetics"),
        parallax_correction=bool(preset.get("studio_px_correct", True)),
        parallax_reduction=bool(preset.get("studio_px_reduce", True)),
        parallax_reduction_level=int(preset.get("studio_px_reduce_level", 5)),
        parallax_deblur=bool(preset.get("studio_px_deblur", True)),
        parallax_deblur_strength=float(preset.get("studio_px_deblur_strength", 0.5)),
        axiom_stretch=str(preset.get("studio_ax_stretch", "auto") or "auto"),
        axiom_black=float(preset.get("studio_ax_black", 0.0)),
        axiom_mid=float(preset.get("studio_ax_mid", 0.25)),
        axiom_white=float(preset.get("studio_ax_white", 1.0)),
        precision="f32",
    )

    want_secondary = False
    secondary_flag = None
    if fam == "axiom" and bool(preset.get("studio_ax_make_stars", True)):
        want_secondary = True; secondary_flag = "--stars-output"
    elif fam == "deep-gradient" and bool(preset.get("studio_dg_make_gradient", False)):
        want_secondary = True; secondary_flag = "--gradient-output"
    elif fam == "gui" and bool(preset.get("studio_ax_make_stars", True)):
        # The editor takes no --stars-output; the worker finds its layer.
        want_secondary = True

    dlg = _ProcDialog(main, title=_tr("SyQon Studio Progress"))
    dlg.append_text(f"Starting SyQon Studio ({mid})…\n")

    hdr_in, wcs_in = studio_input_headers(doc)
    thr = _SyQonStudioCLIThread(
        input_image=x_in, exe=exe, model_id=mid,
        argv_opts=opts, want_secondary=want_secondary, secondary_flag=secondary_flag,
        header=hdr_in, wcs_header=wcs_in,
        parent=dlg,
    )

    def _on_prog(pct, stage):
        dlg.set_progress(pct, 100, stage)

    def _on_done(primary, secondary, info, err):
        if err == "__cancelled__":
            dlg.close(); return
        if err:
            QMessageBox.critical(main, "SyQon Studio", err); dlg.close(); return

        primary = np.asarray(primary, dtype=np.float32)
        if primary.ndim == 2:
            primary = np.stack([primary] * 3, axis=-1)

        # The image Studio was given, not the document as it is now.
        orig = np.nan_to_num(src, nan=0.0, posinf=0.0, neginf=0.0)
        if orig.ndim == 2:
            orig_rgb = np.stack([orig] * 3, axis=-1)
        elif orig.ndim == 3 and orig.shape[2] == 1:
            orig_rgb = np.repeat(orig, 3, axis=2)
        else:
            orig_rgb = orig[..., :3]

        # Every family goes back through the mask captured at the start.
        final_rgb, secondary, mask_used = studio_apply_mask(
            primary, orig_rgb, run_mask, secondary,
            stars_layer=bool(info.get("star_removal")))
        if run_mask is not None and not mask_used:
            try:
                if hasattr(main, "_log"):
                    main._log("SyQon Studio: the result is a different size from the image "
                              "sent, so the active mask was not applied.")
            except Exception:
                pass

        final_to_apply = final_rgb.mean(axis=2).astype(np.float32, copy=False) if orig_was_mono else final_rgb
        final_to_apply = np.asarray(final_to_apply, dtype=np.float32)
        # Clip only a document that was in [0, 1] to begin with.
        if doc_in_unit_range:
            final_to_apply = np.clip(final_to_apply, 0.0, 1.0).astype(np.float32, copy=False)

        # Studio before 1.2 ran in the app: the user chose what it did.
        step_name = {"prism": "Denoise (SyQon Studio)", "parallax": "Sharpen (SyQon Studio)",
                     "axiom": "Stars Removed (SyQon Studio)",
                     "deep-gradient": "Gradient Removed (SyQon Studio)"}.get(
                         "" if info.get("mode") == "app" else fam, "SyQon Studio")
        meta = {
            "step_name": step_name,
            "command_id": "syqontools",
            "preset": dict(preset),
            "bit_depth": "32-bit floating point",
            "is_mono": bool(orig_was_mono),
            "masked": bool(mask_used),
            "mask_id": run_mask_id if mask_used else None,
            "mask_blend": "m*out+(1-m)*src",
            "replay_last": {"op": "syqon_studio",
                            "params": {**dict(preset), "label": f"SyQon Studio ({mid})"}},
        }
        doc.apply_edit(final_to_apply, metadata=meta, step_name=step_name)
        try:
            if hasattr(main, "_log"):
                main._log(f"SyQon Studio {mid} (headless)")
        except Exception:
            pass

        # After the apply so the pushed doc's copied history includes this step.
        if secondary is not None:
            try:
                sec = np.asarray(secondary, dtype=np.float32)
                if sec.ndim == 2:
                    sec = np.stack([sec] * 3, axis=-1)
                if fam == "deep-gradient":
                    suffix, source = "_gradient", "Gradient (SyQon Deep Gradient)"
                elif info.get("secondary_source") == "unscreen":
                    suffix, source = "_stars", "Stars-Only (SyQon Axiom, unscreen)"
                else:
                    suffix, source = "_stars", "Stars-Only (SyQon Axiom)"
                sec_push = sec.mean(axis=2).astype(np.float32, copy=False) if orig_was_mono else sec
                _push_as_new_doc(main, doc, sec_push, title_suffix=suffix, source=source)
            except Exception:
                pass
        dlg.close()

    # Studio before 1.2 opens the image in the app: shown once it waits for
    # the user's save, for a save outside the folder it watches.
    btn_saved = use_saved_button(dlg)
    dlg.layout().insertWidget(dlg.layout().indexOf(dlg.cancel_button), btn_saved)

    def _use_saved():
        if thr.isRunning():
            path = pick_app_result(dlg)
            if path and thr.isRunning():
                thr.use_file(path)

    btn_saved.clicked.connect(_use_saved)
    thr.app_wait.connect(lambda _run_dir: btn_saved.setVisible(True))

    thr.progress.connect(_on_prog)
    thr.result.connect(_on_done)
    dlg.cancel_button.clicked.connect(lambda: thr.cancel())
    dlg.show()
    _start_syqon_thread(thr)
    dlg.exec()


def run_syqon_studio_via_preset(main, doc, preset: dict | None = None):
    preset = dict(preset or {})
    preset["family"] = "studio"
    return run_syqon_tools_via_preset(main, doc, preset)


def _run_syqon_prism_headless(main, doc, preset: dict | None = None):
    preset = dict(preset or {})

    model_kind = str(preset.get("prism_model_kind", "prism_mini") or "prism_mini").strip().lower()
    tile = int(preset.get("prism_tile_size", 512))
    overlap = int(preset.get("prism_overlap", 64))
    pad = int(preset.get("prism_pad", 64))
    strength = float(preset.get("prism_strength", 0.85))
    use_mtf = bool(preset.get("prism_use_mtf", True))
    mtf_target = float(preset.get("prism_mtf_target_median", 0.10))
    use_amp = bool(preset.get("prism_use_amp", False))

    # Resolve the model the SAME way the UI does: prefer the remembered install
    # path in QSettings, fall back to the canonical path (older installs).
    from PyQt6.QtCore import QSettings as _QSettings
    _s = _QSettings()
    _remembered = str(_s.value(f"syqon/prism_model_installed_path/{model_kind}", "", type=str) or "").strip()
    model_path = None
    if _remembered:
        _pp = Path(_remembered)
        if _pp.exists() and _pp.is_file():
            model_path = _pp
    if model_path is None:
        _canon = syqon_prism_model_path(model_kind)
        if _canon.exists() and _canon.is_file():
            model_path = _canon
    if model_path is None:
        QMessageBox.warning(main, "SyQon Prism",
            _tr("The {0} model is not installed. Open Smart Tools > SyQon Tools, choose "
                "Denoise (legacy) as the tool family, then use the Get Model Here... and "
                "Install Downloaded Model... buttons.").format(
                    "Prism Deep" if model_kind == "prism_deep" else "Prism Mini"))
        return

    src = np.asarray(doc.image).astype(np.float32, copy=False)
    orig_was_mono = (src.ndim == 2) or (src.ndim == 3 and src.shape[2] == 1)

    x = np.nan_to_num(src, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)

    scale_factor = float(np.max(x)) if x.size else 1.0
    if scale_factor > 1.01:
        x01 = np.clip(x / scale_factor, 0.0, 1.0)
    else:
        x01 = np.clip(x, 0.0, 1.0)

    if x01.ndim == 2:
        xrgb = np.stack([x01] * 3, axis=-1)
    elif x01.ndim == 3 and x01.shape[2] == 1:
        xrgb = np.repeat(x01, 3, axis=2)
    else:
        xrgb = x01[..., :3]

    if use_mtf:
        mtf_params = _mtf_params_unlinked(xrgb, shadows_clipping=-2.8, targetbg=mtf_target)
        x_for_net = _apply_mtf_unlinked_rgb(xrgb, mtf_params)
    else:
        mtf_params = None
        x_for_net = xrgb

    dlg = _ProcDialog(main, title=_tr("SyQon Prism Progress"))
    dlg.append_text("Starting SyQon Prism…\n")

    thr = _SyQonPrismProcessThread(
        x_for_net=x_for_net,
        ckpt_path=str(model_path),
        model_kind=model_kind,
        tile=tile,
        overlap=overlap,
        pad=pad,
        use_amp=use_amp,
        amp_dtype="fp16",
        parent=dlg,
    )

    def _on_prog(pct: int, stage: str):
        dlg.set_progress(pct, 100, stage)

    def _on_done(denoised_s, info: dict, err: str):
        if err:
            QMessageBox.critical(main, "SyQon Prism", err)
            dlg.close()
            return

        denoised_s = np.asarray(denoised_s, dtype=np.float32)
        if denoised_s.ndim == 2:
            denoised_s = np.stack([denoised_s] * 3, axis=-1)

        denoised_lin = denoised_s
        if use_mtf and mtf_params is not None:
            denoised_lin = _invert_mtf_unlinked_rgb(denoised_s, mtf_params)

        if scale_factor > 1.01:
            denoised_lin = np.clip(denoised_lin * scale_factor, 0.0, 1.0).astype(np.float32, copy=False)

        orig = np.asarray(doc.image).astype(np.float32, copy=False)
        orig = np.nan_to_num(orig, nan=0.0, posinf=0.0, neginf=0.0)

        if orig_was_mono:
            if orig.ndim == 3:
                if orig.shape[2] == 1:
                    orig_base = orig[..., 0]
                else:
                    orig_base = orig.mean(axis=2)
            else:
                orig_base = orig

            den_base = denoised_lin.mean(axis=2).astype(np.float32, copy=False)
            final_to_apply = ((1.0 - strength) * orig_base + strength * den_base).astype(np.float32, copy=False)
            orig_for_mask = orig_base
        else:
            if orig.ndim == 2:
                orig_rgb = np.stack([orig] * 3, axis=-1)
            elif orig.ndim == 3 and orig.shape[2] == 1:
                orig_rgb = np.repeat(orig, 3, axis=2)
            else:
                orig_rgb = orig[..., :3]

            final_to_apply = ((1.0 - strength) * orig_rgb + strength * denoised_lin).astype(np.float32, copy=False)
            orig_for_mask = orig_rgb

        final_to_apply = np.clip(final_to_apply, 0.0, 1.0).astype(np.float32, copy=False)
        orig_for_mask = orig_base if orig_was_mono else orig_rgb
        final_to_apply = _blend_result_with_mask(final_to_apply, orig_for_mask, doc)

        meta = {
            "step_name": "Denoise (SyQon Prism)",
            "command_id": "syqontools",
            "preset": dict(preset or {}),
            "bit_depth": "32-bit floating point",
            "is_mono": bool(orig_was_mono),
            "masked": bool(getattr(doc, "active_mask_id", None)),
            "mask_id": getattr(doc, "active_mask_id", None) or None,
            "mask_blend": "m*out+(1-m)*src",            
            "replay_last": {
                "op": "syqon_prism",
                "params": {
                    "model_kind": model_kind,
                    "tile_size": tile,
                    "overlap": overlap,
                    "pad": pad,
                    "strength": strength,
                    "model_path": str(model_path),
                    "use_mtf": use_mtf,
                    "mtf_target_median": mtf_target,
                    "use_amp": use_amp,
                    "label": "Denoise (SyQon Prism)",
                }
            }
        }

        doc.apply_edit(final_to_apply, metadata=meta, step_name="Denoise (SyQon Prism)")

        try:
            if hasattr(main, "_log"):
                main._log("SyQon Prism Denoise (headless)")
        except Exception:
            pass

        dlg.close()

    thr.progress.connect(_on_prog)
    thr.result.connect(_on_done)
    dlg.cancel_button.clicked.connect(lambda: thr.cancel())
    dlg.show()
    _start_syqon_thread(thr)
    dlg.exec()    


def run_syqon_prism_via_preset(main, doc, preset: dict | None = None):
    preset = dict(preset or {})
    preset["family"] = "denoise"
    return run_syqon_tools_via_preset(main, doc, preset)


def run_syqon_starless_via_preset(main, doc, preset: dict | None = None):
    preset = dict(preset or {})
    preset["family"] = "starless"
    return run_syqon_tools_via_preset(main, doc, preset)    

def open_syqontools_with_preset(main_window, preset: dict | None = None):
    p = dict(preset or {})

    doc = None
    try:
        sw = main_window.mdi.activeSubWindow()
        if sw is not None:
            doc = getattr(sw.widget(), "document", None)
    except Exception:
        doc = None
    if doc is None:
        dm = getattr(main_window, "doc_manager", getattr(main_window, "docman", None))
        if dm is not None:
            try:
                doc = (dm.get_active_document() if hasattr(dm, "get_active_document")
                       else getattr(dm, "active_document", None))
            except Exception:
                doc = None
    if doc is None:
        try:
            ad = getattr(main_window, "_active_doc", None)
            if callable(ad):
                doc = ad()
        except Exception:
            doc = None
    if doc is None or getattr(doc, "image", None) is None:
        return None

    _icon = QIcon()
    try:
        from setiastro.saspro.resources import syqon_path
        _icon = QIcon(syqon_path)
    except Exception:
        _icon = QIcon()

    docman = getattr(main_window, "doc_manager", getattr(main_window, "docman", None))
    get_active = getattr(main_window, "_active_doc", None)
    if not callable(get_active):
        _d = doc
        def get_active():
            return _d

    dlg = SyQonToolsDialog(main_window, docman, get_active, icon=_icon)

    family = str(p.get("family", "studio") or "studio").strip().lower()
    fam_idx = dlg.cmb_family.findData(family)
    if fam_idx >= 0:
        dlg.cmb_family.setCurrentIndex(fam_idx)   # fires _on_family_changed -> _sync_page

    try:
        if family == "studio":
            dlg.page_studio.seed_from_preset(p)
        elif family == "denoise":
            dlg.page_denoise.seed_from_preset(p)
        elif family == "sharpening":
            dlg.page_sharpen.seed_from_preset(p)
        # starless is owned by remove_stars' embedded dialog — no seed here
    except Exception:
        pass

    try:
        main_window._syqontools_dialog = dlg   # retain against GC
    except Exception:
        pass
    dlg.show(); dlg.raise_(); dlg.activateWindow()
    return dlg