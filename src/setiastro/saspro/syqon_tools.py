# src/setiastro/saspro/syqon_tools.py
from __future__ import annotations

import os
from pathlib import Path
from PyQt6.QtCore import Qt, QCoreApplication, QTimer
from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QComboBox,
    QStackedWidget, QWidget, QMessageBox,
)
from PyQt6.QtGui import QIcon

from setiastro.saspro.widgets.factory_reset import make_reset_button
from setiastro.saspro.widgets.settings_scroll import SettingsScroll
from setiastro.saspro.syqon_presets import studio_preset
from setiastro.saspro.thread_keeper import start_owned_thread, thread_running
from setiastro.saspro.remove_stars import _ProcDialog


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


def _old_model_folders() -> list[str]:
    """Folders still holding model files the discontinued standalone tools used."""
    try:
        from setiastro.saspro.resources import get_resources
        base = Path(get_resources().MODELS_DIR)
        dirs = [base / name for name in ("syqon_starless", "syqon_denoise", "syqon_sharpen")]
        return [str(d) for d in dirs if d.is_dir() and any(d.iterdir())]
    except Exception:
        return []


class SyQonToolsDialog(QDialog):
    def __init__(self, parent, docman, get_active_doc_callable, icon: QIcon | None = None):
        super().__init__(parent)
        self.docman = docman
        self.get_active_doc = get_active_doc_callable

        self.setWindowTitle(self.tr("SyQon Tools"))
        self.setMinimumWidth(640)       # the height follows the Studio page (_fit_height)
        if icon is not None:
            self.setWindowIcon(icon)

        lay = QVBoxLayout(self)

        top = QHBoxLayout()
        lbl_family = QLabel(self.tr("Tool family:"))
        top.addWidget(lbl_family)
        self.cmb_family = QComboBox(self)
        # SyQon Studio runs every model. The second entry only says what became
        # of the standalone models, for people who look for them here.
        self.cmb_family.addItem(self.tr("Studio (all models)"), userData="studio")
        self.cmb_family.addItem(self.tr("Standalone models (discontinued)"), userData="standalone")
        _set_tip(self.tr(
            "SyQon Studio runs every SyQon model; the Studio app must be installed. SyQon has "
            "discontinued the separate Starless, Prism and Parallax model files."),
            self.cmb_family, lbl_family)
        top.addWidget(self.cmb_family, 1)
        lay.addLayout(top)

        self.stack = QStackedWidget(self)
        lay.addWidget(self.stack, 1)

        # Lazy import avoids an import cycle (syqon_studio imports helpers from
        # this module at load time; this module must not import it at top level).
        from setiastro.saspro.syqon_studio import _SyQonStudioHubPage

        self.page_studio = _SyQonStudioHubPage(self)
        self.page_standalone = self._build_standalone_note()
        self._studio_scroll = SettingsScroll(self)      # scrolls on a screen too short for it
        self._studio_scroll.setWidget(self.page_studio)
        self.stack.addWidget(self._studio_scroll)
        self.stack.addWidget(self.page_standalone)

        btns = QHBoxLayout()
        self.btn_launch = QPushButton(self.tr("Process"), self)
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

        self.cmb_family.currentIndexChanged.connect(self._sync_page)
        self._sync_page()

    def _build_standalone_note(self) -> QWidget:
        w = QWidget(self)
        lay = QVBoxLayout(w)
        title = QLabel(self.tr("SyQon has discontinued its standalone models"), w)
        title.setStyleSheet("font-size:15px; font-weight:600;")
        title.setWordWrap(True)
        lay.addWidget(title)
        paras = [
            self.tr("The Starless, Prism and Parallax model files, and the separate Starless "
                    "program, are no longer supported by SyQon. Every SyQon model now runs in "
                    "SyQon Studio."),
            self.tr("Shortcuts, workflows and scripts you saved with the old models now run the "
                    "matching Studio model. You don't have to change them."),
        ]
        old = _old_model_folders()
        if old:
            paras.append(self.tr("SASpro no longer uses the model files in these folders, so you "
                                 "can delete them:\n{0}").format("\n".join(old)))
        for text in paras:
            lbl = QLabel(text, w)
            lbl.setWordWrap(True)
            lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            lay.addWidget(lbl)
        btn = QPushButton(self.tr("Use SyQon Studio"), w)
        btn.clicked.connect(lambda: self.cmb_family.setCurrentIndex(self.cmb_family.findData("studio")))
        row = QHBoxLayout()
        row.addWidget(btn)
        row.addStretch(1)
        lay.addLayout(row)
        lay.addStretch(1)
        return w

    def _reset_to_factory(self):
        self.page_studio._reset_to_factory()

    def _sync_page(self, *_):
        studio = self.cmb_family.currentData() == "studio"
        self.stack.setCurrentWidget(self._studio_scroll if studio else self.page_standalone)
        self.btn_launch.setVisible(studio)
        self.btn_reset.setVisible(studio)

    def showEvent(self, ev):
        super().showEvent(ev)
        QTimer.singleShot(0, self._fit_height)

    def _fit_height(self):
        """Tall enough to show every Studio setting, as far as the screen
        allows. Never shrinks the window."""
        if not self.isVisible() or self.stack.currentWidget() is not self._studio_scroll:
            return
        sa = self._studio_scroll
        need = sa.content_height() - sa.viewport().height()
        if need <= 0:
            return
        h = self.height() + need
        scr = self.screen().availableGeometry() if self.screen() is not None else None
        if scr is not None:
            h = min(h, scr.height() - 60)       # room for the title bar
        if h > self.height():
            self.resize(self.width(), h)

    def show_preset(self, preset: dict | None):
        """Show Studio with a preset's settings (any SyQon preset, old or new).
        A run in progress keeps the settings it was started with."""
        self.cmb_family.setCurrentIndex(self.cmb_family.findData("studio"))
        if not thread_running(self.page_studio.proc_thr):
            self.page_studio.seed_from_preset(studio_preset(preset))

    def _launch_selected_tool(self):
        if thread_running(self.page_studio.proc_thr):
            return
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

        # The image is read here, when Process is clicked; the run keeps it, so
        # clicking another image meanwhile changes nothing.
        self.page_studio.process_document(doc, self.parent())

    def done(self, result):
        # reject() (Close button / Esc) and accept() both funnel through done()
        # WITHOUT calling closeEvent — guard here so a running worker isn't
        # destroyed when the widget tree is torn down.
        if not self.page_studio._safe_to_close():
            return
        super().done(result)

    def closeEvent(self, ev):
        # Window-X path. reject()/accept() go through done() above instead.
        if not self.page_studio._safe_to_close():
            ev.ignore()
            return
        super().closeEvent(ev)


def run_syqon_tools_via_preset(main, doc, preset: dict | None = None):
    """
    Public headless entrypoint for SyQon tools.
    Used by command-drop / shortcuts / bundles / scripts.

    SyQon Studio runs every preset. One saved for a discontinued standalone
    model runs the matching Studio model (studio_preset); one that holds no
    settings runs what SyQon Tools is set to.
    """
    if doc is None or getattr(doc, "image", None) is None:
        from setiastro.saspro.widgets.action_prompt import offer_open_image
        offer_open_image(main, _tr("SyQon Tools"))
        return

    p = studio_preset(preset)
    if not p.get("studio_model"):
        from setiastro.saspro.syqon_studio import saved_studio_preset
        p = {**saved_studio_preset(), **p}
    _run_syqon_studio_headless(main, doc, p)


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
        studio_mask_snapshot, studio_apply_mask, studio_preview_refusal,
        studio_size_metadata, STUDIO_STEPS,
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

    refusal = studio_preview_refusal(doc, mid)
    if refusal:
        QMessageBox.warning(main, "SyQon Studio", refusal)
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
        planet_amount=int(preset.get("studio_pl_amount", 50)),
        planet_ultra=bool(preset.get("studio_pl_ultra", False)),
        scale=int(preset.get("studio_sr_scale", 2)),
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
        parent=None,  # start_owned_thread holds it until it finishes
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
        step_name = ("SyQon Studio" if info.get("mode") == "app" or fam == "gui"
                     else STUDIO_STEPS.get(fam, "SyQon Studio"))
        meta = {
            **(studio_size_metadata(doc, orig_rgb.shape, final_to_apply.shape, step_name)
               if fam == "superres" else {}),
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
        try:
            doc.apply_edit(final_to_apply, metadata=meta, step_name=step_name)
        except Exception as e:
            QMessageBox.critical(main, "SyQon Studio", str(e) or type(e).__name__)
            dlg.close(); return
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
    start_owned_thread(thr)
    dlg.exec()


def run_syqon_studio_via_preset(main, doc, preset: dict | None = None):
    preset = dict(preset or {})
    preset["family"] = "studio"
    return run_syqon_tools_via_preset(main, doc, preset)


def run_syqon_prism_via_preset(main, doc, preset: dict | None = None):
    preset = dict(preset or {})
    preset["family"] = "denoise"
    return run_syqon_tools_via_preset(main, doc, preset)


def run_syqon_starless_via_preset(main, doc, preset: dict | None = None):
    preset = dict(preset or {})
    preset["family"] = "starless"
    return run_syqon_tools_via_preset(main, doc, preset)


def open_syqontools_with_preset(main_window, preset: dict | None = None):
    """Open SyQon Tools (or raise it) with a preset's settings."""
    return main_window._open_syqon_tools(preset or {})
