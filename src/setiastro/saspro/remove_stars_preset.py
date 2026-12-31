#saspro/remove_stars_preset.py
from __future__ import annotations
import os
import platform
import shutil
import tempfile
import numpy as np

from PyQt6.QtWidgets import (
    QMessageBox, QDialog, QFormLayout, QDialogButtonBox, QComboBox,
    QCheckBox, QSpinBox, QDoubleSpinBox, QLabel,
    QLineEdit, QPushButton, QHBoxLayout, QWidget, QFileDialog,
)
from PyQt6.QtCore import QThread, pyqtSignal, QSettings, QCoreApplication
from setiastro.saspro.legacy.image_manager import save_image, load_image
from setiastro.saspro.cosmicclarity_engines.darkstar_engine import (
    DarkStarParams,
)
# Reuse helpers & plumbing from the interactive module
from .remove_stars import (
    _ProcThread, _ProcDialog,
    _mtf_params_unlinked, _apply_mtf_unlinked_rgb, _invert_mtf_unlinked_rgb,
    _active_mask3_from_doc, _mask_blend_with_doc_mask, _push_as_new_doc,
    _ensure_exec_bit, _pad_reflect, _crop_unpad, _extract_stars_only,
    _detect_starnet_version, _safe_rmdir, _DarkStarAI5Thread, _DarkStarThread,
    _darkstar_saved_values, protect_galaxies_tip,
)
from setiastro.saspro.starless_engines.syqon_nafnet_engine import nafnet_starless_rgb01
# Worker QThreads have no Qt parent (CLAUDE.md); this holds them until they finish.
from setiastro.saspro.thread_keeper import start_owned_thread


def _tr(text: str) -> str:
    return QCoreApplication.translate("RemoveStarsPreset", text)


# ---------- Headless public entry ----------
def run_remove_stars_via_preset(main, doc_or_preset=None, preset: dict | None = None, target_doc=None):
    """
    Headless star removal from a shortcut preset.

    Supports BOTH call shapes:
      1) New CommandRunner shape:
            run_remove_stars_via_preset(main, target_doc, preset)
      2) Legacy shape:
            run_remove_stars_via_preset(main, preset_dict, target_doc=doc)
            run_remove_stars_via_preset(main, preset_dict)
    """
    from PyQt6.QtWidgets import QMessageBox
    from PyQt6.QtCore import QTimer

    if preset is None and isinstance(doc_or_preset, dict):
        p   = dict(doc_or_preset or {})
        doc = target_doc
    else:
        p   = dict(preset or {})
        doc = target_doc if target_doc is not None else doc_or_preset

    if doc is None:
        d   = getattr(main, "_active_doc", None)
        doc = d() if callable(d) else d

    if doc is None or getattr(doc, "image", None) is None:
        from setiastro.saspro.widgets.action_prompt import offer_open_image
        offer_open_image(main, _tr("Remove Stars"))
        return

    tool = str(p.get("tool", "starnet")).lower()

    setattr(main, "_remove_stars_headless_running", True)
    setattr(main, "_remove_stars_guard", True)

    def _clear_flags():
        for name in ("_remove_stars_headless_running", "_remove_stars_guard"):
            try:
                delattr(main, name)
            except Exception:
                setattr(main, name, False)

    try:
        if tool in ("starnet", "star_net", "sn"):
            _run_starnet_headless(main, doc, p)
        elif tool in ("darkstar", "cosmicclarity", "cosmic_clarity"):
            _run_darkstar_headless(main, doc, p)
        elif tool in ("syqon", "syqon_starless"):
            _run_syqon_headless(main, doc, p)
        else:
            QMessageBox.critical(main, _tr("Remove Stars"), _tr("Unknown tool '{0}'.").format(tool))
    finally:
        QTimer.singleShot(1200, _clear_flags)


def apply_remove_stars_to_doc(parent, target_doc, preset: dict | None):
    """Replay helper: apply Remove Stars to a specific doc (base/ROI)."""
    if parent is None:
        return
    main = parent
    while main is not None and not hasattr(main, "doc_manager"):
        main = main.parent() if hasattr(main, "parent") else None
    if main is None:
        main = parent
    run_remove_stars_via_preset(main, preset, target_doc=target_doc)


# ---------- StarNet headless ----------
def _resolve_starnet_exe_headless(main, override: str | None) -> str | None:
    from setiastro.saspro import starnet_cli
    exe = starnet_cli.resolve_program(override) if override else ""
    if not exe:
        # paths/starnet is the Settings key; starnet/exe_path is the old one,
        # read only when that one is empty. A wrapper script is fine.
        exe, _set_as = starnet_cli.configured_program(getattr(main, "settings", None))
    if exe and platform.system() in ("Darwin", "Linux"): _ensure_exec_bit(exe)
    return exe or None

def _run_starnet_headless(main, doc, p):
    exe = _resolve_starnet_exe_headless(main, p.get("starnet_exe") or p.get("exe"))
    if not exe:
        QMessageBox.warning(main, "StarNet", _tr(
            "StarNet is not set up yet. Install StarNet (StarNet++ or StarNet2), then run "
            "Remove Stars once and choose StarNet; SASpro asks for the StarNet program and "
            "remembers it. Settings > Preferences > StarNet executable also works."))
        return

    src = np.asarray(doc.image)
    if src.ndim == 2: processing_image = np.stack([src]*3, axis=-1)
    elif src.ndim == 3 and src.shape[2] == 1: processing_image = np.repeat(src, 3, axis=2)
    else: processing_image = src
    processing_image = processing_image.astype(np.float32, copy=False)

    is_linear   = bool(p.get("linear", True))
    did_stretch = is_linear

    processing_image = np.nan_to_num(processing_image, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)
    scale_factor     = float(np.max(processing_image)) if processing_image.size else 1.0
    processing_norm  = (processing_image / scale_factor) if scale_factor > 1.0 else processing_image
    processing_norm  = np.clip(processing_norm, 0.0, 1.0)
    img_for_starnet  = processing_norm

    if is_linear:
        mtf_params      = _mtf_params_unlinked(processing_norm, shadows_clipping=-2.8, targetbg=0.25)
        img_for_starnet = _apply_mtf_unlinked_rgb(processing_norm, mtf_params)
        try:
            setattr(main, "_starnet_stat_meta", {
                "scheme": "s__mtf",
                "s":      np.asarray(mtf_params["s"], dtype=np.float32),
                "m":      np.asarray(mtf_params["m"], dtype=np.float32),
                "h":      np.asarray(mtf_params["h"], dtype=np.float32),
                "scale":  float(scale_factor),
            })
        except Exception:
            pass
    else:
        try:
            if hasattr(main, "_starnet_stat_meta"):
                delattr(main, "_starnet_stat_meta")
        except Exception:
            pass

    tmp_dir     = tempfile.mkdtemp(prefix="SASpro_StarNet_")
    in_path     = os.path.join(tmp_dir, "imagetoremovestars.tif")
    out_path    = os.path.join(tmp_dir, "starless.tif")

    try:
        save_image(img_for_starnet, in_path, original_format="tif",
                   bit_depth="16-bit", original_header=None, is_mono=False,
                   image_meta=None, file_meta=None)
    except Exception as e:
        QMessageBox.critical(main, "StarNet", _tr("Failed to write input TIFF:\n{0}").format(e))
        _safe_rmdir(tmp_dir)
        return

    # The CLI style of the StarNet behind exe (a wrapper's too), run in that
    # program's folder (classic StarNet++ reads its weights there).
    from setiastro.saspro import starnet_cli
    command, starnet_dir, run_note = starnet_cli.command(exe, in_path, out_path)

    dlg = _ProcDialog(main, title=_tr("StarNet Progress"))
    dlg.append_text(run_note + "\n")
    thr = _ProcThread(command, cwd=starnet_dir)
    thr.output_signal.connect(dlg.append_text)
    thr.finished_signal.connect(lambda rc: _finish_starnet(main, doc, rc, dlg, in_path, out_path, did_stretch))
    dlg.cancel_button.clicked.connect(thr.terminate)
    dlg.show(); start_owned_thread(thr); dlg.exec()

def _finish_starnet(main, doc, rc, dlg, in_path, out_path, did_stretch):
    if rc != 0 or not os.path.exists(out_path):
        QMessageBox.critical(main, "StarNet", _tr("StarNet failed or no output image produced."))
        _safe_rm(in_path); _safe_rm(out_path); _safe_rmdir(os.path.dirname(in_path)); dlg.close(); return

    starless_rgb, _, _, _ = load_image(out_path)
    if starless_rgb is None:
        QMessageBox.critical(main, "StarNet", _tr("Failed to load starless image."))
        _safe_rm(in_path); _safe_rm(out_path); _safe_rmdir(os.path.dirname(in_path)); dlg.close(); return

    if starless_rgb.ndim == 2 or (starless_rgb.ndim == 3 and starless_rgb.shape[2] == 1):
        starless_rgb = np.stack([starless_rgb]*3, axis=-1)
    starless_rgb = starless_rgb.astype(np.float32, copy=False)

    if did_stretch:
        meta = getattr(main, "_starnet_stat_meta", None)
        if isinstance(meta, dict) and meta.get("scheme") == "s__mtf":
            try:
                p = {
                    "s": np.asarray(meta.get("s"), dtype=np.float32),
                    "m": np.asarray(meta.get("m"), dtype=np.float32),
                    "h": np.asarray(meta.get("h"), dtype=np.float32),
                }
                inv = _invert_mtf_unlinked_rgb(starless_rgb, p)
                sc  = float(meta.get("scale", 1.0))
                if sc > 1.0:
                    inv *= sc
                starless_rgb = np.clip(inv, 0.0, 1.0).astype(np.float32, copy=False)
            except Exception:
                pass
        try:
            if hasattr(main, "_starnet_stat_meta"):
                delattr(main, "_starnet_stat_meta")
        except Exception:
            pass

    orig = np.asarray(doc.image)
    if orig.ndim == 2: original_rgb = np.stack([orig]*3, axis=-1)
    elif orig.ndim == 3 and orig.shape[2] == 1: original_rgb = np.repeat(orig, 3, axis=2)
    else: original_rgb = orig
    original_rgb = original_rgb.astype(np.float32, copy=False)

    with np.errstate(divide='ignore', invalid='ignore'):
        stars_only = (original_rgb - starless_rgb) / np.clip(1.0 - starless_rgb, 1e-6, None)
        stars_only = np.nan_to_num(stars_only, nan=0.0, posinf=0.0, neginf=0.0)
    stars_only = np.clip(stars_only, 0.0, 1.0)
    m3 = _active_mask3_from_doc(doc, stars_only.shape[1], stars_only.shape[0])
    if m3 is not None: stars_only *= m3

    final_starless = _mask_blend_with_doc_mask(doc, starless_rgb, original_rgb)
    try:
        meta = {"step_name": "Stars Removed (StarNet)", "bit_depth": "32-bit floating point", "is_mono": False,
                "command_id": "remove_stars", "preset": {"tool": "starnet", "linear": bool(did_stretch)}}
        doc.apply_edit(final_starless.astype(np.float32, copy=False), metadata=meta, step_name="Stars Removed (StarNet)")
        if hasattr(main, "_log"): main._log("Stars Removed (StarNet, headless)")
    except Exception as e:
        QMessageBox.critical(main, "StarNet", _tr("Failed to apply starless result:\n{0}").format(e))

    # Push after the apply so the new doc's copied history includes the removal step.
    _push_as_new_doc(main, doc, stars_only, title_suffix="_stars", source="Stars-Only (StarNet)")

    _safe_rm(in_path); _safe_rm(out_path); _safe_rmdir(os.path.dirname(in_path)); dlg.close()


# ---------- DarkStar headless ----------
def _resolve_darkstar_exe_headless(main, override: str | None) -> tuple[str | None, str | None]:
    if override and os.path.exists(override):
        base = os.path.dirname(override)
        if platform.system() in ("Darwin", "Linux"): _ensure_exec_bit(override)
        return override, base
    s    = getattr(main, "settings", None)
    base = None
    if s:
        for key in ("paths/cosmic_clarity", "cosmic_clarity_folder"):
            try:
                v = s.value(key, "", type=str)
            except Exception:
                v = s.value(key, "")
            if isinstance(v, str) and v.strip() and os.path.isdir(v):
                base = v.strip(); break
    if not base: return None, None
    exe = os.path.join(base, "setiastrocosmicclarity_darkstar.exe" if platform.system() == "Windows"
                                else "setiastrocosmicclarity_darkstar")
    if not os.path.exists(exe): return None, None
    if platform.system() in ("Darwin", "Linux"): _ensure_exec_bit(exe)
    return exe, base

def _run_darkstar_headless(main, doc, p):
    src           = np.asarray(doc.image)
    orig_was_mono = (src.ndim == 2) or (src.ndim == 3 and src.shape[2] == 1)
    x = np.nan_to_num(src.astype(np.float32, copy=False), nan=0.0, posinf=0.0, neginf=0.0)
    scale_factor  = float(np.max(x)) if x.size else 1.0
    if scale_factor > 1.0:
        x = x / scale_factor
    x = np.clip(x, 0.0, 1.0).astype(np.float32, copy=False)

    disable_gpu = bool(p.get("disable_gpu", False))
    mode        = str(p.get("mode", "unscreen"))
    show        = bool(p.get("show_extracted_stars", True))
    stride      = int(p.get("stride", 512))
    # "ai5": True = Cosmic Clarity 5's Dark Star models. A shortcut or Replay never opens
    # the licence window: without the licence or the models it says what is missing and stops.
    ai5         = bool(p.get("ai5", False))
    proc_path   = str(p.get("processing_path", "hybrid_luma_color"))
    # (A shortcut made before this option follows Dark Star's saved setting.)
    protect     = bool(p.get("protect_galaxies", _darkstar_saved_values()["protect_galaxies"]))
    if ai5:
        from setiastro.saspro.cosmicclarity_engines import ai5_engine
        ok5, why5 = ai5_engine.ready(ai5_engine.needs("darkstar"))
        if not ok5:
            QMessageBox.warning(main, "CosmicClarity DarkStar", why5)
            return

    params = DarkStarParams(
        use_gpu=(not disable_gpu),
        chunk_size=int(stride),
        overlap_frac=0.125,
        mode=mode,
        output_stars_only=show,
    )

    dlg = _ProcDialog(main, title=_tr("Dark Star Progress"))
    shield = None
    if protect:
        from setiastro.saspro.galaxy_protect import Shield
        shield = Shield(doc)
    # No Qt parent (CLAUDE.md); start_owned_thread holds it until it finishes.
    if ai5:
        dlg.append_text("Starting Dark Star (Cosmic Clarity 5 models)…\n")
        thr = _DarkStarAI5Thread(x, proc_path, mode, (not disable_gpu), show, shield=shield, parent=None)
    else:
        dlg.append_text("Starting Dark Star (integrated engine)…\n")
        thr = _DarkStarThread(x, params, shield=shield, parent=None)

    def _on_note(text):
        dlg.append_text(str(text) + "\n")
        if str(text).startswith("Galaxy protection") and hasattr(main, "_log"):
            main._log("Dark Star: " + str(text))
    thr.note_signal.connect(_on_note)

    def _on_prog(done, total, stage):
        dlg.set_progress(done, total, stage)

    def _on_done(starless, stars_only, was_mono, err):
        if err:
            if getattr(thr, "was_cancelled", False):
                dlg.close(); return
            QMessageBox.critical(main, "CosmicClarity DarkStar", _tr("DarkStar failed:\n{0}").format(err))
            dlg.close(); return

        if scale_factor > 1.0:
            try:
                starless = starless * scale_factor
                if stars_only is not None:
                    stars_only = stars_only * scale_factor
            except Exception:
                pass

        starless_arr = np.asarray(starless, dtype=np.float32)
        if starless_arr.ndim == 2 or (starless_arr.ndim == 3 and starless_arr.shape[2] == 1):
            starless_rgb = np.stack([starless_arr.squeeze()] * 3, axis=-1)
        else:
            starless_rgb = starless_arr[..., :3]

        orig = np.asarray(doc.image, dtype=np.float32)
        if orig.ndim == 2: original_rgb = np.stack([orig] * 3, axis=-1)
        elif orig.ndim == 3 and orig.shape[2] == 1: original_rgb = np.repeat(orig, 3, axis=2)
        else: original_rgb = orig[..., :3]

        final_starless = _mask_blend_with_doc_mask(doc, starless_rgb, original_rgb)
        final_to_apply = final_starless.mean(axis=2).astype(np.float32, copy=False) if orig_was_mono else final_starless
        final_to_apply = np.clip(final_to_apply, 0.0, 1.0).astype(np.float32, copy=False)

        try:
            meta = {"step_name": "Stars Removed (Dark Star)", "bit_depth": "32-bit floating point", "is_mono": bool(orig_was_mono),
                    "command_id": "remove_stars",
                    "preset": {"tool": "darkstar", "mode": mode, "stride": stride,
                               "disable_gpu": disable_gpu, "show_extracted_stars": show,
                               "protect_galaxies": protect}}
            if ai5:
                meta["preset"]["ai5"] = True
                meta["preset"]["processing_path"] = proc_path
            doc.apply_edit(final_to_apply, metadata=meta, step_name="Stars Removed (Dark Star)")
            if hasattr(main, "_log"):
                main._log("Stars Removed (DarkStar, Cosmic Clarity 5, headless)" if ai5
                          else "Stars Removed (DarkStar, headless/integrated)")
        except Exception as e:
            QMessageBox.critical(main, "CosmicClarity DarkStar", _tr("Failed to apply starless result:\n{0}").format(e))

        # Push after the apply so the new doc's copied history includes the removal step.
        if show and stars_only is not None:
            so = np.asarray(stars_only, dtype=np.float32)
            if so.ndim == 2 or (so.ndim == 3 and so.shape[2] == 1):
                so_rgb = np.stack([so.squeeze()] * 3, axis=-1)
            else:
                so_rgb = so[..., :3]
            m3 = _active_mask3_from_doc(doc, so_rgb.shape[1], so_rgb.shape[0])
            if m3 is not None: so_rgb *= m3
            _push_as_new_doc(main, doc,
                             so_rgb.mean(axis=2).astype(np.float32) if orig_was_mono else so_rgb,
                             title_suffix="_stars", source="Stars-Only (DarkStar)")

        dlg.close()

    thr.progress_signal.connect(_on_prog)
    thr.finished_signal.connect(_on_done)
    if ai5:
        def _cancel():
            thr.requestInterruption()           # the engine checks between tiles
            dlg.append_text("Cancelling…\n")
        dlg.cancel_button.clicked.connect(_cancel)
    else:
        dlg.cancel_button.clicked.connect(lambda: dlg.append_text("Cancel not supported for in-process engine.\n"))
    dlg.show(); start_owned_thread(thr); dlg.exec()


def _finish_darkstar(main, doc, rc, dlg, in_path, output_dir):
    if rc != 0:
        QMessageBox.critical(main, "CosmicClarity DarkStar", _tr("Process failed."))
        _safe_rm(in_path); dlg.close(); return

    starless_path = os.path.join(output_dir, "imagetoremovestars_starless.tif")
    if not os.path.exists(starless_path):
        QMessageBox.critical(main, "CosmicClarity DarkStar", _tr("Starless image not found."))
        _safe_rm(in_path); dlg.close(); return

    starless, _, _, _ = load_image(starless_path)
    if starless is None:
        QMessageBox.critical(main, "CosmicClarity DarkStar", _tr("Failed to load starless image."))
        _safe_rm(in_path); dlg.close(); return

    if starless.ndim == 2 or (starless.ndim == 3 and starless.shape[2] == 1):
        starless_rgb = np.stack([starless]*3, axis=-1)
    else:
        starless_rgb = starless
    starless_rgb = starless_rgb.astype(np.float32, copy=False)

    src = np.asarray(doc.image)
    if src.ndim == 2: original_rgb = np.stack([src]*3, axis=-1)
    elif src.ndim == 3 and src.shape[2] == 1: original_rgb = np.repeat(src, 3, axis=2)
    else: original_rgb = src
    original_rgb = original_rgb.astype(np.float32, copy=False)

    stars_path = os.path.join(output_dir, "imagetoremovestars_stars_only.tif")

    final_starless = _mask_blend_with_doc_mask(doc, starless_rgb, original_rgb)
    try:
        meta = {"step_name": "Stars Removed (Dark Star)", "bit_depth": "32-bit floating point", "is_mono": False}
        doc.apply_edit(final_starless.astype(np.float32, copy=False), metadata=meta, step_name="Stars Removed (Dark Star)")
        if hasattr(main, "_log"): main._log("Stars Removed (DarkStar, headless)")
    except Exception as e:
        QMessageBox.critical(main, "CosmicClarity DarkStar", _tr("Failed to apply result:\n{0}").format(e))

    # Push after the apply so the new doc's copied history includes the removal step.
    if os.path.exists(stars_path):
        stars_only, _, _, _ = load_image(stars_path)
        if stars_only is not None:
            if stars_only.ndim == 2 or (stars_only.ndim == 3 and stars_only.shape[2] == 1):
                stars_only = np.stack([stars_only]*3, axis=-1)
            stars_only = stars_only.astype(np.float32, copy=False)
            m3 = _active_mask3_from_doc(doc, stars_only.shape[1], stars_only.shape[0])
            if m3 is not None: stars_only *= m3
            _push_as_new_doc(main, doc, stars_only, title_suffix="_stars", source="Stars-Only (DarkStar)")

    try:
        _safe_rm(in_path)
        for fn in ("imagetoremovestars_starless.tif", "imagetoremovestars_stars_only.tif"):
            fp = os.path.join(output_dir, fn)
            if os.path.exists(fp): _safe_rm(fp)
    except Exception:
        pass
    dlg.close()


# ---------- Simple preset editor ----------
class RemoveStarsPresetDialog(QDialog):
    def __init__(self, parent=None, initial: dict | None = None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Remove Stars — Preset"))
        p = dict(initial or {})

        self.cmb_tool = QComboBox()
        self.cmb_tool.addItems(["StarNet", "CosmicClarity DarkStar", "SyQon"])
        tool = str(p.get("tool", "starnet")).strip().lower()
        if tool in ("starnet", "star_net", "sn"):
            idx = 0
        elif tool in ("syqon", "syqon_starless", "nafnet"):
            idx = 2
        else:
            idx = 1
        self.cmb_tool.setCurrentIndex(idx)

        # StarNet options
        self.chk_linear = QCheckBox(self.tr("Image is linear (apply temporary stretch)"))
        self.chk_linear.setChecked(bool(p.get("linear", True)))

        # DarkStar options
        self.chk_disable_gpu = QCheckBox(self.tr("Disable GPU"))
        self.chk_disable_gpu.setChecked(bool(p.get("disable_gpu", False)))
        self.cmb_mode = QComboBox(); self.cmb_mode.addItems(["unscreen", "additive"])
        self.cmb_mode.setCurrentText(str(p.get("mode", "unscreen")))
        self.chk_show = QCheckBox(self.tr("Show extracted stars"))
        self.chk_show.setChecked(bool(p.get("show_extracted_stars", True)))
        self.cmb_stride = QComboBox()
        for v in (64, 128, 256, 512, 1024): self.cmb_stride.addItem(str(v), v)
        self.cmb_stride.setCurrentText(str(int(p.get("stride", 512))))
        self.chk_ai5 = QCheckBox(self.tr("Use the Cosmic Clarity 5 (AI5) models"))
        self.chk_ai5.setChecked(bool(p.get("ai5", False)))
        self.chk_ai5.setToolTip(self.tr(
            "Runs Dark Star with the Cosmic Clarity 5 models. Needs the AI5 licence and models "
            "on this computer. AI5 sets its own tile size, so Stride is not used."))
        self.chk_galaxies = QCheckBox(self.tr("Protect catalogued galaxies"))
        self.chk_galaxies.setChecked(bool(p.get("protect_galaxies", _darkstar_saved_values()["protect_galaxies"])))
        self.chk_galaxies.setToolTip(protect_galaxies_tip())
        self._processing_path = p.get("processing_path")    # kept as it came (no control here)

        # SyQon options
        self.syq_engine = QComboBox()
        self.syq_engine.addItem(self.tr("Integrated (built-in model)"), "integrated")
        self.syq_engine.addItem(self.tr("Standalone CLI (SyQonStarless)"), "standalone_cli")
        em = str(p.get("engine_mode", "integrated")).strip().lower()
        self.syq_engine.setCurrentIndex(
            1 if em in ("standalone_cli", "cli", "standalone") else 0
        )

        self.lbl_cli_path   = QLabel(self.tr("CLI executable:"))
        self.syq_cli_path   = QLineEdit()
        self.syq_cli_browse = QPushButton(self.tr("Browse…"))
        self.syq_cli_browse.clicked.connect(self._browse_syqon_cli)
        cli_default = str(p.get("cli_path") or "")
        if not cli_default:
            try:
                cli_default = str(QSettings().value("syqon/standalone_cli_path", "", type=str))
            except Exception:
                cli_default = ""
        self.syq_cli_path.setText(cli_default)

        self.syq_cli_row = QWidget()
        _cli_row_lay = QHBoxLayout(self.syq_cli_row)
        _cli_row_lay.setContentsMargins(0, 0, 0, 0)
        _cli_row_lay.addWidget(self.syq_cli_path, 1)
        _cli_row_lay.addWidget(self.syq_cli_browse)

        self.syq_model = QComboBox()
        self.syq_model.addItem("Nadir",     "nadir")
        self.syq_model.addItem("AxiomV2",   "axiomv2")
        self.syq_model.addItem("AxiomV2.1", "axiomv2.1")
        self.syq_model.addItem("AxiomV2.2", "axiomv2.2")
        self.syq_model.addItem("AxiomV3", "axiomv3")
        self.syq_model.setCurrentIndex(0)
        mk = str(p.get("model_kind", "nadir")).strip().lower()
        from .remove_stars import _syqon_norm_kind
        j = self.syq_model.findData(_syqon_norm_kind(mk))
        if j >= 0: self.syq_model.setCurrentIndex(j)

        # A new SyQon preset starts from the SyQon Starless window's defaults. A
        # saved SyQon preset keeps the fallbacks _run_syqon_headless uses for a
        # key it lacks, so the editor shows what that preset runs with.
        _syq_saved = idx == 2 and any(k in p for k in (
            "tile_size", "overlap", "pad_pixels", "mtf_target_median", "stars_extract",
            "use_mtf", "make_stars", "pad_edges", "model_kind", "engine_mode"))
        _d_overlap, _d_pad, _d_median, _d_extract = (
            (64, 128, 0.25, "subtract") if _syq_saved else (128, 256, 0.10, "unscreen"))

        self.syq_tile    = QSpinBox(); self.syq_tile.setRange(128, 2048); self.syq_tile.setSingleStep(64)
        self.syq_overlap = QSpinBox(); self.syq_overlap.setRange(16, 512); self.syq_overlap.setSingleStep(16)
        self.syq_tile.setValue(int(p.get("tile_size", 512)))
        self.syq_overlap.setValue(int(p.get("overlap", _d_overlap)))

        # Temp stretch controls
        self.syq_use_mtf = QCheckBox(self.tr("Apply temporary stretch before inference (recommended for linear data)"))
        self.syq_use_mtf.setChecked(bool(p.get("use_mtf", True)))

        self.syq_mtf_median = QDoubleSpinBox()
        self.syq_mtf_median.setRange(0.01, 0.50)
        self.syq_mtf_median.setSingleStep(0.01)
        self.syq_mtf_median.setDecimals(3)
        self.syq_mtf_median.setValue(float(p.get("mtf_target_median", _d_median)))
        self.syq_mtf_median.setEnabled(self.syq_use_mtf.isChecked())
        self.syq_use_mtf.toggled.connect(self.syq_mtf_median.setEnabled)
        self.lbl_mtf_median = QLabel(self.tr("Stretch target median:"))

        self.syq_make_stars = QCheckBox(self.tr("Also create stars-only document (_stars)"))
        self.syq_make_stars.setChecked(bool(p.get("make_stars", True)))

        self.syq_pad = QCheckBox(self.tr("Pad edges (reflect)"))
        self.syq_pad.setChecked(bool(p.get("pad_edges", True)))
        self.syq_pad_px = QSpinBox(); self.syq_pad_px.setRange(0, 1024); self.syq_pad_px.setSingleStep(16)
        self.syq_pad_px.setValue(int(p.get("pad_pixels", _d_pad)))

        self.syq_extract = QComboBox(); self.syq_extract.addItems(["subtract", "unscreen"])
        sx = str(p.get("stars_extract", _d_extract)).lower()
        self.syq_extract.setCurrentText("unscreen" if sx == "unscreen" else "subtract")

        # Tooltips: same wording as the matching controls in remove_stars.py.
        self.cmb_tool.setToolTip(self.tr(
            "Which star removal tool this shortcut runs. Only the settings for that tool are used."))
        self.chk_linear.setToolTip(self.tr(
            "On: SASpro stretches the image for StarNet and reverses the stretch afterwards, so the "
            "result stays linear. Turn off for images that are already stretched."))
        self.cmb_mode.setToolTip(self.tr(
            "How the stars-only image is computed; the starless result is the same either way. "
            "unscreen: for adding stars back with a Screen blend. additive: original minus "
            "starless, for adding back with an Add blend."))
        self.cmb_stride.setToolTip(self.tr(
            "Size in pixels of the tiles the model processes at a time. Larger = fewer tiles but "
            "more GPU memory. 512 is typical."))
        self.chk_show.setToolTip(self.tr(
            "Also opens the removed stars as a new image (name ending in _stars), for adding back "
            "later with Add Stars."))
        self.syq_engine.setToolTip(self.tr(
            "Integrated runs an installed SyQon model inside SASpro. Standalone CLI runs SyQon's "
            "separate Starless program instead."))
        tip = self.tr("Location of SyQon's standalone Starless program, which you install "
                      "yourself (the .exe on Windows, the .app on macOS). Click Browse… to pick it.")
        self.lbl_cli_path.setToolTip(tip)
        self.syq_cli_path.setToolTip(tip)
        self.syq_cli_browse.setToolTip(self.tr("Pick SyQon's standalone Starless program file."))
        self.syq_model.setToolTip(self.tr(
            "Which SyQon starless model to use. It must be installed first, from the SyQon "
            "Starless window (Install Downloaded Model…)."))
        self.syq_tile.setToolTip(self.tr(
            "Size in pixels of the tiles the model processes at a time. Larger = fewer seams but "
            "more GPU memory. 512 is typical."))
        self.syq_overlap.setToolTip(self.tr(
            "Pixels shared by neighboring tiles, blended to hide seams. Must be smaller than "
            "Tile size."))
        self.syq_use_mtf.setToolTip(self.tr(
            "Stretches the image for the model and reverses the stretch afterwards, so linear "
            "data stays linear. Leave on unless the image is already stretched."))
        tip = self.tr("Background level the temporary stretch aims for (0.01 to 0.50). "
                      "Higher = brighter stretched image for the model.")
        self.lbl_mtf_median.setToolTip(tip)
        self.syq_mtf_median.setToolTip(tip)
        self.syq_make_stars.setToolTip(self.chk_show.toolTip())
        self.syq_pad.setToolTip(self.tr(
            "Adds a mirrored border before processing and crops it afterwards, so stars at the "
            "image edges are removed cleanly."))
        self.syq_pad_px.setToolTip(self.tr(
            "Width of the mirrored border added on each side, in pixels. Larger is slower."))
        self.syq_extract.setToolTip(self.tr(
            "How the stars-only image is computed. unscreen: for adding stars back with a Screen "
            "blend; cleaner around bright cores. subtract: original minus starless, for adding "
            "back with an Add blend."))

        form = QFormLayout(self)
        form.addRow(self.tr("Tool:"), self.cmb_tool)
        form.addRow(QLabel("— StarNet —"))
        form.addRow("", self.chk_linear)
        form.addRow(QLabel("— DarkStar —"))
        form.addRow("", self.chk_ai5)
        form.addRow(self.tr("Mode:"), self.cmb_mode)
        form.addRow(self.tr("Stride:"), self.cmb_stride)
        form.addRow("", self.chk_disable_gpu)
        form.addRow("", self.chk_show)
        form.addRow("", self.chk_galaxies)
        form.addRow(QLabel("— SyQon —"))
        form.addRow(self.tr("Engine:"), self.syq_engine)
        form.addRow(self.lbl_cli_path, self.syq_cli_row)
        form.addRow(self.tr("Model:"), self.syq_model)
        form.addRow(self.tr("Tile size:"), self.syq_tile)
        form.addRow(self.tr("Overlap:"), self.syq_overlap)
        form.addRow("", self.syq_use_mtf)
        form.addRow(self.lbl_mtf_median, self.syq_mtf_median)
        form.addRow("", self.syq_make_stars)
        form.addRow("", self.syq_pad)
        form.addRow(self.tr("Pad pixels:"), self.syq_pad_px)
        form.addRow(self.tr("Stars-only extraction:"), self.syq_extract)
        for _w in (self.cmb_tool, self.cmb_mode, self.cmb_stride, self.syq_engine, self.syq_model,
                   self.syq_tile, self.syq_overlap, self.syq_pad_px, self.syq_extract):
            _lbl = form.labelForField(_w)
            if _lbl is not None:
                _lbl.setToolTip(_w.toolTip())

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, parent=self)
        btns.accepted.connect(self.accept); btns.rejected.connect(self.reject)
        form.addRow(btns)

        def _toggle():
            idx         = self.cmb_tool.currentIndex()
            is_starnet  = (idx == 0)
            is_darkstar = (idx == 1)
            is_syqon    = (idx == 2)
            self.chk_linear.setEnabled(is_starnet)
            for w in (self.cmb_mode, self.cmb_stride, self.chk_disable_gpu, self.chk_show, self.chk_ai5,
                      self.chk_galaxies):
                w.setEnabled(is_darkstar)
            self.cmb_stride.setEnabled(is_darkstar and not self.chk_ai5.isChecked())
            for w in (self.syq_engine, self.syq_model, self.syq_tile, self.syq_overlap,
                      self.syq_use_mtf, self.syq_mtf_median, self.lbl_mtf_median,
                      self.syq_make_stars, self.syq_pad, self.syq_pad_px, self.syq_extract,
                      self.syq_cli_path, self.syq_cli_browse, self.lbl_cli_path,
                      self.syq_cli_row):
                w.setEnabled(is_syqon)
            if is_syqon:
                is_cli = (self.syq_engine.currentData() == "standalone_cli")
                # Model + MTF only apply to the integrated engine
                for w in (self.syq_model, self.syq_use_mtf,
                          self.syq_mtf_median, self.lbl_mtf_median):
                    w.setEnabled(not is_cli)
                # CLI path row only visible for standalone CLI
                for w in (self.syq_cli_row, self.lbl_cli_path):
                    w.setVisible(is_cli)
                if not is_cli:
                    self.syq_mtf_median.setEnabled(self.syq_use_mtf.isChecked())
            else:
                for w in (self.syq_cli_row, self.lbl_cli_path):
                    w.setVisible(False)

        self.cmb_tool.currentIndexChanged.connect(lambda _: _toggle())
        self.syq_engine.currentIndexChanged.connect(lambda _: _toggle())
        self.chk_ai5.toggled.connect(lambda _: _toggle())
        _toggle()

    def _browse_syqon_cli(self):
        start = self.syq_cli_path.text().strip()
        if not start:
            try:
                start = str(QSettings().value("syqon/standalone_cli_path", "", type=str))
            except Exception:
                start = ""
        filt = "Executable (*.exe)" if os.name == "nt" else "All Files (*)"
        path, _ = QFileDialog.getOpenFileName(
            self, self.tr("Select Starless Standalone Executable"), start, filt
        )
        if path:
            self.syq_cli_path.setText(path)
            try:
                QSettings().setValue("syqon/standalone_cli_path", path)
            except Exception:
                pass

    def result_dict(self) -> dict:
        idx = self.cmb_tool.currentIndex()
        if idx == 0:
            return {"tool": "starnet", "linear": bool(self.chk_linear.isChecked())}
        if idx == 1:
            out = {
                "tool":                  "darkstar",
                "disable_gpu":           bool(self.chk_disable_gpu.isChecked()),
                "mode":                  self.cmb_mode.currentText(),
                "show_extracted_stars":  bool(self.chk_show.isChecked()),
                "stride":                int(self.cmb_stride.currentData()),
                "ai5":                   bool(self.chk_ai5.isChecked()),
                "protect_galaxies":      bool(self.chk_galaxies.isChecked()),
            }
            if self._processing_path:
                out["processing_path"] = str(self._processing_path)
            return out
        # SyQon
        return {
            "tool":               "syqon",
            "engine_mode":        str(self.syq_engine.currentData() or "integrated"),
            "cli_path":           self.syq_cli_path.text().strip(),
            "model_kind":         str(self.syq_model.currentData() or "nadir"),
            "tile_size":          int(self.syq_tile.value()),
            "overlap":            int(self.syq_overlap.value()),
            "use_mtf":            bool(self.syq_use_mtf.isChecked()),
            "mtf_target_median":  float(self.syq_mtf_median.value()),
            "make_stars":         bool(self.syq_make_stars.isChecked()),
            "pad_edges":          bool(self.syq_pad.isChecked()),
            "pad_pixels":         int(self.syq_pad_px.value()),
            "stars_extract":      str(self.syq_extract.currentText()),
        }


class _SyQonEngineThread(QThread):
    progress_signal = pyqtSignal(int, int, str)
    finished_signal = pyqtSignal(object, dict, dict, str)

    def __init__(self, x_for_net_rgb01: np.ndarray, ckpt_path: str,
                 tile: int, overlap: int, model_kind: str = "nadir", parent=None):
        super().__init__(parent)
        self._x       = x_for_net_rgb01
        self._ckpt    = ckpt_path
        self._tile    = int(tile)
        self._overlap = int(overlap)
        self._kind    = (model_kind or "nadir").lower().strip()

    def run(self):
        try:
            def prog(done, total, stage):
                self.progress_signal.emit(int(done), int(total), str(stage))
            starless_s, stars_s, info = nafnet_starless_rgb01(
                self._x,
                ckpt_path=self._ckpt,
                tile=self._tile,
                overlap=self._overlap,
                use_gpu=True,
                prefer_dml=True,
                model_kind=self._kind,
                residual_mode=True,   # auto-resolved inside engine
                progress_cb=prog,
            )
            self.finished_signal.emit(starless_s, info, {"stars_s": stars_s}, "")
        except Exception as e:
            self.finished_signal.emit(None, None, {}, str(e))


def _run_syqon_headless(main, doc, p):
    engine_mode = str(p.get("engine_mode", "integrated")).strip().lower()
    if engine_mode in ("standalone_cli", "cli", "standalone"):
        _run_syqon_standalone_cli_headless(main, doc, p)
        return

    from .remove_stars import _syqon_norm_kind, _syqon_data_dir, _syqon_model_path
    model_kind = _syqon_norm_kind(str(p.get("model_kind", "nadir")))

    # ---- resolve ckpt path ----
    ckpt_path = ""
    try:
        s = getattr(main, "settings", None)
        if s:
            ckpt_path = str(s.value(f"syqon/model_installed_path/{model_kind}", "", type=str)).strip()
    except Exception:
        pass
    if not ckpt_path:
        try:
            ckpt_path = str(_syqon_model_path(_syqon_data_dir(), model_kind))
        except Exception:
            ckpt_path = str(p.get("model_path", "")).strip()
    if not ckpt_path or not os.path.exists(ckpt_path):
        QMessageBox.warning(
            main, "SyQon",
            _tr("The SyQon model '{0}' is not installed. Open Remove Stars, choose SyQon Starless, "
            "select that model variant and click Install Downloaded Model… to install it.").format(model_kind)
        )
        return

    # ---- params ----
    tile              = int(p.get("tile_size", 512))
    overlap           = int(p.get("overlap", 64))
    shadow_clip       = float(p.get("shadow_clip", 2.8))
    make_stars        = bool(p.get("make_stars", True))
    pad_edges         = bool(p.get("pad_edges", True))
    pad_pixels        = int(p.get("pad_pixels", 128))
    stars_extract     = str(p.get("stars_extract", "subtract")).lower()
    do_mtf            = bool(p.get("use_mtf", True))
    mtf_target_median = float(p.get("mtf_target_median", 0.25))

    # ---- prep image ----
    src = np.asarray(doc.image)
    orig_was_mono = (src.ndim == 2) or (src.ndim == 3 and src.shape[2] == 1)

    x = np.nan_to_num(src.astype(np.float32, copy=False), nan=0.0, posinf=0.0, neginf=0.0)
    scale_factor = float(np.max(x)) if x.size else 1.0
    x01 = (x / scale_factor) if scale_factor > 1.01 else x
    x01 = np.clip(x01, 0.0, 1.0).astype(np.float32, copy=False)

    if x01.ndim == 2:
        xrgb = np.stack([x01] * 3, axis=-1)
    elif x01.ndim == 3 and x01.shape[2] == 1:
        xrgb = np.repeat(x01, 3, axis=2)
    else:
        xrgb = x01[..., :3]

    H0, W0 = xrgb.shape[:2]
    if pad_edges and pad_pixels > 0:
        xrgb = _pad_reflect(xrgb, pad_pixels)

    # ---- optional temp stretch ----
    if do_mtf:
        mtf_params = _mtf_params_unlinked(xrgb, shadows_clipping=-2.8, targetbg=mtf_target_median)
        x_for_net  = _apply_mtf_unlinked_rgb(xrgb, mtf_params)
    else:
        mtf_params = None
        x_for_net  = xrgb

    # ---- UI progress dialog + thread ----
    dlg = _ProcDialog(main, title=_tr("SyQon Progress"))
    dlg.append_text("Starting SyQon…\n")

    thr = _SyQonEngineThread(
        x_for_net, ckpt_path=ckpt_path, tile=tile, overlap=overlap,
        model_kind=model_kind, parent=None   # owned by start_owned_thread, not the dialog
    )

    def _on_prog(done, total, stage):
        dlg.set_progress(done, total, stage)

    def _on_done(starless_s, info, aux, err):
        if err or starless_s is None:
            QMessageBox.critical(main, "SyQon", _tr("SyQon failed:\n{0}").format(err or _tr("Unknown error")))
            dlg.close(); return

        starless_s = np.asarray(starless_s, dtype=np.float32)
        if starless_s.ndim == 2:
            starless_s = np.stack([starless_s] * 3, axis=-1)

        # invert stretch if we applied it
        if do_mtf and mtf_params is not None:
            starless_lin = _invert_mtf_unlinked_rgb(starless_s, mtf_params)
        else:
            starless_lin = starless_s

        if scale_factor > 1.01:
            starless_lin = np.clip(starless_lin * scale_factor, 0.0, 1.0).astype(np.float32, copy=False)

        if pad_edges and pad_pixels > 0:
            starless_lin = _crop_unpad(starless_lin, pad_pixels, H0, W0)

        orig = np.asarray(doc.image, dtype=np.float32)
        if orig.ndim == 2: original_rgb = np.stack([orig] * 3, axis=-1)
        elif orig.ndim == 3 and orig.shape[2] == 1: original_rgb = np.repeat(orig, 3, axis=2)
        else: original_rgb = orig[..., :3]

        starless_rgb = starless_lin.astype(np.float32, copy=False)

        final_starless = _mask_blend_with_doc_mask(doc, starless_rgb, original_rgb)
        final_to_apply = final_starless.mean(axis=2).astype(np.float32, copy=False) if orig_was_mono else final_starless
        final_to_apply = np.clip(final_to_apply, 0.0, 1.0).astype(np.float32, copy=False)

        meta = {
            "step_name": "Stars Removed (SyQon)",
            "bit_depth": "32-bit floating point",
            "is_mono":   bool(orig_was_mono),
            "replay_last": {
                "op": "remove_stars",
                "params": {
                    "tool":              "syqon",
                    "tile_size":         tile,
                    "overlap":           overlap,
                    "shadow_clip":       shadow_clip,
                    "make_stars":        make_stars,
                    "pad_edges":         pad_edges,
                    "pad_pixels":        pad_pixels,
                    "stars_extract":     stars_extract,
                    "model_path":        ckpt_path,
                    "model_kind":        model_kind,
                    "use_mtf":           do_mtf,
                    "mtf_target_median": mtf_target_median,
                }
            }
        }
        meta["command_id"] = "remove_stars"
        meta["preset"] = dict(meta["replay_last"]["params"])

        try:
            doc.apply_edit(final_to_apply, metadata=meta, step_name="Stars Removed (SyQon)")
            if hasattr(main, "_log"):
                main._log("Stars Removed (SyQon, headless)")
        except Exception as e:
            QMessageBox.critical(main, "SyQon", _tr("Failed to apply result:\n{0}").format(e))

        # Push after the apply so the new doc's copied history includes the removal step.
        if make_stars:
            stars_only = _extract_stars_only(original_rgb, starless_rgb, mode=stars_extract)
            m3 = _active_mask3_from_doc(doc, stars_only.shape[1], stars_only.shape[0])
            if m3 is not None: stars_only *= m3
            stars_to_push = stars_only.mean(axis=2).astype(np.float32, copy=False) if orig_was_mono else stars_only
            _push_as_new_doc(main, doc, stars_to_push, title_suffix="_stars", source="Stars-Only (SyQon)")

        dlg.close()

    thr.progress_signal.connect(_on_prog)
    thr.finished_signal.connect(_on_done)
    dlg.cancel_button.clicked.connect(lambda: dlg.append_text("Cancel not supported for SyQon thread yet.\n"))
    dlg.show(); start_owned_thread(thr); dlg.exec()


# ---------- SyQon Standalone CLI headless ----------
def _run_syqon_standalone_cli_headless(main, doc, p):
    from .remove_stars import _SyQonStandaloneCLIThread

    # Resolve exe path — preset first, then QSettings
    exe_path = str(p.get("cli_path") or p.get("exe_path") or "").strip()
    if not exe_path:
        try:
            s = getattr(main, "settings", None) or QSettings()
            exe_path = str(s.value("syqon/standalone_cli_path", "", type=str)).strip()
        except Exception:
            pass

    # Resolve macOS .app bundles to the actual binary inside
    if exe_path.endswith(".app") and os.path.isdir(exe_path):
        app_name = os.path.splitext(os.path.basename(exe_path))[0]
        exe_path = os.path.join(exe_path, "Contents", "MacOS", app_name)

    if not exe_path or not (os.path.isfile(exe_path) or os.path.isdir(exe_path)):
        QMessageBox.warning(
            main, "SyQon",
            _tr("SyQon's standalone Starless program is not set up. Open Remove Stars, choose "
            "SyQon Starless, set Processing engine to Starless Standalone CLI and click Browse… "
            "to pick the program.")
        )
        return

    tile          = int(p.get("tile_size", 512))
    overlap       = int(p.get("overlap", 64))
    make_stars    = bool(p.get("make_stars", True))
    pad_edges     = bool(p.get("pad_edges", True))
    pad_pixels    = int(p.get("pad_pixels", 128))
    stars_extract = str(p.get("stars_extract", "subtract")).lower()
    device        = str(p.get("device", "Auto"))

    # ---- prep image ----
    src = np.asarray(doc.image)
    orig_was_mono = (src.ndim == 2) or (src.ndim == 3 and src.shape[2] == 1)

    x = np.nan_to_num(src.astype(np.float32, copy=False),
                      nan=0.0, posinf=0.0, neginf=0.0)
    scale_factor = float(np.max(x)) if x.size else 1.0
    x01 = (x / scale_factor) if scale_factor > 1.01 else x
    x01 = np.clip(x01, 0.0, 1.0).astype(np.float32, copy=False)

    if x01.ndim == 2:
        xrgb = np.stack([x01] * 3, axis=-1)
    elif x01.ndim == 3 and x01.shape[2] == 1:
        xrgb = np.repeat(x01, 3, axis=2)
    else:
        xrgb = x01[..., :3]

    H0, W0 = xrgb.shape[:2]
    if pad_edges and pad_pixels > 0:
        xrgb = _pad_reflect(xrgb, pad_pixels)

    # ---- progress dialog + thread ----
    dlg = _ProcDialog(main, title=_tr("SyQon Starless CLI Progress"))
    dlg.append_text("Starting SyQon Starless (standalone CLI)…\n")

    thr = _SyQonStandaloneCLIThread(
        input_rgb01=xrgb, exe_path=exe_path,
        tile=tile, overlap=overlap, device=device,
        parent=None,   # owned by start_owned_thread, not the dialog
    )

    def _on_prog(pct, stage):
        dlg.set_progress(int(pct), 100, str(stage or ""))

    def _on_done(starless_rgb, stars_rgb, info, err):
        if err or starless_rgb is None:
            QMessageBox.critical(main, "SyQon",
                                 _tr("SyQon Starless failed:\n{0}").format(err or _tr("Unknown error")))
            dlg.close(); return

        starless_lin = np.asarray(starless_rgb, dtype=np.float32)
        if starless_lin.ndim == 2:
            starless_lin = np.stack([starless_lin] * 3, axis=-1)

        if scale_factor > 1.01:
            starless_lin = np.clip(starless_lin * scale_factor,
                                   0.0, 1.0).astype(np.float32, copy=False)

        if pad_edges and pad_pixels > 0:
            starless_lin = _crop_unpad(starless_lin, pad_pixels, H0, W0)

        orig = np.asarray(doc.image, dtype=np.float32)
        if orig.ndim == 2:
            original_rgb = np.stack([orig] * 3, axis=-1)
        elif orig.ndim == 3 and orig.shape[2] == 1:
            original_rgb = np.repeat(orig, 3, axis=2)
        else:
            original_rgb = orig[..., :3]

        starless_rgb_out = starless_lin.astype(np.float32, copy=False)

        final_starless = _mask_blend_with_doc_mask(doc, starless_rgb_out, original_rgb)
        final_to_apply = (final_starless.mean(axis=2).astype(np.float32, copy=False)
                          if orig_was_mono else final_starless)
        final_to_apply = np.clip(final_to_apply, 0.0, 1.0).astype(np.float32, copy=False)

        meta = {
            "step_name": "Stars Removed (SyQon)",
            "bit_depth": "32-bit floating point",
            "is_mono":   bool(orig_was_mono),
            "replay_last": {
                "op": "remove_stars",
                "params": {
                    "tool":          "syqon",
                    "engine_mode":   "standalone_cli",
                    "cli_path":      exe_path,
                    "tile_size":     tile,
                    "overlap":       overlap,
                    "make_stars":    make_stars,
                    "pad_edges":     pad_edges,
                    "pad_pixels":    pad_pixels,
                    "stars_extract": stars_extract,
                    "device":        device,
                    "label":         "Remove Stars (SyQon CLI)",
                }
            }
        }
        meta["command_id"] = "remove_stars"
        meta["preset"] = dict(meta["replay_last"]["params"])

        try:
            doc.apply_edit(final_to_apply, metadata=meta, step_name="Stars Removed (SyQon)")
            if hasattr(main, "_log"):
                main._log("Stars Removed (SyQon Standalone CLI, headless)")
        except Exception as e:
            QMessageBox.critical(main, "SyQon",
                                 _tr("Failed to apply starless result:\n{0}").format(e))

        # Push after the apply so the new doc's copied history includes the removal step.
        if make_stars:
            stars_only = _extract_stars_only(original_rgb, starless_rgb_out,
                                             mode=stars_extract)
            m3 = _active_mask3_from_doc(doc, stars_only.shape[1], stars_only.shape[0])
            if m3 is not None:
                stars_only *= m3
            stars_to_push = (stars_only.mean(axis=2).astype(np.float32, copy=False)
                             if orig_was_mono else stars_only)
            _push_as_new_doc(main, doc, stars_to_push,
                             title_suffix="_stars",
                             source="Stars-Only (SyQon CLI)")

        dlg.close()

    thr.progress.connect(_on_prog)
    # `result` (4 args), not QThread.finished (no args): the thread's own signal
    # was renamed to stop it shadowing QThread.finished, and this connect was
    # left pointing at the no-arg Qt signal, so the result was never applied.
    thr.result.connect(_on_done)
    dlg.cancel_button.clicked.connect(thr.cancel)
    dlg.show(); start_owned_thread(thr); dlg.exec()


# ---------- local util ----------
def _safe_rm(p):
    try:
        if p and os.path.exists(p): os.remove(p)
    except Exception as e:
        import logging
        logging.debug(f"Exception suppressed: {type(e).__name__}: {e}")

# ---------- Double-click open (seed live dialog) ----------
def open_remove_stars_with_preset(main_window, preset: dict | None = None):
    """
    Double-click a Remove Stars shortcut -> open the matching tool dialog seeded.
      tool=syqon    -> SyQon Starless dialog (non-modal), seeded
      tool=darkstar -> DarkStar config dialog (non-modal), seeded
      tool=starnet  -> no settings dialog; run headless with the seeded preset
    Drop-on-image still routes through run_remove_stars_via_preset().
    """
    p = dict(preset or {})
    tool = str(p.get("tool", "starnet")).strip().lower()

    # Resolve doc: active MDI subwindow first, then docman fallback.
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
            doc = (dm.get_active_document() if hasattr(dm, "get_active_document")
                   else getattr(dm, "active_document", None))
    if doc is None or getattr(doc, "image", None) is None:
        return None

    if tool in ("syqon", "syqon_starless", "nafnet"):
        from .remove_stars import open_syqon_starless_with_preset
        return open_syqon_starless_with_preset(main_window, doc, p)

    if tool in ("darkstar", "cosmicclarity", "cosmic_clarity"):
        from .remove_stars import open_darkstar_with_preset
        return open_darkstar_with_preset(main_window, doc, p)

    # StarNet (or unknown): no settings surface -> run headless with the seeded preset.
    run_remove_stars_via_preset(main_window, p, target_doc=doc)
    return None