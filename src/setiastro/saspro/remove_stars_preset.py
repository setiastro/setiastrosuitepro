#saspro/remove_stars_preset.py
from __future__ import annotations
import os
import platform
import shutil
import tempfile
import numpy as np

from PyQt6.QtWidgets import (
    QMessageBox, QDialog, QFormLayout, QDialogButtonBox, QComboBox,
    QCheckBox, QLabel,
)
from PyQt6.QtCore import QCoreApplication
from setiastro.saspro.legacy.image_manager import save_image, load_image
from setiastro.saspro.cosmicclarity_engines.darkstar_engine import (
    DarkStarParams,
)
# Reuse helpers & plumbing from the interactive module
from .remove_stars import (
    _ProcThread, _ProcDialog,
    _mtf_params_unlinked, _apply_mtf_unlinked_rgb, _invert_mtf_unlinked_rgb,
    _active_mask3_from_doc, _mask_blend_with_doc_mask, _push_as_new_doc,
    _ensure_exec_bit,
    _detect_starnet_version, _safe_rmdir, _DarkStarAI5Thread, _DarkStarThread,
    _darkstar_saved_values, protect_galaxies_tip,
)
from setiastro.saspro.syqon_presets import studio_preset
# Worker QThreads have no Qt parent (CLAUDE.md); this holds them until they finish.
from setiastro.saspro.thread_keeper import start_owned_thread


def _tr(text: str) -> str:
    return QCoreApplication.translate("RemoveStarsPreset", text)


_SYQON_TOOLS = ("syqon", "syqon_starless", "nafnet")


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
        elif tool in _SYQON_TOOLS:
            # Axiom in SyQon Studio; presets for the discontinued standalone
            # models run the matching Studio model.
            from setiastro.saspro.syqon_tools import run_syqon_tools_via_preset
            run_syqon_tools_via_preset(main, doc, studio_preset(p, family="starless"))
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
        elif tool in _SYQON_TOOLS:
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

        # SyQon options: Axiom in SyQon Studio. A preset saved for a discontinued
        # standalone model shows the Studio settings it now runs with.
        from .syqon_studio import STUDIO_MODELS, studio_axiom_model
        self._syq = (studio_preset(p, family="starless") if idx == 2
                     else {"studio_model": studio_axiom_model()})
        self.syq_model = QComboBox()
        for m in STUDIO_MODELS:
            if m[3] == "axiom":
                self.syq_model.addItem(QCoreApplication.translate("SyQonStudio", m[1]), m[0])
        self.syq_model.setCurrentIndex(max(0, self.syq_model.findData(self._syq.get("studio_model"))))
        stretch = str(self._syq.get("studio_ax_stretch", "auto"))
        self.syq_stretch = QComboBox()
        self.syq_stretch.addItem(self.tr("Auto"), "auto")
        self.syq_stretch.addItem(self.tr("Identity (already stretched)"), "identity")
        if stretch == "custom":         # made in SyQon Tools; its points are kept
            self.syq_stretch.addItem(self.tr("Custom"), "custom")
        self.syq_stretch.setCurrentIndex(max(0, self.syq_stretch.findData(stretch)))
        self.syq_make_stars = QCheckBox(self.tr("Also create stars-only document (_stars)"))
        self.syq_make_stars.setChecked(bool(self._syq.get("studio_ax_make_stars", True)))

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
        self.syq_model.setToolTip(self.tr(
            "Which Axiom model SyQon Studio runs. Axiom Mini is free with a signed-in Studio "
            "account; Axiom V4 must be part of your SyQon license."))
        self.syq_stretch.setToolTip(self.tr(
            "How Axiom stretches the image for star removal. Auto: Axiom picks a stretch (for "
            "linear images). Identity: the image is already stretched."))
        self.syq_make_stars.setToolTip(self.chk_show.toolTip())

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
        form.addRow(QLabel("— SyQon Studio —"))
        form.addRow(self.tr("Model:"), self.syq_model)
        form.addRow(self.tr("Axiom stretch:"), self.syq_stretch)
        form.addRow("", self.syq_make_stars)
        for _w in (self.cmb_tool, self.cmb_mode, self.cmb_stride, self.syq_model, self.syq_stretch):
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
            for w in (self.syq_model, self.syq_stretch, self.syq_make_stars):
                w.setEnabled(is_syqon)

        self.cmb_tool.currentIndexChanged.connect(lambda _: _toggle())
        self.chk_ai5.toggled.connect(lambda _: _toggle())
        _toggle()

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
            **self._syq,
            "tool":                 "syqon",
            "studio_model":         str(self.syq_model.currentData()),
            "studio_ax_stretch":    str(self.syq_stretch.currentData() or "auto"),
            "studio_ax_make_stars": bool(self.syq_make_stars.isChecked()),
        }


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
      tool=syqon    -> SyQon Tools on its Axiom model (non-modal), seeded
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

    if tool in _SYQON_TOOLS:
        from .syqon_tools import open_syqontools_with_preset
        return open_syqontools_with_preset(main_window, studio_preset(p, family="starless"))

    if tool in ("darkstar", "cosmicclarity", "cosmic_clarity"):
        from .remove_stars import open_darkstar_with_preset
        return open_darkstar_with_preset(main_window, doc, p)

    # StarNet (or unknown): no settings surface -> run headless with the seeded preset.
    run_remove_stars_via_preset(main_window, p, target_doc=doc)
    return None