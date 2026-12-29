#saspro/cosmicclarity_preset.py
from __future__ import annotations
from setiastro.saspro.main_helpers import non_blocking_sleep
import os
import sys
import time
import glob
import shutil
import subprocess
import numpy as np

from PyQt6.QtCore import QThread, pyqtSignal, Qt, QTimer, QSettings, QLockFile
from PyQt6.QtWidgets import QDialog, QFormLayout, QDialogButtonBox, QDoubleSpinBox, QComboBox, QCheckBox, QMessageBox, QApplication, QHBoxLayout, QVBoxLayout, QLabel, QPushButton, QWidget
from PyQt6.QtCore import QThread, pyqtSignal, Qt, QTimer, QSettings, QLockFile, QEventLoop, QCoreApplication


# reuse your legacy IO + helpers
from setiastro.saspro.legacy.image_manager import load_image, save_image

from .remove_stars import _ProcThread, _ProcDialog
from .cosmicclarity import CosmicClarityDialogPro
from .cosmicclarity_headless import (
    parse_overlap_pct,
    nearest_overlap_pct,
    OVERLAP_PCT_CHOICES,
    DEFAULT_OVERLAP_PCT,
)


def _tr(text: str) -> str:
    return QCoreApplication.translate("CosmicClarityPreset", text)


# pull tiny helpers from the main CC module (or re-declare)
def _platform_exe_names(mode: str) -> str:
    is_win = os.name == "nt"
    is_mac = sys.platform == "darwin"
    if mode == "sharpen":
        return "SetiAstroCosmicClarity.exe" if is_win else ("SetiAstroCosmicClaritymac" if is_mac else "SetiAstroCosmicClarity")
    elif mode == "denoise":
        return "SetiAstroCosmicClarity_denoise.exe" if is_win else ("SetiAstroCosmicClarity_denoisemac" if is_mac else "SetiAstroCosmicClarity_denoise")
    elif mode == "superres":
        return "setiastrocosmicclarity_superres.exe" if is_win else "setiastrocosmicclarity_superres"
    return ""

def _cosmic_root(main) -> str:
    s = getattr(main, "settings", None)
    if not s:
        return ""
    try:
        return s.value("paths/cosmic_clarity", "", type=str) or ""
    except Exception:
        return s.value("paths/cosmic_clarity", "") or ""

def _base_from_doc(doc) -> str:
    fp = getattr(doc, "file_path", None)
    if isinstance(fp, str) and fp:
        return os.path.splitext(os.path.basename(fp))[0]
    name = getattr(doc, "display_name", None)
    if callable(name):
        try:
            n = name() or ""
            if n:
                return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in n).strip("_") or "image"
        except Exception:
            pass
    return "image"


# ---------------- Worker (no UI) ----------------
class _CCHeadlessWorker(QThread):
    finished_ok = pyqtSignal(np.ndarray)
    failed      = pyqtSignal(str)
    log         = pyqtSignal(str)
    progress    = pyqtSignal(int)   # 0..100
    step_changed= pyqtSignal(str)   # "sharpen" | "denoise" | "superres"

    def __init__(self, cosmic_root: str, doc, ops: list[tuple[str, str]], params: dict, create_new: bool):
        super().__init__()
        self.root = cosmic_root
        self.doc = doc
        self.ops = ops
        self.p   = params
        self.create_new = create_new
        self._stop  = False
        self._proc  = None

    def cancel(self):
        self._stop = True
        try:
            if self._proc and self._proc.poll() is None:
                self._proc.terminate()
                try: self._proc.wait(timeout=5)
                except Exception: self._proc.kill()
        except Exception:
            pass

    def _emit_progress_line(self, line: str):
        s = line.strip()
        if not s:
            return
        self.log.emit(s)
        # Parse both formats used by your tools
        if s.startswith("Progress:"):
            try: self.progress.emit(int(float(s.split()[1].replace("%",""))))
            except Exception as e:
                import logging
                logging.debug(f"Exception suppressed: {type(e).__name__}: {e}")
        elif s.startswith("PROGRESS:"):
            try: self.progress.emit(int(s.split(":",1)[1].strip().replace("%","")))
            except Exception as e:
                import logging
                logging.debug(f"Exception suppressed: {type(e).__name__}: {e}")

    def run(self):
        try:
            print("starting cc headless worker")
            in_dir  = os.path.join(self.root, "input")
            out_dir = os.path.join(self.root, "output")
            os.makedirs(in_dir, exist_ok=True)
            os.makedirs(out_dir, exist_ok=True)

            base    = _base_from_doc(self.doc)
            in_path = os.path.join(in_dir, f"{base}.tif")

            # Stage current image
            img = np.clip(np.asarray(self.doc.image), 0.0, 1.0).astype(np.float32, copy=False)
            save_image(img, in_path, "tiff", "32-bit floating point",
                       getattr(self.doc, "original_header", None),
                       getattr(self.doc, "is_mono", False))

            staged_input = in_path
            result = None
            print("entering cc headless run")
            for (mode, suffix) in self.ops:
                if self._stop: raise RuntimeError("Cancelled")
                self.step_changed.emit(mode)

                exe = os.path.join(self.root, _platform_exe_names(mode))
                if not os.path.exists(exe):
                    raise RuntimeError(f"Cosmic Clarity executable not found:\n{exe}")

                # Build args
                args = []
                if mode == "sharpen":
                    if not self.p.get("gpu", True):
                        args.append("--disable_gpu")
                    if self.p.get("auto_psf", True):
                        args.append("--auto_detect_psf")
                    args += [
                        "--sharpening_mode", self.p.get("sharpening_mode", "Both"),
                        "--stellar_amount", f"{float(self.p.get('stellar_amount', 0.50)):.2f}",
                        "--nonstellar_strength", f"{float(self.p.get('nonstellar_psf', 3.0)):.1f}",
                        "--nonstellar_amount", f"{float(self.p.get('nonstellar_amount', 0.50)):.2f}",
                    ]
                    # NEW: per-channel sharpen flag from preset
                    if self.p.get("sharpen_channels_separately", False):
                        args.append("--sharpen_channels_separately")
                elif mode == "denoise":
                    if not self.p.get("gpu", True): args.append("--disable_gpu")
                    if self.p.get("separate_channels", False): args.append("--separate_channels")
                    args += [
                        "--denoise_strength", f"{float(self.p.get('denoise_luma', 0.50)):.2f}",
                        "--color_denoise_strength", f"{float(self.p.get('denoise_color', 0.50)):.2f}",
                        "--denoise_mode", self.p.get("denoise_mode", "full"),
                    ]
                elif mode == "superres":
                    scale = int(self.p.get("scale", 2))
                    args = ["--input", staged_input, "--output_dir", out_dir,
                            "--scale", str(scale), "--model_dir", self.root]
                else:
                    raise RuntimeError(f"Unknown mode: {mode}")

                self.log.emit(f"Launching: {os.path.basename(exe)} {' '.join(args)}")
                self.progress.emit(0)

                # Run process and stream stdout
                self._proc = subprocess.Popen([exe] + args, cwd=self.root,
                                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                              text=True, universal_newlines=True)
                try:
                    for line in self._proc.stdout:
                        if self._stop: break
                        self._emit_progress_line(line)
                except Exception:
                    pass
                rc = self._proc.wait()
                self._proc = None
                if self._stop: raise RuntimeError("Cancelled")
                if rc != 0:
                    raise RuntimeError(f"{os.path.basename(exe)} exited with code {rc}")

                # Wait for produced file
                if mode == "superres":
                    scale = int(self.p.get("scale", 2))
                    pat = os.path.join(out_dir, f"{base}_upscaled{scale}.*")
                else:
                    pat = os.path.join(out_dir, f"{base}{suffix}.*")
                self.log.emit("Waiting for output file…")
                out_path = self._wait_for_file(pat, timeout=1800)
                if not out_path:
                    raise RuntimeError("Output file not found.")

                arr, _, _, _ = load_image(out_path)
                if arr is None:
                    raise RuntimeError("Failed to load output image.")

                result = np.asarray(arr).astype(np.float32, copy=False)
                self.progress.emit(100)

                # Stage as next input if more to do
                if (mode, suffix) != self.ops[-1]:
                    save_image(result, in_path, "tiff", "32-bit floating point",
                               getattr(self.doc, "original_header", None),
                               getattr(self.doc, "is_mono", False))
                    staged_input = in_path

                # Cleanup produced out file
                try:
                    if os.path.exists(out_path): os.remove(out_path)
                except Exception:
                    pass

            # Cleanup input
            try:
                if os.path.exists(in_path): os.remove(in_path)
            except Exception:
                pass

            if result is None:
                raise RuntimeError("No result produced.")
            self.finished_ok.emit(result)

        except Exception as e:
            self.failed.emit(str(e))

    def _wait_for_file(self, pattern: str, timeout: float = 1800.0, poll: float = 0.25):
        """
        Wait for a file matching glob `pattern`. Returns most recent match or "".
        """
        t0 = time.time()
        last = ""
        while time.time() - t0 < timeout:
            matches = glob.glob(pattern)
            if matches:
                try:
                    # pick newest file (mtime)
                    matches.sort(key=lambda p: os.path.getmtime(p), reverse=True)
                except Exception:
                    matches.sort()
                last = matches[0]
                # make sure it’s non-zero and stable-ish
                try:
                    if os.path.getsize(last) > 0:
                        return last
                except Exception:
                    return last
            non_blocking_sleep(poll)
        return ""


# ---------------- Public entry ----------------
def run_cosmicclarity_via_preset(main, preset: dict | None = None, *, doc=None, ctx=None):
    """Run CC headlessly by driving the same pipeline as the Execute button.

    Returns True when the result was applied, False otherwise (the reason has
    already been shown to the user). When called from a script (`ctx` given,
    which ctx.run_command does), a failure raises RuntimeError instead so the
    script can catch it.
    """
    p = dict(preset or {})
    failure = None

    # ---- Record for Replay Last Action ----
    try:
        remember = getattr(main, "remember_last_headless_command", None)
        if remember is None:
            remember = getattr(main, "_remember_last_headless_command", None)
        if callable(remember):
            remember("cosmic_clarity", p, description="Cosmic Clarity")
        else:
            setattr(main, "_last_headless_command", {
                "command_id": "cosmic_clarity",
                "preset": dict(p),
            })
    except Exception:
        pass
    # --------------------------------------

    # Guard so users can’t open another CC panel while this runs
    setattr(main, "_cosmicclarity_headless_running", True)
    setattr(main, "_cosmicclarity_guard", True)
    s = QSettings()
    try:
        s.setValue("cc/headless_in_progress", True); s.sync()
    except Exception:
        pass

    try:
        # Prefer the explicit doc (from target_sw); otherwise fall back to active
        if doc is None:
            doc = getattr(main, "_active_doc", None)
            if callable(doc):
                doc = doc()

        if doc is None or getattr(doc, "image", None) is None:
            if ctx is not None:
                failure = "Cosmic Clarity: no image to process."
                return False
            from setiastro.saspro.widgets.action_prompt import offer_open_image
            offer_open_image(main, "Cosmic Clarity")
            return False

        dlg = CosmicClarityDialogPro(main, doc, headless=True, bypass_guard=True)
        if getattr(dlg, "_headless", False) is not True:
            # The dialog stopped in __init__; with bypass_guard that means the
            # models are missing, and it says so in _headless_error.
            failure = (getattr(dlg, "_headless_error", None)
                       or "Cosmic Clarity: another Cosmic Clarity run is in progress.")
            return False

        try:
            dlg.apply_preset(p)
        except Exception:
            mode = str(p.get("mode","sharpen")).lower()
            dlg.cmb_mode.setCurrentIndex({"sharpen": 0, "denoise": 1, "both": 2, "superres": 3, "dust": 5,
                                          "planetary": 6}.get(mode, 0))
            dlg.cmb_gpu.setCurrentIndex(0 if p.get("gpu", True) else 1)
            dlg.cmb_target.setCurrentIndex(1 if p.get("create_new_view", False) else 0)

        dlg._run_main()
        if getattr(dlg, "_engine_thread", None) is None:
            # _run_main returned before starting the worker (no image, a
            # missing model, ...) and has already said why. Waiting for
            # finished() here would block forever.
            failure = (getattr(dlg, "_headless_error", None)
                       or "Cosmic Clarity did not start (see the message shown).")
            try:
                dlg.close()
                dlg.deleteLater()
            except Exception:
                pass
            return False

        loop = QEventLoop()
        dlg.finished.connect(loop.quit)
        loop.exec_() if hasattr(loop, "exec_") else loop.exec()

        ok = dlg.result() == QDialog.DialogCode.Accepted
        if not ok:
            failure = getattr(dlg, "_headless_error", None) or "Cosmic Clarity did not complete."
        try:
            dlg.close()          # releases the full-size buffer it holds
            dlg.deleteLater()
        except Exception:
            pass
        return ok

    finally:
        try:
            s.setValue("cc/headless_in_progress", False); s.sync()
        except Exception:
            pass
        for name in ("_cosmicclarity_headless_running", "_cosmicclarity_guard"):
            try:
                delattr(main, name)
            except Exception:
                setattr(main, name, False)
        if failure and ctx is not None:
            raise RuntimeError(failure)
        if failure:
            # Shortcut drops and bundles get no prompt from a headless run, so
            # say in the log why nothing was applied.
            try:
                log = getattr(main, "_log", None)
                if callable(log):
                    log(failure)
                else:
                    print(failure)
            except Exception:
                pass



# ---------------- Optional: tiny preset editor for the shortcut button ----------------
class _CosmicClarityPresetDialog(QDialog):
    def __init__(self, parent=None, initial: dict | None = None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Cosmic Clarity — Preset"))
        p = dict(initial or {})

        # Check if correction model is available
        try:
            from setiastro.saspro.resources import get_resources
            _r = get_resources()
            _cp = getattr(_r, "CC_C_PTH", None)
            self._correct_available = bool(_cp and os.path.exists(_cp))
        except Exception:
            self._correct_available = False

        f = QFormLayout(self)

        self.mode = QComboBox()
        self.mode.addItems(["sharpen", "denoise", "both", "superres", "dust", "planetary"])
        self.mode.setCurrentText(str(p.get("mode", "sharpen")))
        self.mode.currentTextChanged.connect(self._mode_changed)
        f.addRow(self.tr("Mode:"), self.mode)
        tip = self.tr("sharpen, denoise, both (sharpen, then denoise), superres (Super Resolution: "
                      "upscale 2x to 4x), dust (the Dust and Donut Remover) or planetary (Planetary "
                      "Sharpening; both Cosmic Clarity 5 only). "
                      "Only the settings for the chosen mode are shown.")
        self.mode.setToolTip(tip)
        f.labelForField(self.mode).setToolTip(tip)

        # Cosmic Clarity generation (sharpen / denoise / both / superres). A preset without it is AI4.
        self.ai = QComboBox()
        self.ai.addItem("AI4", "AI4")
        self.ai.addItem(self.tr("AI5 (Cosmic Clarity 5)"), "AI5")
        self.ai.setCurrentIndex(1 if str(p.get("ai_version") or "AI4").strip().upper() == "AI5" else 0)
        self._ai_label = QLabel(self.tr("AI Model:"))
        tip = self.tr("AI4 is the free Cosmic Clarity. AI5 is Cosmic Clarity 5; it needs its licence and "
                      "models on the computer the shortcut runs on.")
        self._ai_label.setToolTip(tip)
        self.ai.setToolTip(tip)
        f.addRow(self._ai_label, self.ai)
        self.ai.currentIndexChanged.connect(self._mode_changed)
        self.ai.activated.connect(self._ai_picked)
        self._scm_explicit = "stellar_correct_mode" in p

        self.gpu = QCheckBox(self.tr("Use GPU"))
        self.gpu.setChecked(bool(p.get("gpu", True)))
        self.gpu.setToolTip(self.tr(
            "Uses your GPU when one is available and falls back to the CPU if the GPU fails. "
            "Off runs on the CPU only, which is slower."))
        f.addRow(self.gpu)

        self.ab_first = QCheckBox(self.tr("Run Aberration Remover first"))
        self.ab_first.setChecked(False)   # permanently disabled — superseded by native correction
        self.ab_first.setVisible(False)   # hidden
        f.addRow(self.ab_first)

        self.newview = QCheckBox(self.tr("Create new view"))
        self.newview.setChecked(bool(p.get("create_new_view", False)))
        self.newview.setToolTip(self.tr(
            "On: the result opens in a new window and the original stays as it is. "
            "Off: the result replaces the image (Undo brings it back)."))
        f.addRow(self.newview)

        # --- Global controls (apply to sharpen AND denoise) ---
        self.compat = QCheckBox(self.tr("GPU Compatibility Mode (slower, safer)"))
        self.compat.setChecked(bool(p.get("compat_mode", p.get("denoise_compat_mode", False))))
        self.compat.setToolTip(self.tr(
            "Uses safer inference settings for Cosmic Clarity processing.\n"
            "Recommended if sharpen or denoise fails, hangs, or produces GPU errors on older or fragile hardware."
        ))
        f.addRow(self.compat)

        self.temp_stretch = QCheckBox(self.tr("Temporary Stretch for AI (linear assist)"))
        self.temp_stretch.setChecked(bool(p.get("temp_stretch", False)))
        self.temp_stretch.setToolTip(self.tr(
            "Stretches the image before the AI runs and reverses the stretch afterwards, so linear "
            "data looks like what the models were trained on. When off, a stretch is still applied "
            "automatically to very dark (linear) images."
        ))
        f.addRow(self.temp_stretch)

        self.target_median = QDoubleSpinBox()
        self.target_median.setRange(0.01, 0.50)
        self.target_median.setSingleStep(0.01)
        try:
            self.target_median.setValue(max(0.01, min(0.50, float(p.get("target_median", 0.25)))))
        except Exception:
            self.target_median.setValue(0.25)
        self._target_median_label = QLabel(self.tr("Target Median (0.01–0.50):"))
        f.addRow(self._target_median_label, self.target_median)
        tip = self.tr("Background level the temporary stretch aims for. Raise it (about 0.30) for "
                      "very dim linear data; lower it (about 0.15) for data that is already bright. "
                      "0.25 suits most images.")
        self._target_median_label.setToolTip(tip)
        self.target_median.setToolTip(tip)
        self.temp_stretch.toggled.connect(
            lambda on: (self.target_median.setEnabled(on), self._target_median_label.setEnabled(on)))
        self.target_median.setEnabled(self.temp_stretch.isChecked())
        self._target_median_label.setEnabled(self.temp_stretch.isChecked())

        # --- Stellar Correction Mode (only shown if model installed) ---
        self._corr_label = QLabel(self.tr("Stellar Correction:"))
        corr_row = QWidget()
        corr_lay = QHBoxLayout(corr_row)
        corr_lay.setContentsMargins(0, 0, 0, 0)
        from PyQt6.QtWidgets import QRadioButton
        self.rb_correct_only    = QRadioButton(self.tr("Correct Only"))
        self.rb_correct_sharpen = QRadioButton(self.tr("Correct + Sharpen"))
        self.rb_sharpen_only    = QRadioButton(self.tr("Sharpen Only"))
        self.rb_sharpen_only.setChecked(True)
        self.rb_correct_only.setToolTip(self.tr(
            "Run the Aberration Correction model only.\n"
            "Fixes pinched optics, coma, spherical aberration, chromatic aberration etc.\n"
            "No sharpening is applied."
        ))
        self.rb_correct_sharpen.setToolTip(self.tr(
            "Run Aberration Correction first, then Stellar Sharpening.\n"
            "Best for images with both shape aberrations and soft stars."
        ))
        self.rb_sharpen_only.setToolTip(self.tr(
            "Standard Cosmic Clarity stellar sharpening — no correction pre-pass."
        ))
        corr_lay.addWidget(self.rb_correct_only)
        corr_lay.addWidget(self.rb_correct_sharpen)
        corr_lay.addWidget(self.rb_sharpen_only)
        corr_lay.addStretch(1)
        f.addRow(self._corr_label, corr_row)
        self._corr_row_widget = corr_row

        # Restore correction mode from preset (a Cosmic Clarity 5 preset without it means
        # Correct + Sharpen, the Cosmic Clarity dialog's default)
        scm = p.get("stellar_correct_mode", "correct_sharpen" if self.ai.currentData() == "AI5" else "sharpen_only")
        self.rb_correct_only.setChecked(scm == "correct_only")
        self.rb_correct_sharpen.setChecked(scm == "correct_sharpen")
        self.rb_sharpen_only.setChecked(scm not in ("correct_only", "correct_sharpen"))

        # Connect to update sharpen sub-control visibility
        self.rb_correct_only.toggled.connect(self._mode_changed)
        self.rb_correct_sharpen.toggled.connect(self._mode_changed)
        self.rb_sharpen_only.toggled.connect(self._mode_changed)
        for _rb in (self.rb_correct_only, self.rb_correct_sharpen, self.rb_sharpen_only):
            _rb.clicked.connect(lambda *_: setattr(self, "_scm_explicit", True))

        # --- Sharpen controls ---
        self.sh_mode = QComboBox()
        self.sh_mode.addItems(["Both", "Stellar Only", "Non-Stellar Only"])
        self.sh_mode.setCurrentText(p.get("sharpening_mode", "Both"))

        self.auto_psf = QCheckBox(self.tr("Auto PSF"))
        self.auto_psf.setChecked(bool(p.get("auto_psf", True)))

        self.psf = QDoubleSpinBox()
        self.psf.setRange(1.0, 8.0)
        self.psf.setSingleStep(0.1)
        self.psf.setValue(float(p.get("nonstellar_psf", 3.0)))

        self.st_amt = QDoubleSpinBox()
        self.st_amt.setRange(0.0, 1.0)
        self.st_amt.setSingleStep(0.05)
        self.st_amt.setValue(float(p.get("stellar_amount", 0.5)))

        self.nst_amt = QDoubleSpinBox()
        self.nst_amt.setRange(0.0, 1.0)
        self.nst_amt.setSingleStep(0.05)
        self.nst_amt.setValue(float(p.get("nonstellar_amount", 0.5)))

        self.sh_sep = QCheckBox(self.tr("Sharpen RGB channels separately"))
        self.sh_sep.setChecked(bool(p.get("sharpen_channels_separately", False)))

        self._sh_mode_label = QLabel(self.tr("Sharpening Mode:"))
        f.addRow(self._sh_mode_label, self.sh_mode)
        tip = self.tr("Both sharpens stars and extended detail (nebulae, galaxies). "
                      "Stellar Only sharpens stars and leaves the rest alone. "
                      "Non-Stellar Only sharpens extended detail and leaves stars alone.")
        self._sh_mode_label.setToolTip(tip)
        self.sh_mode.setToolTip(tip)
        self.auto_psf.setToolTip(self.tr(
            "Measures the star size in each tile and uses it for non-stellar sharpening. "
            "Turn off to set Non-stellar PSF yourself."))
        f.addRow(self.auto_psf)
        self._psf_label = QLabel(self.tr("Non-stellar PSF:"))
        f.addRow(self._psf_label, self.psf)
        tip = self.tr("Star blur radius in pixels (half the star FWHM) that non-stellar sharpening "
                      "corrects for. Higher = treats the image as blurrier. "
                      "Ignored while Auto PSF is on.")
        self._psf_label.setToolTip(tip)
        self.psf.setToolTip(tip)
        self._st_label = QLabel(self.tr("Stellar Amount (0-1):"))
        f.addRow(self._st_label, self.st_amt)
        tip = self.tr("Blend between the original (0) and the full stellar sharpening result (1). "
                      "Higher = tighter stars. 0.5 is a good start.")
        self._st_label.setToolTip(tip)
        self.st_amt.setToolTip(tip)
        self._nst_label = QLabel(self.tr("Non-stellar Amount (0-1):"))
        f.addRow(self._nst_label, self.nst_amt)
        tip = self.tr("Blend between the original (0) and the full non-stellar sharpening result (1). "
                      "Higher = more detail in nebulae and galaxies. 0.3 to 0.5 is typical.")
        self._nst_label.setToolTip(tip)
        self.nst_amt.setToolTip(tip)
        self.sh_sep.setToolTip(self.tr(
            "Run the mono sharpening model independently on R, G, and B instead of a shared color model.\n"
            "Use for difficult color data where channels need slightly different sharpening."
        ))
        f.addRow(self.sh_sep)
        self.ai5_spike = QCheckBox(self.tr("Keep the faint far ends of diffraction spikes as they are"))
        self.ai5_spike.setChecked(bool(p.get("ai5_spike_rule", True)))
        self.ai5_spike.setToolTip(self.tr(
            "Cosmic Clarity 5: where a diffraction spike is too faint to sharpen, it keeps the width "
            "it had, so long spikes stay straight out to their tips."))
        f.addRow(self.ai5_spike)
        # the Lite models: used where they are installed, else the standard models run
        self.ai5_correct_lite = QCheckBox(self.tr("Lite correct model (smaller and faster)"))
        self.ai5_correct_lite.setChecked(bool(p.get("ai5_correct_lite", False)))
        self.ai5_correct_lite.setToolTip(self.tr(
            "Cosmic Clarity 5's Lite correct model, for slower computers. It corrects less than the "
            "standard model. Where the Lite model is not installed, the standard model runs."))
        f.addRow(self.ai5_correct_lite)
        self.ai5_sharpen_lite = QCheckBox(self.tr("Lite sharpen model (smaller and faster)"))
        self.ai5_sharpen_lite.setChecked(bool(p.get("ai5_sharpen_lite", False)))
        self.ai5_sharpen_lite.setToolTip(self.tr(
            "Cosmic Clarity 5's Lite sharpen model, for slower computers. Stars as by the standard "
            "model; nebula and galaxy detail a little less. Where the Lite model is not installed, "
            "the standard model runs."))
        f.addRow(self.ai5_sharpen_lite)
        self.correct_conservative = QCheckBox(self.tr("Conservative White Compression (reduces tiling on high-contrast images)"))
        self.correct_conservative.setChecked(bool(p.get("correct_conservative", False)))
        self.correct_conservative.setToolTip(self.tr(
            "Compresses highlights more (white point 0.75 instead of 0.95) during aberration correction. "
            "Use it if correction leaves tile seams where very bright cores sit next to dark sky."
        ))
        f.addRow(self.correct_conservative)

        # Correction model version (sharpen-only; mirrors main dialog combo)
        self.correct_ver = QComboBox()
        self.correct_ver.addItems(["V2 (latest)", "V1"])
        cv = str(p.get("correct_model_version", "V2 (latest)"))
        if self.correct_ver.findText(cv) >= 0:
            self.correct_ver.setCurrentText(cv)
        self._correct_ver_label = QLabel(self.tr("Correction Model:"))
        f.addRow(self._correct_ver_label, self.correct_ver)
        tip = self.tr(
            "V2: Updated weights, improved correction quality (recommended).\n"
            "V1: Original correction model."
        )
        self._correct_ver_label.setToolTip(tip)
        self.correct_ver.setToolTip(tip)

        # Tiling (sharpen-only; mirrors main dialog chunk/overlap dropdowns)
        self.chunk = QComboBox()
        self.chunk.addItems(["128", "192", "256", "320", "384", "512", "640", "768", "1024"])
        self.chunk.setCurrentText(str(int(p.get("chunk_size", 256))))
        self._chunk_label = QLabel(self.tr("Chunk Size:"))
        f.addRow(self._chunk_label, self.chunk)
        tip = self.tr("Size in pixels of the tiles the AI processes at a time. Larger = fewer seams "
                      "but more memory; try 128 or 192 on 4 GB GPUs. 256 suits most systems.")
        self._chunk_label.setToolTip(tip)
        self.chunk.setToolTip(tip)

        self.overlap = QComboBox()
        self.overlap.addItems([f"{c}%" for c in OVERLAP_PCT_CHOICES])
        self.overlap.setToolTip(self.tr(
            "Tile overlap as a percentage of Chunk Size. Higher = fewer visible seams but slower; "
            "runtime climbs steeply, so it is capped at 50%. 25% is a good default."
        ))
        # Seed from overlap_pct if present, else migrate a legacy pixel overlap.
        if p.get("overlap_pct") is not None:
            _init_pct = p["overlap_pct"]
        elif "overlap" in p:
            try:
                _ck = int(p.get("chunk_size", 256))
                _init_pct = round(100.0 * float(p["overlap"]) / max(1, _ck))
            except Exception:
                _init_pct = DEFAULT_OVERLAP_PCT
        else:
            _init_pct = DEFAULT_OVERLAP_PCT
        self.overlap.setCurrentText(f"{nearest_overlap_pct(_init_pct)}%")
        self._overlap_label = QLabel(self.tr("Overlap (% of tile):"))
        self._overlap_label.setToolTip(self.overlap.toolTip())
        f.addRow(self._overlap_label, self.overlap)
        # Track sharpen sub-widgets for visibility toggling
        self._sharpen_sub_widgets = [
            self._sh_mode_label, self.sh_mode,
            self.auto_psf,
            self._psf_label, self.psf,
            self._st_label, self.st_amt,
            self._nst_label, self.nst_amt,
            self.sh_sep,
            self.correct_conservative,
            self._correct_ver_label, self.correct_ver,
            self._chunk_label, self.chunk,
            self._overlap_label, self.overlap,
        ]

        # --- Denoise controls ---
        self.dn_lum = QDoubleSpinBox()
        self.dn_lum.setRange(0.0, 1.0)
        self.dn_lum.setSingleStep(0.05)
        self.dn_lum.setValue(float(p.get("denoise_luma", 0.5)))

        self.dn_col = QDoubleSpinBox()
        self.dn_col.setRange(0.0, 1.0)
        self.dn_col.setSingleStep(0.05)
        self.dn_col.setValue(float(p.get("denoise_color", 0.5)))

        self.dn_mode = QComboBox()
        self.dn_mode.addItems(["full", "luminance"])
        self.dn_mode.setCurrentText(p.get("denoise_mode", "full"))

        self.dn_sep = QCheckBox(self.tr("Separate RGB channels"))
        self.dn_sep.setChecked(bool(p.get("separate_channels", False)))

        self.dn_model = QComboBox()
        self.dn_model.addItems(["Standard", "Walking Noise", "Lite (faster)"])
        if p.get("denoise_walking", False):
            self.dn_model.setCurrentText("Walking Noise")
        elif p.get("denoise_lite", False):
            self.dn_model.setCurrentText("Lite (faster)")
        else:
            self.dn_model.setCurrentText("Standard")

        self._dn_lum_label = QLabel(self.tr("Denoise Luma:"))
        self._dn_col_label = QLabel(self.tr("Denoise Color:"))
        self._dn_mode_label = QLabel(self.tr("Denoise Mode:"))
        self._dn_model_label = QLabel(self.tr("Denoise Model:"))
        tip = self.tr("Strength of brightness (luminance) noise reduction: 0 = none, 1 = the full "
                      "model result. 0.4 to 0.5 suits most images. With RGB channels denoised "
                      "separately, this sets the strength for each channel.")
        self._dn_lum_label.setToolTip(tip)
        self.dn_lum.setToolTip(tip)
        tip = self.tr("Strength of color noise (blotchy color speckle) reduction: "
                      "0 = none, 1 = the full model result. "
                      "Used only when Denoise Mode is full.")
        self._dn_col_label.setToolTip(tip)
        self.dn_col.setToolTip(tip)
        tip = self.tr("full reduces both brightness and color noise. luminance reduces "
                      "brightness noise only and leaves color as it is "
                      "(Denoise Color is not used).")
        self._dn_mode_label.setToolTip(tip)
        self.dn_mode.setToolTip(tip)
        self.dn_sep.setToolTip(self.tr(
            "Runs the mono denoise model on R, G and B one at a time, at the Denoise Luma "
            "strength. Slower; Denoise Color and Denoise Mode are not used."))
        tip = self.tr(
            "Standard: general-purpose denoise model.\n"
            "Walking Noise: for diagonal streaks left by drift between frames (polar "
            "misalignment, no guiding); also handles normal noise. Needs its own model download.\n"
            "Lite: smaller and faster, slightly less detail."
        )
        self._dn_model_label.setToolTip(tip)
        self.dn_model.setToolTip(tip)
        f.addRow(self._dn_lum_label, self.dn_lum)
        f.addRow(self._dn_col_label, self.dn_col)
        f.addRow(self._dn_mode_label, self.dn_mode)
        f.addRow(self.dn_sep)
        f.addRow(self._dn_model_label, self.dn_model)

        # --- Cosmic Clarity 5 Denoise: one option at a time ---
        self.ai5_dn = QComboBox()
        self.ai5_dn.addItems(["normal", "lumcolor", "banding", "freq", "walking"])
        _opt = str(p.get("ai5_denoise_mode", "normal"))
        try:        # saved before normal had one amount (2026-12-29): two different amounts = lumcolor, the same run
            if _opt == "normal" and abs(float(p.get("denoise_luma", 0.5)) - float(p.get("denoise_color", 0.5))) > 1e-6:
                _opt = "lumcolor"
        except Exception:
            pass
        self.ai5_dn.setCurrentText(_opt if self.ai5_dn.findText(_opt) >= 0 else "normal")
        self.ai5_dn.currentTextChanged.connect(self._mode_changed)
        self._ai5_dn_label = QLabel(self.tr("Denoise Option:"))
        tip = self.tr("normal: ordinary noise, one amount. lumcolor: the same, with separate brightness "
                      "and color amounts. banding: only banding along whole rows or columns. "
                      "freq: fine and coarse noise by separate amounts. walking: walking noise, "
                      "and ordinary noise too. One option runs at a time.")
        self._ai5_dn_label.setToolTip(tip)
        self.ai5_dn.setToolTip(tip)
        # the Lite model: the normal option only (_mode_changed holds the option at normal while it is ticked)
        self.ai5_dn_lite = QCheckBox(self.tr("Lite denoise model (smaller and faster; normal and lumcolor only)"))
        self.ai5_dn_lite.setChecked(bool(p.get("ai5_denoise_lite", False)))
        self.ai5_dn_lite.setToolTip(self.tr(
            "Cosmic Clarity 5's Lite denoise model, for slower computers. It has the normal and lumcolor "
            "options only. "
            "Where the Lite model is not installed, the standard model runs."))
        self.ai5_dn_lite.toggled.connect(self._mode_changed)
        f.addRow(self.ai5_dn_lite)
        f.addRow(self._ai5_dn_label, self.ai5_dn)
        self._ai5_freq = {}
        self._ai5_freq_widgets = []
        for _key, _text, _lo, _hi, _step, _def in (
                ("ai5_dn_fine_luma", self.tr("Fine Luminance (0-1):"), 0.0, 1.0, 0.05, 1.0),
                ("ai5_dn_coarse_luma", self.tr("Coarse Luminance (0-1):"), 0.0, 1.0, 0.05, 1.0),
                ("ai5_dn_fine_color", self.tr("Fine Color (0-1):"), 0.0, 1.0, 0.05, 1.0),
                ("ai5_dn_coarse_color", self.tr("Coarse Color (0-1):"), 0.0, 1.0, 0.05, 1.0),
                ("ai5_dn_scale", self.tr("Fine / Coarse Split (px):"), 1.5, 32.0, 0.5, 6.0),
                ("ai5_dn_snr", self.tr("Coarse Only Below SNR (0 = everywhere):"), 0.0, 50.0, 0.5, 3.0)):
            _sp = QDoubleSpinBox()
            _sp.setRange(_lo, _hi)
            _sp.setSingleStep(_step)
            _sp.setDecimals(2 if _hi <= 1.0 else 1)
            try:
                _sp.setValue(float(p.get(_key, _def)))
            except Exception:
                _sp.setValue(_def)
            _lab = QLabel(_text)
            f.addRow(_lab, _sp)
            self._ai5_freq[_key] = _sp
            self._ai5_freq_widgets += [_lab, _sp]

        # --- Dust and Donut Remover (Cosmic Clarity 5) ---
        self.dust_strength = QDoubleSpinBox()
        self.dust_strength.setRange(0.0, 2.0)
        self.dust_strength.setSingleStep(0.05)
        try:
            self.dust_strength.setValue(float(p.get("dust_strength", 1.0)))
        except Exception:
            self.dust_strength.setValue(1.0)
        self._dust_strength_label = QLabel(self.tr("Dust Strength (0-2):"))
        tip = self.tr("How much of the dust that was found is corrected: 1 = all of it.")
        self._dust_strength_label.setToolTip(tip)
        self.dust_strength.setToolTip(tip)
        f.addRow(self._dust_strength_label, self.dust_strength)
        self.dust_corr = QComboBox()
        self.dust_corr.addItems(["divide", "subtract"])
        self.dust_corr.setCurrentText("subtract" if str(p.get("dust_correction", "divide")) == "subtract" else "divide")
        self._dust_corr_label = QLabel(self.tr("Dust Correction:"))
        tip = self.tr("divide: the image is divided by a dust flat made from what was found, as a real "
                      "flat does. subtract: the missing light is added back as a smooth amount.")
        self._dust_corr_label.setToolTip(tip)
        self.dust_corr.setToolTip(tip)
        f.addRow(self._dust_corr_label, self.dust_corr)
        self.dust_map = QCheckBox(self.tr("Also open the dust map as a new image"))
        self.dust_map.setChecked(bool(p.get("dust_map", True)))
        f.addRow(self.dust_map)
        self._dust_widgets = [self._dust_strength_label, self.dust_strength,
                              self._dust_corr_label, self.dust_corr, self.dust_map]

        # --- Planetary Sharpening (Cosmic Clarity 5) ---
        _blur = p.get("ai5_pl_blur", "auto")
        self.pl_blur = QComboBox()
        self.pl_blur.addItems(["auto", "px"])
        self.pl_blur.setCurrentText("auto" if str(_blur).lower() == "auto" else "px")
        self._pl_blur_label = QLabel(self.tr("Blur Size:"))
        tip = self.tr("auto: measured from the image. px: the blur width set below.")
        self._pl_blur_label.setToolTip(tip)
        self.pl_blur.setToolTip(tip)
        f.addRow(self._pl_blur_label, self.pl_blur)
        self.pl_px = QDoubleSpinBox()
        self.pl_px.setRange(0.5, 24.0)
        self.pl_px.setSingleStep(0.25)
        try:
            self.pl_px.setValue(4.0 if str(_blur).lower() == "auto" else float(_blur))
        except Exception:
            self.pl_px.setValue(4.0)
        self._pl_px_label = QLabel(self.tr("Blur Width (px):"))
        f.addRow(self._pl_px_label, self.pl_px)
        self.pl_amount = QDoubleSpinBox()
        self.pl_amount.setRange(0.0, 1.0)
        self.pl_amount.setSingleStep(0.05)
        try:
            self.pl_amount.setValue(float(p.get("ai5_pl_amount", 1.0)))
        except Exception:
            self.pl_amount.setValue(1.0)
        self._pl_amount_label = QLabel(self.tr("Amount (0-1):"))
        f.addRow(self._pl_amount_label, self.pl_amount)
        self.pl_blur.currentTextChanged.connect(self._mode_changed)
        self._pl_widgets = [self._pl_blur_label, self.pl_blur, self._pl_amount_label, self.pl_amount]

        self._denoise_sub_widgets = [
            self._dn_lum_label, self.dn_lum,
            self._dn_col_label, self.dn_col,
            self._dn_mode_label, self.dn_mode,
            self.dn_sep,
            self._dn_model_label, self.dn_model,
        ]

        # --- Super-res ---
        self.scale = QComboBox()
        self.scale.addItems(["2", "3", "4"])
        self.scale.setCurrentText(str(int(p.get("scale", 2))))
        self._scale_label = QLabel(self.tr("Super-Res Scale:"))
        f.addRow(self._scale_label, self.scale)
        tip = self.tr("How many times larger the result is in width and height. "
                      "2x is typical; 3x and 4x take longer and invent more detail.")
        self._scale_label.setToolTip(tip)
        self.scale.setToolTip(tip)
        # Cosmic Clarity 5 Super Resolution: fine grain added to the enlarged image
        self.sr_grain = QDoubleSpinBox()
        self.sr_grain.setRange(0.0, 1.0)
        self.sr_grain.setSingleStep(0.05)
        try:
            self.sr_grain.setValue(float(p.get("ai5_sr_grain", 0.0)))
        except Exception:
            self.sr_grain.setValue(0.0)
        self._sr_grain_label = QLabel(self.tr("Super-Res Grain (0-1):"))
        tip = self.tr("New fine grain for the enlarged image, matched to the image's own noise: "
                      "0 = none, 1 = as much as an image taken at this scale would have. "
                      "It is added, not recovered.")
        self._sr_grain_label.setToolTip(tip)
        self.sr_grain.setToolTip(tip)
        f.addRow(self._sr_grain_label, self.sr_grain)

        btns = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            parent=self
        )
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        f.addRow(btns)

        self._mode_changed()

    def _ai5(self) -> bool:
        """This preset runs Cosmic Clarity 5: dust and planetary always, the other modes when AI5 is chosen."""
        m = self.mode.currentText()
        return m in ("dust", "planetary") or (m in ("sharpen", "denoise", "both", "superres")
                               and self.ai.currentData() == "AI5")

    def _ai_picked(self, *_):
        # Chosen by hand: Cosmic Clarity 5's default is Correct + Sharpen and this editor's AI4
        # default is Sharpen Only, unless a correction mode was picked.
        if not self._scm_explicit:
            (self.rb_correct_sharpen if self.ai.currentData() == "AI5" else self.rb_sharpen_only).setChecked(True)

    def _mode_changed(self, *_):
        m = self.mode.currentText()
        show_sh = m in ("sharpen", "both")
        show_dn = m in ("denoise", "both")
        show_sr = m == "superres"
        show_dust = m == "dust"
        ai5 = self._ai5()
        self._ai_label.setVisible(m in ("sharpen", "denoise", "both", "superres"))
        self.ai.setVisible(m in ("sharpen", "denoise", "both", "superres"))

        # (Cosmic Clarity 5 has its own Correct model.)
        corr_visible = show_sh and (self._correct_available or ai5)
        self._corr_label.setVisible(corr_visible)
        self._corr_row_widget.setVisible(corr_visible)
        self.correct_conservative.setVisible(corr_visible and not ai5)

        sharpen_active = show_sh and not (
            (self._correct_available or ai5) and self.rb_correct_only.isChecked()
        )
        for w in self._sharpen_sub_widgets:
            w.setVisible(sharpen_active and not ai5)
        if ai5:
            # AI5 takes the two amounts as network inputs; the other sharpen choices are AI4's.
            for w in (self._st_label, self.st_amt, self._nst_label, self.nst_amt):
                w.setVisible(sharpen_active)
        self.ai5_spike.setVisible(ai5 and sharpen_active)
        self.ai5_correct_lite.setVisible(ai5 and show_sh and not self.rb_sharpen_only.isChecked())
        self.ai5_sharpen_lite.setVisible(ai5 and sharpen_active)

        for w in self._denoise_sub_widgets:
            w.setVisible(show_dn and not ai5)
        ai5_dn = ai5 and show_dn
        self.ai5_dn_lite.setVisible(ai5_dn)
        lite = ai5_dn and self.ai5_dn_lite.isChecked()
        if lite and self.ai5_dn.currentText() not in ("normal", "lumcolor"):    # the Lite model: the Normal run only
            self.ai5_dn.blockSignals(True)
            self.ai5_dn.setCurrentText("normal")
            self.ai5_dn.blockSignals(False)
        opt = self.ai5_dn.currentText()
        if ai5_dn:
            for w in (self._dn_lum_label, self.dn_lum):
                w.setVisible(opt in ("normal", "lumcolor", "walking"))
            for w in (self._dn_col_label, self.dn_col):         # normal: one amount (the first box)
                w.setVisible(opt in ("lumcolor", "walking"))
        self._ai5_dn_label.setVisible(ai5_dn)
        self.ai5_dn.setVisible(ai5_dn)
        for w in self._ai5_freq_widgets:
            w.setVisible(ai5_dn and opt == "freq")
        for w in self._dust_widgets:
            w.setVisible(show_dust)
        show_pl = m == "planetary"
        for w in self._pl_widgets:
            w.setVisible(show_pl)
        for w in (self._pl_px_label, self.pl_px):
            w.setVisible(show_pl and self.pl_blur.currentText() == "px")

        # temp-stretch / target-median / compat apply to AI4 sharpen+denoise, not superres or AI5
        globals_active = not show_sr and not ai5
        for w in (self.compat, self.temp_stretch,
                  self._target_median_label, self.target_median):
            w.setVisible(globals_active)

        self._scale_label.setVisible(show_sr)
        self.scale.setVisible(show_sr)
        self._sr_grain_label.setVisible(show_sr and ai5)
        self.sr_grain.setVisible(show_sr and ai5)

    def result_dict(self) -> dict:
        m = self.mode.currentText()
        compat = bool(self.compat.isChecked())

        out = {
            "mode": m,
            "gpu": bool(self.gpu.isChecked()),
            "create_new_view": bool(self.newview.isChecked()),
            "aberration_first": False,
            "ai_version": "AI5" if self._ai5() else "AI4",

            # global compatibility controls (mirror build_preset_from_ui's derivation)
            "compat_mode": compat,
            "execution_mode": "compatibility" if compat else "auto",
            "batch_size_override": 1 if compat else 0,
        }
        if m in ("sharpen", "both"):
            scm = (
                "correct_only"    if self.rb_correct_only.isChecked()    else
                "correct_sharpen" if self.rb_correct_sharpen.isChecked() else
                "sharpen_only"
            ) if (self._correct_available or self._ai5()) else "sharpen_only"

            out.update({
                "stellar_correct_mode": scm,
                "ai5_spike_rule": bool(self.ai5_spike.isChecked()),
                "ai5_correct_lite": bool(self.ai5_correct_lite.isChecked()),
                "ai5_sharpen_lite": bool(self.ai5_sharpen_lite.isChecked()),
                "sharpening_mode": self.sh_mode.currentText(),
                "auto_psf": bool(self.auto_psf.isChecked()),
                "nonstellar_psf": float(self.psf.value()),
                "stellar_amount": float(self.st_amt.value()),
                "nonstellar_amount": float(self.nst_amt.value()),
                "sharpen_channels_separately": bool(self.sh_sep.isChecked()),
                "correct_conservative": bool(self.correct_conservative.isChecked()),
                "correct_model_version": self.correct_ver.currentText(),
                "chunk_size": int(self.chunk.currentText()),
                "overlap_pct": parse_overlap_pct(self.overlap.currentText()),
                "temp_stretch": bool(self.temp_stretch.isChecked()),
                "target_median": float(self.target_median.value()),

                # sharpen compatibility controls
                "sharpen_execution_mode": "compatibility" if compat else "auto",
                "sharpen_batch_size_override": 1 if compat else 0,
            })
        if m in ("denoise", "both"):
            dn_model = self.dn_model.currentText()
            _one = bool(self._ai5() and self.ai5_dn.currentText() == "normal")      # one amount for the whole image
            out.update({
                "denoise_luma": float(self.dn_lum.value()),
                "denoise_color": float((self.dn_lum if _one else self.dn_col).value()),
                "ai5_denoise_mode": self.ai5_dn.currentText(),
                "ai5_denoise_lite": bool(self.ai5_dn_lite.isChecked()),
                **{k: float(sp.value()) for k, sp in self._ai5_freq.items()},
                "denoise_mode": self.dn_mode.currentText(),
                "separate_channels": bool(self.dn_sep.isChecked()),
                "denoise_lite":    (dn_model == "Lite (faster)"),
                "denoise_walking": (dn_model == "Walking Noise"),

                # denoise compatibility controls
                "denoise_compat_mode": compat,
                "denoise_execution_mode": "compatibility" if compat else "auto",
                "denoise_batch_size_override": 1 if compat else 0,
                "temp_stretch": bool(self.temp_stretch.isChecked()),
                "target_median": float(self.target_median.value()),
            })
        if m == "dust":
            out.update({
                "dust_strength": float(self.dust_strength.value()),
                "dust_correction": self.dust_corr.currentText(),
                "dust_map": bool(self.dust_map.isChecked()),
            })
        if m == "planetary":
            out.update({
                "ai5_pl_blur": "auto" if self.pl_blur.currentText() == "auto" else float(self.pl_px.value()),
                "ai5_pl_amount": float(self.pl_amount.value()),
            })
        if m == "superres":
            out["scale"] = int(self.scale.currentText())
            out["ai5_sr_grain"] = float(self.sr_grain.value())
        return out