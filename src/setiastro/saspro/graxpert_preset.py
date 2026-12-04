# saspro/graxpert_preset.py
from __future__ import annotations
import os
import shutil
import tempfile
import numpy as np
from PyQt6.QtWidgets import (QMessageBox, QDialog, QFormLayout, QDialogButtonBox, QDoubleSpinBox, QCheckBox,
    QRadioButton, QLabel, QComboBox)
from PyQt6.QtCore import QTimer, QCoreApplication

# Reuse your existing implementation
from .graxpert import (
    _resolve_graxpert_exec,
    _run_graxpert_command, _write_tiff_float32
)


def _tr(text: str) -> str:
    return QCoreApplication.translate("GraXpertPreset", text)


def _build_graxpert_cmd(
    exe: str,
    operation: str,
    input_path: str,
    *,
    smoothing: float | None = None,
    strength: float | None = None,
    ai_version: str | None = None,
    gpu: bool = True,
    batch_size: int | None = None
) -> list[str]:
    op = "denoising" if operation == "denoise" else "background-extraction"
    cmd = [exe, "-cmd", op, input_path, "-cli", "-gpu", "true" if gpu else "false"]
    if op == "denoising":
        if strength is not None:
            cmd += ["-strength", f"{strength:.2f}"]
        if batch_size is not None:
            cmd += ["-batch_size", str(int(batch_size))]
        if ai_version:
            cmd += ["-ai_version", ai_version]
    else:
        if smoothing is not None:
            cmd += ["-smoothing", f"{smoothing:.2f}"]
    return cmd


# -------------------------- Headless runner --------------------------

def run_graxpert_via_preset(main_window, preset: dict | None = None, target_doc=None):
    """
    Headless GraXpert call:
      - No smoothing prompt (uses preset).
      - Optional GPU toggle from preset (default True).
      - Optional explicit exe override in preset["exe"].
      - Writes input_image.tif and runs same CLI as v2.
    """
    # 1) active doc (match your v2 access pattern)
    doc = target_doc
    if doc is None:
        doc = getattr(main_window, "_active_doc", None)
        if callable(doc):
            doc = doc()
    if doc is None or getattr(doc, "image", None) is None:
        from setiastro.saspro.widgets.action_prompt import offer_open_image
        offer_open_image(main_window, "GraXpert")
        return

    p = dict(preset or {})
    op = str(p.get("op", "background")).lower()

    strength = p.get("strength", 0.50)
    smoothing = float(p.get("smoothing", 0.10))
    smoothing = max(0.0, min(1.0, smoothing))

    # ---- NEW: default GPU from QSettings if preset omitted it
    use_gpu_default = True
    try:
        if hasattr(main_window, "settings"):
            use_gpu_default = main_window.settings.value("graxpert/use_gpu", True, type=bool)
    except Exception:
        pass
    gpu = bool(p.get("gpu", use_gpu_default))

    # Optional batch_size override; otherwise pick sensible default from gpu
    batch_size = p.get("batch_size", None)
    if batch_size is None:
        batch_size = 4 if gpu else 1

    ai_version = p.get("ai_version")  # None or e.g. "3.0.2"

    # 2) GraXpert executable. Headless: no file picker (a bundle or script
    # would stop on it); say in the log why nothing ran.
    exe = p.get("exe") or _resolve_graxpert_exec(main_window, headless=True)
    if not exe:
        msg = ("GraXpert: no GraXpert program is set, so this run was skipped. Set it in "
               "Settings > Preferences (GraXpert executable), or run GraXpert once from its menu.")
        try:
            if hasattr(main_window, "_log"):
                main_window._log(msg)
            else:
                print(msg)
        except Exception:
            pass
        return

    # 3) temp write (unchanged)
    workdir = tempfile.mkdtemp(prefix="saspro_graxpert_")
    input_basename = "input_image"
    input_path = os.path.join(workdir, f"{input_basename}.tif")
    try:
        _write_tiff_float32(doc.image, input_path)
    except Exception as e:
        QMessageBox.critical(main_window, "GraXpert", _tr("Failed to write temporary input:\n{0}").format(e))
        shutil.rmtree(workdir, ignore_errors=True)
        return

    # 4) exact command (now with resolved gpu + batch_size)
    command = _build_graxpert_cmd(
        exe,
        op,
        input_path,
        smoothing=float(smoothing) if op == "background" else None,
        strength=float(strength) if op == "denoise" else None,
        ai_version=str(ai_version) if (op == "denoise" and ai_version) else None,
        gpu=gpu,
        batch_size=int(batch_size) if batch_size is not None else None,
    )

    # Persist the resolved GPU preference so dialogs/presets stay in sync
    try:
        if hasattr(main_window, "settings"):
            main_window.settings.setValue("graxpert/use_gpu", bool(gpu))
    except Exception:
        pass

    # 5) store normalized preset for Replay
    try:
        preset_for_replay = {"op": op, "gpu": bool(gpu)}
        if op == "background":
            preset_for_replay["smoothing"] = float(smoothing)
        else:
            preset_for_replay["strength"] = float(strength)
            if ai_version:
                preset_for_replay["ai_version"] = ai_version
        if batch_size is not None:
            preset_for_replay["batch_size"] = int(batch_size)

        op_label = "GraXpert Denoise" if op == "denoise" else "GraXpert Gradient Removal"

        remember = getattr(main_window, "remember_last_headless_command", None)
        if remember is None:
            remember = getattr(main_window, "_remember_last_headless_command", None)
        if callable(remember):
            remember("graxpert", preset_for_replay, description=op_label)
            try:
                if hasattr(main_window, "_log"):
                    main_window._log(
                        f"[Replay] GraXpert preset stored: op={op}, "
                        f"keys={list(preset_for_replay.keys())}"
                    )
            except Exception:
                pass
    except Exception:
        op_label = "GraXpert Denoise" if op == "denoise" else "GraXpert Gradient Removal"

    # 6) run
    output_basename = f"{input_basename}_GraXpert"

    meta_extras = {
        "graxpert_operation": op,                             # "denoise" | "background"
        "graxpert_param": float(strength if op == "denoise" else smoothing),
        "graxpert_ai_version": (ai_version or "latest") if op == "denoise" else None,
        "graxpert_gpu": bool(gpu),
    }

    setattr(main_window, "_graxpert_headless_running", True)
    setattr(main_window, "_graxpert_silent", True)
    setattr(main_window, "_graxpert_guard", True)
    try:
        _run_graxpert_command(
            main_window,
            command,
            output_basename,
            workdir,
            target_doc=doc,
            op_label=op_label,
            meta_extras=meta_extras,
            replay_preset=preset_for_replay,
        )
    finally:
        def _clear_flags():
            for name in ("_graxpert_headless_running", "_graxpert_silent", "_graxpert_guard"):
                try:
                    delattr(main_window, name)
                except Exception:
                    setattr(main_window, name, False)
        QTimer.singleShot(1200, _clear_flags)
    return True     # launched; the early returns above (nothing ran) give None


# -------------------------- Preset editor (optional) --------------------------

class GraXpertPresetDialog(QDialog):
    """
    Preset editor:
      - Operation: Remove gradient (background) OR Denoise
      - Parameter: Smoothing (0..1) for background OR Strength (0..1) for denoise
      - GPU on/off
      - Optional denoise model (ai_version); blank = latest/auto
    """
    def __init__(self, parent=None, initial: dict | None = None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("GraXpert — Preset"))
        p = dict(initial or {})
        op = str(p.get("op", "background")).lower()  # "background" or "denoise"

        form = QFormLayout(self)

        # --- operation radios ---
        self.rb_background = QRadioButton(self.tr("Remove gradient"))
        self.rb_denoise    = QRadioButton(self.tr("Denoise"))
        if op == "denoise":
            self.rb_denoise.setChecked(True)
        else:
            self.rb_background.setChecked(True)
        self.rb_background.setToolTip(self.tr(
            "Runs GraXpert's AI background extraction to remove sky gradients such as light "
            "pollution. GraXpert must be installed separately (graxpert.com)."))
        self.rb_denoise.setToolTip(self.tr(
            "Runs GraXpert's AI denoiser. GraXpert must be installed separately (graxpert.com)."))
        form.addRow(self.rb_background)
        form.addRow(self.rb_denoise)

        # --- shared numeric control (label changes with op) ---
        self.param_label = QLabel()
        self.param = QDoubleSpinBox()
        self.param.setRange(0.0, 1.0)
        self.param.setDecimals(2)
        self.param.setSingleStep(0.01)

        smoothing = float(p.get("smoothing", 0.10))
        strength  = float(p.get("strength", 0.50))

        def _set_for_background():
            self.param_label.setText(self.tr("Smoothing (0–1):"))
            tip = self.tr("How smooth GraXpert's background model is. Higher = follows only broad "
                          "gradients; lower = also follows smaller variations. 0.10 is the default.")
            self.param_label.setToolTip(tip)
            self.param.setToolTip(tip)
            self.param.setValue(smoothing)
            self.model_label.setEnabled(False)
            self.model_combo.setEnabled(False)

        def _set_for_denoise():
            self.param_label.setText(self.tr("Strength (0–1):"))
            tip = self.tr("How strongly GraXpert suppresses noise. Higher = smoother, with less "
                          "fine detail. 0.50 is the default.")
            self.param_label.setToolTip(tip)
            self.param.setToolTip(tip)
            self.param.setValue(strength)
            self.model_label.setEnabled(True)
            self.model_combo.setEnabled(True)

        # --- denoise model picker ---
        self.model_label = QLabel(self.tr("Denoise model:"))
        self.model_combo = QComboBox()
        self.model_combo.addItem(self.tr("Latest (auto)"), "")
        for v in ["3.0.2", "3.0.1", "3.0.0", "2.0.0", "1.1.0", "1.0.0"]:
            self.model_combo.addItem(v, v)
        # preselect from preset if provided
        ai_ver = str(p.get("ai_version") or "")
        idx = max(0, self.model_combo.findData(ai_ver))
        self.model_combo.setCurrentIndex(idx)
        tip = self.tr("GraXpert AI model version used for Denoise. Latest (auto) lets GraXpert "
                      "choose; pick a version to get the same result every time.")
        self.model_label.setToolTip(tip)
        self.model_combo.setToolTip(tip)

        self.rb_background.toggled.connect(lambda checked: _set_for_background() if checked else None)
        self.rb_denoise.toggled.connect(lambda checked: _set_for_denoise() if checked else None)

        # Initialize label/value once
        if self.rb_denoise.isChecked():
            _set_for_denoise()
        else:
            _set_for_background()

        form.addRow(self.param_label, self.param)
        form.addRow(self.model_label, self.model_combo)

        # --- GPU ---
        self.gpu = QCheckBox(self.tr("Use GPU (if available)"))
        use_gpu_default = True
        try:
            settings = getattr(parent, "settings", None)
            if settings is not None:
                use_gpu_default = settings.value("graxpert/use_gpu", True, type=bool)
        except Exception:
            pass
        self.gpu.setChecked(bool(p.get("gpu", use_gpu_default)))
        self.gpu.setToolTip(self.tr(
            "Lets GraXpert run on your GPU. Turn off if GraXpert fails with GPU errors; the CPU "
            "is slower."))

        form.addRow(self.gpu)

        # Buttons
        btns = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            parent=self
        )
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        form.addRow(btns)

    def result_dict(self) -> dict:
        op = "denoise" if self.rb_denoise.isChecked() else "background"
        out = {"op": op, "gpu": bool(self.gpu.isChecked())}
        if op == "background":
            out["smoothing"] = float(self.param.value())
        else:
            out["strength"] = float(self.param.value())
            ai_version = self.model_combo.currentData() or ""
            if ai_version:  # only include if explicitly chosen
                out["ai_version"] = ai_version
        return out

def open_graxpert_with_preset(main_window, preset: dict | None = None):
    """
    Double-click preset-open path: reuse the standard GraXpert flow
    (remove_gradient_with_graxpert), but pre-seed the op/param prompt from the
    shortcut's preset. Modal .exec() inside, exactly like the toolbar action —
    the only difference is the prompt opens pre-filled.
    """
    from setiastro.saspro.graxpert import remove_gradient_with_graxpert
    remove_gradient_with_graxpert(main_window, seed_preset=dict(preset or {}))