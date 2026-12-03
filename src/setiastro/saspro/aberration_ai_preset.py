#saspro/aberration_ai_preset.py
from __future__ import annotations
import os
import time
import numpy as np
from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import QDialog, QVBoxLayout, QProgressBar, QPushButton, QMessageBox, QFormLayout, QDialogButtonBox, QSpinBox, QCheckBox, QComboBox, QLabel, QApplication

from PyQt6.QtCore import QSettings, QCoreApplication
# reuse everything from the UI module
from .aberration_ai import (
    ort, IS_APPLE_ARM,
    _ONNXWorker, pick_providers, _preserve_border
)


def _tr(text: str) -> str:
    return QCoreApplication.translate("AberrationAIPreset", text)


# ---------------------- Headless entry ----------------------

def run_aberration_ai_via_preset(main, preset: dict | None = None, doc=None):
    """
    Headless Aberration AI

    preset keys (all optional except model):
      - model: str (path to .onnx). If omitted, uses QSettings "AberrationAI/model_path".
      - patch: int (default 512)
      - overlap: int (default 64)
      - border_px: int (default 10)
      - auto_gpu: bool (default True; forced False on Apple Silicon)
      - provider: str (used when auto_gpu=False), e.g. "CPUExecutionProvider",
                  "CUDAExecutionProvider", "DmlExecutionProvider"
    """
    if ort is None:
        QMessageBox.critical(main, "Aberration AI", _tr("onnxruntime not installed."))
        return

    # active doc
    if doc is None:
        d = getattr(main, "_active_doc", None)
        doc = d() if callable(d) else d

    if doc is None or getattr(doc, "image", None) is None:
        from setiastro.saspro.widgets.action_prompt import offer_open_image
        offer_open_image(main, "Aberration AI")
        return

    p = dict(preset or {})

    # model path (preset beats QSettings)
    model = p.get("model") or QSettings().value("AberrationAI/model_path", type=str)
    if not model or not os.path.isfile(model):
        QMessageBox.warning(main, "Aberration AI", _tr(
            "No Aberration AI model is installed yet. Open the Aberration AI tool and click "
            "Download latest model… (or Run once, which downloads it), then use this shortcut again."))
        return

    patch    = int(p.get("patch", 512))
    overlap  = int(p.get("overlap", 64))
    border_px= int(p.get("border_px", 10))

    #sasproviders
    if IS_APPLE_ARM:
        providers = ["CPUExecutionProvider"]
        auto_gpu = False
        provider_label = "CPUExecutionProvider"
    else:
        auto_gpu = bool(p.get("auto_gpu", True))
        if auto_gpu:
            providers = pick_providers(auto_gpu=True)
            provider_label = "auto"
        else:
            sel = str(p.get("provider", "CPUExecutionProvider"))
            providers = [sel]
            provider_label = sel or "CPUExecutionProvider"

    # Safety for CoreML if someone forces it
    if "CoreMLExecutionProvider" in providers and patch > 128:
        patch = 128

    # Guard so interactive dialog won't pop during/after apply
    setattr(main, "_aberration_ai_headless_running", True)
    setattr(main, "_aberration_ai_guard", True)

    # ---- minimal progress dialog ----
    dlg = QDialog(main)
    dlg.setWindowTitle(_tr("Aberration AI (Headless)"))
    lay = QVBoxLayout(dlg)
    bar = QProgressBar(); bar.setRange(0, 100); lay.addWidget(bar)
    btn = QPushButton(_tr("Cancel")); lay.addWidget(btn)

    img = np.asarray(doc.image)
    orig_for_border = img.copy()

    t0 = time.perf_counter()

    worker = _ONNXWorker(model, img, patch, overlap, providers)
    worker.progressed.connect(bar.setValue)

    def _cancel_clicked():
        btn.setEnabled(False)
        btn.setText(_tr("Canceling…"))
        worker.cancel()  # <-- SAFE
        QApplication.processEvents()

    def _fail(msg: str):
        try:
            if hasattr(main, "_log"):
                main._log(f"❌ Aberration AI failed: {msg}")
        except Exception:
            pass
        # If canceled, don't pop an error box
        if "Canceled" not in (msg or ""):
            QMessageBox.critical(main, "Aberration AI", msg)
        dlg.close()

    def _canceled():
        try:
            if hasattr(main, "_log"):
                main._log("⛔ Aberration AI canceled.")
        except Exception:
            pass
        dlg.close()

    def _ok(out: np.ndarray):
        # preserve border and commit
        try:
            out2 = _preserve_border(out, orig_for_border, border_px)
        except Exception:
            out2 = out

        # Build the canonical replay preset up front so it can be stamped onto
        # BOTH the committed edit's metadata (the replay marker) and
        # _last_headless_command (replay-last). Same schema as the dialog's
        # get_preset(): {model, patch, overlap, border_px, auto_gpu, provider?}.
        auto_flag = bool(auto_gpu)
        replay_preset = {
            "model": model,
            "patch": int(patch),
            "overlap": int(overlap),
            "border_px": int(border_px),
            "auto_gpu": auto_flag,
        }
        if not auto_flag:
            replay_preset["provider"] = provider_label

        meta = {
            "command_id": "aberrationai",
            "preset": dict(replay_preset),
            "is_mono": (out2.ndim == 2),
            "processing_parameters": {
                "AberrationAI": {
                    "model_path": model,
                    "patch_size": int(patch),
                    "overlap": int(overlap),
                    "provider": provider_label,
                    "border_px": int(border_px),
                }
            }
        }
        try:
            doc.apply_edit(out2, meta, step_name="Aberration AI")
            used = getattr(worker, "used_provider", provider_label)
            dt = time.perf_counter() - t0
            if hasattr(main, "_log"):
                main._log(
                    f"✅ Aberration AI (headless) model={os.path.basename(model)}, "
                    f"provider={used}, patch={patch}, overlap={overlap}, "
                    f"border={border_px}px, time={dt:.2f}s"
                )

            # ---- Register as last_headless_command for Replay ----
            try:
                setattr(main, "_last_headless_command", {
                    "command_id": "aberrationai",
                    "preset": dict(replay_preset),
                })
            except Exception:
                pass
            # -------------------------------------------------------
        except Exception as e:
            QMessageBox.critical(main, "Aberration AI", _tr("Failed to apply result:\n{0}").format(e))
        finally:
            dlg.close()

    worker.failed.connect(_fail)
    worker.canceled.connect(_canceled)          # <-- NEW
    worker.finished_ok.connect(_ok)
    worker.finished.connect(lambda: btn.setEnabled(False))

    btn.clicked.connect(_cancel_clicked)

    # If user closes dialog via window X, also cancel
    dlg.rejected.connect(_cancel_clicked)

    worker.start()
    dlg.exec()

    # Ensure the worker is not left running after the modal closes
    if worker.isRunning():
        worker.cancel()
        worker.wait(2000)  # don't hang forever; just give it a moment

    # clear the guard after a brief tick so downstream signals don’t re-open UI
    def _clear():
        for k in ("_aberration_ai_headless_running", "_aberration_ai_guard"):
            try: delattr(main, k)
            except Exception: setattr(main, k, False)
    QTimer.singleShot(1000, _clear)


# ---------------------- Preset editor (for shortcut) ----------------------

class AberrationAIPresetDialog(QDialog):
    def __init__(self, parent=None, initial: dict | None = None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Aberration AI — Preset"))
        p = dict(initial or {})

        self.spin_patch   = QSpinBox(); self.spin_patch.setRange(128, 2048); self.spin_patch.setValue(int(p.get("patch", 512)))
        self.spin_overlap = QSpinBox(); self.spin_overlap.setRange(16, 512);  self.spin_overlap.setValue(int(p.get("overlap", 64)))
        self.spin_border  = QSpinBox(); self.spin_border.setRange(0, 64);     self.spin_border.setValue(int(p.get("border_px", 10)))

        self.chk_auto = QCheckBox(self.tr("Auto GPU (prefer DML/CUDA)")); self.chk_auto.setChecked(bool(p.get("auto_gpu", True)))
        self.cmb_provider = QComboBox(); self.cmb_provider.addItems([
            "CPUExecutionProvider", "DmlExecutionProvider", "CUDAExecutionProvider", "CoreMLExecutionProvider"
        ])
        self.cmb_provider.setCurrentText(str(p.get("provider", "CPUExecutionProvider")))

        # info: model is taken from QSettings unless preset provides an absolute path from code
        info = QLabel(self.tr("Uses the model saved with this shortcut, or else the model downloaded "
                              "in the Aberration AI tool. If there is none yet, open that tool and "
                              "click Download latest model… first."))
        info.setWordWrap(True); info.setStyleSheet("color:#888; font-size:11px;")

        form = QFormLayout(self)
        form.addRow(self.tr("Patch:"), self.spin_patch)
        form.addRow(self.tr("Overlap:"), self.spin_overlap)
        form.addRow(self.tr("Preserve border (px):"), self.spin_border)
        form.addRow(self.chk_auto)
        form.addRow(self.tr("Provider (if Auto off):"), self.cmb_provider)
        form.addRow(info)

        tip = self.tr("Tile size in pixels the model processes at a time. If the model needs a "
                      "fixed size, that size is used instead. 512 is typical.")
        self.spin_patch.setToolTip(tip)
        form.labelForField(self.spin_patch).setToolTip(tip)
        tip = self.tr("Pixels shared by neighboring tiles, blended to hide seams. Higher = smoother "
                      "seams but slower. 64 is typical; try 128 if you see seams.")
        self.spin_overlap.setToolTip(tip)
        form.labelForField(self.spin_overlap).setToolTip(tip)
        tip = self.tr("Width in pixels of the edge strip copied back from the original after "
                      "correction, which hides dim edges the model can leave. 10 is typical; "
                      "0 turns it off.")
        self.spin_border.setToolTip(tip)
        form.labelForField(self.spin_border).setToolTip(tip)
        self.chk_auto.setToolTip(self.tr(
            "Picks the GPU automatically (DirectML, then CUDA) and falls back to the CPU. "
            "Turn off to choose a Provider yourself. Apple Silicon always runs on the CPU."))
        tip = self.tr("Backend used when Auto GPU is off: DmlExecutionProvider (DirectML, any "
                      "Windows GPU), CUDAExecutionProvider (NVIDIA), CPUExecutionProvider "
                      "(slowest, always works), CoreMLExecutionProvider (Intel Mac).")
        self.cmb_provider.setToolTip(tip)
        form.labelForField(self.cmb_provider).setToolTip(tip)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, parent=self)
        btns.accepted.connect(self.accept); btns.rejected.connect(self.reject)
        form.addRow(btns)

        # toggle enable
        def _toggle():
            en = not self.chk_auto.isChecked()
            self.cmb_provider.setEnabled(en)
        self.chk_auto.stateChanged.connect(lambda _: _toggle()); _toggle()

    def result_dict(self) -> dict:
        d = {
            "patch": int(self.spin_patch.value()),
            "overlap": int(self.spin_overlap.value()),
            "border_px": int(self.spin_border.value()),
            "auto_gpu": bool(self.chk_auto.isChecked()),
        }
        if not d["auto_gpu"]:
            d["provider"] = self.cmb_provider.currentText()
        return d
