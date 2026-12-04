# saspro/graxpert.py
from __future__ import annotations
import os
import platform
import shutil
import tempfile
import stat
import glob
import subprocess
import numpy as np

from PyQt6.QtCore import QThread, pyqtSignal, Qt, QCoreApplication
from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QTextEdit, QPushButton, QFileDialog,
    QMessageBox, QInputDialog, QFormLayout, QDialogButtonBox, QDoubleSpinBox,
    QRadioButton, QLabel, QComboBox, QCheckBox, QWidget
)
from PyQt6.QtGui import QIcon
from setiastro.saspro.config import Config
from setiastro.saspro.widgets.factory_reset import (
    make_reset_button, snapshot_controls, restore_controls)

# Prefer the exact loader you used in SASv2
try:
    # adjust this import path if your loader lives elsewhere
    from setiastro.saspro.legacy.image_manager import load_image as _legacy_load_image
except Exception:
    _legacy_load_image = None


def _tr(text: str) -> str:
    return QCoreApplication.translate("GraXpert", text)


class GraXpertOperationDialog(QDialog):
    """Choose operation + parameter (smoothing or strength) + (optional) denoise model."""
    def __init__(self, parent=None):
        super().__init__(parent)

        self.setWindowTitle("GraXpert")
        self.setWindowFlag(Qt.WindowType.Window, True)
        import platform
        if platform.system() == "Darwin":
            self.setWindowFlag(Qt.WindowType.Tool, True)  
        self.setWindowModality(Qt.WindowModality.NonModal)
        self.setModal(False)

        root = QVBoxLayout(self)

        # radios
        self.rb_bg  = QRadioButton(self.tr("Remove gradient"))
        self.rb_dn  = QRadioButton(self.tr("Denoise"))
        self.rb_bg.setChecked(True)
        self.rb_bg.setToolTip(self.tr(
            "Runs GraXpert's AI background extraction to remove sky gradients such as light "
            "pollution. GraXpert must be installed separately (graxpert.com)."))
        self.rb_dn.setToolTip(self.tr(
            "Runs GraXpert's AI denoiser. GraXpert must be installed separately (graxpert.com)."))

        # param widgets
        self.spin = QDoubleSpinBox()
        self.spin.setRange(0.0, 1.0)
        self.spin.setDecimals(2)
        self.spin.setSingleStep(0.01)
        self.spin.setValue(0.10)   # default for smoothing

        # dynamic label
        self.param_label = QLabel(self.tr("Smoothing (0–1):"))

        # denoise model (optional)
        self.model_label = QLabel(self.tr("Denoise model:"))
        self.model_combo = QComboBox()
        # Index 0 = auto/latest (empty payload → omit flag)
        self.model_combo.addItem(self.tr("Latest (auto)"), "")     # omit -ai_version
        for v in ["3.0.2", "3.0.1", "3.0.0", "2.0.0", "1.1.0", "1.0.0"]:
            self.model_combo.addItem(v, v)
        tip = self.tr("GraXpert AI model version used for Denoise. Latest (auto) lets GraXpert "
                      "choose; pick a version to get the same result every time.")
        self.model_label.setToolTip(tip)
        self.model_combo.setToolTip(tip)

        # GPU toggle (persists via QSettings if available; the saved value is
        # loaded at the end of __init__, after the factory snapshot)
        self.cb_gpu = QCheckBox(self.tr("Use GPU acceleration"))
        self.cb_gpu.setChecked(True)
        self.cb_gpu.setToolTip(self.tr(
            "Lets GraXpert run on your GPU. Turn off if GraXpert fails with GPU errors; the CPU "
            "is slower. Remembered between sessions."))


        # layout
        form = QFormLayout()
        form.addRow(self.rb_bg)
        form.addRow(self.rb_dn)
        form.addRow(self.param_label, self.spin)
        form.addRow(self.model_label, self.model_combo)
        form.addRow(self.cb_gpu)
        root.addLayout(form)

        # switch label/defaults and enable/disable model picker
        def _to_bg():
            self.param_label.setText(self.tr("Smoothing (0–1):"))
            tip = self.tr("How smooth GraXpert's background model is. Higher = follows only broad "
                          "gradients; lower = also follows smaller variations. 0.10 is the default.")
            self.param_label.setToolTip(tip)
            self.spin.setToolTip(tip)
            # If param was the denoise default, flip back to smoothing default
            self.spin.setValue(0.10 if abs(self.spin.value() - 0.50) < 1e-6 else self.spin.value())
            self.model_label.setEnabled(False)
            self.model_combo.setEnabled(False)

        def _to_dn():
            self.param_label.setText(self.tr("Strength (0–1):"))
            tip = self.tr("How strongly GraXpert suppresses noise. Higher = smoother, with less "
                          "fine detail. 0.50 is the default.")
            self.param_label.setToolTip(tip)
            self.spin.setToolTip(tip)
            # If param was the smoothing default, flip to denoise default
            self.spin.setValue(0.50 if abs(self.spin.value() - 0.10) < 1e-6 else self.spin.value())
            self.model_label.setEnabled(True)
            self.model_combo.setEnabled(True)

        self.rb_bg.toggled.connect(lambda checked: _to_bg() if checked else None)
        self.rb_dn.toggled.connect(lambda checked: _to_dn() if checked else None)

        # initialize state
        _to_bg()

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        self.btn_reset = make_reset_button(self)
        btns.addButton(self.btn_reset, QDialogButtonBox.ButtonRole.ActionRole)   # OK | Reset | Cancel
        self.btn_reset.clicked.connect(self._reset_to_factory)
        root.addWidget(btns)

        # ── Drag-to-canvas grip (PI-style "new instance") ─────────────────
        # Deferred import avoids a shortcuts.py <-> graxpert import cycle.
        from setiastro.saspro.shortcuts import PresetDragHandle
        from setiastro.saspro.help_support import make_help_button
        try:
            from setiastro.saspro.resources import graxperticon_path
            _gx_icon = QIcon(graxperticon_path)
        except Exception:
            from PyQt6.QtGui import QIcon as _QIcon
            _gx_icon = _QIcon()

        drag_row = QHBoxLayout()
        drag_row.setContentsMargins(0, 0, 0, 0)
        self.preset_drag_handle = PresetDragHandle(
            "graxpert",
            self.get_preset,
            icon=_gx_icon,
            tooltip=self.tr(
                "Drag to the canvas to create a GraXpert shortcut with these\n"
                "exact settings (operation, parameter, model, GPU).\n"
                "Drop directly on an image to run it headlessly."
            ),
            parent=self,
        )
        drag_row.addWidget(self.preset_drag_handle)
        drag_row.addStretch(1)
        self.btn_help = make_help_button("graxpert", self)
        drag_row.addWidget(self.btn_help)
        root.addLayout(drag_row)

        self._factory = snapshot_controls(self)   # before the saved GPU choice / a preset
        try:
            settings = getattr(parent, "settings", None)
            if settings is not None:
                self.cb_gpu.setChecked(bool(settings.value("graxpert/use_gpu", True, type=bool)))
        except Exception:
            pass

    def _reset_to_factory(self):
        """Operation, parameter, denoise model and GPU back to their defaults.
        The GraXpert executable path is not a setting of this dialog."""
        restore_controls(self._factory)
        # the GPU choice is otherwise saved only when GraXpert runs
        try:
            settings = getattr(self.parent(), "settings", None)
            if settings is not None:
                settings.setValue("graxpert/use_gpu", bool(self.cb_gpu.isChecked()))
        except Exception:
            pass

    def seed_from_preset(self, preset: dict | None):
        """
        Pre-fill op / param / gpu / model from a preset. Set the op radio FIRST —
        its toggled handler (_to_bg/_to_dn) rewrites the param label and resets
        the spinbox to a default, so the param value must be set AFTER the radio.
        """
        if not preset:
            return
        p = dict(preset)
        op = str(p.get("op", "background")).lower()

        if op == "denoise":
            self.rb_dn.setChecked(True)
        else:
            self.rb_bg.setChecked(True)

        if op == "background":
            if "smoothing" in p:
                self.spin.setValue(float(p["smoothing"]))
        else:
            if "strength" in p:
                self.spin.setValue(float(p["strength"]))
            ai = str(p.get("ai_version") or "")
            idx = self.model_combo.findData(ai)
            if idx >= 0:
                self.model_combo.setCurrentIndex(idx)

        if "gpu" in p:
            self.cb_gpu.setChecked(bool(p["gpu"]))

    def get_preset(self) -> dict:
        """
        Emit current UI state as a run_graxpert_via_preset-compatible dict — the
        exact inverse of seed_from_preset and the same schema the headless
        consumer reads. Single source of truth = result() (raw widget values).
        """
        op, val, ai_version, use_gpu = self.result()
        p = {"op": op, "gpu": bool(use_gpu)}
        if op == "background":
            p["smoothing"] = float(val)
        else:
            p["strength"] = float(val)
            if ai_version:
                p["ai_version"] = ai_version
        return p

    def result(self):
        op = "background" if self.rb_bg.isChecked() else "denoise"
        val = float(self.spin.value())
        ai_version = self.model_combo.currentData() if not self.rb_bg.isChecked() else ""
        use_gpu = self.cb_gpu.isChecked()
        return op, val, (ai_version or None), use_gpu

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
        # Only include if user chose a specific model
        if ai_version:
            cmd += ["-ai_version", ai_version]
    else:
        if smoothing is not None:
            cmd += ["-smoothing", f"{smoothing:.2f}"]
    return cmd

# ---------- Public entry point (call this from your main window) ----------
def remove_gradient_with_graxpert(main_window, target_doc=None, seed_preset=None):
    """
    Exactly mirror SASv2 flow:
      - write input_image.tif
      - run GraXpert
      - read input_image_GraXpert.{fits|tif|tiff|png} using legacy loader
      - apply to target document
    """
    if getattr(main_window, "_graxpert_headless_running", False):
        return
    if getattr(main_window, "_graxpert_guard", False):   # cool-down guard
        return

    # 1) pick the document: explicit > fallback
    doc = target_doc

    if doc is None:
        # Backwards compatibility: fall back to _active_doc
        doc = getattr(main_window, "_active_doc", None)
        if callable(doc):
            doc = doc()

    if doc is None and hasattr(main_window, "mdi"):
        # Extra fallback: resolve from active subwindow if possible
        try:
            sw = main_window.mdi.activeSubWindow()
            if sw is not None:
                view = sw.widget()
                doc = getattr(view, "document", None)
        except Exception:
            pass

    if doc is None or getattr(doc, "image", None) is None:
        # Offer File > Open (the main window's prompt); once an image is open,
        # carry on with it.
        prompt = getattr(main_window, "_prompt_open_image", None)
        if callable(prompt):
            if not prompt("GraXpert"):
                return
            doc = getattr(main_window, "_active_doc", None)
            if callable(doc):
                doc = doc()
        if doc is None or getattr(doc, "image", None) is None:
            if not callable(prompt):
                from setiastro.saspro.widgets.action_prompt import offer_open_image
                offer_open_image(main_window, _tr("No Image"))
            return

    # 2) smoothing/denoise prompt — NON-MODAL. The dialog runs itself on OK
    #    (see _graxpert_run_from_dialog wired below); we retain a reference on
    #    main_window so it isn't garbage-collected while shown.
    op_dlg = GraXpertOperationDialog(main_window)
    if seed_preset:
        try:
            op_dlg.seed_from_preset(seed_preset)
        except Exception:
            pass

    op_dlg.accepted.connect(
        lambda mw=main_window, d=doc, dlg=op_dlg: _graxpert_run_from_dialog(mw, d, dlg)
    )

    main_window._graxpert_op_dialog = op_dlg  # retain against GC
    op_dlg.show()
    op_dlg.raise_()
    op_dlg.activateWindow()
    return


def _graxpert_run_from_dialog(main_window, doc, op_dlg):
    """Post-prompt GraXpert run — fired by the dialog's OK (non-modal path)."""
    operation, param, ai_version, use_gpu = op_dlg.result()

    # Drop the retained reference now that we've read the values.
    try:
        if getattr(main_window, "_graxpert_op_dialog", None) is op_dlg:
            main_window._graxpert_op_dialog = None
    except Exception:
        pass

    # 3) resolve GraXpert executable; not there -> offer to locate or get it
    exe = _resolve_graxpert_exec(main_window, interactive=True)
    if not exe:
        exe = _offer_graxpert_setup(main_window, _tr(
            "GraXpert was not run: no GraXpert program was selected. GraXpert is a "
            "separate program from graxpert.com."))
    elif not _graxpert_exe_found(exe):
        exe = _offer_graxpert_setup(main_window, _tr(
            "SASpro can't find the GraXpert program ({0}). GraXpert is a separate "
            "program from graxpert.com.").format(exe))
    if not exe:
        return

    # Persist the checkbox choice for next time
    try:
        if hasattr(main_window, "settings"):
            main_window.settings.setValue("graxpert/use_gpu", bool(use_gpu))
    except Exception:
        pass

    # 🔁 NEW: record this as a replayable headless-style command. The same
    # preset rides along with the run (replay_preset below), so a Retry on CPU
    # can re-record what actually ran and the edit's metadata carries it.
    preset = {
        "op": operation,           # "background" or "denoise"
        "gpu": bool(use_gpu),
    }
    if operation == "background":
        preset["smoothing"] = float(param)
    else:
        preset["strength"] = float(param)
        if ai_version:
            preset["ai_version"] = ai_version
    try:
        remember = getattr(main_window, "remember_last_headless_command", None)
        if remember is None:
            remember = getattr(main_window, "_remember_last_headless_command", None)

        if callable(remember):
            desc = "GraXpert Gradient Removal" if operation == "background" else "GraXpert Denoise"

            remember("graxpert", preset, description=desc)

            # Optional log entry, if you want:
            if hasattr(main_window, "_log"):
                try:
                    main_window._log(
                        f"[Replay] GraXpert preset stored from dialog: "
                        f"op={operation}, keys={list(preset.keys())}"
                    )
                except Exception:
                    pass
    except Exception:
        # Don't let replay bookkeeping break GraXpert itself
        pass

    # 4) write input to a temp working dir but KEEP THE SAME BASENAMES as v2
    workdir = tempfile.mkdtemp(prefix="saspro_graxpert_")
    input_basename = "input_image"
    input_path = os.path.join(workdir, f"{input_basename}.tif")
    try:
        _write_tiff_float32(doc.image, input_path)
    except Exception as e:
        QMessageBox.critical(main_window, "GraXpert", _tr("Failed to write temporary input:\n{0}").format(e))
        shutil.rmtree(workdir, ignore_errors=True)
        return

    # 5) build the exact v2 command (now with optional ai_version for denoise)
    command = _build_graxpert_cmd(
        exe,
        operation,
        input_path,
        smoothing=param if operation == "background" else None,
        strength=param if operation == "denoise" else None,
        ai_version=ai_version if operation == "denoise" else None,
        gpu=bool(use_gpu),
        batch_size=(4 if use_gpu else 1)
    )

    # Label + metadata for history/undo
    op_label = "GraXpert Denoise" if operation == "denoise" else "GraXpert Gradient Removal"
    meta_extras = {
        "graxpert_operation": operation,  # "denoise" | "background"
        "graxpert_param": float(param),
        "graxpert_ai_version": (ai_version or "latest") if operation == "denoise" else None,
        "graxpert_gpu": bool(use_gpu),
    }

    # 6) run and wait with a small log dialog
    output_basename = f"{input_basename}_GraXpert"
    _run_graxpert_command(
        main_window,
        command,
        output_basename,
        workdir,
        target_doc=doc,
        op_label=op_label,
        meta_extras=meta_extras,
        replay_preset=dict(preset),
    )


# ---------- helpers ----------
def _resolve_macos_app_bundle(path: str) -> str:
    """
    If path points to a .app bundle, resolve to the actual binary inside.
    e.g. /Applications/GraXpert.app -> /Applications/GraXpert.app/Contents/MacOS/GraXpert
    """
    if not path.endswith(".app"):
        return path
    # Try to derive binary name from bundle name
    bundle_name = os.path.splitext(os.path.basename(path))[0]
    binary = os.path.join(path, "Contents", "MacOS", bundle_name)
    if os.path.exists(binary):
        return binary
    # Fallback: scan Contents/MacOS/ and return the first executable
    macos_dir = os.path.join(path, "Contents", "MacOS")
    if os.path.isdir(macos_dir):
        for entry in os.listdir(macos_dir):
            candidate = os.path.join(macos_dir, entry)
            if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
                return candidate
    return path  # give up and return as-is


def _clean_tool_path(path) -> str:
    """A path as typed or pasted into Preferences: no quotes round it
    (Explorer's Copy as path), %VARS% and ~ expanded."""
    p = str(path or "").strip().strip('"').strip("'").strip()
    if not p:
        return ""
    return os.path.normpath(os.path.expandvars(os.path.expanduser(p)))


# The program's names: GraXpert.exe from the installer (3.x, .msi), and
# GraXpert-win64.exe, the 2.x download and the name the GraXpert README uses.
_GRAXPERT_WIN_NAMES = ("GraXpert.exe", "GraXpert-win64.exe")


def _graxpert_in_folder(folder: str) -> str | None:
    """The GraXpert program in a folder someone pointed at (a GraXpert
    install folder), or None."""
    sysname = platform.system()
    try:
        if sysname == "Windows":
            for name in _GRAXPERT_WIN_NAMES:
                p = os.path.join(folder, name)
                if os.path.isfile(p):
                    return p
            hits = sorted(glob.glob(os.path.join(folder, "GraXpert*.exe")))
            return hits[0] if hits else None
        if sysname == "Darwin":
            app = os.path.join(folder, "GraXpert.app")
            if os.path.isdir(app):
                p = _resolve_macos_app_bundle(app)
                return p if os.path.isfile(p) else None
        for p in sorted(glob.glob(os.path.join(folder, "GraXpert*"))):
            if os.path.isfile(p) and os.access(p, os.X_OK):
                return p
    except Exception:
        pass
    return None


def _find_graxpert_windows(near: str | None = None) -> str | None:
    """GraXpert on Windows, best guess first: beside a Preferences path that
    isn't there (its folder, a GraXpert folder in it: "C:\\Program Files\\
    GraXpert-win64.exe" finds C:\\Program Files\\GraXpert\\GraXpert.exe), on
    PATH, then where the GraXpert installer puts it (per user, per machine)."""
    if near:
        base = near if os.path.isdir(near) else os.path.dirname(near)
        if base and os.path.isdir(base):
            hit = _graxpert_in_folders(
                [base] + sorted(glob.glob(os.path.join(base, "GraXpert*"))))
            if hit:
                return hit
    for name in _GRAXPERT_WIN_NAMES:
        try:
            hit = shutil.which(name)
        except Exception:
            hit = None
        if hit:
            return hit
    local = os.environ.get("LOCALAPPDATA", "")
    folders = []
    for root in (os.path.join(local, "Programs") if local else "",
                 os.environ.get("ProgramFiles", ""),
                 os.environ.get("ProgramW6432", ""),
                 os.environ.get("ProgramFiles(x86)", "")):
        if root and os.path.isdir(root):
            folders += sorted(glob.glob(os.path.join(root, "GraXpert*")))
    return _graxpert_in_folders(folders)


def _graxpert_in_folders(folders) -> str | None:
    seen = set()
    for f in folders:
        key = os.path.normcase(os.path.abspath(f))
        if key in seen or not os.path.isdir(f):
            continue
        seen.add(key)
        hit = _graxpert_in_folder(f)
        if hit:
            return hit
    return None


def _resolve_graxpert_exec(main_window, interactive: bool = False,
                           headless: bool = False) -> str | None:
    """interactive: the GraXpert dialog's run, which offers its own fixes
    (_offer_graxpert_setup) when no program is picked here.
    headless: a preset / bundle / script run, which must not stop on a file
    picker; None when no program is known (the caller logs why)."""
    saved = None
    if hasattr(main_window, "settings"):
        try:
            saved = main_window.settings.value("paths/graxpert", type=str)
        except Exception:
            saved = None

    # Preferences > GraXpert executable: the program, or the folder it is in.
    path = _clean_tool_path(saved)
    if path:
        # macOS: auto-resolve .app bundles to the actual binary
        if platform.system() == "Darwin":
            path = _resolve_macos_app_bundle(path)
        if os.path.isdir(path):
            found = _graxpert_in_folder(path)
            if found:
                _ensure_exec_bit(found)
                return found
        elif os.path.isfile(path):
            _ensure_exec_bit(path)
            return path

    sysname = platform.system()
    default = Config.get_graxpert_default_path()

    if sysname == "Windows":
        # Not there (a mistyped path, an old program name, GraXpert installed
        # somewhere else): look beside what was typed, on PATH, and where the
        # GraXpert installer puts it. Found: run it, and Preferences shows it.
        found = _find_graxpert_windows(near=path)
        if found:
            if path and hasattr(main_window, "settings"):
                try:
                    main_window.settings.setValue("paths/graxpert", found)
                    msg = f"[GraXpert] Preferences path {path} not found; using {found}"
                    log = getattr(main_window, "_log", None)
                    log(msg) if callable(log) else print(msg)
                except Exception:
                    pass
            return found
        if path:
            return path          # the caller says it isn't there, and offers Locate
        return default if default else "GraXpert.exe"

    if sysname == "Darwin":
        if default and os.path.exists(default):
            resolved = _resolve_macos_app_bundle(default)
            if os.path.exists(resolved):
                _ensure_exec_bit(resolved)
                if hasattr(main_window, "settings"):
                    main_window.settings.setValue("paths/graxpert", resolved)
                return resolved
        if headless:
            return None
        return _pick_graxpert_path_and_store(main_window, interactive)

    if sysname == "Linux":
        if headless:
            return None
        return _pick_graxpert_path_and_store(main_window, interactive)

    QMessageBox.critical(main_window, "GraXpert", _tr("Unsupported operating system: {0}").format(sysname))
    return None

def _pick_graxpert_path_and_store(main_window, interactive: bool = False) -> str | None:
    path, _ = QFileDialog.getOpenFileName(
        main_window, _tr("Select the GraXpert program you installed (get it from graxpert.com)"))
    if not path:
        if interactive:
            return None      # the caller offers Locate / Download
        QMessageBox.warning(main_window, _tr("Cancelled"), _tr(
            "GraXpert was not run because no GraXpert program was selected. Install GraXpert "
            "from graxpert.com, then set its location in Settings > Preferences "
            "(GraXpert executable)."))
        return None
    try:
        _ensure_exec_bit(path)
    except Exception as e:
        QMessageBox.critical(main_window, "GraXpert", _tr("Failed to set execute permissions:\n{0}").format(e))
        return None
    if hasattr(main_window, "settings"):
        main_window.settings.setValue("paths/graxpert", path)
    return path


GRAXPERT_URL = "https://www.graxpert.com/"


def _graxpert_exe_found(exe: str) -> bool:
    """The program exists as a path, or (a bare name like GraXpert.exe) on PATH.
    On Windows a folder is not one (Preferences may name the install folder;
    _resolve_graxpert_exec looks inside it)."""
    try:
        if not exe:
            return False
        if platform.system() == "Windows":
            return os.path.isfile(exe) or shutil.which(exe) is not None
        return os.path.exists(exe) or shutil.which(exe) is not None
    except Exception:
        return True          # can't tell: let the launch decide


def _offer_graxpert_setup(main_window, text: str) -> str | None:
    """GraXpert isn't there: offer to locate it (stored as paths/graxpert, the
    key _resolve_graxpert_exec reads) or to download it. Returns the program
    to run now, or None."""
    from setiastro.saspro.widgets.action_prompt import Action, ask_action
    choice = ask_action(main_window, _tr("GraXpert Not Found"), text, [
        Action("locate", _tr("Locate GraXpert…"), "recommended",
               _tr("Pick the GraXpert program you installed. SASpro remembers it and "
                   "runs GraXpert.")),
        Action("get", _tr("Download GraXpert"), "neutral",
               _tr("Opens graxpert.com in your browser. Install GraXpert, then run it "
                   "again from SASpro.")),
    ])
    if choice == "locate":
        return _pick_graxpert_path_and_store(main_window, interactive=True)
    if choice == "get":
        from PyQt6.QtCore import QUrl
        from PyQt6.QtGui import QDesktopServices
        QDesktopServices.openUrl(QUrl(GRAXPERT_URL))
    return None


def _ensure_exec_bit(path: str) -> None:
    if platform.system() == "Windows":
        return
    try:
        st = os.stat(path)
        os.chmod(path, st.st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    except Exception:
        pass


def _write_tiff_float32(image, path: str, *, clip01: bool = True):
    """
    Always write a 32-bit floating-point TIFF for GraXpert.
    - Mono stays 2D; RGB stays HxWx3.
    - Values are clipped to [0,1] by default to avoid weird HDR ranges.
    """
    import numpy as np

    arr = np.asarray(image)
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[..., 0]

    # Convert to float32 in [0,1]
    if np.issubdtype(arr.dtype, np.floating):
        a32 = arr.astype(np.float32, copy=False)
        if clip01:
            a32 = np.clip(a32, 0.0, 1.0)
    elif np.issubdtype(arr.dtype, np.integer):
        # Scale integers to [0,1] float32
        maxv = np.float32(np.iinfo(arr.dtype).max)
        a32 = (arr.astype(np.float32) / maxv)
    else:
        a32 = arr.astype(np.float32)

    if clip01:
        a32 = np.clip(a32, 0.0, 1.0)

    # Prefer tifffile to guarantee float32 TIFFs
    try:
        import tifffile as tiff
        # Write a plain, contiguous, uncompressed float32 TIFF
        # (GraXpert doesn't need ImageJ tags; photometric=minisblack is fine)
        tiff.imwrite(
            path,
            a32,
            dtype=np.float32,
            photometric='minisblack' if a32.ndim == 2 else None,
            planarconfig='contig',
            compression=None,
            imagej=False,
        )
        return
    except Exception as e:
        e1 = e               # Python drops the except name at the block's end

    # Fallback: imageio (uses tifffile under the hood in many installs)
    try:
        import imageio.v3 as iio
        iio.imwrite(path, a32.astype(np.float32))
        return
    except Exception as e2:
        raise RuntimeError(
            "Could not write 32-bit TIFF for GraXpert. "
            "Please install 'tifffile' or 'imageio'.\n"
            f"tifffile error: {e1}\nimageio error: {e2}"
        )



# ---------- runner + dialog ----------
class _GraXpertThread(QThread):
    stdout_signal = pyqtSignal(str)
    finished_signal = pyqtSignal(int)

    def __init__(self, command: list[str], cwd: str | None = None, parent=None):
        super().__init__(parent)
        self.command = command
        self.cwd = cwd

    def run(self):
        env = os.environ.copy()
        for k in ("PYTHONHOME", "PYTHONPATH", "DYLD_LIBRARY_PATH",
                  "DYLD_FALLBACK_LIBRARY_PATH", "PYTHONEXECUTABLE"):
            env.pop(k, None)
        try:
            p = subprocess.Popen(
                self.command,
                cwd=self.cwd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,  # merge; avoids ResourceWarning + deadlocks
                text=True,
                universal_newlines=True,
                env=env,
                start_new_session=True
            )
            for line in iter(p.stdout.readline, ""):
                if not line:
                    break
                self.stdout_signal.emit(line.rstrip())
            try:
                p.stdout.close()
            except Exception:
                pass
            rc = p.wait()
        except Exception as e:
            self.stdout_signal.emit(str(e))
            rc = -1
        self.finished_signal.emit(rc)


def _run_graxpert_command(parent, command: list[str], output_basename: str,
                          working_dir: str, target_doc,
                          op_label: str | None = None,
                          meta_extras: dict | None = None,
                          replay_preset: dict | None = None):
    dlg = QDialog(parent)
    dlg.setWindowTitle(_tr("GraXpert Progress"))
    dlg.setMinimumSize(600, 420)
    lay = QVBoxLayout(dlg)
    log = QTextEdit(readOnly=True)
    lay.addWidget(log)
    btn_cancel = QPushButton(_tr("Cancel"))
    lay.addWidget(btn_cancel)

    thr = _GraXpertThread(command, cwd=working_dir)
    thr.stdout_signal.connect(lambda s: log.append(s))
    thr.finished_signal.connect(
        lambda code: _on_graxpert_finished(
            parent,
            code,
            output_basename,
            working_dir,
            target_doc,
            dlg,
            op_label,
            meta_extras,
            replay_preset,
            command=command,
        )
    )
    btn_cancel.clicked.connect(thr.terminate)

    thr.start()
    dlg.exec()



# ---------- finish: import EXACT base like v2, via legacy loader ----------
def _persist_output_file(src_path: str) -> str | None:
    """Optional: move/copy GraXpert output to an app cache we control."""
    try:
        from PyQt6.QtCore import QStandardPaths
        cache_root = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.CacheLocation)
    except Exception:
        cache_root = None
    try:
        base = os.path.join(cache_root or os.path.expanduser("~/.saspro_cache"), "graxpert")
        os.makedirs(base, exist_ok=True)
        dst = os.path.join(base, os.path.basename(src_path))
        # prefer move (cheaper); fall back to copy if cross-device issues
        try:
            shutil.move(src_path, dst)
        except Exception:
            shutil.copy2(src_path, dst)
        return dst
    except Exception:
        return None


def _on_graxpert_finished(parent,
                          return_code: int,
                          output_basename: str,
                          working_dir: str,
                          target_doc,
                          dlg,
                          op_label: str | None = None,
                          meta_extras: dict | None = None,
                          replay_preset: dict | None = None,
                          command: list[str] | None = None):
    try:
        dlg.close()
    except Exception:
        pass

    if return_code != 0 and command and not getattr(parent, "_graxpert_headless_running", False):
        # The dialog's run: offer the fixes SASpro can make, then run again.
        if _offer_graxpert_retry(parent, return_code, command, output_basename, working_dir,
                                 target_doc, dlg, op_label, meta_extras, replay_preset):
            return
        shutil.rmtree(working_dir, ignore_errors=True)
        return

    if return_code != 0:
        QMessageBox.critical(parent, "GraXpert", _tr(
            "GraXpert did not finish (exit code {0}). If GraXpert is not installed yet, get it "
            "from graxpert.com and point Settings > Preferences > GraXpert executable at it."
        ).format(return_code))
        shutil.rmtree(working_dir, ignore_errors=True)
        return

    # 1) find output file in the temp working dir
    output_file = _pick_exact_output(working_dir, output_basename)
    if not output_file:
        QMessageBox.critical(parent, "GraXpert", _tr("GraXpert output file not found."))
        shutil.rmtree(working_dir, ignore_errors=True)
        return

    # 2) read pixels (we *do not* want its header to replace ours)
    arr, header = None, None
    bit_depth = "32-bit floating point"
    is_mono = None
    out_meta = {}

    if _legacy_load_image is not None:
        try:
            out = _legacy_load_image(output_file, return_metadata=True)
            if out is None:
                raise ValueError("legacy loader returned None")
            if len(out) == 5:
                a, h, bit_depth, is_mono, out_meta = out
            elif len(out) == 4:
                a, h, bit_depth, is_mono = out
                out_meta = {}
            else:
                raise ValueError(f"unexpected loader return arity: {len(out)}")
            arr, header = a, h  # a may still be None; caught by the fallback below
        except Exception as e:
            if hasattr(parent, "_log"):
                try:
                    parent._log(f"[GraXpert] legacy loader failed on {output_file}: {e}")
                except Exception:
                    pass
            arr, header = None, None

    # Fallback: the legacy loader returns None (or raises) on some GraXpert
    # outputs — notably certain float TIFFs from Intel macOS builds. Read the
    # pixels directly so the result still imports.
    if arr is None:
        arr = _fallback_read_float01(output_file)
        header = None  # no trustworthy header from the fallback path
        if arr is not None and hasattr(parent, "_log"):
            try:
                parent._log(f"[GraXpert] recovered output via fallback reader: {output_file}")
            except Exception:
                pass

    # Still nothing → fail cleanly instead of crashing on .astype(None).
    if arr is None:
        QMessageBox.critical(
            parent,
            "GraXpert",
            _tr("GraXpert finished, but SASpro couldn't read its output image:\n"
            "{0}\n\n"
            "The file may be in a format the loader doesn't recognize. "
            "Make sure 'tifffile' and 'imageio' are installed, or check the "
            "GraXpert log above.").format(output_file)
        )
        shutil.rmtree(working_dir, ignore_errors=True)
        return

    # Normalize to clean float32 before handing off.
    arr = np.asarray(arr)
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[..., 0]
    if arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[..., :3]  # drop alpha if the loader tacked one on
    arr = arr.astype(np.float32, copy=False) if np.issubdtype(arr.dtype, np.floating) \
          else arr.astype(np.float32)
    if not np.all(np.isfinite(arr)):
        arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)
    if is_mono is None:
        is_mono = (arr.ndim == 2)
    # Decide how it appears in history/undo
    step_label = op_label or "GraXpert Gradient Removal"

    # 3) base metadata: START FROM EXISTING DOC METADATA
    base_meta = dict(getattr(target_doc, "metadata", {}) or {})

    # Keep original_header / wcs_header from the doc.
    # If you want to keep GraXpert's header for debugging, store separately:
    from astropy.io import fits as _fits_mod
    if header is not None and isinstance(header, _fits_mod.Header):
        base_meta.setdefault("graxpert_header", header)

    # Basic fields we do want to update
    base_meta["step_name"]   = step_label
    base_meta["description"] = step_label
    base_meta["bit_depth"]   = "32-bit floating point"
    if is_mono is not None:
        base_meta["is_mono"] = bool(is_mono)

    # Copy over any interesting fields from GraXpert's own metadata that are SAFE
    # but do NOT overwrite original_header / wcs_header.
    for k, v in (out_meta or {}).items():
        if k in ("original_header", "fits_header", "wcs_header"):
            continue
        base_meta.setdefault(k, v)

    # Operation-specific extras
    if meta_extras:
        # these are non-header fields like graxpert_operation, etc.
        base_meta.update(meta_extras)

    # Replay marker — base_meta was copied from the doc's live metadata
    # above, so scrub any stale replay keys the PREVIOUS tool left (Hard
    # Rule #1: a leaked command_id/preset would mislabel this edit), then
    # stamp graxpert's own explicitly. Both callers (dialog + headless drop)
    # thread replay_preset.
    for _k in ("command_id", "cid", "preset", "preset_dict"):
        base_meta.pop(_k, None)
    base_meta["command_id"] = "graxpert"
    if replay_preset:
        base_meta["preset"] = dict(replay_preset)

    # 4) apply to the target doc
    try:
        target_doc.apply_edit(
            arr,  # validated float32 above
            metadata=base_meta,
            step_name=step_label,
        )
    except Exception as e:
        QMessageBox.critical(parent, "GraXpert", _tr("Failed to apply result:\n{0}").format(e))
    finally:
        shutil.rmtree(working_dir, ignore_errors=True)


def _offer_graxpert_retry(parent, return_code, command, output_basename, working_dir,
                          target_doc, dlg, op_label, meta_extras, replay_preset) -> bool:
    """GraXpert failed on the dialog's run: offer to run it again on the CPU
    (Use GPU off, remembered as graxpert/use_gpu) or with another GraXpert
    program (paths/graxpert). True when a new run was started; it owns
    working_dir from then on."""
    from setiastro.saspro.widgets.action_prompt import Action, ask_action
    cmd = list(command)
    exe = cmd[0] if cmd else ""
    found = _graxpert_exe_found(exe)
    try:
        gi = cmd.index("-gpu")
        gpu_on = gi + 1 < len(cmd) and str(cmd[gi + 1]).lower() == "true"
    except ValueError:
        gi, gpu_on = -1, False

    actions = []
    if not found:
        text = _tr("GraXpert could not be started: SASpro can't find the GraXpert "
                   "program ({0}).").format(exe)
        actions.append(Action("locate", _tr("Locate GraXpert…"), "recommended",
                              _tr("Pick the GraXpert program you installed. SASpro remembers "
                                  "it and runs GraXpert again.")))
        actions.append(Action("get", _tr("Download GraXpert"), "neutral",
                              _tr("Opens graxpert.com in your browser.")))
    else:
        text = _tr("GraXpert stopped with an error (exit code {0}). Its log is under "
                   "Show details.").format(return_code)
        if gpu_on:
            actions.append(Action("cpu", _tr("Retry on CPU"), "recommended",
                                  _tr("Runs GraXpert again with Use GPU off, and keeps it off. "
                                      "Slower, but avoids GPU and driver errors.")))
        actions.append(Action("locate", _tr("Locate GraXpert…"),
                              "advanced" if actions else "recommended",
                              _tr("Pick a different GraXpert program (for example a newer "
                                  "install). SASpro remembers it and runs GraXpert again.")))

    details = ""
    try:
        box = dlg.findChild(QTextEdit)
        if box is not None:
            details = "\n".join(box.toPlainText().splitlines()[-40:])
    except Exception:
        details = ""

    choice = ask_action(parent, _tr("GraXpert Failed"), text, actions,
                        details=details, icon="error", cancel_label=_tr("Close"))
    if choice == "cpu":
        cmd[gi + 1] = "false"
        if "-batch_size" in cmd:
            bi = cmd.index("-batch_size")
            if bi + 1 < len(cmd):
                cmd[bi + 1] = "1"
        try:
            parent.settings.setValue("graxpert/use_gpu", False)
        except Exception:
            pass
        meta_extras = dict(meta_extras or {})
        meta_extras["graxpert_gpu"] = False
        if replay_preset:
            failed_preset = dict(replay_preset)
            replay_preset = dict(replay_preset)
            replay_preset["gpu"] = False
            if "batch_size" in replay_preset:
                replay_preset["batch_size"] = 1
            _remember_graxpert_rerun(parent, failed_preset, replay_preset, op_label)
    elif choice == "locate":
        new_exe = _pick_graxpert_path_and_store(parent, interactive=True)
        if not new_exe:
            return False
        cmd[0] = new_exe
    else:
        if choice == "get":
            from PyQt6.QtCore import QUrl
            from PyQt6.QtGui import QDesktopServices
            QDesktopServices.openUrl(QUrl(GRAXPERT_URL))
        return False

    _run_graxpert_command(parent, cmd, output_basename, working_dir, target_doc,
                          op_label=op_label, meta_extras=meta_extras,
                          replay_preset=replay_preset)
    return True


def _remember_graxpert_rerun(main_window, failed_preset: dict, preset: dict,
                             op_label: str | None) -> None:
    """Replay Last repeats the run that happened: after Retry on CPU, swap the
    entry the failed GPU run recorded for the CPU one (or just record it)."""
    try:
        hist = getattr(main_window, "_headless_history", None)
        if (isinstance(hist, list) and hist and isinstance(hist[-1], dict)
                and hist[-1].get("command_id") == "graxpert"
                and hist[-1].get("preset") == failed_preset):
            hist.pop()
        remember = (getattr(main_window, "remember_last_headless_command", None)
                    or getattr(main_window, "_remember_last_headless_command", None))
        if callable(remember):
            remember("graxpert", dict(preset), description=op_label or "GraXpert")
    except Exception:
        pass


def _pick_exact_output(folder: str, base: str) -> str | None:
    # exact filenames only, like v2 did
    exts = ("fits", "tif", "tiff", "png")
    for ext in exts:
        p = os.path.join(folder, f"{base}.{ext}")
        if os.path.exists(p):
            return p
        # also try case-variants just in case
        for q in glob.glob(os.path.join(folder, f"{base}.*")):
            if q.lower().endswith("." + ext):
                return q
    return None


def _fallback_read_float01(path: str) -> np.ndarray | None:
    """Basic loader: return float32 in [0,1], mono or RGB, without being too clever."""
    try:
        import imageio.v3 as iio
        arr = iio.imread(path)
    except Exception:
        try:
            import tifffile as tiff
            arr = tiff.imread(path)
        except Exception:
            try:
                from astropy.io import fits
                with fits.open(path, memmap=False) as hdul:
                    arr = hdul[0].data
            except Exception:
                try:
                    import cv2
                    arr = cv2.imread(path, cv2.IMREAD_UNCHANGED)
                    if arr is not None and arr.ndim == 3:
                        arr = arr[..., ::-1]  # BGR->RGB
                except Exception:
                    arr = None
    if arr is None:
        return None

    arr = np.asarray(arr)
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[..., 0]
    if arr.dtype.kind in "ui":
        scale = 65535.0 if arr.dtype.itemsize >= 2 else 255.0
        arr = arr.astype(np.float32) / scale
    else:
        arr = arr.astype(np.float32, copy=False)
        mx = float(arr.max()) if arr.size else 1.0
        if mx > 5.0:
            arr = arr / mx
    return arr