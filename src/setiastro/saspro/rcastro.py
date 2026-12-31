# src/setiastro/saspro/rcastro.py — RC-Astro CLI Integration
# =============================================================================
#
#  Integrates Russ Croman's rc-astro CLI tools:
#    • BlurXTerminator  (bxt) — AI deconvolution / sharpening
#    • StarXTerminator  (sxt) — AI star removal
#    • NoiseXTerminator (nxt) — AI noise reduction
#
#  Each product requires a separate license activated via:
#    rc-astro <product> --activate <email> <key>
#
#  Written by Franklin Marek  |  www.setiastro.com
#
# =============================================================================
from __future__ import annotations

import os
import re
import platform
import tempfile
import shutil
import numpy as np

from PyQt6.QtCore    import Qt, QThread, pyqtSignal, QSettings, QCoreApplication
from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QFormLayout, QLabel,
    QPushButton, QComboBox, QDoubleSpinBox, QSpinBox,
    QGroupBox, QSlider, QFileDialog, QMessageBox, QProgressBar,
    QWidget, QSizePolicy, QCheckBox, QRadioButton, QTabWidget, QTextEdit,
    QLineEdit, QApplication, QScrollArea,
)
from PyQt6.QtGui import QFont

from setiastro.saspro.widgets.image_utils import blend_with_mask, extract_mask_resized
from setiastro.saspro.widgets.factory_reset import (
    make_reset_button, snapshot_controls, restore_controls)
from setiastro.saspro.widgets.guide_hint import point_at


def _tr(text: str) -> str:
    return QCoreApplication.translate("RCAstro", text)


def _set_tip(text: str, *widgets) -> None:
    """One tooltip on a control and the labels that name it (None is skipped)."""
    for w in widgets:
        if w is not None:
            w.setToolTip(text)


# ── SetiAstro copyright header ────────────────────────────────────────────────
#
#   _____      __  _ ___         __
#  / ___/___  / /_(_)   |  _____/ /__________
#  \__ \/ _ \/ __/ / /| | / ___/ __/ ___/ __ \
# ___/ /  __/ /_/ / ___ |(__  ) /_/ /  / /_/ /
#/____/\___/\__/_/_/  |_/____/\__/_/   \____/
#
# =============================================================================

PRODUCT_LABELS = {
    "bxt": "BlurXTerminator",
    "sxt": "StarXTerminator",
    "nxt": "NoiseXTerminator",
}


def _release_ram_before_rcastro() -> None:
    """
    Free torch caches / trigger GC before the long rc-astro subprocess.

    Callers must drop their prep arrays (img / img_rgb) first — the input
    TIFF is already on disk. doc.image stays resident for undo/apply.
    """
    try:
        from setiastro.saspro.free_torch_memory import _free_torch_memory
        _free_torch_memory()
    except Exception:
        import gc
        gc.collect()


def _prefer_high_perf_gpu(exe_path: str) -> None:
    if platform.system() != "Windows" or not exe_path:
        return
    try:
        import winreg
        full = os.path.abspath(exe_path)
        with winreg.CreateKeyEx(
            winreg.HKEY_CURRENT_USER,
            r"Software\Microsoft\DirectX\UserGpuPreferences",
            0, winreg.KEY_SET_VALUE,
        ) as key:
            winreg.SetValueEx(key, full, 0, winreg.REG_SZ, "GpuPreference=2;")
    except Exception:
        pass

# ---------------------------------------------------------------------------
# --host support (rc-astro CLI schemaVersion >= 6)
#
# Russ Croman's rc-astro CLI 2.6.2 (schemaVersion 6) adds an optional --host
# flag so support can see which integration a machine is running. We discover
# the schemaVersion via a bare `rc-astro --no-banner --json` on startup /
# executable-path change, cache it in QSettings under rcastro/schema_version,
# and gate --host on version >= 6. Older CLIs reject --host as unknown.
# ---------------------------------------------------------------------------
def _saspro_host_tag() -> str:
    """
    Returns the short 'SASPro-<version>' tag passed via --host. Falls back to
    plain 'SASPro' if the version can't be resolved. Sanitization on the CLI
    side is documented as: printable ASCII only, ',', '(', ')' dropped,
    whitespace collapsed, length-capped -- so we don't need to be clever here.
    """
    try:
        from setiastro.saspro._generated.build_info import APP_VERSION as _v  # type: ignore
        v = str(_v).strip()
        if v:
            return f"SASPro-{v}"
    except Exception:
        pass
    return "SASPro"


# # === SASpro rcastro v5/lp v1 ===
def _probe_rcastro_json(exe: str) -> dict | None:
    """Runs `rc-astro --no-banner --json` and returns the parsed JSON as a
    dict, or None if it can't be obtained (older CLI, no exe, timeout,
    parse error). Called by _probe_schema_version and _probe_version so
    we only pay the subprocess cost once per probe cycle.
    """
    if not exe or not os.path.exists(exe):
        return None
    import subprocess, json as _json
    try:
        r = subprocess.run(
            [exe, "--no-banner", "--json"],
            capture_output=True, text=True, timeout=8,
        )
        out = (r.stdout or "").strip()
        if not out:
            return None
        i = out.find("{")
        if i < 0:
            return None
        return _json.loads(out[i:])
    except Exception:
        return None


def _ml_versions_for(products_json: list | None, key: str) -> list[str]:
    """Extract mlVersions for a given product key from the --json products
    list, formatted as printable strings that preserve floats (3.1 stays
    "3.1", 5 becomes "5"). Returns [] if not present.
    """
    if not products_json:
        return []
    for p in products_json:
        if not isinstance(p, dict):
            continue
        if p.get("key") == key:
            versions = p.get("mlVersions") or []
            out: list[str] = []
            for v in versions:
                if isinstance(v, bool):
                    continue
                if isinstance(v, (int, float)):
                    # Preserve floats; drop trailing .0 on whole numbers.
                    s = f"{v:g}"
                    out.append(s)
                elif isinstance(v, str) and v.strip():
                    out.append(v.strip())
            return out
    return []


def _probe_schema_version(exe: str):
    """
    Runs `rc-astro --no-banner --json` and returns the top-level schemaVersion
    as an int, or None if it can't be determined (older CLI, parse error, no
    exe, timeout, etc.). Cheap: no product, no work.
    """
    data = _probe_rcastro_json(exe)
    if not data:
        return None
    sv = data.get("schemaVersion")
    if isinstance(sv, bool):  # bool is a subclass of int; reject
        return None
    if isinstance(sv, int):
        return sv
    if isinstance(sv, str) and sv.strip().isdigit():
        return int(sv.strip())
    return None


def _host_args() -> list[str]:
    """
    Returns ['--host', '<tag>'] when the cached rc-astro schemaVersion is
    >= 6, else []. Appended to the end of every rc-astro invocation.
    """
    try:
        s = QSettings()
        sv = s.value("rcastro/schema_version", 0, type=int)
        if isinstance(sv, int) and sv >= 6:
            return ["--host", _saspro_host_tag()]
    except Exception:
        pass
    return []


def _detect_cli_uses_device_flag(exe: str) -> bool:
    """
    Returns True if this rc-astro binary uses --device (0.9.7+),
    False if it uses the old --engine flag (0.9.6 and earlier).
    Probes via --no-banner --help and looks for '--device' in the output.
    """
    if not exe or not os.path.exists(exe):
        return True  # assume new if unknown
    import subprocess
    try:
        r = subprocess.run(
            [exe, "--no-banner", "--help"],
            capture_output=True, text=True, timeout=8
        )
        out = (r.stdout or "") + (r.stderr or "")
        return "--device" in out
    except Exception:
        return True  # assume new on error


# ---------------------------------------------------------------------------
# Compute devices (CLI 0.9.7+ --device designators)
#
# The valid ids depend on the machine: 'auto', 'gpu' (ONLY on a single-GPU
# host), 'gpu0', 'gpu1', ... (one per GPU when there are several), 'cpu'. On a
# multi-GPU host the CLI rejects 'gpu' as ambiguous, and it never accepted the
# old provider names (dml/cuda/coreml). The bare `--json` products document we
# already fetch carries the host's list under "devices" (README-DEVS.md s.13);
# it is cached in rcastro/devices for the preset editor and headless runs.
# ---------------------------------------------------------------------------
_DEFAULT_DEVICE_IDS = ["auto", "gpu", "cpu"]


def _devices_from_json(data) -> list[dict]:
    """The 'devices' entries (dicts with an 'id') of an rc-astro --json document."""
    devs = data.get("devices") if isinstance(data, dict) else None
    if not isinstance(devs, list):
        return []
    return [d for d in devs if isinstance(d, dict) and str(d.get("id") or "").strip()]


def _cached_devices() -> list[dict]:
    try:
        import json as _json
        devs = _json.loads(str(QSettings().value("rcastro/devices", "") or "[]"))
        return _devices_from_json({"devices": devs})
    except Exception:
        return []


def _device_ids(devices: list[dict]) -> list[str]:
    return [str(d["id"]).strip() for d in devices]


def _resolve_device(token, ids: list[str]) -> str:
    """The --device value to pass. Pre-0.9.7 provider names become 'gpu'; a 'gpu'
    this host does not offer (several GPUs, or none) becomes 'auto', the CLI's
    first-ranked GPU, else CPU. Anything else is passed through unchanged."""
    t = str(token or "").strip().lower() or "auto"
    if t in ("dml", "cuda", "coreml"):
        t = "gpu"
    if t == "gpu" and ids and "gpu" not in ids:
        return "auto"
    return t


def _fill_device_combo(combo, devices: list[dict], current: str) -> str:
    """Rebuild an engine combo from the host's device list (names as item tooltips)
    and select `current`, resolved against it. Returns the selected id."""
    ids = _device_ids(devices) or list(_DEFAULT_DEVICE_IDS)
    sel = _resolve_device(current, _device_ids(devices))
    combo.blockSignals(True)
    try:
        combo.clear()
        combo.addItems(ids)
        for i, d in enumerate(devices):
            name = str(d.get("name") or "").strip()
            if name:
                combo.setItemData(i, name, Qt.ItemDataRole.ToolTipRole)
    finally:
        combo.blockSignals(False)
    i = combo.findText(sel)
    if i >= 0:
        combo.setCurrentIndex(i)
    else:
        combo.setCurrentText(sel)
    return sel


def _devices_summary(devices: list[dict]) -> str:
    """One line per GPU id with its card name, plus what 'auto' resolves to."""
    lines = []
    for d in devices:
        did, name = str(d.get("id") or ""), str(d.get("name") or "").strip()
        if d.get("kind") == "gpu" and name:
            lines.append(f"{did} — {name}")
    for d in devices:
        if d.get("kind") == "auto" and d.get("device"):
            name = str(d.get("name") or "").strip()
            lines.append(_tr("auto → {0}").format(
                f"{d['device']} ({name})" if name else str(d["device"])))
    return "\n".join(lines)
# ---------------------------------------------------------------------------
# Worker — runs any rc-astro subprocess, streams stdout+stderr
# ---------------------------------------------------------------------------

class _RCAstroWorker(QThread):
    output_signal   = pyqtSignal(str)   # one line of text
    finished_signal = pyqtSignal(int)   #sasprocess return code

    def __init__(self, command: list[str], cwd: str, parent=None):
        super().__init__(parent)
        self._command = command
        self._cwd     = cwd
        self._proc    = None

    def cancel(self):
        if self._proc:
            try:
                self._proc.terminate()
            except Exception:
                pass

    def run(self):
        import subprocess
        try:
            self._proc = subprocess.Popen(
                self._command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                cwd=self._cwd,
                text=True,
            )
            for line in self._proc.stdout:
                self.output_signal.emit(line.rstrip("\n"))
            self._proc.wait()
            self.finished_signal.emit(self._proc.returncode)
        except Exception as e:
            self.output_signal.emit(f"[Error launching process] {e}")
            self.finished_signal.emit(-1)


# ---------------------------------------------------------------------------
#sasprogress / log dialog
# ---------------------------------------------------------------------------

class _ProgressDialog(QDialog):
    def __init__(self, parent, title: str):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setModal(True)
        self.setMinimumWidth(560)
        self.setMinimumHeight(320)

        outer = QVBoxLayout(self)

        self.lbl_stage = QLabel(self.tr("Starting…"))
        outer.addWidget(self.lbl_stage)

        self.pbar = QProgressBar()
        self.pbar.setRange(0, 0)
        outer.addWidget(self.pbar)

        self.log = QTextEdit()
        self.log.setReadOnly(True)
        self.log.setMinimumHeight(200)
        self.log.setFont(QFont("Courier New", 9))
        outer.addWidget(self.log, 1)

        self.btn_cancel = QPushButton(self.tr("Cancel"))
        self.btn_cancel.clicked.connect(self._on_cancel_clicked)
        outer.addWidget(self.btn_cancel)

        self._cancel_fn = None   # set by caller to cancel the worker
        self._done = False       # set by mark_done(): the button now closes
        self.lines: list[str] = []   # the log as written (see _cli_error)

    def set_cancel_fn(self, fn):
        """Register the function to call when Cancel is clicked during processing."""
        self._cancel_fn = fn

    def _on_cancel_clicked(self):
        if self._done:
            self.accept()
        else:
            if self._cancel_fn:
                self._cancel_fn()

    def mark_done(self):
        """Switch Cancel -> Close and wire it to close the dialog."""
        self._done = True
        self.btn_cancel.setText(self.tr("Close"))

    def append(self, text: str):
        self.lines.append(text)
        self.log.append(text)
        self.log.ensureCursorVisible()

    def set_stage(self, stage: str):
        self.lbl_stage.setText(stage)

    def set_progress(self, done: int, total: int, stage: str = ""):
        self.pbar.setRange(0, max(total, 1))
        self.pbar.setValue(done)
        if stage:
            self.lbl_stage.setText(stage)


# ---------------------------------------------------------------------------
# rc-astro's own defaults for the amounts the sliders set (`rc-astro bxt --help`,
# `rc-astro nxt --help`, CLI 2.6.11): --sharpen-stars 0.50,
# --sharpen-nonstellar 0.50, every NXT --denoise* 0.90. Each of those flags
# takes 0 ("off") and is now always passed, and the sliders start at these
# values, so an untouched run is what it always was. Until 2026-12-03 a slider
# at 0 left its flag out, which ran the CLI default instead: settings and
# presets saved before then (no "zero_is_off" marker) still read 0 that way.
# ---------------------------------------------------------------------------
_BXT_CLI_SHARPEN = 0.50
_NXT_CLI_DENOISE = 0.90
_ZERO_IS_OFF_KEY = "rcastro/zero_is_off"


def _legacy_zero(v, cli_default: float, legacy: bool) -> float:
    """A 0 saved before zero_is_off meant 'CLI default' (the flag was left out)."""
    v = float(v)
    return cli_default if (legacy and v == 0.0) else v


# ---------------------------------------------------------------------------
# NXT denoises four bands: intensity and color, each high and low frequency.
# Every --denoise* option sets some of them, and rc-astro (2.6.11 at least)
# refuses two options that set the same band: "Conflicting denoise options".
# So Frequency mode sends High-freq/Low-freq OR the four per-band sliders,
# never both. 2.1.4 sent all six (a 0 no longer left its flag out), and every
# Frequency run failed.
# ---------------------------------------------------------------------------
_NXT_BANDS = {
    "--denoise":                     ("ih", "il", "ch", "cl"),
    "--denoise-intensity":           ("ih", "il"),
    "--denoise-color":               ("ch", "cl"),
    "--denoise-high-freq":           ("ih", "ch"),
    "--denoise-low-freq":            ("il", "cl"),
    "--denoise-intensity-high-freq": ("ih",),
    "--denoise-intensity-low-freq":  ("il",),
    "--denoise-color-high-freq":     ("ch",),
    "--denoise-color-low-freq":      ("cl",),
}
_NXT_BAND_FLAG = {"ih": "--denoise-intensity-high-freq",
                  "il": "--denoise-intensity-low-freq",
                  "ch": "--denoise-color-high-freq",
                  "cl": "--denoise-color-low-freq"}


def _nxt_split_guess(ihf, ilf, chf, clf) -> bool:
    """
    Settings and presets saved before the Separate checkbox: which set was
    meant? The four per-band sliders if any of them is off the CLI default,
    else High-freq/Low-freq. Before 2.1.4 a 0 left its flag out, so the four
    were in use exactly when they were set, and the loaders have already
    turned those zeros into the default.
    """
    d = int(round(_NXT_CLI_DENOISE * 100))
    return any(int(round(float(v))) != d for v in (ihf, ilf, chf, clf))


def _nxt_denoise_pairs(args: list) -> list:
    return [(args[i], args[i + 1]) for i in range(len(args) - 1)
            if args[i] in _NXT_BANDS]


def _nxt_overlapping(args: list) -> bool:
    """True when two --denoise* options in args set the same band."""
    bands = [b for f, _ in _nxt_denoise_pairs(args) for b in _NXT_BANDS[f]]
    return len(bands) != len(set(bands))


def _nxt_disjoint_args(args: list) -> list:
    """
    args with overlapping --denoise* options resolved band by band, the most
    specific option winning (a later one on a tie), and sent as per-band
    flags. Only for frozen args with no readable params to rebuild from.
    """
    if not _nxt_overlapping(args):
        return list(args)
    pairs = _nxt_denoise_pairs(args)
    out, i = [], 0
    while i < len(args):
        if args[i] in _NXT_BANDS and i + 1 < len(args):
            i += 2
            continue
        out.append(args[i])
        i += 1
    band = {}
    for f, v in sorted(pairs, key=lambda fv: -len(_NXT_BANDS[fv[0]])):
        for b in _NXT_BANDS[f]:
            band[b] = v
    for b in ("ih", "il", "ch", "cl"):
        if b in band:
            out += [_NXT_BAND_FLAG[b], band[b]]
    return out


# ---------------------------------------------------------------------------
# Options only newer models take. An older one stops with exit code 109, "The
# following argument was not expected". `rc-astro <product> --json --ml-version N`
# lists what a model takes; these are from CLI 2.7.0.
# ---------------------------------------------------------------------------
_BXT_LP_MIN_ML = 5.0      # --lp
_NXT_FULL_MIN_ML = 3.0    # --iterations, --frequency-scale, every --denoise* but --denoise
_NXT_ML3_FLAGS = ("--iterations", "--frequency-scale",
                  *(f for f in _NXT_BANDS if f != "--denoise"))


def _ml_at_least(ver, minimum: float) -> bool:
    """An unknown version (no list from the CLI) counts as the newest model."""
    try:
        return ver is None or float(ver) >= minimum
    except (TypeError, ValueError):
        return True


def _running_ml_version(panel) -> str | None:
    """The model a run will use. 'Latest' is the newest one the user's license
    covers (the CLI lists it first), so it can be an old model too."""
    return panel._selected_ml_version() or (
        panel._ml_versions[0] if panel._ml_versions else None)


def _cached_ml_versions(key: str) -> list[str]:
    """The model versions RC-Astro Tools last read from the CLI for a product."""
    try:
        import json as _json
        return list(_json.loads(str(QSettings().value(f"rcastro/{key}_ml_versions", "[]") or "[]")))
    except Exception:
        return []


def _saved_args_for_model(product: str, args: list, readable: bool) -> tuple[list, str]:
    """
    A preset's frozen args without the options its model refuses, and a log
    line naming them ('' when nothing was refused). Empty args mean: rebuild
    from the preset's readable params.
    """
    versions = _cached_ml_versions(product)
    ver = versions[0] if versions else None
    if "--ml-version" in args[:-1]:
        ver = args[args.index("--ml-version") + 1]
    if product == "nxt" and not _ml_at_least(ver, _NXT_FULL_MIN_ML):
        refused = [a for a in args if a in _NXT_ML3_FLAGS]
        if refused and readable:
            out = []
        else:
            out = [a for i, a in enumerate(args)
                   if a not in _NXT_ML3_FLAGS[:2]
                   and not (i and args[i - 1] in _NXT_ML3_FLAGS[:2])]
    elif product == "bxt" and not _ml_at_least(ver, _BXT_LP_MIN_ML):
        refused = [a for a in args if a == "--lp"]
        out = [a for a in args if a != "--lp"]
        # --lp kept the stars alone; without it the CLI would sharpen them at
        # its 0.50 default.
        if refused and "--sharpen-stars" not in out and "--correct-only" not in out:
            out += ["--sharpen-stars", "0.00"]
    else:
        return args, ""
    if not refused:
        return args, ""
    return out, f"Left out {', '.join(refused)}: the ML{ver} model does not take it.\n"


# ---------------------------------------------------------------------------
# Slider helper
# ---------------------------------------------------------------------------

def _form_slider(form: QFormLayout, label: str,
                 lo: float, hi: float, default: float,
                 decimals: int = 2, scale: int = 100, tip: str = "") -> QSlider:
    row = QWidget()
    h   = QHBoxLayout(row)
    h.setContentsMargins(0, 0, 0, 0); h.setSpacing(6)
    sld = QSlider(Qt.Orientation.Horizontal)
    sld.setRange(int(lo * scale), int(hi * scale))
    sld.setValue(int(default * scale))
    h.addWidget(sld, 1)
    val_lbl = QLabel(f"{default:.{decimals}f}")
    val_lbl.setFixedWidth(48)
    h.addWidget(val_lbl)
    sld.valueChanged.connect(
        lambda v, l=val_lbl, d=decimals, s=scale: l.setText(f"{v/s:.{d}f}"))
    form.addRow(label, row)
    if tip:
        _set_tip(tip, sld, val_lbl, form.labelForField(row))
    return sld


# ---------------------------------------------------------------------------
# BXT parameter panel
# ---------------------------------------------------------------------------

class _BXTPanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        form = QFormLayout(self)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)

        # Correct Only checkbox — disables star sharpening when checked
        self.chk_correct_only = QCheckBox(
            self.tr("Correct Only  (PSF aberration correction without any sharpening)")
        )
        self.chk_correct_only.setChecked(False)
        self.chk_correct_only.setToolTip(self.tr(
            "Only corrects star shapes distorted by the optics (aberrations), without "
            "sharpening: Sharpen Stars, Adjust Star Halos and Sharpen Nonstellar are all set to 0."
        ))
        form.addRow("", self.chk_correct_only)

        self.cmb_model = QComboBox()
        # # === SASpro rcastro v5/lp v1 ===: starts with legacy 2-item list; rebuilt by
        # set_ml_versions() once the --json probe has run.
        self.cmb_model.addItems([self.tr("Latest"), self.tr("AI2 (legacy)")])
        form.addRow(self.tr("Model:"), self.cmb_model)
        _set_tip(self.tr(
            "Which version of the BlurXTerminator AI model to use. Latest is recommended; pick "
            "an older one only to match earlier results. Needs RC-Astro CLI 0.9.8 or later."),
            self.cmb_model, form.labelForField(self.cmb_model))
        self._model_form   = form
        self._ml_supported = False
        self._ml_versions: list[str] = []   # populated by set_ml_versions
        self.set_ml_version_supported(False)

        # # === SASpro rcastro v5/lp v1 ===: lunar / planetary mode (--lp flag, BXT only).
        # Hidden by default; the parent dialog un-hides it once it has
        # confirmed the CLI supports --lp (via a --help grep).
        self.chk_lunar_planetary = QCheckBox(self.tr("Lunar / planetary mode"))
        self.chk_lunar_planetary.setChecked(False)
        self._lp_tip = self.tr(
            "For Moon and planet images: sharpens surface detail instead of stars. The star "
            "controls are turned off and Manual Nonstellar PSF is used (2.0 px if left at 0). "
            "Needs RC-Astro CLI 2.6.6 or later.")
        self.chk_lunar_planetary.setToolTip(self._lp_tip)
        form.addRow("", self.chk_lunar_planetary)
        self._lp_supported = False
        self.chk_lunar_planetary.setVisible(False)
        # Grey out star-related controls when LP is on (they're pinned to 0
        # by the CLI; leaving them enabled would confuse users who moved
        # the sliders and wondered why nothing changed).
        self.chk_lunar_planetary.toggled.connect(self._on_lp_toggled)
        self.cmb_model.currentIndexChanged.connect(self._on_model_changed)

        self.sld_ss  = _form_slider(form, self.tr("Sharpen Stars (0 – 0.7):"),
                                    0.0, 0.7, _BXT_CLI_SHARPEN, decimals=2, scale=100,
                                    tip=self.tr("How much BXT shrinks and tightens stars. "
                                                "Higher = smaller, sharper stars."))
        self.sld_ash = _form_slider(form, self.tr("Adjust Star Halos (−0.5 – 0.5):"),
                                    -0.5, 0.5, 0.0, decimals=2, scale=100,
                                    tip=self.tr("Changes the faint halos around stars: below 0 "
                                                "dims them, above 0 brightens them."))

        self.chk_auto_nsr = QCheckBox(self.tr("Auto-detect nonstellar PSF (recommended)"))
        self.chk_auto_nsr.setChecked(True)
        self.chk_auto_nsr.setToolTip(self.tr(
            "BXT measures the image's blur (PSF) from its stars. Turn off to set the blur "
            "size yourself with Manual Nonstellar PSF."))
        form.addRow("", self.chk_auto_nsr)

        self.sld_nsr = _form_slider(form, self.tr("Manual Nonstellar PSF (0 – 8 px):"),
                                    0.0, 8.0, 0.0, decimals=1, scale=10,
                                    tip=self.tr("Blur size (PSF) in pixels that BXT corrects in "
                                                "nebula and galaxy detail when auto-detect is "
                                                "off. Larger = assumes more blur."))
        self.sld_nsr.setEnabled(False)
        self.chk_auto_nsr.toggled.connect(
            lambda on: self.sld_nsr.setEnabled(not on))

        self.sld_sn  = _form_slider(form, self.tr("Sharpen Nonstellar (0 – 1):"),
                                    0.0, 1.0, _BXT_CLI_SHARPEN, decimals=2, scale=100,
                                    tip=self.tr("How strongly BXT sharpens nebula and galaxy "
                                                "detail (everything that is not a star). "
                                                "Higher = sharper."))

        note = QLabel(self.tr(
            "BXT handles linear / non-linear detection automatically.\n"
            "No pre-stretch needed — just run it on your linear or stretched image."))
        note.setWordWrap(True)
        note.setStyleSheet("color:#888; font-size:11px;")
        form.addRow("", note)

        # Wire Correct Only → disable/enable Sharpen Stars slider
        self.chk_correct_only.toggled.connect(self._on_correct_only_toggled)

    def set_ml_version_supported(self, supported: bool):
        self._ml_supported = supported
        self.cmb_model.setVisible(supported)
        lbl = self._model_form.labelForField(self.cmb_model)
        if lbl:
            lbl.setVisible(supported)
        if not supported:
            self.cmb_model.setCurrentIndex(0)

    def _on_correct_only_toggled(self, checked: bool):
        self.sld_ss.setEnabled(not checked)
        self.sld_ash.setEnabled(not checked)
        self.sld_sn.setEnabled(not checked)

    def _on_model_changed(self, *_):
        """Lunar / planetary mode is off and greyed out for a model without it."""
        ok = _ml_at_least(_running_ml_version(self), _BXT_LP_MIN_ML)
        if not ok:
            self.chk_lunar_planetary.setChecked(False)
        self.chk_lunar_planetary.setEnabled(ok)
        self.chk_lunar_planetary.setToolTip(
            self._lp_tip if ok else self.tr("Only ML5 and later models have this mode."))

    def _on_lp_toggled(self, checked: bool):
        # LP mode: no stars, so star sharpening + halo adjust + auto-PSF
        # are all invalid.  Nonstellar sharpening still applies (surface
        # detail is the whole point).
        self.sld_ss.setEnabled(not checked)
        self.sld_ash.setEnabled(not checked)
        self.chk_auto_nsr.setEnabled(not checked)
        # Nonstellar PSF slider becomes always-enabled in LP (auto is off);
        # outside LP it follows the auto-detect checkbox as before.
        if checked:
            self.sld_nsr.setEnabled(True)
        else:
            self.sld_nsr.setEnabled(not self.chk_auto_nsr.isChecked())

    def build_args(self) -> list[str]:
        # CLI ≥ 1.0.0 renamed:
        #   --no-auto-nonstellar-radius → --no-auto-nonstellar-psf
        #   --nonstellar-radius         → --nonstellar-diameter
        s = QSettings()
        uses_psf_flag = bool(s.value("rcastro/uses_nonstellar_psf_flag", False, type=bool))
        no_auto_flag = "--no-auto-nonstellar-psf" if uses_psf_flag else "--no-auto-nonstellar-radius"
        nsr_value_flag = "--nonstellar-diameter" if uses_psf_flag else "--nonstellar-radius"

        args: list[str] = []
        lp_on = (self._lp_supported and self.chk_lunar_planetary.isChecked()
                 and _ml_at_least(_running_ml_version(self), _BXT_LP_MIN_ML))

        if self.chk_correct_only.isChecked():
            # --correct-only pins ansp=true, ash/nsd/sn/ss=0 on the CLI side.
            # Passing any of those flags ourselves contradicts the mode's pins,
            # so emit the single flag and nothing else.
            args.append("--correct-only")
        else:
            # LP mode pins star-related flags to zero (no stars on the moon)
            # AND auto-PSF is meaningless (it estimates from stars).  Skip
            # all three; the nonstellar sharpening still applies to surface
            # detail and is the whole point of LP mode.
            if not lp_on:
                # Always passed: left out, the CLI would sharpen at its 0.50
                # default when the slider says 0 (off).
                ss = self.sld_ss.value() / 100.0
                args += ["--sharpen-stars", f"{ss:.2f}"]

                ash = self.sld_ash.value() / 100.0
                if abs(ash) > 0:
                    args += ["--adjust-star-halos", f"{ash:.2f}"]

                if not self.chk_auto_nsr.isChecked():
                    nsr = self.sld_nsr.value() / 10.0
                    args += [no_auto_flag,
                             nsr_value_flag, f"{nsr:.1f}"]
            else:
                # In LP mode always use manual nonstellar PSF (auto needs stars).
                # Fall back to a sensible default if the user hasn't picked one.
                nsr = self.sld_nsr.value() / 10.0
                if nsr <= 0.0:
                    nsr = 2.0  # reasonable starting point for planetary
                args += [no_auto_flag,
                         nsr_value_flag, f"{nsr:.1f}"]

            sn = self.sld_sn.value() / 100.0
            args += ["--sharpen-nonstellar", f"{sn:.2f}"]   # always: 0 = off (CLI default 0.50)

        # # === SASpro rcastro v5/lp v1 ===: dynamic ml-version + --lp
        if self._ml_supported:
            ver = self._selected_ml_version()
            if ver:
                args += ["--ml-version", ver]

        if lp_on:
            args.append("--lp")

        return args

    # # === SASpro rcastro v5/lp v1 ===
    def _selected_ml_version(self) -> str | None:
        """Return the ML-version string to pass to --ml-version, or None
        for the 'Latest' entry (which passes nothing so the CLI picks
        its own default). Handles both the legacy hardcoded combo and
        the dynamically-populated one."""
        idx = self.cmb_model.currentIndex()
        # New-style dynamic list: ["Latest (MLN)", "MLN", "MLM", ...]
        if self._ml_versions:
            if idx <= 0:
                return None  # "Latest"
            j = idx - 1  # skip the "Latest" row
            if 0 <= j < len(self._ml_versions):
                return self._ml_versions[j]
            return None
        # Legacy hardcoded list: ["Latest", "AI2 (legacy)"]
        return "2" if idx == 1 else None

    # # === SASpro rcastro v5/lp v1 ===
    def set_ml_versions(self, versions: list[str]):
        """Rebuild the model combo from a list like ["5", "4", "2"].
        Empty list falls back to the legacy hardcoded combo so nothing
        regresses when the CLI's --json doesn't yield anything usable."""
        self._ml_versions = list(versions or [])
        # Remember the current pick so we can restore it if possible
        prev = self._selected_ml_version()
        self.cmb_model.blockSignals(True)
        self.cmb_model.clear()
        if self._ml_versions:
            latest = self._ml_versions[0]
            self.cmb_model.addItem(self.tr("Latest (ML{0})").format(latest))
            for v in self._ml_versions:
                self.cmb_model.addItem(f"ML{v}")
            # Restore selection: match the version string if we can
            if prev is None:
                self.cmb_model.setCurrentIndex(0)
            else:
                try:
                    j = self._ml_versions.index(prev)
                    self.cmb_model.setCurrentIndex(j + 1)
                except ValueError:
                    self.cmb_model.setCurrentIndex(0)
        else:
            self.cmb_model.addItems([self.tr("Latest"), self.tr("AI2 (legacy)")])
            self.cmb_model.setCurrentIndex(1 if prev == "2" else 0)
        self.cmb_model.blockSignals(False)
        # The rebuild was silent, and the same row can now be another model.
        self._on_model_changed()

    # # === SASpro rcastro v5/lp v1 ===
    def set_lp_supported(self, supported: bool):
        """Show/hide the lunar/planetary checkbox based on CLI capability."""
        self._lp_supported = bool(supported)
        self.chk_lunar_planetary.setVisible(self._lp_supported)
        if not self._lp_supported:
            self.chk_lunar_planetary.setChecked(False)

    def save_settings(self, s: QSettings):
        s.setValue("rcastro/bxt_correct_only", self.chk_correct_only.isChecked())
        s.setValue("rcastro/bxt_ss",   self.sld_ss.value())
        s.setValue("rcastro/bxt_ash",  self.sld_ash.value())
        s.setValue("rcastro/bxt_auto", self.chk_auto_nsr.isChecked())
        s.setValue("rcastro/bxt_nsr",  self.sld_nsr.value())
        s.setValue("rcastro/bxt_sn",   self.sld_sn.value())
        # # === SASpro rcastro v5/lp v1 ===
        s.setValue("rcastro/bxt_ml_version", self.cmb_model.currentIndex())  # legacy
        _v = self._selected_ml_version()
        s.setValue("rcastro/bxt_ml_version_num", "" if _v is None else _v)
        s.setValue("rcastro/bxt_lunar_planetary", self.chk_lunar_planetary.isChecked())
        s.setValue(_ZERO_IS_OFF_KEY, True)

    def load_settings(self, s: QSettings):
        # Before zero_is_off, a saved 0 ran the CLI default (see _BXT_CLI_SHARPEN).
        legacy = not bool(s.value(_ZERO_IS_OFF_KEY, False, type=bool))
        _d = int(round(_BXT_CLI_SHARPEN * 100))
        self.chk_correct_only.setChecked(
            bool(s.value("rcastro/bxt_correct_only", False, type=bool)))
        self.sld_ss.setValue(int(_legacy_zero(s.value("rcastro/bxt_ss", _d), _d, legacy)))
        self.sld_ash.setValue(         int( s.value("rcastro/bxt_ash",  0)))
        self.chk_auto_nsr.setChecked( bool( s.value("rcastro/bxt_auto", True, type=bool)))
        self.sld_nsr.setValue(         int( s.value("rcastro/bxt_nsr",  0)))
        self.sld_sn.setValue(int(_legacy_zero(s.value("rcastro/bxt_sn", _d), _d, legacy)))
        # # === SASpro rcastro v5/lp v1 ===
        # Prefer new versioned key; fall back to old index-based key for
        # existing installs.
        _saved_ver = str(s.value("rcastro/bxt_ml_version_num", "") or "")
        if _saved_ver and self._ml_versions:
            try:
                j = self._ml_versions.index(_saved_ver)
                self.cmb_model.setCurrentIndex(j + 1)
            except ValueError:
                self.cmb_model.setCurrentIndex(0)
        elif _saved_ver == "2" and not self._ml_versions:
            self.cmb_model.setCurrentIndex(1)
        else:
            self.cmb_model.setCurrentIndex(int(s.value("rcastro/bxt_ml_version", 0)))
        self.chk_lunar_planetary.setChecked(
            bool(s.value("rcastro/bxt_lunar_planetary", False, type=bool)))
        # Sync enabled state after load
        self._on_model_changed()
        self._on_correct_only_toggled(self.chk_correct_only.isChecked())

# ---------------------------------------------------------------------------
# SXT parameter panel
# ---------------------------------------------------------------------------
class _SXTPanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        form = QFormLayout(self)

        self.chk_stars = QCheckBox(
            self.tr("Also write stars-only image  (original − starless)"))
        self.chk_stars.setChecked(True)
        self.chk_stars.setToolTip(self.tr(
            "After star removal, also opens the removed stars as a new image (original minus "
            "starless), named after the image with _stars."))
        form.addRow("", self.chk_stars)

        self.chk_unscreen = QCheckBox(self.tr(
            "Unscreen — recover star intensities lost to screening\n"
            "(requires stars-only output above)"))
        self.chk_unscreen.setChecked(False)
        self.chk_unscreen.setEnabled(False)
        self.chk_unscreen.setToolTip(self.tr(
            "Builds the stars-only image by unscreen instead of subtraction, so stars over "
            "bright nebula keep their full brightness. Use it if you add stars back with Screen "
            "blending."))
        self.chk_stars.toggled.connect(self.chk_unscreen.setEnabled)
        self.chk_unscreen.setEnabled(self.chk_stars.isChecked())
        form.addRow("", self.chk_unscreen)

        self.sld_overlap = _form_slider(
            form, self.tr("Tile Overlap (0 – 0.5):"),
            0.0, 0.5, 0.2, decimals=2, scale=100,
            tip=self.tr("How much neighboring tiles overlap, as a fraction of the tile "
                        "(0.20 = 20%). Higher = fewer seams, slower. Default 0.20.")
        )

        note = QLabel(self.tr(
            "The active image mask protects pixels in both the starless "
            "result and the optional stars-only output. "
            "Input values outside [0, 1] are clipped before processing."))
        note.setWordWrap(True)
        note.setStyleSheet("color:#888; font-size:11px;")
        form.addRow("", note)

    def build_args(self) -> list[str]:
        # --stars / --unscreen are deliberately NOT emitted anymore.
        # RC-Astro CLI 2.x renamed the stars output to a difference image
        # (<input>-sxt-difference[-unscreened].tif), which broke our old
        # <input>-sxt-stars.tif lookup. We now build the stars-only image
        # ourselves from (original, starless) in _compute_stars(); the
        # chk_stars / chk_unscreen checkboxes drive THAT, not the CLI.
        args: list[str] = []
        overlap = self.sld_overlap.value() / 100.0
        if abs(overlap - 0.2) > 0.005:
            args += ["--overlap", f"{overlap:.2f}"]
        return args

    def save_settings(self, s: QSettings):
        s.setValue("rcastro/sxt_stars",    self.chk_stars.isChecked())
        s.setValue("rcastro/sxt_unscreen", self.chk_unscreen.isChecked())
        s.setValue("rcastro/sxt_overlap",  self.sld_overlap.value())

    def load_settings(self, s: QSettings):
        self.chk_stars.setChecked(   bool(s.value("rcastro/sxt_stars",    True,  type=bool)))
        self.chk_unscreen.setChecked(bool(s.value("rcastro/sxt_unscreen", False, type=bool)))
        self.sld_overlap.setValue(    int(s.value("rcastro/sxt_overlap",  20)))

# ---------------------------------------------------------------------------
# NXT parameter panel
# ---------------------------------------------------------------------------
class _NXTPanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        # ── Mode selector ─────────────────────────────────────────────────────
        mode_box = QGroupBox(self.tr("Denoise Mode"))
        mode_h   = QHBoxLayout(mode_box)
        self.rb_simple = QRadioButton(self.tr("Simple"))
        self.rb_ic     = QRadioButton(self.tr("Intensity && Color"))
        self.rb_freq   = QRadioButton(self.tr("Frequency"))
        self.rb_simple.setChecked(True)
        self.rb_simple.setToolTip(self.tr("One Denoise amount for all noise."))
        self.rb_ic.setToolTip(self.tr(
            "Separate amounts for brightness (intensity) noise and color noise."))
        self.rb_freq.setToolTip(self.tr(
            "Separate amounts for fine and coarse noise, split at the Frequency Scale, for "
            "brightness and color."))
        for rb in (self.rb_simple, self.rb_ic, self.rb_freq):
            mode_h.addWidget(rb)
        mode_h.addStretch(1)
        outer.addWidget(mode_box)
        # ── Model version ─────────────────────────────────────────────────────
        model_row = QWidget()
        model_h   = QHBoxLayout(model_row)
        model_h.setContentsMargins(0, 0, 0, 0)
        self.lbl_model = QLabel(self.tr("Model:"))
        self.cmb_model = QComboBox()
        # # === SASpro rcastro v5/lp v1 ===: starts with legacy 2-item list; rebuilt by
        # set_ml_versions() once the --json probe has run.
        self.cmb_model.addItems([self.tr("Latest"), self.tr("AI2 (legacy)")])
        _set_tip(self.tr(
            "Which version of the NoiseXTerminator AI model to use. Latest is recommended; pick "
            "an older one only to match earlier results. Needs RC-Astro CLI 0.9.8 or later."),
            self.cmb_model, self.lbl_model)
        self._ml_versions: list[str] = []
        model_h.addWidget(self.lbl_model)
        model_h.addWidget(self.cmb_model)
        model_h.addStretch(1)
        outer.addWidget(model_row)
        self._model_row     = model_row
        self._ml_supported   = False
        self.cmb_model.currentIndexChanged.connect(self._on_model_changed)
        self.set_ml_version_supported(False)
        # ── Simple ────────────────────────────────────────────────────────────
        # The denoise sliders start at the CLI's 0.90 default; 0 is off.
        _dd = _NXT_CLI_DENOISE
        self._simple_box = QGroupBox(self.tr("Simple"))
        simple_form = QFormLayout(self._simple_box)
        self.sld_dn = _form_slider(simple_form, self.tr("Denoise (0–1):"), 0, 1, _dd,
                                   tip=self.tr("How much noise NXT removes. Higher = smoother, "
                                               "with more risk of losing fine detail."))
        outer.addWidget(self._simple_box)

        # ── Intensity & Color ─────────────────────────────────────────────────
        self._ic_box = QGroupBox(self.tr("Intensity && Color"))
        ic_form = QFormLayout(self._ic_box)
        self.sld_di = _form_slider(ic_form, self.tr("Denoise Intensity (0–1):"), 0, 1, _dd,
                                   tip=self.tr("Noise reduction for brightness (luminance) "
                                               "noise. Higher = smoother."))
        self.sld_dc = _form_slider(ic_form, self.tr("Denoise Color (0–1):"),     0, 1, _dd,
                                   tip=self.tr("Noise reduction for color noise (colored "
                                               "speckles). Higher = smoother color."))
        outer.addWidget(self._ic_box)

        # ── Frequency ─────────────────────────────────────────────────────────
        self._freq_box = QGroupBox(self.tr("Frequency"))
        freq_form = QFormLayout(self._freq_box)
        self.sld_hf  = _form_slider(freq_form, self.tr("High-freq (0–1):"),              0, 1, _dd,
                                    tip=self.tr("Noise reduction for fine-grained noise, "
                                                "smaller than the Frequency Scale."))
        self.sld_lf  = _form_slider(freq_form, self.tr("Low-freq (0–1):"),               0, 1, _dd,
                                    tip=self.tr("Noise reduction for coarse, blotchy noise, "
                                                "larger than the Frequency Scale."))
        # High-freq/Low-freq and the four sliders below set the same noise,
        # and RC-Astro refuses both at once (see _NXT_BANDS).
        self.chk_split = QCheckBox(self.tr("Separate intensity and color"))
        self.chk_split.setToolTip(self.tr(
            "Off: High-freq and Low-freq set brightness and color noise together.\n"
            "On: set them separately with the four sliders below.\n"
            "RC-Astro takes one set or the other, not both."))
        freq_form.addRow(self.chk_split)
        self._freq_form = freq_form
        self.sld_ihf = _form_slider(freq_form, self.tr("Intensity High-freq (0–1):"),    0, 1, _dd,
                                    tip=self.tr("Fine-grained noise reduction for brightness "
                                                "noise only."))
        self.sld_ilf = _form_slider(freq_form, self.tr("Intensity Low-freq (0–1):"),     0, 1, _dd,
                                    tip=self.tr("Coarse noise reduction for brightness noise only."))
        self.sld_chf = _form_slider(freq_form, self.tr("Color High-freq (0–1):"),        0, 1, _dd,
                                    tip=self.tr("Fine-grained noise reduction for color noise only."))
        self.sld_clf = _form_slider(freq_form, self.tr("Color Low-freq (0–1):"),         0, 1, _dd,
                                    tip=self.tr("Coarse noise reduction for color noise only."))

        fs_row = QWidget()
        fs_h   = QHBoxLayout(fs_row)
        fs_h.setContentsMargins(0, 0, 0, 0)
        fs_h.setSpacing(6)
        self.sld_fs  = QSlider(Qt.Orientation.Horizontal)
        self.sld_fs.setRange(10, 1000)
        self.sld_fs.setValue(50)
        self.lbl_fs  = QLabel("5.0")
        self.lbl_fs.setFixedWidth(48)
        self.sld_fs.valueChanged.connect(
            lambda v: self.lbl_fs.setText(f"{v/10.0:.1f}"))
        fs_h.addWidget(self.sld_fs, 1)
        fs_h.addWidget(self.lbl_fs)
        freq_form.addRow(self.tr("Frequency Scale (1–100 px):"), fs_row)
        _set_tip(self.tr(
            "Size in pixels that separates fine noise from coarse noise for the sliders "
            "above. Default 5 px."),
            self.sld_fs, self.lbl_fs, freq_form.labelForField(fs_row))
        outer.addWidget(self._freq_box)

        # ── Iterations (common to all modes) ──────────────────────────────────
        iter_row = QWidget()
        iter_h   = QHBoxLayout(iter_row)
        iter_h.setContentsMargins(0, 0, 0, 0)
        self.sp_iter = QDoubleSpinBox()
        self.sp_iter.setRange(1.0, 5.0)
        self.sp_iter.setSingleStep(0.5)
        self.sp_iter.setValue(2.0)
        self.sp_iter.setDecimals(1)
        iter_h.addWidget(self.sp_iter)
        iter_h.addStretch(1)
        iter_form = QFormLayout()
        iter_form.addRow(self.tr("Iterations (1–5):"), iter_row)
        self._lbl_iter = iter_form.labelForField(iter_row)
        self._iter_tip = self.tr("How many denoise passes NXT makes. More = stronger, slower. Default 2.")
        _set_tip(self._iter_tip, self.sp_iter, self._lbl_iter)
        outer.addLayout(iter_form)
        outer.addStretch(1)

        # ── Wire radio buttons ────────────────────────────────────────────────
        self.rb_simple.toggled.connect(self._update_mode)
        self.rb_ic.toggled.connect(self._update_mode)
        self.rb_freq.toggled.connect(self._update_mode)
        self.chk_split.toggled.connect(self._update_mode)
        self._update_mode()

    def _on_model_changed(self, *_):
        # Key on the model the item stands for, not its row: only the fallback
        # list has "AI2 (legacy)" at row 1; in the probed list row 1 is the
        # newest model. Models before ML3 have no Intensity/Color or
        # Frequency modes, and no Iterations.
        full = _ml_at_least(_running_ml_version(self), _NXT_FULL_MIN_ML)
        self.rb_ic.setEnabled(full)
        self.rb_freq.setEnabled(full)
        if not full:
            self.rb_simple.setChecked(True)
        self.sp_iter.setEnabled(full)
        self._lbl_iter.setEnabled(full)
        _set_tip(self._iter_tip if full else
                 self.tr("Only ML3 and later models have this setting."),
                 self.sp_iter, self._lbl_iter)

    def set_ml_version_supported(self, supported: bool):
        self._ml_supported = supported
        self._model_row.setVisible(supported)
        if not supported:
            self.cmb_model.setCurrentIndex(0)

    # # === SASpro rcastro v5/lp v1 ===
    def _selected_ml_version(self) -> str | None:
        idx = self.cmb_model.currentIndex()
        if self._ml_versions:
            if idx <= 0:
                return None
            j = idx - 1
            if 0 <= j < len(self._ml_versions):
                return self._ml_versions[j]
            return None
        return "2" if idx == 1 else None

    # # === SASpro rcastro v5/lp v1 ===
    def set_ml_versions(self, versions: list[str]):
        self._ml_versions = list(versions or [])
        prev = self._selected_ml_version()
        self.cmb_model.blockSignals(True)
        self.cmb_model.clear()
        if self._ml_versions:
            latest = self._ml_versions[0]
            self.cmb_model.addItem(self.tr("Latest (ML{0})").format(latest))
            for v in self._ml_versions:
                self.cmb_model.addItem(f"ML{v}")
            if prev is None:
                self.cmb_model.setCurrentIndex(0)
            else:
                try:
                    j = self._ml_versions.index(prev)
                    self.cmb_model.setCurrentIndex(j + 1)
                except ValueError:
                    self.cmb_model.setCurrentIndex(0)
        else:
            self.cmb_model.addItems([self.tr("Latest"), self.tr("AI2 (legacy)")])
            self.cmb_model.setCurrentIndex(1 if prev == "2" else 0)
        self.cmb_model.blockSignals(False)
        # The rebuild was silent, and the same row can now be another model.
        self._on_model_changed()

    def _update_mode(self):
        simple = self.rb_simple.isChecked()
        ic     = self.rb_ic.isChecked()
        freq   = self.rb_freq.isChecked()
        self._simple_box.setEnabled(simple)
        self._ic_box.setEnabled(ic)
        self._freq_box.setEnabled(freq)
        # Grey out the set that will not be sent, label and value included.
        split = self.chk_split.isChecked()
        for sld, on in ((self.sld_hf, not split), (self.sld_lf, not split),
                        (self.sld_ihf, split), (self.sld_ilf, split),
                        (self.sld_chf, split), (self.sld_clf, split)):
            row = sld.parentWidget()
            row.setEnabled(on)
            lbl = self._freq_form.labelForField(row)
            if lbl is not None:
                lbl.setEnabled(on)

    def _active_mode(self) -> str:
        if self.rb_ic.isChecked():
            return "ic"
        if self.rb_freq.isChecked():
            return "freq"
        return "simple"

    def build_args(self) -> list[str]:
        args: list[str] = []

        def _a(flag, val):
            # Always passed: left out, the CLI would denoise at its 0.90
            # default when the slider says 0 (off).
            args.append(flag)
            args.append(f"{val:.2f}")

        mode = self._active_mode()

        if mode == "simple":
            _a("--denoise", self.sld_dn.value() / 100.0)

        elif mode == "ic":
            _a("--denoise-intensity", self.sld_di.value() / 100.0)
            _a("--denoise-color",     self.sld_dc.value() / 100.0)

        elif mode == "freq":
            # One set or the other: RC-Astro refuses options that set the
            # same band (_NXT_BANDS).
            if self.chk_split.isChecked():
                _a("--denoise-intensity-high-freq", self.sld_ihf.value() / 100.0)
                _a("--denoise-intensity-low-freq",  self.sld_ilf.value() / 100.0)
                _a("--denoise-color-high-freq",     self.sld_chf.value() / 100.0)
                _a("--denoise-color-low-freq",      self.sld_clf.value() / 100.0)
            else:
                _a("--denoise-high-freq",           self.sld_hf.value()  / 100.0)
                _a("--denoise-low-freq",            self.sld_lf.value()  / 100.0)
            fs = self.sld_fs.value() / 10.0
            if abs(fs - 5.0) > 0.05:
                args += ["--frequency-scale", f"{fs:.1f}"]

        it = float(self.sp_iter.value())
        if abs(it - 2.0) > 0.05 and _ml_at_least(_running_ml_version(self), _NXT_FULL_MIN_ML):
            args += ["--iterations", f"{it:.1f}"]

        if self._ml_supported:
            # # === SASpro rcastro v5/lp v1 ===: dynamic ml-version selection
            ver = self._selected_ml_version()
            if ver:
                args += ["--ml-version", ver]

        return args

    def save_settings(self, s: QSettings):
        mode = self._active_mode()
        s.setValue("rcastro/nxt_mode", mode)
        for attr, key in [
            ("sld_dn",  "rcastro/nxt_dn"),  ("sld_di",  "rcastro/nxt_di"),
            ("sld_dc",  "rcastro/nxt_dc"),  ("sld_hf",  "rcastro/nxt_hf"),
            ("sld_lf",  "rcastro/nxt_lf"),  ("sld_ihf", "rcastro/nxt_ihf"),
            ("sld_ilf", "rcastro/nxt_ilf"), ("sld_chf", "rcastro/nxt_chf"),
            ("sld_clf", "rcastro/nxt_clf"), ("sld_fs",  "rcastro/nxt_fs"),
        ]:
            s.setValue(key, getattr(self, attr).value())
        s.setValue("rcastro/nxt_freq_split", self.chk_split.isChecked())
        s.setValue("rcastro/nxt_iter", self.sp_iter.value())
        # # === SASpro rcastro v5/lp v1 ===
        s.setValue("rcastro/nxt_ml_version", self.cmb_model.currentIndex())  # legacy
        _v = self._selected_ml_version()
        s.setValue("rcastro/nxt_ml_version_num", "" if _v is None else _v)
        s.setValue(_ZERO_IS_OFF_KEY, True)

    def load_settings(self, s: QSettings):
        # Before zero_is_off, a saved 0 ran the CLI default (see _NXT_CLI_DENOISE).
        legacy = not bool(s.value(_ZERO_IS_OFF_KEY, False, type=bool))
        _d = int(round(_NXT_CLI_DENOISE * 100))
        mode = str(s.value("rcastro/nxt_mode", "simple"))
        if mode == "ic":
            self.rb_ic.setChecked(True)
        elif mode == "freq":
            self.rb_freq.setChecked(True)
        else:
            self.rb_simple.setChecked(True)

        for attr, key, default in [
            ("sld_dn",  "rcastro/nxt_dn",  _d), ("sld_di",  "rcastro/nxt_di",  _d),
            ("sld_dc",  "rcastro/nxt_dc",  _d), ("sld_hf",  "rcastro/nxt_hf",  _d),
            ("sld_lf",  "rcastro/nxt_lf",  _d), ("sld_ihf", "rcastro/nxt_ihf", _d),
            ("sld_ilf", "rcastro/nxt_ilf", _d), ("sld_chf", "rcastro/nxt_chf", _d),
            ("sld_clf", "rcastro/nxt_clf", _d), ("sld_fs",  "rcastro/nxt_fs",  50),
        ]:
            v = s.value(key, default)
            if attr != "sld_fs":
                v = _legacy_zero(v, _d, legacy)
            getattr(self, attr).setValue(int(v))
        if s.contains("rcastro/nxt_freq_split"):
            split = bool(s.value("rcastro/nxt_freq_split", False, type=bool))
        else:
            split = _nxt_split_guess(self.sld_ihf.value(), self.sld_ilf.value(),
                                     self.sld_chf.value(), self.sld_clf.value())
        self.chk_split.setChecked(split)
        self.sp_iter.setValue(float(s.value("rcastro/nxt_iter", 2.0)))
        # # === SASpro rcastro v5/lp v1 ===
        _saved_ver = str(s.value("rcastro/nxt_ml_version_num", "") or "")
        if _saved_ver and self._ml_versions:
            try:
                j = self._ml_versions.index(_saved_ver)
                self.cmb_model.setCurrentIndex(j + 1)
            except ValueError:
                self.cmb_model.setCurrentIndex(0)
        elif _saved_ver == "2" and not self._ml_versions:
            self.cmb_model.setCurrentIndex(1)
        else:
            self.cmb_model.setCurrentIndex(int(s.value("rcastro/nxt_ml_version", 0)))
        self._on_model_changed()
        self._update_mode()

# ---------------------------------------------------------------------------
# Per-product license / activation panel
# ---------------------------------------------------------------------------

class _LicensePanel(QWidget):
    def __init__(self, product: str, get_exe_fn, parent=None):
        super().__init__(parent)
        self._product   = product
        self._get_exe   = get_exe_fn
        label           = PRODUCT_LABELS[product]

        form = QFormLayout(self)

        self.edit_email = QLineEdit()
        self.edit_email.setPlaceholderText("license@example.com")
        form.addRow(self.tr("Email:"), self.edit_email)
        _set_tip(self.tr("The email address your RC-Astro license was issued to."),
                 self.edit_email, form.labelForField(self.edit_email))

        key_row = QHBoxLayout()
        self.edit_key = QLineEdit()
        self.edit_key.setPlaceholderText("XXXX-XXXX-XXXX-XXXX")
        self.edit_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.btn_show = QPushButton(self.tr("Show"))
        self.btn_show.setCheckable(True)
        self.btn_show.setFixedWidth(54)
        self.btn_show.toggled.connect(self._toggle_show)
        key_row.addWidget(self.edit_key, 1)
        key_row.addWidget(self.btn_show)
        form.addRow(self.tr("License Key:"), key_row)
        _set_tip(self.tr("Your license key for {0}. Each RC-Astro product has its own key.").format(label),
                 self.edit_key, form.labelForField(key_row))

        btn_row = QHBoxLayout()
        self.btn_activate = QPushButton(self.tr("Activate {0}").format(label))
        self.btn_check    = QPushButton(self.tr("Check Status"))
        self.btn_activate.setToolTip(self.tr(
            "Activates {0} on this computer through rc-astro, using the email and key above. "
            "SASpro also remembers them.").format(label))
        self.btn_check.setToolTip(self.tr(
            "Asks rc-astro whether {0} is activated on this computer. The answer appears "
            "under Status.").format(label))
        self.btn_activate.clicked.connect(self._activate)
        self.btn_check.clicked.connect(self._check_status)
        btn_row.addWidget(self.btn_activate)
        btn_row.addWidget(self.btn_check)
        btn_row.addStretch(1)
        form.addRow("", btn_row)

        self.lbl_status = QLabel("")
        self.lbl_status.setWordWrap(True)
        self.lbl_status.setStyleSheet("font-size:11px; color:#aaa;")
        form.addRow(self.tr("Status:"), self.lbl_status)

        self._load()

    def _toggle_show(self, on: bool):
        self.edit_key.setEchoMode(
            QLineEdit.EchoMode.Normal if on else QLineEdit.EchoMode.Password)
        self.btn_show.setText(self.tr("Hide") if on else self.tr("Show"))

    def _save(self):
        s = QSettings()
        s.setValue(f"rcastro/{self._product}_email", self.edit_email.text().strip())
        s.setValue(f"rcastro/{self._product}_key",   self.edit_key.text().strip())

    def _load(self):
        s = QSettings()
        self.edit_email.setText(str(s.value(f"rcastro/{self._product}_email", "")))
        self.edit_key.setText(  str(s.value(f"rcastro/{self._product}_key",   "")))

    def _run_cli(self, extra_args: list[str], stage: str):
        exe = self._get_exe()
        if not exe or not os.path.exists(exe):
            msg = self.tr("Set the rc-astro program first: click Browse… at the top of this "
                          "window and select rc-astro (rc-astro.exe on Windows).")
            btn = getattr(self.window(), "btn_browse", None)
            if btn is not None:
                point_at(btn, msg)
            else:
                QMessageBox.warning(self, "RC-Astro", msg)
            return
        import subprocess
        self.lbl_status.setText(stage)
        QApplication.processEvents()
        try:
            cmd = [exe, "--no-banner", self._product] + extra_args + _host_args()
            r   = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            out = ((r.stdout or "") + (r.stderr or "")).strip()
            # strip ASCII-art banner lines
            lines = [l for l in out.splitlines()
                     if l.strip() and not l.strip()[0] in "/_\\|"]
            self.lbl_status.setText("\n".join(lines) or self.tr("Done."))
        except Exception as e:
            self.lbl_status.setText(self.tr("Error: {0}").format(e))

    def _activate(self):
        email = self.edit_email.text().strip()
        key   = self.edit_key.text().strip()
        if not email or not key:
            point_at(self.edit_key if email else self.edit_email, self.tr(
                "Type the email address your license was issued to and your {0} license key, "
                "then click Activate again.").format(PRODUCT_LABELS[self._product]))
            return
        self._save()
        self._run_cli(["--activate", email, key],
                      self.tr("Activating {0}…").format(PRODUCT_LABELS[self._product]))

    def _check_status(self):
        self._run_cli(["--license"], self.tr("Checking license status…"))

def _parse_cli_version(text: str):
    """Extract a (major, minor, patch) tuple from rc-astro --help output."""
    m = re.search(r'version\s+(\d+)\.(\d+)\.(\d+)', text, re.IGNORECASE)
    if not m:
        m = re.search(r'\b(\d+)\.(\d+)\.(\d+)\b', text)
    if not m:
        return None
    return tuple(int(g) for g in m.groups())
# ---------------------------------------------------------------------------
# Main RC-Astro dialog
# ---------------------------------------------------------------------------

class RCAstroDialog(QDialog):
    def __init__(self, parent, doc=None, doc_manager=None,
                 list_open_docs_fn=None, rcastro_icon=None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("RC-Astro Tools"))
        self.setWindowFlag(Qt.WindowType.Window, True)
        if platform.system() == "Darwin":
            self.setWindowFlag(Qt.WindowType.Tool, True)
        self.setWindowModality(Qt.WindowModality.NonModal)
        self.setModal(False)
        self.setMinimumWidth(640)

        if rcastro_icon:
            self.setWindowIcon(rcastro_icon)

        self._doc  = doc
        self._main = parent
        self._worker: _RCAstroWorker | None = None

        # Follow the active view: Run processes the image active when it is
        # pressed, not the one active when this dialog was first opened.
        # Reopening from the menu only raises this dialog.
        self._follow_conn = None
        if hasattr(self._main, "currentDocumentChanged"):
            try:
                self._main.currentDocumentChanged.connect(self._on_active_doc_changed)
                self._follow_conn = True
            except Exception:
                self._follow_conn = None

        try:
            self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        except Exception:
            pass

        self._build_ui()
        # Factory state, before saved settings load. The licence tabs (email,
        # key) are account data, not settings.
        self._factory = snapshot_controls(
            self, exclude=(self._lic_bxt, self._lic_sxt, self._lic_nxt))
        self._load_settings()

    def _reset_to_factory(self):
        w = self._worker
        try:
            if w is not None and w.isRunning():
                return
        except RuntimeError:
            pass
        restore_controls(self._factory)
        # The engine combo is editable, so the restore set only its text;
        # select the matching item too, as _load_settings does.
        i = self.cmb_engine.findText(self.cmb_engine.currentText())
        if i >= 0:
            self.cmb_engine.setCurrentIndex(i)

    # ── Build UI ──────────────────────────────────────────────────────────────

    def _build_ui(self):
        root = QVBoxLayout(self)

        # ── Executable row ────────────────────────────────────────────────────
        exe_box  = QGroupBox(self.tr("RC-Astro Executable"))
        exe_form = QFormLayout(exe_box)

        exe_row = QHBoxLayout()
        self.edit_exe = QLineEdit()
        self.edit_exe.setReadOnly(True)
        self.edit_exe.setPlaceholderText(self.tr("Path to rc-astro  (.exe on Windows)"))
        self.btn_browse = QPushButton(self.tr("Browse…"))
        self.btn_browse.clicked.connect(self._browse_exe)
        exe_row.addWidget(self.edit_exe, 1)
        exe_row.addWidget(self.btn_browse)
        exe_form.addRow(self.tr("Executable:"), exe_row)
        _set_tip(self.tr(
            "Where the rc-astro program is (rc-astro.exe on Windows). It comes with RC-Astro's "
            "command-line tools, installed separately from SASpro. Click Browse… to set it."),
            self.edit_exe, exe_form.labelForField(exe_row))
        self.btn_browse.setToolTip(self.tr(
            "Choose the rc-astro program (rc-astro.exe on Windows). SASpro reads its version and "
            "the models and devices it offers, and remembers the path."))

        self.lbl_version = QLabel("")
        self.lbl_version.setStyleSheet("color:#888; font-size:11px;")
        exe_form.addRow("", self.lbl_version)

        dl_row = QHBoxLayout()
        self.btn_dl_models = QPushButton(self.tr("Download All Models"))
        self.btn_dl_models.setToolTip(self.tr(
            "Downloads model weights for every activated product.\n"
            "Requires an internet connection."))
        self.btn_dl_models.clicked.connect(self._download_models)
        dl_row.addWidget(self.btn_dl_models)

        self.btn_update = QPushButton(self.tr("Upgrade RC-Astro CLI"))
        self.btn_update.setToolTip(self.tr(
            "Downloads and installs the latest RC-Astro CLI version.\n"
            "Requires an internet connection."))
        self.btn_update.clicked.connect(self._upgrade_cli)
        dl_row.addWidget(self.btn_update)

        dl_row.addStretch(1)
        exe_form.addRow("", dl_row)

        root.addWidget(exe_box)

        # ── Tabs: BXT / SXT / NXT / Licenses ─────────────────────────────────
        self.tabs = QTabWidget()

        def _scroll(w: QWidget) -> QScrollArea:
            sa = QScrollArea()
            sa.setWidgetResizable(True)
            sa.setWidget(w)
            return sa

        self.bxt_panel = _BXTPanel()
        self.sxt_panel = _SXTPanel()
        self.nxt_panel = _NXTPanel()
        self.tabs.addTab(_scroll(self.bxt_panel), "BlurXTerminator")
        self.tabs.addTab(_scroll(self.sxt_panel), "StarXTerminator")
        self.tabs.addTab(_scroll(self.nxt_panel), "NoiseXTerminator")

        # Licenses tab — one sub-tab per product
        lic_outer = QWidget()
        lic_v     = QVBoxLayout(lic_outer)
        lic_tabs  = QTabWidget()
        for prod in ("bxt", "sxt", "nxt"):
            panel = _LicensePanel(prod, self._get_exe)
            setattr(self, f"_lic_{prod}", panel)
            lic_tabs.addTab(panel, PRODUCT_LABELS[prod])
        lic_v.addWidget(lic_tabs)
        self.tabs.addTab(lic_outer, self.tr("Licenses / Activation"))

        root.addWidget(self.tabs, 1)

        # ── Common options ────────────────────────────────────────────────────
        common_box  = QGroupBox(self.tr("Common Options"))
        common_form = QFormLayout(common_box)

        eng_row = QHBoxLayout()
        self.cmb_engine = QComboBox()
        self.cmb_engine.addItems(["auto", "gpu", "cpu"])
        self.cmb_engine.setEditable(True)
        eng_row.addWidget(self.cmb_engine)
        self.btn_list_devices = QPushButton(self.tr("List Devices"))
        self.btn_list_devices.setToolTip(self.tr(
            "Asks rc-astro which GPUs and CPU it can use on this computer and lists them below."))
        self.btn_list_devices.clicked.connect(self._list_devices)
        eng_row.addWidget(self.btn_list_devices)
        eng_row.addStretch(1)
        common_form.addRow(self.tr("Compute Device:"), eng_row)
        _set_tip(self.tr(
            "Where rc-astro runs: auto picks the best device, gpu uses the graphics card, cpu the "
            "processor (slow but always works). With several GPUs pick gpu0, gpu1 and so on; "
            "List Devices shows them."),
            self.cmb_engine, common_form.labelForField(eng_row))

        self.lbl_devices = QLabel("")
        self.lbl_devices.setWordWrap(True)
        self.lbl_devices.setStyleSheet("color:#aaa; font-size:11px;")
        common_form.addRow("", self.lbl_devices)

        self.chk_overwrite = QCheckBox(self.tr("Overwrite existing output files"))
        self.chk_overwrite.setChecked(True)
        self.chk_overwrite.setToolTip(self.tr(
            "Lets rc-astro replace an existing output file of the same name. Each run writes "
            "to a new temporary folder, so leave this on."))
        common_form.addRow("", self.chk_overwrite)
        self.chk_high_perf_gpu = QCheckBox(self.tr("Prefer high-performance GPU (NVIDIA)"))
        self.chk_high_perf_gpu.setChecked(True)
        self.chk_high_perf_gpu.setToolTip(self.tr(
            "On hybrid-GPU Windows laptops, DirectML defaults to the Intel\n"
            "integrated GPU. This tells Windows to run rc-astro on the\n"
            "discrete NVIDIA GPU instead. No effect on macOS/Linux or\n"
            "single-GPU systems."))
        common_form.addRow("", self.chk_high_perf_gpu)

        self.cmb_engine.currentTextChanged.connect(self._update_gpu_pref_visibility)
        self._update_gpu_pref_visibility(self.cmb_engine.currentText())
        root.addWidget(common_box)

        # ── Run / Close ───────────────────────────────────────────────────────
        btn_row = QHBoxLayout()
        self.btn_run = QPushButton(self.tr("▶  Run"))
        self.btn_run.setToolTip(self.tr(
            "Runs the product whose tab is open (BlurXTerminator, StarXTerminator or "
            "NoiseXTerminator) on the active image (the image window you clicked last). "
            "The result replaces it; Ctrl+Z undoes it."))
        self.btn_run.setStyleSheet("font-weight:bold; padding:6px 22px;")
        self.btn_run.clicked.connect(self._run)
        btn_close = QPushButton(self.tr("Close"))
        btn_close.clicked.connect(self.close)
        btn_reset = make_reset_button(self)
        btn_reset.clicked.connect(self._reset_to_factory)
        btn_row.addWidget(self.btn_run)
        btn_row.addStretch(1)
        btn_row.addWidget(btn_reset)
        btn_row.addWidget(btn_close)
        root.addLayout(btn_row)

        # --- preset drag handle (grip), pinned lower-left ---
        try:
            from PyQt6.QtGui import QIcon
            from setiastro.saspro.shortcuts import PresetDragHandle
            try:
                from setiastro.saspro.resources import rcastro_path
                _grip_icon = QIcon(rcastro_path)
            except Exception:
                _grip_icon = QIcon()
            drag_row = QHBoxLayout()
            drag_row.setContentsMargins(0, 0, 0, 0)
            self.preset_drag_handle = PresetDragHandle(
                "rcastro", self.get_preset, icon=_grip_icon,
                tooltip=self.tr(
                    "Drag to the canvas to create an RC-Astro shortcut for the ACTIVE tab's "
                    "product and settings.\nDrop directly on an image to apply them headlessly."),
                parent=self,
            )
            drag_row.addWidget(self.preset_drag_handle)
            drag_row.addStretch(1)   # push grip hard to the LEFT edge
            root.addLayout(drag_row)
        except Exception:
            pass

        foot = QLabel("Franklin Marek  |  www.setiastro.com")
        foot.setAlignment(Qt.AlignmentFlag.AlignCenter)
        foot.setStyleSheet("color:#444; font-size:10px;")
        root.addWidget(foot)

    # ── Helpers ───────────────────────────────────────────────────────────────
    def _list_devices(self):
        exe = self._get_exe()
        if not exe or not os.path.exists(exe):
            self._point_at_browse()
            return
        s = QSettings()
        if not bool(s.value("rcastro/uses_device_flag", True, type=bool)):
            self.lbl_devices.setText(self.tr(
                "Device listing requires RC-Astro CLI 0.9.7 or later. "
                "Please upgrade using the button above."))
            return
        import subprocess
        self.lbl_devices.setText(self.tr("Querying devices…"))
        QApplication.processEvents()
        QApplication.processEvents()
        try:
            r = subprocess.run(
                [exe, "--no-banner", "--device"] + _host_args(),
                capture_output=True, text=True, timeout=10
            )
            out = ((r.stdout or "") + (r.stderr or "")).strip()
            # Filter out banner art lines and empty lines
            lines = [
                l for l in out.splitlines()
                if l.strip() and l.strip()[0] not in "/_\\|"
            ]
            # Drop the "Select a device with..." trailing instruction line
            lines = [l for l in lines if not l.strip().lower().startswith("select a device")]
            self.lbl_devices.setText("\n".join(lines) or self.tr("No device info returned."))
        except Exception as e:
            self.lbl_devices.setText(self.tr("Error: {0}").format(e))

    def _show_license_status(self, product: str):
        """A run failed: open the product's Licenses / Activation tab and ask
        rc-astro for its license status (that tab's Check Status)."""
        panel = getattr(self, f"_lic_{product}", None)
        if panel is None:
            return
        for tw in self.findChildren(QTabWidget):
            w = panel
            while w is not None and w is not self:
                i = tw.indexOf(w)
                if i >= 0:
                    tw.setCurrentIndex(i)
                    break
                w = w.parentWidget()
        self.raise_()
        self.activateWindow()
        from PyQt6.QtCore import QTimer
        QTimer.singleShot(0, panel._check_status)

    def _point_at_browse(self):
        """rc-astro is not set: take the user to Browse…."""
        point_at(self.btn_browse, self.tr(
            "Set the rc-astro program first: click Browse… and select rc-astro "
            "(rc-astro.exe on Windows) from your RC-Astro command-line tools."))

    def _device_flag(self) -> str:
        """Returns '--device' for 0.9.7+ or '--engine' for older CLI."""
        s = QSettings()
        uses_device = bool(s.value("rcastro/uses_device_flag", True, type=bool))
        return "--device" if uses_device else "--engine"

    def _update_gpu_pref_visibility(self, engine: str):
        self.chk_high_perf_gpu.setVisible(str(engine).strip().lower() != "cpu")

    def _upgrade_cli(self):
        exe = self._get_exe()
        if not exe or not os.path.exists(exe):
            self._point_at_browse()
            return
        dlg = _ProgressDialog(self, self.tr("Upgrade RC-Astro CLI"))
        dlg.set_stage(self.tr("Connecting…"))
        cmd = [exe, "update", "--install"] + _host_args()
        worker = _RCAstroWorker(cmd, os.path.dirname(exe) or os.getcwd())
        dlg.set_cancel_fn(worker.cancel)
        worker.output_signal.connect(dlg.append)
        def _on_finish(rc: int):
            if rc == 0:
                dlg.set_stage(self.tr("Upgrade complete."))
                self._probe_version(exe)  # refresh version label
            else:
                dlg.set_stage(self.tr("Upgrade failed (code {0}).").format(rc))
            dlg.mark_done()
        worker.finished_signal.connect(_on_finish)
        worker.start()
        dlg.exec()

    def _get_exe(self) -> str:
        return self.edit_exe.text().strip()

    def _browse_exe(self):
        if platform.system() == "Windows":
            filt = "Executable Files (*.exe);;All Files (*)"
        else:
            filt = "All Files (*)"
        fn, _ = QFileDialog.getOpenFileName(
            self, self.tr("Select rc-astro Executable"), "", filt)
        if not fn:
            return
        self.edit_exe.setText(fn)
        s = QSettings()
        s.setValue("rcastro/exe_path", fn)
        s.setValue("rcastro/uses_device_flag", bool(_detect_cli_uses_device_flag(fn)))
        self._probe_version(fn)

    def _probe_version(self, exe: str):
        import subprocess
        # Refresh cached rc-astro schemaVersion first so subsequent invocations
        # (including the --help probe below, if we ever want to attach --host
        # to it) can gate on it. Value is 0 when unknown / older CLI.
        try:
            sv = _probe_schema_version(exe)
            QSettings().setValue("rcastro/schema_version", int(sv) if isinstance(sv, int) else 0)
        except Exception:
            QSettings().setValue("rcastro/schema_version", 0)
        try:
            r = subprocess.run(
                [exe, "--no-banner", "--help"] + _host_args(),
                capture_output=True, text=True, timeout=8)
            out = (r.stdout or "") + (r.stderr or "")
            # Update device-flag detection while we have the help output
            s = QSettings()
            s.setValue("rcastro/uses_device_flag", bool("--device" in out))

            ver = _parse_cli_version(out)
            supports_ml2 = bool(ver and ver >= (0, 9, 8))
            s.setValue("rcastro/supports_ml_version", supports_ml2)
            self.bxt_panel.set_ml_version_supported(supports_ml2)
            self.nxt_panel.set_ml_version_supported(supports_ml2)

            # CLI ≥ 1.0.0 renamed --no-auto-nonstellar-radius to --no-auto-nonstellar-psf
            uses_nonstellar_psf = bool(ver and ver >= (1, 0, 0))
            s.setValue("rcastro/uses_nonstellar_psf_flag", uses_nonstellar_psf)

            # # === SASpro rcastro v5/lp v1 ===: pull mlVersions per product from --json and
            # rebuild the model combos.  Falls back gracefully if --json is
            # absent (older CLI): both panels keep their legacy 2-item combo.
            try:
                data = _probe_rcastro_json(exe)
                # This host's compute devices: gpu0/gpu1/... when it has several GPUs.
                devices = _devices_from_json(data)
                if devices:
                    import json as _json
                    s.setValue("rcastro/devices", _json.dumps(devices))
                    _fill_device_combo(self.cmb_engine, devices, self.cmb_engine.currentText())
                    self.lbl_devices.setText(_devices_summary(devices))
                products = (data or {}).get("products") if isinstance(data, dict) else None
                bxt_versions = _ml_versions_for(products, "bxt")
                nxt_versions = _ml_versions_for(products, "nxt")
                self.bxt_panel.set_ml_versions(bxt_versions)
                self.nxt_panel.set_ml_versions(nxt_versions)
                # Re-apply saved selections now that combos have their real items
                self.bxt_panel.load_settings(s)
                self.nxt_panel.load_settings(s)
                # Cache probe results for RCAstroPresetDialog to read (avoids
                # a second round of subprocess probes when opening the preset
                # editor — those probes can add several seconds of lag).
                import json as _json
                s.setValue("rcastro/bxt_ml_versions",
                           _json.dumps(list(bxt_versions or [])))
                s.setValue("rcastro/nxt_ml_versions",
                           _json.dumps(list(nxt_versions or [])))
            except Exception:
                pass

            # # === SASpro rcastro v5/lp v1 ===: --lp is a BXT-only flag added in
            # CLI 2.6.6. Per-command help is what `rc-astro bxt` (no args) prints —
            # NOT `rc-astro --help`, which only lists the top-level commands.
            try:
                import subprocess as _sp
                _r = _sp.run([exe, "--no-banner", "bxt"] + _host_args(),
                             capture_output=True, text=True, timeout=8)
                _bxt_help = (_r.stdout or "") + (_r.stderr or "")
                _lp_supported = ("--lp" in _bxt_help
                                 or "--lunar-planetary" in _bxt_help)
                self.bxt_panel.set_lp_supported(_lp_supported)
                s.setValue("rcastro/bxt_lp_supported", bool(_lp_supported))
            except Exception:
                self.bxt_panel.set_lp_supported(False)
                s.setValue("rcastro/bxt_lp_supported", False)

            for line in out.splitlines():
                line = line.strip()
                if line.lower().startswith("version"):
                    self.lbl_version.setText(line)
                    return
                if "version" in line.lower() and ("build" in line.lower() or re.search(r'\d+\.\d+', line)):
                    self.lbl_version.setText(line)
                    return
            self.lbl_version.setText(self.tr("rc-astro found."))
        except Exception as e:
            self.lbl_version.setText(self.tr("rc-astro found (could not read version: {0})").format(e))

    def _download_models(self):
        exe = self._get_exe()
        if not exe or not os.path.exists(exe):
            self._point_at_browse()
            return
        dlg = _ProgressDialog(self, self.tr("Download Models"))
        dlg.set_stage(self.tr("Connecting…"))
        cmd = [exe, "--no-banner", "download-models"] + _host_args()
        worker = _RCAstroWorker(cmd, os.path.dirname(exe) or os.getcwd())
        dlg.set_cancel_fn(worker.cancel)
        worker.output_signal.connect(dlg.append)
        def _on_finish(rc: int):
            dlg.set_stage(self.tr("Download complete.") if rc == 0 else self.tr("Failed (code {0}).").format(rc))
            dlg.mark_done()
        worker.finished_signal.connect(_on_finish)
        worker.start()
        dlg.exec()

    # ── Settings ──────────────────────────────────────────────────────────────

    def _load_settings(self):
        s = QSettings()
        exe = str(s.value("rcastro/exe_path", ""))
        self.edit_exe.setText(exe)
        if exe and os.path.exists(exe):
            self._probe_version(exe)
        else:
            self.bxt_panel.set_ml_version_supported(False)
            self.nxt_panel.set_ml_version_supported(False)
            if exe:
                self.lbl_version.setText(self.tr(
                    "rc-astro is no longer at the saved location. Click Browse… and select it again."))
            else:
                self.lbl_version.setText(self.tr(
                    "To get started, click Browse… and select rc-astro (rc-astro.exe on Windows), "
                    "then activate each product on the Licenses / Activation tab."))
        # Migrate old engine values from pre-0.9.7 (--engine → --device)
        raw_engine = str(s.value("rcastro/engine", "auto"))
        # Migrate old provider names from pre-0.9.7
        if raw_engine in ("dml", "coreml", "cuda"):
            raw_engine = "gpu"
            s.setValue("rcastro/engine", "gpu")
        # 'gpu' is rejected on a multi-GPU host: select what will actually run
        raw_engine = _resolve_device(raw_engine, _device_ids(_cached_devices()))
        idx = self.cmb_engine.findText(raw_engine)
        if idx >= 0:
            self.cmb_engine.setCurrentIndex(idx)
        else:
            self.cmb_engine.setCurrentText(raw_engine)
        self.chk_overwrite.setChecked(
            bool(s.value("rcastro/overwrite", True, type=bool)))
        self.chk_high_perf_gpu.setChecked(
            bool(s.value("rcastro/high_perf_gpu", True, type=bool)))
        self.bxt_panel.load_settings(s)
        self.sxt_panel.load_settings(s)
        self.nxt_panel.load_settings(s)

        tab_idx = int(s.value("rcastro/last_tab", 0))
        if 0 <= tab_idx < self.tabs.count():
            self.tabs.setCurrentIndex(tab_idx)

    def _save_settings(self):
        s = QSettings()
        s.setValue("rcastro/engine",   self.cmb_engine.currentText())
        s.setValue("rcastro/overwrite", self.chk_overwrite.isChecked())
        s.setValue("rcastro/high_perf_gpu", self.chk_high_perf_gpu.isChecked())
        s.setValue("rcastro/last_tab",  self.tabs.currentIndex())
        self.bxt_panel.save_settings(s)
        self.sxt_panel.save_settings(s)
        self.nxt_panel.save_settings(s)

    # ── Run ───────────────────────────────────────────────────────────────────
    # ── preset emit / seed (grip + double-click) ───────────────────────
    def get_preset(self) -> dict:
        """
        Emit the ACTIVE tab's product + human-readable params — mirroring how
        _run() dispatches on the current tab. Deliberately OMITS `args`: frozen
        CLI args bake in version-gated flag names (--nonstellar-diameter vs
        --nonstellar-radius, --ml-version) that the consumer re-derives correctly
        from these readable params against current QSettings at drop time.
        Returns {} for the Licenses tab (no product).
        """
        product_map = {0: "bxt", 1: "sxt", 2: "nxt"}
        product = product_map.get(self.tabs.currentIndex())
        if product is None:
            return {}
        p: dict = {"product": product, "engine": self.cmb_engine.currentText()}
        if product == "bxt":
            b = self.bxt_panel
            p.update({
                "correct_only":       b.chk_correct_only.isChecked(),
                "sharpen_stars":      b.sld_ss.value()  / 100.0,
                "adjust_star_halos":  b.sld_ash.value() / 100.0,
                "auto_nsr":           b.chk_auto_nsr.isChecked(),
                "nonstellar_radius":  b.sld_nsr.value() / 10.0,
                "sharpen_nonstellar": b.sld_sn.value()  / 100.0,
                # The version the picked item stands for ("5", "2", ... or None
                # for Latest), not "row 1 = AI2": the probed list differs.
                "ml_version": b._selected_ml_version(),
                "lunar_planetary": b.chk_lunar_planetary.isChecked(),
                "zero_is_off": True,   # a 0 here means off (see _BXT_CLI_SHARPEN)
            })
        elif product == "sxt":
            x = self.sxt_panel
            p.update({
                "stars":    x.chk_stars.isChecked(),
                "unscreen": x.chk_unscreen.isChecked(),
                "overlap":  x.sld_overlap.value() / 100.0,
            })
        elif product == "nxt":
            n = self.nxt_panel
            p.update({
                "nxt_mode":      n._active_mode(),
                "denoise":       n.sld_dn.value()  / 100.0,
                "denoise_int":   n.sld_di.value()  / 100.0,
                "denoise_color": n.sld_dc.value()  / 100.0,
                "freq_hf":       n.sld_hf.value()  / 100.0,
                "freq_lf":       n.sld_lf.value()  / 100.0,
                "freq_ihf":      n.sld_ihf.value() / 100.0,
                "freq_ilf":      n.sld_ilf.value() / 100.0,
                "freq_chf":      n.sld_chf.value() / 100.0,
                "freq_clf":      n.sld_clf.value() / 100.0,
                "freq_split":    n.chk_split.isChecked(),
                "freq_scale":    n.sld_fs.value()  / 10.0,
                "iterations":    float(n.sp_iter.value()),
                "ml_version": n._selected_ml_version(),
                "zero_is_off": True,   # a 0 here means off (see _NXT_CLI_DENOISE)
            })
        return p

    def seed_from_preset(self, preset: dict | None):
        """
        Inverse of get_preset: select the product tab, set engine, then seed that
        panel via the shared _apply_*_preset helpers (which set NXT mode first).
        Reuses the exact seeders the standalone editor uses, so there's one seed
        surface. Does not restore `args` (not emitted; re-derived on run).
        """
        p = dict(preset or {})
        product = str(p.get("product", "bxt")).lower()
        tab_idx = {"bxt": 0, "sxt": 1, "nxt": 2}.get(product, 0)
        self.tabs.setCurrentIndex(tab_idx)

        if "engine" in p:
            eng = _resolve_device(p["engine"], _device_ids(_cached_devices()))
            i = self.cmb_engine.findText(eng)
            if i >= 0:
                self.cmb_engine.setCurrentIndex(i)
            else:
                self.cmb_engine.setCurrentText(eng)

        if product == "bxt":
            _apply_bxt_preset(self.bxt_panel, p)
            self.bxt_panel._on_correct_only_toggled(
                self.bxt_panel.chk_correct_only.isChecked())
        elif product == "sxt":
            _apply_sxt_preset(self.sxt_panel, p)
        elif product == "nxt":
            _apply_nxt_preset(self.nxt_panel, p)

    def _run(self):
        exe = self._get_exe()
        if not exe or not os.path.exists(exe):
            self._point_at_browse()
            return

        # The image active right now (kept current by _on_active_doc_changed).
        # A closed image has had its pixels released, so it fails this check.
        doc = self._doc
        if doc is None or getattr(doc, "image", None) is None:
            # Offer File > Open (the main window's prompt); once an image is
            # open, run on it.
            prompt = getattr(self._main, "_prompt_open_image", None)
            if callable(prompt):
                if not prompt("RC-Astro Tools"):
                    return
                doc = self._doc
                if doc is None or getattr(doc, "image", None) is None:
                    try:
                        ad = getattr(self._main, "_active_doc", None)
                        doc = ad() if callable(ad) else ad
                    except Exception:
                        doc = None
                    if doc is not None and getattr(doc, "image", None) is not None:
                        self._doc = doc
            if doc is None or getattr(doc, "image", None) is None:
                if not callable(prompt):
                    from setiastro.saspro.widgets.action_prompt import offer_open_image
                    offer_open_image(self, "RC-Astro")
                return

        tab = self.tabs.currentIndex()
        product_map = {0: "bxt", 1: "sxt", 2: "nxt"}
        product = product_map.get(tab)
        if product is None:
            point_at(self.tabs.tabBar(), self.tr(
                "Click the BlurXTerminator, StarXTerminator or NoiseXTerminator tab, then click "
                "Run. The Licenses / Activation tab has nothing to run."))
            return

        self._save_settings()

        panel_args = {
            "bxt": self.bxt_panel.build_args,
            "sxt": self.sxt_panel.build_args,
            "nxt": self.nxt_panel.build_args,
        }[product]()

        make_stars = (product == "sxt" and self.sxt_panel.chk_stars.isChecked())
        unscreen   = (product == "sxt" and self.sxt_panel.chk_unscreen.isChecked())
        # Stash canonical preset so the async post-process commit can mark the edit.
        try:
            if getattr(self, "_main", None) is not None:
                self._main._last_headless_command = {
                    "command_id": "rcastro",
                    "preset": self.get_preset(),
                }
        except Exception:
            pass
        self._run_product(exe, doc, product, panel_args, make_stars, unscreen)        

    def _run_product(self, exe: str, doc, product: str,
                     panel_args: list[str], make_stars: bool = False,
                     unscreen: bool = False):
        from setiastro.saspro.legacy.image_manager import save_image, load_image

        label = PRODUCT_LABELS[product]

        # ── Prepare input array ───────────────────────────────────────────────
        img = np.asarray(doc.image)
        # Snapshot the active mask now: the result is blended through it on finish
        # (all three products, as every SASpro tool honours the mask).
        mask = extract_mask_resized(doc, *img.shape[:2])
        is_mono = img.ndim == 2 or (img.ndim == 3 and img.shape[2] == 1)

        if img.ndim == 2:
            img_rgb = np.stack([img, img, img], axis=-1)
        elif img.ndim == 3 and img.shape[2] == 1:
            img_rgb = np.repeat(img, 3, axis=2)
        else:
            img_rgb = img[..., :3]

        img_rgb = np.clip(img_rgb.astype(np.float32, copy=False), 0.0, 1.0)

        # ── Write 32-bit TIFF to temp dir ─────────────────────────────────────
        work_dir   = tempfile.mkdtemp(prefix="saspro_rcastro_")
        input_path = os.path.join(work_dir, "input.tif")

        try:
            save_image(
                img_rgb, input_path,
                "tif", "32-bit floating point",
                None, False,
                image_meta=None, file_meta=None,
            )
        except Exception as e:
            shutil.rmtree(work_dir, ignore_errors=True)
            QMessageBox.critical(self, label,
                self.tr("Failed to write input TIFF:\n{0}").format(e))
            return

        # TIFF is on disk — drop prep arrays + torch caches before rc-astro
        # allocates its own host buffers (can be 10–20 GB for large SXT runs).
        img = img_rgb = None
        _release_ram_before_rcastro()

        # ── rc-astro output naming convention: <input>-<product>.tif ─────────
        output_path = os.path.join(work_dir, f"input-{product}.tif")
        stars_path  = os.path.join(work_dir, f"input-{product}-stars.tif")

        # ── Build full command ────────────────────────────────────────────────
        device = self.cmb_engine.currentText()
        resolved = device
        if self._device_flag() == "--device":
            resolved = _resolve_device(device, _device_ids(_cached_devices()))
        cmd = [exe, "--no-banner", product, input_path]
        cmd += panel_args
        cmd += [self._device_flag(), resolved]
        cmd += ["--depth", "32F"]
        if self.chk_overwrite.isChecked():
            cmd.append("--overwrite")
        if resolved != "cpu" and self.chk_high_perf_gpu.isChecked():
            _prefer_high_perf_gpu(exe)
        cmd += _host_args()
        # ── Progress dialog ───────────────────────────────────────────────────
        dlg = _ProgressDialog(self, self.tr("{0} — Processing").format(label))
        dlg.set_stage(self.tr("Launching {0}…").format(label))
        if resolved != device:
            dlg.append(f"Device '{device}' is not available on this computer; using '{resolved}'.\n")
        dlg.append("Command: " + " ".join(cmd) + "\n")

        worker = _RCAstroWorker(cmd, cwd=work_dir)
        dlg.set_cancel_fn(worker.cancel)

        _re_pct   = re.compile(r"(\d{1,3})\s*%")
        _re_tiles = re.compile(r"tiles[:\s]+(\d+)", re.IGNORECASE)
        _tile_total: dict = {"n": 0}

        def _on_out(line: str):
            m = _re_tiles.search(line)
            if m:
                try:
                    _tile_total["n"] = int(m.group(1))
                except Exception:
                    pass
            m = _re_pct.search(line)
            if m:
                try:
                    pct  = max(0, min(100, int(m.group(1))))
                    n    = _tile_total["n"] or 100
                    done = int(n * pct / 100.0)
                    dlg.set_progress(done, n, self.tr("Processing… {0}%").format(pct))
                except Exception:
                    pass
            dlg.append(line)

        def _on_finish(rc: int):
            dlg.set_progress(100, 100, self.tr("Finished. Loading result…"))
            _on_finished(
                self, doc, rc, dlg,
                input_path, output_path, stars_path,
                product, is_mono, work_dir, self._main,
                make_stars, unscreen, mask=mask,
            )

        worker.output_signal.connect(_on_out)
        worker.finished_signal.connect(_on_finish)

        self._worker = worker
        worker.start()
        dlg.exec()

    # ── Active-view follow ────────────────────────────────────────────────────
    def _on_active_doc_changed(self, doc):
        # None arrives when the main window loses focus (e.g. to this dialog)
        # or the last image closes: keep the current target then.
        if doc is None or getattr(doc, "image", None) is None:
            return
        # A running job is not retargeted: _run_product captured its own doc
        # and applies the result to that one. Only the next Run uses this.
        self._doc = doc

    def _stop_following(self):
        """Disconnect the active-view hook (once); see the __init__ connect."""
        if not self._follow_conn:
            return
        self._follow_conn = None
        try:
            if hasattr(self._main, "currentDocumentChanged"):
                self._main.currentDocumentChanged.disconnect(self._on_active_doc_changed)
        except Exception:
            pass

    def done(self, r):
        # Esc reaches here without closeEvent; stop following on that path too.
        self._stop_following()
        super().done(r)

    def closeEvent(self, ev):
        self._save_settings()
        self._stop_following()
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        super().closeEvent(ev)


# ---------------------------------------------------------------------------
# Post-processing
# ---------------------------------------------------------------------------

def _compute_stars(original: np.ndarray, starless: np.ndarray,
                   unscreen: bool) -> np.ndarray:
    """
    Derive a stars-only image from the SXT inputs.

        subtraction : stars = O - S
        unscreen    : stars = (O - S) / (1 - S)

    Unscreen inverts the screen recombination SXT uses
    (O = 1 - (1-S)(1-T)  =>  T = (O - S)/(1 - S)), recovering true star
    intensity where stars overlap signal. Both clip to [0, 1]; the
    unscreen denominator is floored to avoid divide-by-zero on saturated
    starless pixels.
    """
    o = np.clip(np.asarray(original, dtype=np.float32), 0.0, 1.0)
    s = np.clip(np.asarray(starless, dtype=np.float32), 0.0, 1.0)
    diff = o - s
    if unscreen:
        stars = diff / np.maximum(1.0 - s, 1e-6)
    else:
        stars = diff
    return np.clip(stars, 0.0, 1.0)

_EXIT_NOT_LICENSED = 77   # the CLI's own code for it (its README-DEVS.md, section 9)


def _cli_error(lines: list[str]) -> str:
    """What rc-astro said went wrong in a failed run: from its last 'Error:'
    line on, else its last line (a refused option comes without 'Error:')."""
    said: list[str] = []
    for ln in "\n".join(lines).splitlines():
        ln = ln.strip()
        if ln.startswith("Command: "):
            said = []        # everything before it is SASpro's own
        elif ln and not re.search(r"\d\s*%", ln) and not ln.startswith(
                ("Initializing", "Run with --help", "Process finished")):
            said.append(ln)
    errors = [i for i, ln in enumerate(said) if ln.lower().startswith("error")]
    return "\n".join(said[errors[-1]:][:4] if errors else said[-1:])


def _on_finished(main_dlg, doc, return_code, dlg,
                  input_path, output_path, stars_path,
                  product, is_mono, work_dir, main_window,
                  make_stars=False, unscreen=False, *, mask=None):
    from setiastro.saspro.legacy.image_manager import load_image

    label = PRODUCT_LABELS[product]

    def _cleanup():
        shutil.rmtree(work_dir, ignore_errors=True)

    dlg.append(f"\nProcess finished with return code {return_code}.\n")

    if return_code != 0:
        said = _cli_error(dlg.lines)
        unlicensed = (return_code == _EXIT_NOT_LICENSED or "not licensed" in said.lower())
        text = _tr(
            "{0} failed (return code {1}). The log in the progress window shows what "
            "rc-astro reported.").format(label, return_code)
        if isinstance(main_dlg, RCAstroDialog):
            # RC-Astro Tools' own run: offer the license check, as the advice
            # only when the license is what failed.
            from setiastro.saspro.widgets.action_prompt import Action, ask_action
            choice = ask_action(main_dlg, label, f"{text}\n\n{said}".strip(), [
                Action("license", _tr("Check License Status"),
                       "recommended" if unlicensed else "neutral",
                       _tr("Opens the Licenses / Activation tab and asks rc-astro whether "
                           "{0} is activated on this computer.").format(label)),
            ], icon="error", cancel_label=_tr("Close"))
            _cleanup()
            dlg.mark_done()
            if choice == "license":
                dlg.accept()        # the progress window; the license tab takes over
                main_dlg._show_license_status(product)
            return
        if unlicensed:
            text = _tr("{0} failed (return code {1}).\n"
                "The log in the progress window shows what rc-astro reported.\n\n"
                "Tip: if it is a license problem, open the Licenses / Activation tab in "
                "RC-Astro Tools and click Check Status.").format(label, return_code)
        box = QMessageBox(QMessageBox.Icon.Critical, label, f"{text}\n\n{said}".strip(),
                          QMessageBox.StandardButton.Ok, main_dlg)
        box.setTextFormat(Qt.TextFormat.PlainText)   # rc-astro writes "<code>"
        box.exec()
        _cleanup()
        dlg.mark_done()
        return

    if not os.path.exists(output_path):
        QMessageBox.critical(main_dlg, label,
            _tr("Output file not found:\n{0}").format(output_path))
        _cleanup()
        dlg.mark_done()
        return

    # Load primary result
    dlg.append(f"Loading: {os.path.basename(output_path)}\n")
    result, _, _, _ = load_image(output_path)

    if result is None:
        QMessageBox.critical(main_dlg, label, _tr("Failed to load output image."))
        _cleanup()
        dlg.mark_done()
        return

    result = np.clip(result.astype(np.float32, copy=False), 0.0, 1.0)

    original = None
    if mask is not None:
        try:
            original, _, _, _ = load_image(input_path)
            if original is None or original.shape != result.shape or mask.shape != result.shape[:2]:
                raise ValueError("The source, starless output, and mask sizes do not match.")
            if is_mono and result.ndim == 3:
                # The input TIFF stores the same mono samples in all three channels.
                original = original[..., 0]
                result = result.mean(axis=2, dtype=np.float32)
            result = blend_with_mask(original, result, mask)
            dlg.append("Applied the active image mask.\n")
        except Exception as e:
            QMessageBox.critical(main_dlg, label, _tr("Failed to apply the active mask:\n{0}").format(e))
            _cleanup()
            dlg.mark_done()
            return

    # Derive stars from the final blend so protected pixels contribute zero.
    if product == "sxt" and make_stars:
        try:
            from setiastro.saspro.legacy.image_manager import save_image
            if original is None:
                original, _, _, _ = load_image(input_path)
            if original is None:
                raise RuntimeError("could not reload original input TIFF")
            stars_img = _compute_stars(original, result, unscreen)
            if is_mono and stars_img.ndim == 3:
                stars_img = stars_img.mean(axis=2).astype(np.float32)
            save_image(
                np.clip(stars_img, 0.0, 1.0), stars_path,
                "tif", "32-bit floating point", None, False,
                image_meta=None, file_meta=None,
            )
            del stars_img
            dlg.append("Built stars-only image "
                       f"({'unscreen' if unscreen else 'subtraction'}).\n")
        except Exception as e:
            dlg.append(f"[warn] could not build stars-only image: {e}\n")
    del original

    # Collapse starless to mono if source was mono
    if is_mono and result.ndim == 3:
        result = result.mean(axis=2).astype(np.float32)

    # Apply to current document
    try:
        _last = getattr(main_window, "_last_headless_command", None)
        if isinstance(_last, dict) and _last.get("command_id") == "rcastro" \
                and isinstance(_last.get("preset"), dict) \
                and str(_last["preset"].get("product", product)) == product:
            _preset = dict(_last["preset"])
        else:
            _preset = {"product": product}
        doc.apply_edit(
            result,
            metadata={
                "step_name": label,
                "command_id": "rcastro",
                "preset": _preset,
                "bit_depth": "32-bit floating point",
                "is_mono": bool(is_mono),
            },
            step_name=label,
        )
        dlg.append(f"{label} result applied to current document.\n")
    except Exception as e:
        QMessageBox.critical(main_dlg, label,
            _tr("Failed to apply result to document:\n{0}").format(e))
        _cleanup()
        dlg.mark_done()
        return

    # Push the derived stars-only image as a new document
    if product == "sxt" and make_stars and os.path.exists(stars_path):
        dlg.append(f"Loading stars-only: {os.path.basename(stars_path)}\n")
        _push_new_doc(main_window, stars_path, source_doc=doc)
        dlg.append("Stars-only image pushed as new document.\n")

    _cleanup()
    dlg.accept()

def _push_new_doc(main, file_path: str, source_doc=None):
    """Open a file via DocManager — registration and subwindow spawn are automatic.
    If source_doc is provided, rename the new doc to source_doc's name + _stars."""
    try:
        dm = getattr(main, "docman", None) or getattr(main, "doc_manager", None)
        if dm is None:
            print("[RC-Astro] _push_new_doc: no doc_manager found on main window")
            return
        new_doc = dm.open_path(file_path)
        if new_doc is not None and source_doc is not None:
            try:
                base = (getattr(source_doc, "display_name", lambda: "")()
                        or getattr(source_doc, "name", "")
                        or "image")
                # Strip any file extension from the base name
                base = os.path.splitext(base)[0]
                new_doc.metadata["display_name"] = f"{base}_stars"
                new_doc.changed.emit()
            except Exception as e:
                print(f"[RC-Astro] _push_new_doc rename failed: {e}")
            # The caller applies the starless result first, so the copied
            # history already ends with this tool's removal step.
            from setiastro.saspro.doc_manager import inherit_history
            inherit_history(new_doc, source_doc)
        if new_doc is not None and source_doc is not None:
            # the parent's Display-Stretch, not one measured on the stars pixels
            from setiastro.saspro.remove_stars import _share_display_stretch
            _share_display_stretch(main, source_doc, new_doc)
    except Exception as e:
        print(f"[RC-Astro] _push_new_doc failed: {e}")



# ---------------------------------------------------------------------------
# Preset dialog  (used by shortcuts / function bundles)
# ---------------------------------------------------------------------------

class RCAstroPresetDialog(QDialog):
    """
    Compact preset editor for RC-Astro shortcuts / headless runs.
    Mirrors _CosmicClarityPresetDialog pattern.
    """
    def __init__(self, parent=None, initial: dict | None = None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("RC-Astro — Preset"))
        p = dict(initial or {})

        from PyQt6.QtWidgets import QDialogButtonBox, QScrollArea
        outer = QVBoxLayout(self)

        #sasproduct selector
        prod_form = QFormLayout()
        self.cmb_product = QComboBox()
        self.cmb_product.addItems(["bxt", "sxt", "nxt"])
        self.cmb_product.setCurrentText(str(p.get("product", "bxt")))
        self.cmb_product.currentTextChanged.connect(self._product_changed)
        prod_form.addRow(self.tr("Product:"), self.cmb_product)
        _set_tip(self.tr(
            "Which RC-Astro tool the shortcut runs: bxt = BlurXTerminator, sxt = StarXTerminator, "
            "nxt = NoiseXTerminator."),
            self.cmb_product, prod_form.labelForField(self.cmb_product))

        self.cmb_engine = QComboBox()
        self.cmb_engine.setEditable(True)
        # this host's device ids (gpu0/gpu1/... with several GPUs), cached by RC-Astro Tools
        _fill_device_combo(self.cmb_engine, _cached_devices(), str(p.get("engine", "auto")))
        prod_form.addRow(self.tr("Engine:"), self.cmb_engine)
        _set_tip(self.tr(
            "Where rc-astro runs: auto picks the best device, gpu the graphics card, cpu the "
            "processor. The list shows this computer's devices as last read by RC-Astro Tools."),
            self.cmb_engine, prod_form.labelForField(self.cmb_engine))
        outer.addLayout(prod_form)

        # Stacked param area — one widget per product
        self._bxt = _BXTPanel(); self._bxt.load_settings(QSettings())
        self._sxt = _SXTPanel(); self._sxt.load_settings(QSettings())
        self._nxt = _NXTPanel(); self._nxt.load_settings(QSettings())
        self._bxt.set_ml_version_supported(True)
        self._nxt.set_ml_version_supported(True)
        # Pull CLI-probe results (dynamic ML versions + --lp support) from
        # the QSettings cache the main dialog populates on open. If the
        # cache is empty (user never opened the main dialog), panels stay
        # on their legacy 2-item combo + hidden LP checkbox — same
        # behaviour as before this patch.
        self._setup_cli_features()
        # Apply initial preset values to the panels
        if p.get("product") == "bxt":
            _apply_bxt_preset(self._bxt, p)
        elif p.get("product") == "sxt":
            _apply_sxt_preset(self._sxt, p)
        elif p.get("product") == "nxt":
            _apply_nxt_preset(self._nxt, p)

        self._stack = QWidget()
        stack_v = QVBoxLayout(self._stack)
        stack_v.setContentsMargins(0, 0, 0, 0)
        for w in (self._bxt, self._sxt, self._nxt):
            stack_v.addWidget(w)

        sa = QScrollArea()
        sa.setWidgetResizable(True)
        sa.setWidget(self._stack)
        sa.setMinimumHeight(200)
        outer.addWidget(sa, 1)

        btns = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok |
            QDialogButtonBox.StandardButton.Cancel,
            parent=self)
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        outer.addWidget(btns)

        self._product_changed(self.cmb_product.currentText())
        self.setMinimumWidth(480)

    def _setup_cli_features(self) -> None:
        """Apply CLI-probed features (dynamic ML versions + LP support)
        from the QSettings cache written by the main dialog's
        _probe_version. Read-only w.r.t. the CLI — no subprocess calls
        here, so opening the preset dialog stays snappy."""
        s = QSettings()
        # Dynamic ML versions per product (JSON-encoded list of strings)
        try:
            import json as _json
            bxt_versions = _json.loads(str(s.value("rcastro/bxt_ml_versions", "[]") or "[]"))
            nxt_versions = _json.loads(str(s.value("rcastro/nxt_ml_versions", "[]") or "[]"))
        except Exception:
            bxt_versions = []
            nxt_versions = []
        if bxt_versions:
            self._bxt.set_ml_versions(bxt_versions)
        if nxt_versions:
            self._nxt.set_ml_versions(nxt_versions)
        # After set_ml_versions the combo is rebuilt with real items;
        # re-load settings so the previously saved version is restored.
        if bxt_versions:
            self._bxt.load_settings(s)
        if nxt_versions:
            self._nxt.load_settings(s)
        # BXT lunar/planetary support (CLI 2.6.6+)
        lp_supported = bool(s.value("rcastro/bxt_lp_supported", False, type=bool))
        self._bxt.set_lp_supported(lp_supported)

    def _product_changed(self, product: str):
        self._bxt.setVisible(product == "bxt")
        self._sxt.setVisible(product == "sxt")
        self._nxt.setVisible(product == "nxt")

    def result_dict(self) -> dict:
        product = self.cmb_product.currentText()
        out: dict = {
            "product": product,
            "engine":  self.cmb_engine.currentText(),
        }
        panel = {"bxt": self._bxt, "sxt": self._sxt, "nxt": self._nxt}[product]
        out["args"] = panel.build_args()
        # Also store human-readable params for re-display / durable re-derivation.
        # NB: we intentionally rely on these (not the frozen `args`) for durability,
        # so they must cover every control build_args() reads.
        if product == "bxt":
            out["correct_only"]        = self._bxt.chk_correct_only.isChecked()
            out["sharpen_stars"]       = self._bxt.sld_ss.value()  / 100.0
            out["adjust_star_halos"]   = self._bxt.sld_ash.value() / 100.0
            out["auto_nsr"]            = self._bxt.chk_auto_nsr.isChecked()
            out["nonstellar_radius"]   = self._bxt.sld_nsr.value() / 10.0
            out["sharpen_nonstellar"]  = self._bxt.sld_sn.value()  / 100.0
            # ml_version: string version ("5", "4", "2", …) from the
            # dynamic combo, or None for "Latest". Legacy panels return
            # "2" or None from the same call, so downstream code that
            # accepts either shape keeps working.
            out["ml_version"]          = self._bxt._selected_ml_version()
            # lunar_planetary is a BXT-only flag from _BXTPanel (--lp,
            # CLI 2.6.6+). Emit unconditionally — build_args gates it
            # on _lp_supported anyway, so a stored True on an old CLI
            # is a harmless no-op.
            out["lunar_planetary"]     = self._bxt.chk_lunar_planetary.isChecked()
            out["zero_is_off"]         = True
        elif product == "sxt":
            out["stars"]    = self._sxt.chk_stars.isChecked()
            out["unscreen"] = self._sxt.chk_unscreen.isChecked()
            out["overlap"]  = self._sxt.sld_overlap.value() / 100.0
        elif product == "nxt":
            out["nxt_mode"]      = self._nxt._active_mode()   # simple | ic | freq
            out["denoise"]       = self._nxt.sld_dn.value()  / 100.0
            out["denoise_int"]   = self._nxt.sld_di.value()  / 100.0
            out["denoise_color"] = self._nxt.sld_dc.value()  / 100.0
            out["freq_hf"]       = self._nxt.sld_hf.value()  / 100.0
            out["freq_lf"]       = self._nxt.sld_lf.value()  / 100.0
            out["freq_ihf"]      = self._nxt.sld_ihf.value() / 100.0
            out["freq_ilf"]      = self._nxt.sld_ilf.value() / 100.0
            out["freq_chf"]      = self._nxt.sld_chf.value() / 100.0
            out["freq_clf"]      = self._nxt.sld_clf.value() / 100.0
            out["freq_split"]    = self._nxt.chk_split.isChecked()
            out["freq_scale"]    = self._nxt.sld_fs.value()  / 10.0
            out["iterations"]    = float(self._nxt.sp_iter.value())
            # Same as BXT — dynamic string, backward-compatible with int
            out["ml_version"]          = self._nxt._selected_ml_version()
            out["zero_is_off"]         = True
        return out


def _apply_bxt_preset(panel: _BXTPanel, p: dict):
    # A preset without the marker was saved when a 0 ran the CLI default.
    legacy = not bool(p.get("zero_is_off", False))
    if "correct_only" in p:
        panel.chk_correct_only.setChecked(bool(p["correct_only"]))
    if "sharpen_stars" in p:
        panel.sld_ss.setValue(int(
            _legacy_zero(p["sharpen_stars"], _BXT_CLI_SHARPEN, legacy) * 100))
    if "adjust_star_halos" in p:
        panel.sld_ash.setValue(int(float(p["adjust_star_halos"]) * 100))
    if "auto_nsr" in p:
        panel.chk_auto_nsr.setChecked(bool(p["auto_nsr"]))
    if "nonstellar_radius" in p:
        panel.sld_nsr.setValue(int(float(p["nonstellar_radius"]) * 10))
    if "sharpen_nonstellar" in p:
        panel.sld_sn.setValue(int(
            _legacy_zero(p["sharpen_nonstellar"], _BXT_CLI_SHARPEN, legacy) * 100))
    # Lunar/planetary mode (only meaningful if CLI supports --lp)
    if "lunar_planetary" in p:
        panel.chk_lunar_planetary.setChecked(bool(p["lunar_planetary"]))
    if "ml_version" in p:
        _v = p["ml_version"]
        if _v is None or _v == 0:
            panel.cmb_model.setCurrentIndex(0)
        else:
            _vs = str(_v)
            if panel._ml_versions:
                try:
                    j = panel._ml_versions.index(_vs)
                    panel.cmb_model.setCurrentIndex(j + 1)
                except ValueError:
                    panel.cmb_model.setCurrentIndex(0)
            else:
                # Legacy 2-item combo — accepts both int 2 and str "2"
                panel.cmb_model.setCurrentIndex(1 if _vs == "2" else 0)
    panel._on_model_changed()   # the model may not have changed, only its settings

def _apply_sxt_preset(panel: _SXTPanel, p: dict):
    if "stars" in p:
        panel.chk_stars.setChecked(bool(p["stars"]))
    if "unscreen" in p:
        panel.chk_unscreen.setChecked(bool(p["unscreen"]))
    if "overlap" in p:
        panel.sld_overlap.setValue(int(round(float(p["overlap"]) * 100)))


def _apply_nxt_preset(panel: _NXTPanel, p: dict):
    # Mode FIRST — build_args() only emits the active mode's sliders, so the
    # radio must be set before (and the freq sliders below only matter in freq mode).
    mode = str(p.get("nxt_mode", "")).lower()
    if mode == "ic":
        panel.rb_ic.setChecked(True)
    elif mode == "freq":
        panel.rb_freq.setChecked(True)
    elif mode == "simple":
        panel.rb_simple.setChecked(True)
    # A preset without the marker was saved when a 0 ran the CLI default.
    legacy = not bool(p.get("zero_is_off", False))

    def _dn(key):
        return int(_legacy_zero(p[key], _NXT_CLI_DENOISE, legacy) * 100)

    if "denoise" in p:
        panel.sld_dn.setValue(_dn("denoise"))
    if "denoise_int" in p:
        panel.sld_di.setValue(_dn("denoise_int"))
    if "denoise_color" in p:
        panel.sld_dc.setValue(_dn("denoise_color"))
    # Frequency-mode sliders
    if "freq_hf" in p:
        panel.sld_hf.setValue(_dn("freq_hf"))
    if "freq_lf" in p:
        panel.sld_lf.setValue(_dn("freq_lf"))
    if "freq_ihf" in p:
        panel.sld_ihf.setValue(_dn("freq_ihf"))
    if "freq_ilf" in p:
        panel.sld_ilf.setValue(_dn("freq_ilf"))
    if "freq_chf" in p:
        panel.sld_chf.setValue(_dn("freq_chf"))
    if "freq_clf" in p:
        panel.sld_clf.setValue(_dn("freq_clf"))
    if "freq_split" in p:
        panel.chk_split.setChecked(bool(p["freq_split"]))
    elif any(k in p for k in ("freq_ihf", "freq_ilf", "freq_chf", "freq_clf")):
        # Saved before the Separate checkbox (see _nxt_split_guess).
        panel.chk_split.setChecked(_nxt_split_guess(
            panel.sld_ihf.value(), panel.sld_ilf.value(),
            panel.sld_chf.value(), panel.sld_clf.value()))
    if "freq_scale" in p:
        panel.sld_fs.setValue(int(float(p["freq_scale"]) * 10))
    if "iterations" in p:
        panel.sp_iter.setValue(float(p["iterations"]))
    # ml_version — accept dynamic list versions (str) or legacy int 2
    if "ml_version" in p:
        _v = p["ml_version"]
        if _v is None or _v == 0:
            panel.cmb_model.setCurrentIndex(0)
        else:
            _vs = str(_v)
            if panel._ml_versions:
                try:
                    j = panel._ml_versions.index(_vs)
                    panel.cmb_model.setCurrentIndex(j + 1)
                except ValueError:
                    panel.cmb_model.setCurrentIndex(0)
            else:
                panel.cmb_model.setCurrentIndex(1 if _vs == "2" else 0)
    panel._on_model_changed()
    panel._update_mode()   # sync enabled-state after mode + sliders set


# ---------------------------------------------------------------------------
# Headless runner  (mirrors run_cosmicclarity_via_preset)
# ---------------------------------------------------------------------------

def run_rcastro_via_preset(main, preset: dict | None = None, *, doc=None):
    """
    Run an RC-Astro product headlessly from a preset dict.
    Called by the shortcuts / function-bundle system.

    preset keys:
        product   str   "bxt" | "sxt" | "nxt"
        engine    str   "auto" | "dml" | "cpu"
        args      list  pre-built CLI args from RCAstroPresetDialog.result_dict()
    """
    from PyQt6.QtWidgets import QMessageBox

    p = dict(preset or {})

    # Record for Replay Last (menu-label bookkeeping), THEN always stamp the
    # canonical marker shape onto _last_headless_command so the async commit in
    # _on_finished recovers the full preset. remember_last_headless_command may
    # store a different shape that _on_finished's strict check rejects — that was
    # the EMPTY-PRESET-on-drop bug (it fell back to {"product": product}). The
    # dialog _run writes this exact shape directly, so it is known-good.
    try:
        remember = getattr(main, "remember_last_headless_command", None) or \
                   getattr(main, "_remember_last_headless_command", None)
        if callable(remember):
            remember("rcastro", p, description="RC-Astro")
    except Exception:
        pass
    try:
        main._last_headless_command = {"command_id": "rcastro", "preset": dict(p)}
    except Exception:
        pass

    # Resolve doc
    if doc is None:
        doc = getattr(main, "_active_doc", None)
        if callable(doc):
            doc = doc()
    if doc is None or getattr(doc, "image", None) is None:
        from setiastro.saspro.widgets.action_prompt import offer_open_image
        offer_open_image(main, "RC-Astro")
        return

    # Resolve exe
    s = QSettings()
    exe = str(s.value("rcastro/exe_path", ""))
    if not exe or not os.path.exists(exe):
        QMessageBox.warning(main, "RC-Astro",
            _tr("The rc-astro program has not been set. Open Smart Tools > RC-Astro Tools, "
                "click Browse… and select rc-astro (rc-astro.exe on Windows)."))
        return

    product = str(p.get("product", "bxt"))
    engine  = str(p.get("engine",  "auto"))
    args    = list(p.get("args", []))

    # Stars-only is derived by SASpro now; capture intent, then strip the
    # CLI flags so RC-Astro doesn't also emit its (renamed) difference image.
    make_stars = False
    unscreen   = False
    if product == "sxt":
        make_stars = bool(p.get("stars", "--stars" in args))
        unscreen   = bool(p.get("unscreen", "--unscreen" in args))
    args = [a for a in args if a not in ("--stars", "--unscreen")]

    # Presets saved by 2.1.4 froze all six Frequency flags, which RC-Astro
    # refuses (_NXT_BANDS). Rebuild those from the readable params, where
    # the Separate guess picks the set that was meant.
    if product == "nxt" and _nxt_overlapping(args):
        args = [] if "nxt_mode" in p else _nxt_disjoint_args(args)

    # Presets saved before 2026-12-30 could freeze an option their model refuses.
    args, left_out = _saved_args_for_model(product, args, "nxt_mode" in p)

    # Re-build args from stored human-readable params if args list is empty
    if not args:
        # The cached version list, so a preset's ml_version ("4", "3.1", ...)
        # maps to its item, as in RCAstroPresetDialog.
        if product == "bxt":
            panel = _BXTPanel()
            panel.set_ml_versions(_cached_ml_versions("bxt"))
            panel.set_lp_supported(bool(s.value("rcastro/bxt_lp_supported", False, type=bool)))
            _apply_bxt_preset(panel, p)
            panel.set_ml_version_supported(True)
            args = panel.build_args()
        elif product == "sxt":
            panel = _SXTPanel(); _apply_sxt_preset(panel, p)
            args = panel.build_args()
        elif product == "nxt":
            panel = _NXTPanel()
            panel.set_ml_versions(_cached_ml_versions("nxt"))
            _apply_nxt_preset(panel, p)
            panel.set_ml_version_supported(True)
            args = panel.build_args()

    # Prepare image
    img = np.asarray(doc.image)
    # Snapshot the active mask now: the result is blended through it on finish
    # (all three products, as every SASpro tool honours the mask).
    mask = extract_mask_resized(doc, *img.shape[:2])
    is_mono = img.ndim == 2 or (img.ndim == 3 and img.shape[2] == 1)
    if img.ndim == 2:
        img_rgb = np.stack([img, img, img], axis=-1)
    elif img.ndim == 3 and img.shape[2] == 1:
        img_rgb = np.repeat(img, 3, axis=2)
    else:
        img_rgb = img[..., :3]
    img_rgb = np.clip(img_rgb.astype(np.float32, copy=False), 0.0, 1.0)

    work_dir   = tempfile.mkdtemp(prefix="saspro_rcastro_headless_")
    input_path = os.path.join(work_dir, "input.tif")
    output_path = os.path.join(work_dir, f"input-{product}.tif")
    stars_path  = os.path.join(work_dir, f"input-{product}-stars.tif")

    from setiastro.saspro.legacy.image_manager import save_image, load_image

    try:
        save_image(img_rgb, input_path,
                   "tif", "32-bit floating point",
                   None, False,
                   image_meta=None, file_meta=None)
    except Exception as e:
        shutil.rmtree(work_dir, ignore_errors=True)
        QMessageBox.critical(main, "RC-Astro", _tr("Failed to write temp TIFF:\n{0}").format(e))
        return

    # TIFF is on disk — drop prep arrays + torch caches before rc-astro runs.
    img = img_rgb = None
    _release_ram_before_rcastro()

    # Determine correct flag for installed CLI version
    uses_device = bool(s.value("rcastro/uses_device_flag", True, type=bool))
    device_flag = "--device" if uses_device else "--engine"
    requested = engine
    if uses_device:
        # old presets say 'dml'/'gpu'; this host may need 'auto' or a gpuN
        engine = _resolve_device(engine, _device_ids(_cached_devices()))

    cmd = [exe, "--no-banner", product, input_path]
    cmd += args
    cmd += [device_flag, engine, "--depth", "32F", "--overwrite"]
    cmd += _host_args()
    if engine != "cpu" and bool(s.value("rcastro/high_perf_gpu", True, type=bool)):
        _prefer_high_perf_gpu(exe)
    label = PRODUCT_LABELS.get(product, product.upper())

    # Show a simple non-blocking progress dialog
    dlg = _ProgressDialog(main, _tr("{0} — Processing").format(label))
    dlg.set_stage(_tr("Running {0} headlessly…").format(label))
    if engine != requested:
        dlg.append(f"Device '{requested}' is not available on this computer; using '{engine}'.\n")
    if left_out:
        dlg.append(left_out)
    dlg.append("Command: " + " ".join(cmd) + "\n")

    worker = _RCAstroWorker(cmd, cwd=work_dir)
    dlg.set_cancel_fn(worker.cancel)

    _re_pct   = re.compile(r"(\d{1,3})\s*%")
    _tile_total: dict = {"n": 0}
    _re_tiles = re.compile(r"tiles[:\s]+(\d+)", re.IGNORECASE)

    def _on_out(line: str):
        m = _re_tiles.search(line)
        if m:
            try: _tile_total["n"] = int(m.group(1))
            except Exception: pass
        m = _re_pct.search(line)
        if m:
            try:
                pct  = max(0, min(100, int(m.group(1))))
                n    = _tile_total["n"] or 100
                dlg.set_progress(int(n * pct / 100), n, _tr("Processing… {0}%").format(pct))
            except Exception: pass
        dlg.append(line)

    def _on_finish(rc: int):
        dlg.set_progress(100, 100, _tr("Finished. Loading result…"))
        _on_finished(
            dlg, doc, rc, dlg,
            input_path, output_path, stars_path,
            product, is_mono, work_dir, main,
            make_stars, unscreen, mask=mask,
        )

    worker.output_signal.connect(_on_out)
    worker.finished_signal.connect(_on_finish)
    worker.start()
    dlg.exec()


def open_rcastro_dialog(parent, doc=None, doc_manager=None,
                         list_open_docs_fn=None, rcastro_icon=None):
    """Open the RC-Astro tools dialog. doc_manager and list_open_docs_fn are
    accepted for backwards compatibility but not used — the dialog enumerates
    MDI subwindows directly via parent."""
    dlg = RCAstroDialog(
        parent,
        doc=doc,
        rcastro_icon=rcastro_icon,
    )
    dlg.show()
    dlg.raise_()
    return dlg


def open_rcastro_with_preset(main_window, preset: dict | None = None):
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

    _icon = None
    try:
        from PyQt6.QtGui import QIcon
        from setiastro.saspro.resources import rcastro_path
        _icon = QIcon(rcastro_path)
    except Exception:
        _icon = None

    dlg = RCAstroDialog(main_window, doc=doc, rcastro_icon=_icon)
    try:
        dlg.seed_from_preset(preset or {})
    except Exception:
        pass
    try:
        main_window._rcastro_dialog = dlg   # retain against GC (WA_DeleteOnClose set in dialog)
    except Exception:
        pass
    dlg.show(); dlg.raise_(); dlg.activateWindow()
    return dlg