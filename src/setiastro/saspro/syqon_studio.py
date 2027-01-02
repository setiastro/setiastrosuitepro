# src/setiastro/saspro/syqon_studio.py
"""
SyQon Studio integration for SASpro.

This is how SASpro runs every SyQon model. It drives SyQon's single
all-inclusive local **neural CLI** that ships inside SyQon Studio (see
https://syqon.eu/develop). The standalone models SASpro used to run itself
(Nadir / Axiom, Prism, Parallax) and the standalone Starless program are
discontinued; syqon_presets.studio_preset() maps their old presets to this.

The CLI runs every SyQon neural process behind one stable, versioned contract:

    syqon-cli --model MODEL [OPTIONS] INPUT OUTPUT

There is also an interactive editor mode, driven by `-gui`:

    syqon-cli -gui [--overwrite] INPUT OUTPUT

The editor presents SyQon's model picker, ROI selector, toggleable autostretch
(display-only — not baked into the result), and processing-intensity controls.
It blocks the host process until the user clicks Done (exit 0, saved output
path on stdout) or Cancel (exit 20). Input and output must share a container
format (TIFF→TIFF, FITS→FITS, XISF→XISF, PNG→PNG, JPEG→JPEG). Authentication
and model licensing behave the same as the headless path.

Design notes / invariants (per the published developer contract):

  * The executable is discovered, never assumed to be on PATH. Order:
      1. previously validated path (QSettings)
      2. $SYQON_CLI_PATH
      3. standard install location for the platform
      4. Windows App Paths registry key
      5. user-selected path (Locate…)
    It is validated with `--version` (exit 0) before use.

  * Entitlement is device-bound to the signed-in Studio account. Flags never
    unlock a model; a licensed model the account lacks fails with exit 4. We
    surface that as an "authenticate in Studio" message rather than an error.

  * We never touch model weights. We select a public identifier (e.g.
    `prism-essential`) and the licensed CLI resolves the installed asset.

  * Process contract:
      - shell disabled, argv array
      - stdout on exit 0 == absolute saved-output path + newline
      - stderr == progress ("model 42%") + diagnostics
      - exit code carries the failure class (0..7, 20 = GUI cancel, 130)
      - SIGINT/terminate cancels; no partial output is published

  * Studio before 1.2 has no command-line tool (Linux is still on 1.1.9):
    the selected file is the Studio app, which opens every argument as an
    image. `--version` tells the two apart (probe_studio). Before 1.2 the
    image is opened in the app alone, the user processes and saves it there,
    and the saved file is picked up from the run's folder (_run_in_app).

  * SASpro documents are in-memory float arrays, so we round-trip through a
    32-bit-float temp file and let the CLI own all preprocessing / tiling /
    reconstruction. No SASpro-side stretch is applied.

This module is intentionally standalone. `syqon_tools.py` imports the page
lazily so there is no import cycle (this module imports a couple of shared
helpers from `syqon_tools` at load time; `syqon_tools` must not import this at
module top level).
"""
from __future__ import annotations

import os
import re
import sys
import time
import shutil
import tempfile
import subprocess
import threading
from pathlib import Path

import numpy as np

from PyQt6.QtCore import Qt, QSettings, QUrl, QThread, pyqtSignal, QCoreApplication, QT_TRANSLATE_NOOP
from PyQt6.QtGui import QIcon, QPixmap, QDesktopServices
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QFormLayout, QGroupBox,
    QLabel, QPushButton, QComboBox, QCheckBox, QSpinBox, QDoubleSpinBox,
    QSlider, QLineEdit, QProgressBar, QStackedWidget, QMessageBox, QFileDialog,
)

from setiastro.saspro.legacy.image_manager import save_image, load_image

# Shared helpers from the hub. syqon_tools imports THIS module lazily, so this
# top-level import does not create a cycle.
from setiastro.saspro.syqon_tools import _WorkerCloseGuardMixin
from setiastro.saspro.syqon_presets import AXIOM_FREE, SR_SCALES, STUDIO_DEFAULTS, sr_scale
from setiastro.saspro.thread_keeper import start_owned_thread, thread_running
from setiastro.saspro.widgets.image_utils import extract_mask_resized, nearest_resize_2d

# Stars-only / gradient side-products are pushed into a new view.
from setiastro.saspro.remove_stars import _push_as_new_doc, _extract_stars_only
from setiastro.saspro.widgets.guide_hint import point_at


def _tr(text: str) -> str:
    return QCoreApplication.translate("SyQonStudio", text)


def _set_tip(text: str, *widgets) -> None:
    """One tooltip on a control and the labels that name it (None is skipped)."""
    for w in widgets:
        if w is not None:
            w.setToolTip(text)


# ─────────────────────────────────────────────────────────────────────────────
# Model registry — stable CLI identifiers (from --list-models / the dev docs).
# Order here is the dropdown order. `family` drives which option page shows.
#
# `studio-gui` is a synthetic entry that does NOT correspond to a --model id;
# it opens the Studio editor via `-gui` and lets the user pick the model,
# ROI, autostretch and intensity interactively. We keep it in this list so it
# shares the same dropdown / preset / dispatch plumbing as the headless models.
# ─────────────────────────────────────────────────────────────────────────────
# (identifier, friendly label, access, family, input contract note)
STUDIO_MODELS: list[tuple[str, str, str, str, str]] = [
    # The label (index 1) and input-contract note (index 4) are display text,
    # marked for translation and translated where shown ("SyQonStudio").
    ("studio-gui",      QT_TRANSLATE_NOOP("SyQonStudio", "Studio Editor (GUI) — ROI · Autostretch · Intensity"), "Included", "gui", QT_TRANSLATE_NOOP("SyQonStudio", "Any supported format (TIFF/FITS/XISF/PNG/JPEG)")),
    ("prism-essential", QT_TRANSLATE_NOOP("SyQonStudio", "Prism Essential — Denoise"),       "Included", "prism",         QT_TRANSLATE_NOOP("SyQonStudio", "Linear RGB or mono")),
    ("prism-advanced",  QT_TRANSLATE_NOOP("SyQonStudio", "Prism Deep Advanced — Denoise"),   "Licensed", "prism",         QT_TRANSLATE_NOOP("SyQonStudio", "Linear RGB or mono")),
    ("prism-ultra",     QT_TRANSLATE_NOOP("SyQonStudio", "Prism Deep Ultra — Denoise"),      "Licensed", "prism",         QT_TRANSLATE_NOOP("SyQonStudio", "Linear or non-linear")),
    ("prism-max",       QT_TRANSLATE_NOOP("SyQonStudio", "Prism Deep Max — Denoise"),        "Licensed", "prism",         QT_TRANSLATE_NOOP("SyQonStudio", "Linear or non-linear")),
    ("prism-quantum",   QT_TRANSLATE_NOOP("SyQonStudio", "Prism Quantum — Denoise"),         "Licensed", "prism",         QT_TRANSLATE_NOOP("SyQonStudio", "Linear or non-linear")),
    ("prism-legacy-v1", QT_TRANSLATE_NOOP("SyQonStudio", "Prism Legacy V1 — Denoise"),       "Licensed", "prism",         QT_TRANSLATE_NOOP("SyQonStudio", "Legacy display-domain input")),
    ("prism-legacy-v2", QT_TRANSLATE_NOOP("SyQonStudio", "Prism Legacy V2 — Denoise"),       "Licensed", "prism",         QT_TRANSLATE_NOOP("SyQonStudio", "Robust linear input")),
    ("parallax-nano",   QT_TRANSLATE_NOOP("SyQonStudio", "Parallax Nano — Correct / Reduce / Deblur"), "Free", "parallax", QT_TRANSLATE_NOOP("SyQonStudio", "Linear or non-linear")),
    ("parallax",        QT_TRANSLATE_NOOP("SyQonStudio", "Parallax — Correct / Reduce / Deblur"), "Licensed", "parallax",  QT_TRANSLATE_NOOP("SyQonStudio", "Linear or non-linear")),
    ("parallax-v2",     QT_TRANSLATE_NOOP("SyQonStudio", "Parallax V2 Fast — Correct / Reduce / Deblur"), "Licensed", "parallax", QT_TRANSLATE_NOOP("SyQonStudio", "Linear or non-linear")),
    ("parallax-ultra",  QT_TRANSLATE_NOOP("SyQonStudio", "Parallax V2 Ultra — Correct / Reduce / Deblur"), "Licensed", "parallax", QT_TRANSLATE_NOOP("SyQonStudio", "Linear or non-linear")),
    ("parallax-natural", QT_TRANSLATE_NOOP("SyQonStudio", "Parallax V2 Natural — Correct / Reduce / Deblur"), "Licensed", "parallax", QT_TRANSLATE_NOOP("SyQonStudio", "Linear or non-linear")),
    ("parallax-planet", QT_TRANSLATE_NOOP("SyQonStudio", "Parallax Planet — Planetary sharpening"), "Licensed", "planet", QT_TRANSLATE_NOOP("SyQonStudio", "Linear or non-linear")),
    ("parallax-sr",     QT_TRANSLATE_NOOP("SyQonStudio", "Parallax Super Resolution — Deep sky"), "Licensed", "superres", QT_TRANSLATE_NOOP("SyQonStudio", "Linear or non-linear")),
    ("parallax-sr-planet", QT_TRANSLATE_NOOP("SyQonStudio", "Parallax Super Resolution — Planetary"), "Licensed", "superres", QT_TRANSLATE_NOOP("SyQonStudio", "Linear or non-linear")),
    ("axiom-mini",      QT_TRANSLATE_NOOP("SyQonStudio", "Axiom Mini — Starless"),           "Free",     "axiom",         QT_TRANSLATE_NOOP("SyQonStudio", "Linear (Axiom stretch) or non-linear")),
    ("axiom",           QT_TRANSLATE_NOOP("SyQonStudio", "Axiom V4 — Starless"),             "Licensed", "axiom",         QT_TRANSLATE_NOOP("SyQonStudio", "Linear (Axiom stretch) or non-linear")),
    ("deep-gradient-mini", QT_TRANSLATE_NOOP("SyQonStudio", "Deep Gradient Mini — Gradient removal"), "Free", "deep-gradient", QT_TRANSLATE_NOOP("SyQonStudio", "Linear RGB or mono")),
    ("deep-gradient",   QT_TRANSLATE_NOOP("SyQonStudio", "Deep Gradient Pro (Untested Beta) — Gradient removal"), "Licensed", "deep-gradient", QT_TRANSLATE_NOOP("SyQonStudio", "Linear RGB or mono; needs the internet")),
]

_MODEL_INDEX = {m[0]: m for m in STUDIO_MODELS}


def studio_family_for(model_id: str) -> str:
    m = _MODEL_INDEX.get(str(model_id))
    return m[3] if m else "prism"


# The step an applied result gets in the image's history, by model family.
STUDIO_STEPS = {
    "prism": "Denoise (SyQon Studio)",
    "parallax": "Sharpen (SyQon Studio)",
    "planet": "Planetary Sharpen (SyQon Studio)",
    "superres": "Super Resolution (SyQon Studio)",
    "axiom": "Stars Removed (SyQon Studio)",
    "deep-gradient": "Gradient Removed (SyQon Studio)",
    "gui": "SyQon Studio Edit",
}


def studio_preview_refusal(doc, model_id: str) -> str:
    """Why this model can't run on this image, or "". A preview stands for part
    of an image, so a result of another size has nowhere to go."""
    if studio_family_for(model_id) == "superres" and getattr(doc, "_roi_info", None):
        return _tr("Super resolution makes the image larger, so it can't run on a preview. "
                   "Click the full image, then run it again.")
    return ""


def studio_size_metadata(doc, in_shape, out_shape, step_name: str) -> dict:
    """The document's metadata carried over to a super resolution result: plate
    solution, Lunar Solver placement, pixel size and scale cards. {} when the
    size did not change (or not by a whole factor)."""
    try:
        (ih, iw), (oh, ow) = in_shape[:2], out_shape[:2]
        if (ih, iw) == (oh, ow) or np.asarray(doc.image).shape[:2] != (ih, iw):
            return {}
        s = ow // iw
        if (oh, ow) != (ih * s, iw * s):
            return {}
        # Studio puts pixel centres where cv2.resize does (measured on 1.2.4).
        off = (s - 1.0) / 2.0
        M = np.array([[s, 0.0, off], [0.0, s, off], [0.0, 0.0, 1.0]])
        from setiastro.saspro.wcs_update import metadata_after_geometry
        meta = metadata_after_geometry(dict(getattr(doc, "metadata", None) or {}),
                                       M, in_shape, out_shape, step_name=step_name)
        for k in ("command_id", "cid", "preset", "preset_dict"):
            meta.pop(k, None)
        return meta
    except Exception as e:
        print(f"[SyQon Studio] header update after super resolution failed: {e}")
        return {}


def fill_sr_scales(combo: QComboBox, model_id: str, scale) -> None:
    """The enlargements `model_id` offers, with the nearest to `scale` picked."""
    combo.blockSignals(True)
    combo.clear()
    for s in SR_SCALES.get(str(model_id), SR_SCALES["parallax-sr"]):
        combo.addItem(f"{s}x", userData=s)
    combo.setCurrentIndex(combo.findData(sr_scale(model_id, scale)))
    combo.blockSignals(False)


_STUDIO_BUY_URL = "https://syqon.eu/syqonstudio"


def studio_axiom_model(settings: QSettings | None = None) -> str:
    """The Axiom model star removal starts with: the one picked last in SyQon
    Tools, else the free one (an account always has it)."""
    s = settings if settings is not None else QSettings()
    for key in ("syqon/studio/axiom_model", "syqon/studio/model"):
        mid = str(s.value(key, "", type=str) or "")
        if mid in _MODEL_INDEX and studio_family_for(mid) == "axiom":
            return mid
    return AXIOM_FREE


def saved_studio_preset(settings: QSettings | None = None) -> dict:
    """SyQon Tools' own settings, as saved by its last run: what a shortcut with
    no settings of its own runs."""
    s = settings if settings is not None else QSettings()
    return {"family": "studio",
            **{k: s.value("syqon/studio/" + k[len("studio_"):], d, type=type(d))
               for k, d in STUDIO_DEFAULTS.items()}}


# ─────────────────────────────────────────────────────────────────────────────
# CLI discovery / validation
# ─────────────────────────────────────────────────────────────────────────────
def _resolve_bundle(path: str) -> str:
    """If given a macOS .app bundle, resolve to the syqon-cli binary inside it."""
    if not path:
        return path
    if sys.platform == "darwin" and path.endswith(".app") and os.path.isdir(path):
        inner = os.path.join(path, "Contents", "MacOS", "syqon-cli")
        if os.path.isfile(inner):
            return inner
    return path


def _windows_app_path(exe_name: str = "syqon-cli.exe") -> str | None:
    if os.name != "nt":
        return None
    try:
        import winreg  # type: ignore
        key = r"Software\Microsoft\Windows\CurrentVersion\App Paths\\" + exe_name
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key) as k:
            val, _ = winreg.QueryValueEx(k, "")
            val = str(val or "").strip().strip('"')
            return val or None
    except Exception:
        return None


def studio_cli_candidates() -> list[str]:
    """Ordered, de-duplicated list of paths to probe (env → standard → registry)."""
    out: list[str] = []

    env = os.environ.get("SYQON_CLI_PATH", "").strip()
    if env:
        out.append(env)

    if sys.platform == "darwin":
        out.append("/Applications/SyQon Studio.app/Contents/MacOS/syqon-cli")
        out.append(str(Path.home() / "Applications" / "SyQon Studio.app" / "Contents" / "MacOS" / "syqon-cli"))
    elif os.name == "nt":
        reg = _windows_app_path()
        if reg:
            out.append(reg)
        local = os.environ.get("LOCALAPPDATA", "")
        if local:
            out.append(str(Path(local) / "Programs" / "SyQon Studio" / "syqon-cli.exe"))
    else:
        # Linux: prefer the CLI on $PATH (this is where the .deb installs it,
        # /usr/bin/syqon-cli, same pattern as astap et al.). Fall back to the
        # standard install location, then to common AppImage / tarball drops.
        which = shutil.which("syqon-cli")
        if which:
            out.append(which)
        out.append("/usr/bin/syqon-cli")
        out.append("/usr/local/bin/syqon-cli")
        out.append("/opt/SyQonStudio/syqon-cli")
        out.append("/opt/syqon-studio/syqon-cli")
        # User-scoped installs (pipx / local tarball / extracted AppImage in $HOME)
        home = Path.home()
        out.append(str(home / ".local" / "bin" / "syqon-cli"))
        out.append(str(home / "Applications" / "SyQonStudio" / "syqon-cli"))
        out.append(str(home / "Applications" / "syqon-studio" / "syqon-cli"))

    # de-dup, keep order
    seen: set[str] = set()
    uniq: list[str] = []
    for p in out:
        p = _resolve_bundle(p.strip())
        if p and p not in seen:
            seen.add(p)
            uniq.append(p)
    return uniq


# The first Studio whose syqon-cli takes the contract above. Before it there
# is no command-line tool (Linux is still on 1.1.9): the Studio app opens every
# argument as an image, so it tried to open SASpro's output path, and
# `--version` printed "[INFO] Loading file from path: <cwd>/--version".
CLI_SINCE = (1, 2)
_VERSION = re.compile(r"(\d+)\.(\d+)(?:\.(\d+))?")
_PROBES: dict = {}


def probe_studio(path: str, timeout: float = 20.0) -> dict:
    """
    What `path` is, from one `--version` run, cached per file (path, size,
    modified time) so the Studio app is not asked again on every run:

      ok       it exited 0
      cli      it printed a version of CLI_SINCE or later: drive the CLI
               contract. Otherwise (no version line, or an older one) the
               image is opened in the app instead (_run_in_app).
      version  the printed version ("1.2.0"), else the one in the file name
               (SyQon_Studio-1.1.9-x86_64.AppImage), else ""
      text     the version line as printed, or the error, for the status line

    Log lines ("[INFO] ...", "[ONNX] ...") are never taken for the version.
    """
    path = _resolve_bundle((path or "").strip())
    if not path or not os.path.isfile(path):
        return {"ok": False, "cli": False, "version": "", "text": _tr("No such file")}
    try:
        st = os.stat(path)
        key = (os.path.normcase(os.path.abspath(path)), st.st_size, st.st_mtime_ns)
    except OSError:
        key = None
    if key in _PROBES:
        return dict(_PROBES[key])
    try:
        r = subprocess.run(
            [path, "--version"],
            capture_output=True, text=True, timeout=timeout,
            **({"creationflags": 0x08000000} if os.name == "nt" else {}),  # CREATE_NO_WINDOW
        )
    except Exception as e:
        return {"ok": False, "cli": False, "version": "", "text": f"{type(e).__name__}: {e}"}
    lines = [ln.strip() for ln in f"{r.stdout or ''}\n{r.stderr or ''}".splitlines() if ln.strip()]
    line = next((ln for ln in lines if not ln.startswith("[") and _VERSION.search(ln)), "")
    m = _VERSION.search(line) if line else None
    cli = r.returncode == 0 and m is not None and (int(m.group(1)), int(m.group(2))) >= CLI_SINCE
    if m is None:
        m = _VERSION.search(os.path.basename(path))
    res = {
        "ok": r.returncode == 0,
        "cli": cli,
        "version": m.group(0) if m else "",
        "text": line or (lines[0] if lines else f"exit {r.returncode}"),
    }
    if key is not None and res["ok"]:
        _PROBES[key] = res
    return dict(res)


def validate_studio_cli(path: str, timeout: float = 20.0) -> tuple[bool, str]:
    """Run `<cli> --version`. Returns (ok, version_or_error_text)."""
    probe = probe_studio(path, timeout)
    return probe["ok"], probe["text"]


def list_studio_models(path: str, timeout: float = 20.0) -> set[str]:
    """
    Best-effort `--list-models`. Returns the set of known identifiers that
    appear in the CLI's output (so the UI can annotate what's actually
    installed/entitled). Empty set means "couldn't determine".

    `studio-gui` is a synthetic entry (not a real --model), so we never
    try to match it against the CLI's model list.
    """
    path = _resolve_bundle((path or "").strip())
    if not path or not os.path.isfile(path):
        return set()
    try:
        r = subprocess.run(
            [path, "--list-models"],
            capture_output=True, text=True, timeout=timeout,
            **({"creationflags": 0x08000000} if os.name == "nt" else {}),
        )
        blob = (r.stdout or "") + "\n" + (r.stderr or "")
        found = {
            mid for mid in _MODEL_INDEX
            if studio_family_for(mid) != "gui"
            and re.search(rf"(?<![\w-]){re.escape(mid)}(?![\w-])", blob)
        }
        return found
    except Exception:
        return set()


def find_studio_cli(settings: QSettings | None = None) -> str | None:
    """Return the first candidate (incl. remembered path) that validates."""
    cands: list[str] = []
    if settings is not None:
        remembered = str(settings.value("syqon/studio/cli_path", "", type=str) or "").strip()
        if remembered:
            cands.append(remembered)
    cands.extend(studio_cli_candidates())

    seen: set[str] = set()
    for c in cands:
        c = _resolve_bundle(c)
        if not c or c in seen:
            continue
        seen.add(c)
        ok, _ = validate_studio_cli(c)
        if ok:
            return c
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Argument construction (pure function — unit-testable without Qt)
# ─────────────────────────────────────────────────────────────────────────────
def build_studio_argv(
    exe: str,
    model_id: str,
    in_path: str,
    out_path: str,
    *,
    domain: str = "auto",
    tile: int | None = None,
    overlap: int | None = None,
    application: float | None = None,
    # parallax
    parallax_family: str = "aesthetics",
    parallax_correction: bool = True,
    parallax_reduction: bool = True,
    parallax_reduction_level: int = 5,
    parallax_deblur: bool = True,
    parallax_deblur_strength: float = 0.5,
    # axiom
    axiom_stretch: str = "auto",
    axiom_black: float | None = None,
    axiom_mid: float | None = None,
    axiom_white: float | None = None,
    stars_output: str | None = None,
    # deep gradient
    gradient_output: str | None = None,
    # planetary sharpening
    planet_amount: int = 50,
    planet_ultra: bool = False,
    # super resolution
    scale: int = 2,
    precision: str = "f32",
    overwrite: bool = True,
) -> list[str]:
    """
    Build the full argv for one Studio CLI invocation. `model_id` chooses which
    model-specific flags are emitted. Positional INPUT/OUTPUT come last, per the
    canonical `syqon-cli --model MODEL [OPTIONS] INPUT OUTPUT`.

    The synthetic `studio-gui` id uses the editor contract instead:
    `syqon-cli -gui [--overwrite] INPUT OUTPUT`. No --model, no per-model
    flags, no domain/precision/tile — the editor exposes all of that.
    """
    family = studio_family_for(model_id)

    # GUI editor path — launches the Studio editor and blocks until the user
    # clicks Done (exit 0) or Cancel (exit 20). The user picks the model,
    # draws the ROI, toggles autostretch and sets intensity inside the editor.
    if family == "gui":
        argv_gui: list[str] = [exe, "-gui"]
        if overwrite:
            argv_gui += ["--overwrite"]
        argv_gui += [str(in_path), str(out_path)]
        return argv_gui

    argv: list[str] = [exe, "--model", model_id]

    # Domain: pass explicitly (auto lets the CLI read container metadata).
    if domain:
        argv += ["--domain", str(domain)]

    # Output sample representation. We keep the in-app round-trip at f32.
    argv += ["--precision", str(precision)]

    # Tile / overlap are advisory for fixed-contract models; Deep Gradient
    # manages its own fixed image contract, so we don't send them there.
    if family in ("prism", "parallax"):
        if tile is not None:
            argv += ["--tile-size", str(int(tile))]
        if overlap is not None:
            argv += ["--overlap", str(int(overlap))]

    # Blend inferred result with original — meaningful for Prism.
    if family == "prism" and application is not None:
        argv += ["--application", f"{float(application):.4f}"]

    if family == "parallax":
        # Nano and the V2 models have one set each and refuse --family.
        if model_id == "parallax":
            argv += ["--family", str(parallax_family)]
        argv += ["--correction", "true" if parallax_correction else "false"]
        argv += ["--reduction", "true" if parallax_reduction else "false"]
        if parallax_reduction:
            argv += ["--reduction-level", str(int(parallax_reduction_level))]
        argv += ["--deblur", "true" if parallax_deblur else "false"]
        if parallax_deblur:
            argv += ["--deblur-strength", f"{float(parallax_deblur_strength):.4f}"]

    elif family == "axiom":
        argv += ["--axiom-stretch", str(axiom_stretch)]
        if axiom_stretch == "custom":
            if axiom_black is not None:
                argv += ["--axiom-black", f"{float(axiom_black):.6f}"]
            if axiom_mid is not None:
                argv += ["--axiom-mid", f"{float(axiom_mid):.6f}"]
            if axiom_white is not None:
                argv += ["--axiom-white", f"{float(axiom_white):.6f}"]
        if stars_output:
            argv += ["--stars-output", str(stars_output)]

    elif family == "deep-gradient":
        if gradient_output:
            argv += ["--gradient-output", str(gradient_output)]

    elif family == "planet":
        argv += ["--planet-amount", str(min(100, max(1, int(planet_amount))))]  # 0 is refused
        if planet_ultra:
            argv += ["--planet-ultra"]

    elif family == "superres":
        argv += ["--scale", str(sr_scale(model_id, scale))]

    if overwrite:
        argv += ["--overwrite"]

    argv += [str(in_path), str(out_path)]
    return argv


# Failure-contract exit codes → human text (developer docs §"Failure contract").
# 20 is the GUI-editor cancel code; we treat it as a user cancel (not an error)
# before this map is ever consulted, but it's listed here for completeness.
# Display text: marked here, translated where it is looked up ("SyQonStudio").
_EXIT_MESSAGES = {
    1: QT_TRANSLATE_NOOP("SyQonStudio", "SyQon CLI reported a general error. The original image was kept."),
    2: QT_TRANSLATE_NOOP("SyQonStudio",
        "The model could not take this input: an option or the input domain does not suit it. "
        "Set Input domain to Linear or Non-linear in SyQon Tools and run again; some models "
        "need linear input."),
    3: QT_TRANSLATE_NOOP("SyQonStudio", "Input/output path error (existence, permissions, or overwrite policy)."),
    4: QT_TRANSLATE_NOOP("SyQonStudio",
        "SyQon Studio did not allow this model: you are not signed in, or your account does "
        "not include it. Open SyQon Studio, sign in, and check that this model is part of "
        "your license."),
    5: QT_TRANSLATE_NOOP("SyQonStudio", "Inference failed — no output was produced."),
    6: QT_TRANSLATE_NOOP("SyQonStudio", "Output encoding failed. Try a different precision or destination."),
    7: QT_TRANSLATE_NOOP("SyQonStudio", "The Studio editor failed to launch, crashed, or could not hand the image back. Check the Studio installation."),
    20: QT_TRANSLATE_NOOP("SyQonStudio", "Cancelled from the SyQon Studio editor."),
}


def _stop_cli_process(p) -> None:
    """
    Stop syqon-cli and everything it started. Even headless, syqon-cli runs the
    work in a child "SyQon Studio.exe" (and -gui shows its editor that way), so
    terminating the CLI alone leaves the engine running until it notices. The
    children are listed first, while the CLI is still their parent, then all
    are terminated. Nothing here waits: the worker's own wait() sees the CLI
    exit. (taskkill /T, the Siril bridge's way, also takes the tree but blocks
    for several seconds while the engine tears down its GPU context.)
    """
    try:
        if p is None or p.poll() is not None:
            return
        kids = []
        try:
            import psutil
            kids = psutil.Process(p.pid).children(recursive=True)
        except Exception:
            kids = None
        if kids is None and os.name == "nt":
            # No psutil: let taskkill find and end the tree.
            subprocess.Popen(
                ["taskkill", "/PID", str(p.pid), "/T", "/F"],
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                creationflags=0x08000000,  # CREATE_NO_WINDOW
            )
            return
        p.terminate()
        for c in kids or ():
            try:
                c.terminate()
            except Exception:
                pass
    except Exception:
        try:
            p.kill()
        except Exception:
            pass


def _same_file(a: str, b: str) -> bool:
    try:
        return (os.path.normcase(os.path.realpath(a)) == os.path.normcase(os.path.realpath(b)))
    except Exception:
        return False


# ─────────────────────────────────────────────────────────────────────────────
# Stars-only layer
#
# Studio's own stars layer is a SCREEN layer (SYQON_STAR_LAYER_FORMAT = SCREEN,
# SYQON_STAR_RECOMBINATION = SETIASTRO_SCREEN): screen(starless, stars) gives
# back the original. Headless Axiom writes it to the --stars-output path we
# choose. The editor (-gui) takes no such flag; its "Save star mask" writes
# the layer beside the input as syqon_<input stem>_stars.<ext>, which is why
# the worker gives each run a private directory and looks there. When Studio
# hands back no layer, the same layer is derived by unscreen.
# ─────────────────────────────────────────────────────────────────────────────
def _header_is_star_removal(hdr) -> bool:
    """True when a Studio output header says Axiom made it. Headless runs stamp
    SYQON_CLI_MODEL; the editor stamps SYQON_AXIOM_* cards instead."""
    if hdr is None:
        return False
    try:
        if str(hdr.get("SYQON_CLI_MODEL", "")).strip().lower().startswith("axiom"):
            return True
        return any(str(k).upper().startswith("SYQON_AXIOM") for k in hdr.keys())
    except Exception:
        return False


def _find_editor_star_layer(run_dir: str, exclude=()) -> str | None:
    """The stars layer the Studio editor saved into this run's directory, or
    None. Studio's dot-prefixed .syq-export-* files are its own leftover
    copies and are skipped. The layer is recognised by its star-layer card,
    or failing that by Studio's _stars file name."""
    if not run_dir or not os.path.isdir(run_dir):
        return None
    skip = {os.path.normcase(os.path.abspath(p)) for p in exclude if p}
    named = None
    from astropy.io import fits as _fits
    for name in sorted(os.listdir(run_dir)):
        path = os.path.join(run_dir, name)
        if name.startswith(".") or not os.path.isfile(path):
            continue
        if os.path.normcase(os.path.abspath(path)) in skip:
            continue
        try:
            if "SYQON_STAR_LAYER_FORMAT" in _fits.getheader(path):
                return path
        except Exception:
            pass
        if named is None and os.path.splitext(name)[0].lower().endswith("_stars"):
            named = path
    return named


def _unscreen_star_layer(original: np.ndarray, starless: np.ndarray) -> np.ndarray | None:
    """
    Stars-only layer from the image before and after star removal:

        stars = 1 - (1 - original) / (1 - starless)

    the inverse of screen(starless, stars) = 1 - (1 - starless)(1 - stars).
    This is the layer Studio itself writes; on an axiom-mini run the two
    agreed to 1e-7. Plain original - starless is short by stars*starless,
    which costs the star cores most where they sit on nebulosity.

    Screen is defined on [0, 1], so an image that peaks above 1 is scaled by
    its peak and the stars scaled back. Returns None when the two images do
    not share a geometry.
    """
    o = np.nan_to_num(np.asarray(original, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    s = np.nan_to_num(np.asarray(starless, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if o.shape[:2] != s.shape[:2]:
        return None
    if o.ndim == 2 and s.ndim == 3:
        o = o[..., None]
    elif s.ndim == 2 and o.ndim == 3:
        s = s[..., None]
    peak = max(float(o.max()), float(s.max()), 1.0)
    if peak > 1.0:
        o = o / peak
        s = s / peak
    stars = _extract_stars_only(o, s, mode="unscreen")
    if peak > 1.0:
        stars = stars * peak
    return np.ascontiguousarray(stars, dtype=np.float32)


# Everything SyQon Studio returns goes back through the active mask, whatever
# the model family and whatever was done in the editor: white takes Studio's
# result, black keeps the image as it was, gray blends. The mask is captured
# when the run starts, together with the image Studio is given, so changing
# masks while Studio works (an editor session can last minutes) changes nothing.
def studio_mask_snapshot(doc, src: np.ndarray):
    """(mask, mask_id) for a run starting now: the active mask sized to src,
    or (None, None) when there is none."""
    try:
        m = extract_mask_resized(doc, int(src.shape[0]), int(src.shape[1]))
    except Exception:
        m = None
    if m is None:
        return None, None
    return m, (getattr(doc, "active_mask_id", None) or None)


def studio_apply_mask(primary_rgb, orig_rgb, mask, secondary=None, *, stars_layer=False):
    """
    Blend Studio's result through the mask captured at the start of the run:
    out = m*result + (1-m)*image sent.

    primary_rgb / orig_rgb are HxWx3 float32: Studio's result and the image it
    was given. Returns (primary_rgb, secondary, applied). No clip here: the
    caller keeps the document's range as before.

    A stars-only layer is multiplied by the mask, so protected areas give no
    stars (as Remove Stars does). A Deep Gradient background model is left
    whole, as ABE leaves its background model.

    A result whose size differs from the image sent cannot be lined up with the
    mask: it comes back as Studio returned it, with applied=False.
    """
    if mask is None:
        return primary_rgb, secondary, False
    p = np.asarray(primary_rgb, dtype=np.float32)
    o = np.asarray(orig_rgb, dtype=np.float32)
    if p.shape != o.shape:
        return primary_rgb, secondary, False
    m = np.asarray(mask, dtype=np.float32)
    if m.shape != p.shape[:2]:
        m = nearest_resize_2d(m, p.shape[0], p.shape[1])
    m3 = m[..., None]
    out = (p * m3 + o * (1.0 - m3)).astype(np.float32, copy=False)
    if stars_layer and secondary is not None:
        s = np.asarray(secondary, dtype=np.float32)
        ms = m if s.shape[:2] == m.shape else nearest_resize_2d(m, s.shape[0], s.shape[1])
        secondary = (s * (ms[..., None] if s.ndim == 3 else ms)).astype(np.float32, copy=False)
    return out, secondary, True


def studio_input_headers(doc):
    """
    (header, wcs_header) for the temp FITS SASpro hands to Studio: the
    document's full current header plus its plate solution, picked the way
    Save As picks them (DocManager.save_document) so Studio sees what a saved
    FITS would carry. Studio reads that header: the WCS drives DeepGradient's
    survey reference and colour correction, and --domain auto reads the
    container metadata. Copies, so the worker never shares the document's
    live headers. Either may be None.
    """
    from astropy.io import fits as _fits
    meta = getattr(doc, "metadata", None) or {}

    def _as_header(v):
        if isinstance(v, _fits.Header):
            return v.copy()
        if isinstance(v, dict):
            try:
                return _fits.Header(v)
            except Exception:
                return None
        return None

    # original_header first: it is the canonical CURRENT header (solver,
    # header editors and WCS Update write it); fits_header is as loaded.
    header = None
    if isinstance(meta.get("original_header"), _fits.Header):
        header = meta["original_header"].copy()
    else:
        for key in ("fits_header", "original_header", "header"):
            header = _as_header(meta.get(key))
            if header is not None:
                break
    return header, _as_header(meta.get("wcs_header"))


def use_saved_button(parent) -> QPushButton:
    """
    "Use Saved File…" for a run in the Studio app (before 1.2), hidden until
    the worker's app_wait. The caller connects clicked to pick_app_result and
    hands the path to the worker's use_file.
    """
    btn = QPushButton(_tr("Use Saved File…"), parent)
    btn.setToolTip(_tr("Import the image you saved in SyQon Studio when it is not in the "
                       "folder SASpro is watching: choose it in any folder (FITS, TIFF or XISF)."))
    btn.setVisible(False)
    return btn


def pick_app_result(parent) -> str:
    """The image the user saved from the Studio app, from any folder; "" if none."""
    # Both cases: a Linux file system tells .FIT from .fit.
    exts = " ".join(f"*{e} *{e.upper()}" for e in _SyQonStudioCLIThread._APP_SAVE_EXTS)
    path, _ = QFileDialog.getOpenFileName(
        parent, _tr("Choose the image you saved in SyQon Studio"),
        str(Path.home()), f"FITS / TIFF / XISF ({exts})")
    return path or ""


# ─────────────────────────────────────────────────────────────────────────────
# Worker thread
# ─────────────────────────────────────────────────────────────────────────────
class _SyQonStudioCLIThread(QThread):
    # (primary_rgb01 | None, secondary_rgb01 | None, info: dict, err: str)
    # err == "__cancelled__" for a user cancel (SASpro-side cancel, SIGINT/130,
    # or GUI-editor Cancel which exits 20).
    progress = pyqtSignal(int, str)
    result = pyqtSignal(object, object, dict, str)
    # Studio before 1.2: the image is open in the app and the worker waits
    # for the user's save (the run folder). UIs show "Use Saved File…".
    app_wait = pyqtSignal(str)

    def __init__(self, *, input_image, exe, model_id, argv_opts: dict,
                 want_secondary: bool, secondary_flag: str | None,
                 header=None, wcs_header=None, parent=None):
        super().__init__(parent)
        # The document's pixels exactly as stored: (H, W) mono or (H, W, 3).
        self.input_image = np.asarray(input_image, dtype=np.float32)
        # The document's header and plate solution (studio_input_headers),
        # written into the temp FITS so Studio sees the full metadata.
        self.header = header
        self.wcs_header = wcs_header
        self.exe = str(exe)
        self.model_id = str(model_id)
        self.argv_opts = dict(argv_opts or {})
        self.want_secondary = bool(want_secondary)
        # "--stars-output" | "--gradient-output" | None. None with
        # want_secondary is the editor: it takes no output flag, so its
        # stars layer is found in the run directory (or derived by unscreen).
        self.secondary_flag = secondary_flag
        self._cancel = False
        self._p = None
        self._run_dir = None
        self._tmp_in = None
        self._tmp_out = None
        self._tmp_sec = None
        self._picked = None

    def cancel(self):
        self._cancel = True
        # Closes the GUI editor too; the CLI then exits and the worker
        # reports a cancel.
        _stop_cli_process(self._p)

    def use_file(self, path: str):
        """The image the user saved from the Studio app somewhere other than
        the run folder (Use Saved File…). The wait in _run_in_app takes it."""
        self._picked = str(path or "") or None

    def _emit(self, pct: int, stage: str):
        self.progress.emit(int(np.clip(pct, 0, 100)), str(stage or ""))

    @staticmethod
    def _write_fits(path: str, arr: np.ndarray, header=None, wcs_header=None):
        """The image exactly as SASpro holds it, as 32-bit float FITS: no
        normalisation, no clipping, no channel replication, no colour profile.
        Mono stays a 2-D image; colour is written as the (3, H, W) cube FITS
        expects. Written with astropy directly so no export path can touch it
        (save_image's TIFF writer embeds a Display P3 ICC profile, which a
        colour-managed reader is entitled to convert).

        The header is the document's, merged and cleaned exactly as the FITS
        writer does it: structural cards rebuilt for this array, the plate
        solution merged in, and DATAMIN/DATAMAX and display-level cards made
        to agree with the data (a Siril DATAMAX=65535 over 0..1 data would
        tell Studio the frame is black). ROWORDER is stamped TOP-DOWN because
        that is how the rows are written; the header's WCS already describes
        top-down pixels (load_image flips it along with the data)."""
        from astropy.io import fits as _fits
        a = np.asarray(arr, dtype=np.float32)
        if a.ndim == 3 and a.shape[2] == 1:
            a = a[:, :, 0]
        if a.ndim == 3:
            a = np.ascontiguousarray(np.transpose(a[:, :, :3], (2, 0, 1)))
        hdr = None
        if header is not None or wcs_header is not None:
            try:
                from setiastro.saspro.legacy.image_manager import (
                    _build_fits_header_for_export, _sync_fits_level_cards)
                hdr = _build_fits_header_for_export(
                    a, original_header=header, wcs_header=wcs_header)
                hdr["BITPIX"] = -32
                hdr["BSCALE"] = 1.0
                hdr["BZERO"] = 0.0
                _sync_fits_level_cards(hdr, a, -32)
                hdr["ROWORDER"] = ("TOP-DOWN", "Row 0 is the top of the image")
            except Exception as e:
                # Pixels still go through; Studio just sees no metadata.
                print(f"[SyQon Studio] header not written ({type(e).__name__}: {e}); "
                      f"sending pixels only", flush=True)
                hdr = None
        _fits.PrimaryHDU(a, header=hdr).writeto(path, overwrite=True)

    @staticmethod
    def _load_result(path: str):
        """SyQon's output read back as it wrote it: (H, W) or (H, W, 3) float32,
        values untouched. Row order follows the same rule load_image applies:
        flipped only for an explicit ROWORDER = BOTTOM-UP. A result saved from
        the Studio app (before 1.2) may be TIFF or XISF: SASpro's loader."""
        from astropy.io import fits as _fits
        if os.path.splitext(path)[1].lower() not in (".fit", ".fits", ".fts"):
            img = load_image(path)[0]
            if img is None:
                return None
            img = np.asarray(img, dtype=np.float32)
            if img.ndim == 3:
                img = img[:, :, 0] if img.shape[2] == 1 else img[:, :, :3]
            return np.ascontiguousarray(img)
        with _fits.open(path, memmap=False) as hdul:
            hdu = next((h for h in hdul if getattr(h, "data", None) is not None), None)
            if hdu is None:
                return None
            arr = np.asarray(hdu.data, dtype=np.float32)
            roworder = str(hdu.header.get("ROWORDER", "")).strip().upper()
        if arr.ndim == 3 and arr.shape[0] in (1, 3, 4) and arr.shape[0] < arr.shape[-1]:
            arr = np.transpose(arr, (1, 2, 0))
        if arr.ndim == 3:
            arr = arr[:, :, 0] if arr.shape[2] == 1 else arr[:, :, :3]
        if roworder == "BOTTOM-UP":
            arr = arr[::-1]
        return np.ascontiguousarray(arr, dtype=np.float32)

    @staticmethod
    def _read_header(path: str):
        from astropy.io import fits as _fits
        try:
            return _fits.getheader(path)
        except Exception:
            return None

    # What the Studio app (before 1.2) may save that SASpro can take back at
    # full depth. PNG / JPEG are left alone.
    _APP_SAVE_EXTS = (".fit", ".fits", ".fts", ".tif", ".tiff", ".xisf")
    # A clean exit sooner than this is a hand-off to an open Studio, or an
    # image it could not open; later, the user closed Studio.
    _APP_QUICK_EXIT_S = 10.0
    # After an error exit, how long a save made as Studio closed may take to
    # show up and settle (two looks 0.5 s apart) before the run fails.
    _APP_EXIT_GRACE_S = 3.0

    @staticmethod
    def _is_star_layer(path: str) -> bool:
        if os.path.splitext(os.path.basename(path))[0].lower().endswith("_stars"):
            return True
        try:
            from astropy.io import fits as _fits
            return "SYQON_STAR_LAYER_FORMAT" in _fits.getheader(path)
        except Exception:
            return False

    def _run_in_app(self, exe, info, reader, stdout_lines, stderr_lines) -> str:
        """
        Studio before 1.2 has no command-line tool: the app opens every
        argument as an image. So it is given the input alone, the user
        processes and saves it there, and the result is the image that turns
        up in this run's folder (the one the input was opened from), or the
        input itself if Studio saves over it, or the file the user picks with
        Use Saved File… (use_file). A file counts once its size and time have
        held for one look and it loads; one that does not load yet (a write
        that paused) is looked at again when it changes.

        The app may hand the image to a Studio that is already open and exit
        at once, so a clean exit (0) does not end the wait: the status line
        says what happened and the wait goes on for a save, a picked file or
        Cancel. An exit with an error code ends the run with Studio's last
        output, after a short grace for a save that landed as it closed.
        Returns the result's path.
        """
        run_dir = self._run_dir
        before = set(os.listdir(run_dir))
        st = os.stat(self._tmp_in)
        in_sig = (st.st_size, st.st_mtime_ns)

        argv = [exe, self._tmp_in]
        info["command"] = argv
        print("\n[SyQon Studio launch: app, no CLI before 1.2]\nCMD:", " ".join(argv), flush=True)
        self._p = subprocess.Popen(
            argv,
            cwd=run_dir,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL,
            text=True, bufsize=1, universal_newlines=True,
            **({"creationflags": 0x08000000} if os.name == "nt" else {}),  # CREATE_NO_WINDOW
        )
        for pipe, sink, is_err in ((self._p.stdout, stdout_lines, False),
                                   (self._p.stderr, stderr_lines, True)):
            threading.Thread(target=reader, args=(pipe, sink, is_err), daemon=True).start()
        self._emit(10, self.tr("The image is open in SyQon Studio. Process it there and save "
                               "the result into this folder; SASpro imports it from there. "
                               "Cancel keeps the original image.\n{0}").format(run_dir))
        self.app_wait.emit(run_dir)

        started = time.monotonic()
        exited_at = None
        last: dict = {}
        bad: dict = {}
        while True:
            if self._cancel:
                raise RuntimeError("__cancelled__")

            picked, self._picked = self._picked, None
            if picked:
                self._emit(10, self.tr("Loading result…"))
                try:
                    loads = self._load_result(picked) is not None
                except Exception as e:
                    print(f"[SyQon Studio] could not read {picked}: {e!r}", flush=True)
                    loads = False
                if loads:
                    info["returncode"] = self._p.poll() if self._p is not None else None
                    info["saved_in_app"] = os.path.basename(picked)
                    info["picked_by_user"] = True
                    print(f"[SyQon Studio] chosen with Use Saved File: {picked}", flush=True)
                    self._p = None          # Studio stays open: the user closes it.
                    return picked
                self._emit(10, self.tr("SASpro could not read {0}. Choose another file, or "
                                       "click Cancel.").format(os.path.basename(picked)))

            names = [n for n in os.listdir(run_dir)
                     if n not in before and not n.startswith(".")
                     and os.path.splitext(n)[1].lower() in self._APP_SAVE_EXTS]
            ready = []
            for path in [os.path.join(run_dir, n) for n in sorted(names)] + [self._tmp_in]:
                try:
                    st = os.stat(path)
                except OSError:
                    continue
                sig = (st.st_size, st.st_mtime_ns)
                if path == self._tmp_in and sig == in_sig:
                    continue
                if sig[0] > 0 and last.get(path) == sig and bad.get(path) != sig:
                    ready.append(path)
                last[path] = sig
            primary = None
            for path in ready:
                if self._is_star_layer(path):
                    continue
                try:
                    loads = self._load_result(path) is not None
                except Exception:
                    loads = False
                if loads:
                    primary = path
                    break
                bad[path] = last[path]
            if primary:
                info["returncode"] = self._p.poll()
                info["saved_in_app"] = os.path.basename(primary)
                print(f"[SyQon Studio] saved in the app: {primary}", flush=True)
                # Studio stays open: the user closes it.
                self._p = None
                return primary

            # The app's exit, told once: what it means depends on how soon.
            rc = self._p.poll() if self._p is not None else None
            if rc is not None and exited_at is None:
                exited_at = time.monotonic()
                ran = exited_at - started
                info["returncode"] = rc
                print(f"[SyQon Studio] the app exited with code {rc} after {ran:.1f} s; "
                      f"nothing saved in {run_dir} yet", flush=True)
                if rc == 0 and ran < self._APP_QUICK_EXIT_S:
                    self._emit(10, self.tr(
                        "SyQon Studio closed straight away. If the image is open in a SyQon "
                        "Studio window, process and save it there. If it is not, Studio could "
                        "not open it: click Cancel."))
                elif rc == 0:
                    self._emit(10, self.tr(
                        "SyQon Studio was closed before a result was saved into the folder "
                        "SASpro is watching. If you saved it somewhere else, click Use Saved "
                        "File… to import it; otherwise click Cancel."))
            if rc not in (None, 0) and time.monotonic() - exited_at >= self._APP_EXIT_GRACE_S:
                msg = self.tr("SyQon Studio closed with exit code {0} before a result was "
                              "saved. The original image was kept.").format(rc)
                tail = "\n".join((stderr_lines or stdout_lines)[-6:]).strip()
                if tail:
                    msg = f"{msg}\n\n{tail}"
                raise RuntimeError(msg)
            time.sleep(0.5)

    def run(self):
        # Studio before 1.2 has no command-line tool, so the image is opened
        # in the app (_run_in_app) and the run is treated as an editor run:
        # what happens to it is chosen in Studio, not by the model picked here.
        probe = probe_studio(self.exe)
        in_app = probe["ok"] and not probe["cli"]
        fam = "gui" if in_app else studio_family_for(self.model_id)
        is_gui = (fam == "gui")

        info: dict = {
            "engine": "syqon_studio_cli",
            "model": self.model_id,
            "exe": self.exe,
            "mode": "app" if in_app else ("gui" if is_gui else "headless"),
            "studio_version": probe["version"],
        }
        stdout_lines: list[str] = []
        stderr_lines: list[str] = []
        re_pct = re.compile(r"(\d+)\s*%")

        def _reader(pipe, sink, is_stderr):
            try:
                for raw in pipe:
                    line = raw.rstrip("\r\n")
                    sink.append(line)
                    print(f"[SyQon Studio {'err' if is_stderr else 'out'}] {line}", flush=True)
                    # The GUI editor doesn't emit percent progress to stderr —
                    # don't try to parse it, so the indeterminate bar stays put.
                    if is_stderr and not is_gui:
                        m = re_pct.search(line)
                        if m:
                            self._emit(min(int(m.group(1)), 99), self.tr("SyQon Studio processing…"))
            except Exception as e:
                print(f"[SyQon Studio reader] {type(e).__name__}: {e}", flush=True)

        try:
            if self._cancel:
                raise RuntimeError("__cancelled__")

            exe = _resolve_bundle(self.exe)
            if not exe or not os.path.isfile(exe):
                raise RuntimeError(f"SyQon CLI not found:\n{self.exe}")

            tag = f"studio_{os.getpid()}_{int(time.time() * 1000)}"
            # A directory of its own per run: Studio writes files beside the
            # input that we never name (the editor's syqon_<stem>_stars layer,
            # and .syq-export-* copies it leaves behind), and the whole
            # directory goes when the run ends.
            run_dir = Path(tempfile.gettempdir()) / "SASpro_SyQon_Studio" / tag
            run_dir.mkdir(parents=True, exist_ok=True)
            self._run_dir = str(run_dir)
            # 32-bit float FITS both ways (the CLI requires matching
            # containers: FITS->FITS). FITS carries the data as-is; the TIFF
            # writer this used to go through embeds an ICC profile.
            self._tmp_in = str(run_dir / f"{tag}_in.fits")
            self._tmp_out = str(run_dir / f"{tag}_out.fits")
            if self.want_secondary and self.secondary_flag:
                self._tmp_sec = str(run_dir / f"{tag}_sec.fits")

            self._emit(2, self.tr("Writing temp image…"))
            self._write_fits(self._tmp_in, self.input_image,
                             header=self.header, wcs_header=self.wcs_header)
            if self._cancel:
                raise RuntimeError("__cancelled__")

            if in_app:
                primary_path = self._run_in_app(exe, info, _reader, stdout_lines, stderr_lines)
            else:
                opts = dict(self.argv_opts)
                if self.want_secondary and self.secondary_flag == "--stars-output":
                    opts["stars_output"] = self._tmp_sec
                elif self.want_secondary and self.secondary_flag == "--gradient-output":
                    opts["gradient_output"] = self._tmp_sec

                argv = build_studio_argv(exe, self.model_id, self._tmp_in, self._tmp_out, **opts)
                info["command"] = argv
                print("\n[SyQon Studio launch]\nCMD:", " ".join(argv), flush=True)
                if is_gui:
                    # Nudge the UI to switch the bar to indeterminate; the status
                    # text tells the user what to do.
                    self._emit(10, self.tr("Opening SyQon Studio editor — click Done when finished."))
                else:
                    self._emit(5, self.tr("Launching SyQon CLI…"))

                self._p = subprocess.Popen(
                    argv,
                    cwd=str(Path(exe).parent),
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL,
                    text=True, bufsize=1, universal_newlines=True,
                    **({"creationflags": 0x08000000} if os.name == "nt" else {}),  # CREATE_NO_WINDOW
                )

                t_out = threading.Thread(target=_reader, args=(self._p.stdout, stdout_lines, False), daemon=True)
                t_err = threading.Thread(target=_reader, args=(self._p.stderr, stderr_lines, True), daemon=True)
                t_out.start(); t_err.start()

                self._p.wait()
                t_out.join(timeout=2.0)
                t_err.join(timeout=2.0)

                rc = self._p.returncode
                info["returncode"] = rc
                info["stdout_tail"] = "\n".join(stdout_lines[-100:])
                info["stderr_tail"] = "\n".join(stderr_lines[-200:])

                # Cancellation paths: SASpro-side cancel, SIGINT (130), or
                # the GUI editor's Cancel button (20).
                if self._cancel or rc == 130 or (is_gui and rc == 20):
                    raise RuntimeError("__cancelled__")

                if rc != 0:
                    msg = (_tr(_EXIT_MESSAGES[rc]) if rc in _EXIT_MESSAGES
                           else _tr("SyQon CLI exited with code {0}.").format(rc))
                    if any("unknown model" in ln.lower() for ln in stderr_lines):
                        msg = _tr("SyQon Studio {0} does not have this model. Update SyQon Studio, "
                                  "then run it again.").format(probe["version"])
                    tail = "\n".join(stderr_lines[-6:]).strip()
                    if tail:
                        msg = f"{msg}\n\n{tail}"
                    raise RuntimeError(msg)

                # stdout on exit 0 is the saved-output path. Only ever import the
                # file SASpro asked for: a different path (an image saved elsewhere
                # from the editor, say) is refused, as the Siril bridge does.
                # Log lines ("[INFO] ...") are not the path, should Studio
                # ever print them there.
                declared = next((ln.strip() for ln in reversed(stdout_lines)
                                 if ln.strip() and not ln.strip().startswith("[")), "")
                if declared and not _same_file(declared, self._tmp_out):
                    raise RuntimeError(
                        "SyQon Studio reported a different output file than the one SASpro "
                        f"asked for, so nothing was applied.  Reported: {declared}")
                primary_path = self._tmp_out
                if not os.path.exists(primary_path):
                    raise RuntimeError("SyQon CLI reported success but no output file was found.")

            self._emit(96, self.tr("Loading result…"))
            primary = self._load_result(primary_path)
            if primary is None:
                raise RuntimeError("Could not load the SyQon CLI output.")

            secondary = None
            if self.want_secondary:
                # Studio's own layer first: the --stars-output / --gradient-
                # output file, or the stars layer the editor saved.
                sec_path = None
                if self._tmp_sec and os.path.exists(self._tmp_sec):
                    sec_path = self._tmp_sec
                elif is_gui:
                    sec_path = _find_editor_star_layer(
                        self._run_dir, exclude=(self._tmp_in, self._tmp_out, primary_path))
                if sec_path:
                    try:
                        secondary = self._load_result(sec_path)
                        info["secondary_source"] = "studio"
                    except Exception as e:
                        print(f"[SyQon Studio] could not load {sec_path}: {e!r}", flush=True)
                        secondary = None

                # A star removal Studio returned no stars layer for (the editor
                # without "Save star mask"): derive the same layer by unscreen.
                star_removal = (fam == "axiom") or (is_gui and (
                    secondary is not None
                    or _header_is_star_removal(self._read_header(primary_path))))
                info["star_removal"] = bool(star_removal)
                if secondary is None and star_removal:
                    self._emit(98, self.tr("Extracting stars (unscreen)…"))
                    secondary = _unscreen_star_layer(self.input_image, primary)
                    if secondary is not None:
                        info["secondary_source"] = "unscreen"
                print(f"[SyQon Studio] secondary: {info.get('secondary_source', 'none')}", flush=True)

            self._emit(100, self.tr("Complete"))
            self.result.emit(primary, secondary, info, "")

        except Exception as e:
            import traceback
            info["traceback"] = traceback.format_exc()
            msg = str(e)
            self.result.emit(None, None, info, msg)

        finally:
            _stop_cli_process(self._p)
            if self._run_dir:
                shutil.rmtree(self._run_dir, ignore_errors=True)


def studio_cli_for_arrays(settings: QSettings | None = None) -> str:
    """syqon-cli for studio_starless_from_array, or a RuntimeError saying what
    is missing. Studio before 1.2 cannot run without its window."""
    exe = find_studio_cli(settings if settings is not None else QSettings())
    if not exe:
        raise RuntimeError("SyQon Studio was not found. Install it, sign in, and set it up once "
                           "in Smart Tools > SyQon Tools.")
    if not probe_studio(exe)["cli"]:
        raise RuntimeError(f"SyQon Studio {probe_studio(exe)['version']} cannot run on its own; "
                           "this needs Studio 1.2 or later.")
    return exe


def studio_starless_from_array(img: np.ndarray, settings: QSettings | None = None) -> np.ndarray:
    """
    One linear frame with its stars removed by Axiom, same shape as given, for
    callers that have an array and no window (the comet stacker). Blocks: call
    it from a worker thread. Raises RuntimeError with Studio's own reason.
    """
    s = settings if settings is not None else QSettings()
    job = _SyQonStudioCLIThread(
        input_image=img, exe=studio_cli_for_arrays(s), model_id=studio_axiom_model(s),
        argv_opts=dict(domain="linear", axiom_stretch="auto"),
        want_secondary=False, secondary_flag=None)
    got = {}
    job.result.connect(lambda starless, _sec, _info, err: got.update(img=starless, err=err))
    job.run()                       # on this thread, not as a QThread of its own
    if got.get("img") is None:
        raise RuntimeError(got.get("err") or "SyQon Studio returned no image.")
    out = np.asarray(got["img"], dtype=np.float32)
    src = np.asarray(img)
    if out.ndim == 2 and src.ndim == 3:
        out = np.repeat(out[..., None], src.shape[2], axis=2)
    if out.shape != src.shape:
        raise RuntimeError(f"SyQon Studio returned a different image size: {out.shape}, not {src.shape}.")
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Hub page
# ─────────────────────────────────────────────────────────────────────────────
class _SyQonStudioHubPage(_WorkerCloseGuardMixin, QWidget):
    _WORKER_LABEL = "SyQon Studio"

    def __init__(self, parent=None):
        super().__init__(parent)
        self.proc_thr = None
        self.doc = None
        self.main = None
        self._scale_factor = 1.0
        self._orig_was_mono = False
        self.settings = QSettings()

        lay = QVBoxLayout(self)
        lay.setSpacing(6)

        # Compact header. The full-size SyQon logo (a ~240px black wordmark
        # square) ate too much vertical space, so we show a small icon beside a
        # text wordmark instead. If the icon asset doesn't load, the text alone
        # still reads fine.
        hdr = QHBoxLayout()
        hdr.setContentsMargins(0, 0, 0, 0)
        hdr.setSpacing(8)
        self.lbl_logo = QLabel(self)
        try:
            from setiastro.saspro.resources import syqon_path
            pm = QPixmap(syqon_path)
            if not pm.isNull():
                self.lbl_logo.setPixmap(pm.scaledToHeight(24, Qt.TransformationMode.SmoothTransformation))
                hdr.addWidget(self.lbl_logo)
        except Exception:
            pass
        _title = QLabel("SyQon Studio", self)
        _title.setStyleSheet("font-size:15px; font-weight:600;")
        hdr.addWidget(_title)
        hdr.addStretch(1)
        _hdr_wrap = QWidget(self)
        _hdr_wrap.setLayout(hdr)
        lay.addWidget(_hdr_wrap)

        # ── CLI discovery box ──────────────────────────────────────────────
        cli_box = QGroupBox("SyQon Studio CLI", self)
        cli_form = QFormLayout(cli_box)

        self.edt_cli = QLineEdit(self)
        self.edt_cli.setPlaceholderText(self.tr("Path to syqon-cli (auto-detected from SyQon Studio)"))
        self.btn_locate = QPushButton(self.tr("Locate…"), self)
        self.btn_validate = QPushButton(self.tr("Validate"), self)
        self.btn_locate.clicked.connect(self._locate_cli)
        self.btn_validate.clicked.connect(self._validate_cli)

        cli_row = QHBoxLayout()
        cli_row.addWidget(self.edt_cli, 1)
        cli_row.addWidget(self.btn_locate)
        cli_row.addWidget(self.btn_validate)
        cli_wrap = QWidget(self); cli_wrap.setLayout(cli_row)
        cli_form.addRow(self.tr("Executable:"), cli_wrap)
        _set_tip(self.tr(
            "Where SyQon Studio's command-line tool, syqon-cli, is. It is found automatically "
            "for a standard SyQon Studio install; if this stays empty, click Locate… to set it."),
            self.edt_cli, cli_form.labelForField(cli_wrap))
        self.btn_locate.setToolTip(self.tr(
            "Choose syqon-cli in the SyQon Studio folder (on Windows usually "
            "%LOCALAPPDATA%\\Programs\\SyQon Studio\\syqon-cli.exe; on macOS pick SyQon Studio.app). "
            "SASpro checks it and remembers it."))
        self.btn_validate.setToolTip(self.tr(
            "Runs the selected file once to check that it works. With Studio 1.2 or later it "
            "also lists the models it reports."))

        self.lbl_cli_status = QLabel("", self)
        self.lbl_cli_status.setWordWrap(True)
        self.lbl_cli_status.setStyleSheet("color:#8e8e93;")
        cli_form.addRow("", self.lbl_cli_status)

        self.btn_get_studio = QPushButton(self.tr("Get SyQon Studio…"), self)
        self.btn_get_studio.setToolTip(self.tr(
            "Opens the SyQon Studio page on syqon.eu in your web browser. Install Studio and "
            "sign in to your SyQon account; SASpro finds it the next time SyQon Tools opens, "
            "or click Locate… to set it."))
        self.btn_get_studio.clicked.connect(
            lambda: QDesktopServices.openUrl(QUrl(_STUDIO_BUY_URL))
        )
        get_row = QHBoxLayout()
        get_row.addWidget(self.btn_get_studio)
        get_row.addStretch(1)
        get_wrap = QWidget(self); get_wrap.setLayout(get_row)
        cli_form.addRow("", get_wrap)

        lay.addWidget(cli_box)

        # ── Model + options box ────────────────────────────────────────────
        box = QGroupBox(self.tr("Neural process"), self)
        form = QFormLayout(box)

        self.cmb_model = QComboBox(self)
        for mid, label, access, _fam, _note in STUDIO_MODELS:
            label = QCoreApplication.translate("SyQonStudio", label)
            if access == "Included":
                item_text = label
            elif access == "Free":
                item_text = self.tr("{0}  ·  Free").format(label)
            else:
                item_text = self.tr("{0}  ·  Licensed").format(label)
            self.cmb_model.addItem(item_text, userData=mid)
        self.cmb_model.currentIndexChanged.connect(self._on_model_changed)
        form.addRow(self.tr("Model:"), self.cmb_model)
        _set_tip(self.tr(
            "Which SyQon model to run. Free models need a signed-in Studio account; Licensed "
            "ones must be included in your SyQon license. Studio Editor opens Studio's own "
            "window instead."),
            self.cmb_model, form.labelForField(self.cmb_model))

        self.lbl_contract = QLabel("", self)
        self.lbl_contract.setWordWrap(True)
        self.lbl_contract.setStyleSheet("color:#8e8e93; font-size:11px;")
        form.addRow("", self.lbl_contract)

        # Common options
        self.cmb_domain = QComboBox(self)
        self.cmb_domain.addItem(self.tr("Auto (read metadata)"), userData="auto")
        self.cmb_domain.addItem(self.tr("Linear"), userData="linear")
        self.cmb_domain.addItem(self.tr("Non-linear"), userData="nonlinear")
        self.lbl_domain = QLabel(self.tr("Input domain:"), self)
        form.addRow(self.lbl_domain, self.cmb_domain)
        _set_tip(self.tr(
            "Whether the image is linear (not yet stretched) or non-linear (stretched). Auto "
            "reads it from the image's metadata. Set it by hand if SyQon reports a domain error."),
            self.cmb_domain, self.lbl_domain)

        self.spin_tile = QSpinBox(self)
        self.spin_tile.setRange(256, 2048)
        self.spin_tile.setSingleStep(64)
        self.spin_tile.setValue(int(self.settings.value("syqon/studio/tile", 512)))
        self.lbl_tile = QLabel(self.tr("Tile size:"), self)
        form.addRow(self.lbl_tile, self.spin_tile)

        self.spin_overlap = QSpinBox(self)
        self.spin_overlap.setRange(0, 512)
        self.spin_overlap.setValue(int(self.settings.value("syqon/studio/overlap", 64)))
        self.lbl_overlap = QLabel(self.tr("Overlap:"), self)
        form.addRow(self.lbl_overlap, self.spin_overlap)
        _set_tip(self.tr(
            "Prism and Parallax process the image in square tiles of this size, in pixels. "
            "Larger tiles need more GPU memory. Typical 512."),
            self.spin_tile, self.lbl_tile)
        _set_tip(self.tr(
            "Pixels each tile shares with its neighbors, to hide seams (Prism and Parallax "
            "only). Higher = smoother seams, slower. Typical 64."),
            self.spin_overlap, self.lbl_overlap)

        # Application (blend) — Prism only
        saved_app = float(self.settings.value("syqon/studio/application", 1.0))
        self.sld_app = QSlider(Qt.Orientation.Horizontal, self)
        self.sld_app.setRange(0, 100)
        self.sld_app.setValue(int(round(saved_app * 100)))
        self.spin_app = QDoubleSpinBox(self)
        self.spin_app.setRange(0.0, 1.0)
        self.spin_app.setSingleStep(0.05)
        self.spin_app.setDecimals(2)
        self.spin_app.setValue(saved_app)
        self._sync_app = False

        def _a_s2b(v):
            if self._sync_app:
                return
            self._sync_app = True; self.spin_app.setValue(v / 100.0); self._sync_app = False

        def _a_b2s(v):
            if self._sync_app:
                return
            self._sync_app = True; self.sld_app.setValue(int(round(v * 100))); self._sync_app = False

        self.sld_app.valueChanged.connect(_a_s2b)
        self.spin_app.valueChanged.connect(_a_b2s)
        app_row = QWidget(self)
        app_lay = QHBoxLayout(app_row); app_lay.setContentsMargins(0, 0, 0, 0)
        app_lay.addWidget(self.sld_app, 1); app_lay.addWidget(self.spin_app)
        self.lbl_app = QLabel(self.tr("Application (blend):"), self)
        form.addRow(self.lbl_app, app_row)
        _set_tip(self.tr(
            "How much of the denoised result to keep: 1.00 = all of it, 0.50 = half original, "
            "half denoised. Lower keeps more of the original grain."),
            self.sld_app, self.spin_app, self.lbl_app)
        self._app_row_widget = app_row

        lay.addWidget(box)

        # ── Per-model option stack ─────────────────────────────────────────
        self.opt_stack = QStackedWidget(self)
        self.opt_stack.addWidget(self._build_prism_page())
        self.opt_stack.addWidget(self._build_parallax_page())
        self.opt_stack.addWidget(self._build_axiom_page())
        self.opt_stack.addWidget(self._build_gradient_page())
        self.opt_stack.addWidget(self._build_gui_page())
        self.opt_stack.addWidget(self._build_planet_page())
        self.opt_stack.addWidget(self._build_superres_page())
        self._family_page = {"prism": 0, "parallax": 1, "axiom": 2, "deep-gradient": 3, "gui": 4,
                             "planet": 5, "superres": 6}
        lay.addWidget(self.opt_stack)

        #sasprogress + cancel
        self.pbar = QProgressBar(self); self.pbar.setRange(0, 100); self.pbar.setValue(0)
        self.pbar.setVisible(False)
        lay.addWidget(self.pbar)
        self.lbl_status = QLabel("", self); self.lbl_status.setWordWrap(True)
        lay.addWidget(self.lbl_status)

        lay.addStretch(1)
        # Studio before 1.2 only: shown once the image is open in the app.
        self.btn_use_saved = use_saved_button(self)
        self.btn_use_saved.clicked.connect(self._use_saved_file)
        lay.addWidget(self.btn_use_saved)
        self.btn_cancel = QPushButton(self.tr("Cancel"), self)
        self.btn_cancel.setVisible(False)
        self.btn_cancel.clicked.connect(self._cancel_processing)
        lay.addWidget(self.btn_cancel)

        # restore model
        saved_model = str(self.settings.value("syqon/studio/model", "prism-essential", type=str) or "prism-essential")
        i = self.cmb_model.findData(saved_model)
        if i >= 0:
            self.cmb_model.setCurrentIndex(i)
        j = self.cmb_domain.findData(str(self.settings.value("syqon/studio/domain", "auto", type=str) or "auto"))
        if j >= 0:
            self.cmb_domain.setCurrentIndex(j)

        # auto-detect CLI on open
        remembered = str(self.settings.value("syqon/studio/cli_path", "", type=str) or "").strip()
        if remembered:
            self.edt_cli.setText(remembered)
        else:
            found = find_studio_cli(self.settings)
            if found:
                self.edt_cli.setText(found)
                self.settings.setValue("syqon/studio/cli_path", found)
        self._update_cli_status(initial=True)

        self._on_model_changed()

        # preset drag handle
        try:
            from setiastro.saspro.shortcuts import PresetDragHandle
            try:
                from setiastro.saspro.resources import syqon_path
                _grip = QIcon(syqon_path)
            except Exception:
                _grip = QIcon()
            drag_row = QHBoxLayout(); drag_row.setContentsMargins(0, 0, 0, 0)
            self.preset_drag_handle = PresetDragHandle(
                "syqontools", self.get_preset, icon=_grip,
                tooltip=self.tr("Drag to the canvas to create a SyQon Studio shortcut.\n"
                        "Drop directly on an image to apply it headlessly."),
                parent=self,
            )
            drag_row.addWidget(self.preset_drag_handle); drag_row.addStretch(1)
            self.layout().addLayout(drag_row)
        except Exception:
            pass

    # ---- per-model option pages -------------------------------------------
    def _build_prism_page(self) -> QWidget:
        w = QWidget(self)
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 0, 0, 0)
        lbl = QLabel(
            self.tr("Denoise · Application blends the result with the original."), self
        )
        lbl.setWordWrap(True); lbl.setStyleSheet("color:#8e8e93;")
        v.addWidget(lbl)
        return w

    def _build_parallax_page(self) -> QWidget:
        w = QWidget(self)
        form = QFormLayout(w)

        self.cmb_px_family = QComboBox(self)
        self.cmb_px_family.addItem(self.tr("Aesthetics"), userData="aesthetics")
        self.cmb_px_family.addItem(self.tr("Classic"), userData="classic")
        f = self.cmb_px_family.findData(str(self.settings.value("syqon/studio/px_family", "aesthetics", type=str) or "aesthetics"))
        if f >= 0:
            self.cmb_px_family.setCurrentIndex(f)
        form.addRow(self.tr("Family:"), self.cmb_px_family)
        _set_tip(self.tr(
            "Which Parallax model set to use: Classic (natural look) or Aesthetics (more "
            "defined). Only the Parallax model has both, so this is off for the others."),
            self.cmb_px_family, form.labelForField(self.cmb_px_family))

        self.chk_px_correct = QCheckBox(self.tr("Stellar correction / defect repair"), self)
        self.chk_px_correct.setChecked(bool(self.settings.value("syqon/studio/px_correct", True, type=bool)))
        self.chk_px_correct.setToolTip(self.tr(
            "Repairs star shapes distorted by the optics (aberrations) and other image "
            "defects. Runs before star reduction and deblur."))
        form.addRow("", self.chk_px_correct)

        red_row = QWidget(self); red_lay = QHBoxLayout(red_row); red_lay.setContentsMargins(0, 0, 0, 0)
        self.chk_px_reduce = QCheckBox(self.tr("Star reduction"), self)
        self.chk_px_reduce.setChecked(bool(self.settings.value("syqon/studio/px_reduce", True, type=bool)))
        self.spin_px_reduce = QSpinBox(self); self.spin_px_reduce.setRange(0, 10)
        self.spin_px_reduce.setValue(int(self.settings.value("syqon/studio/px_reduce_level", 5)))
        self.spin_px_reduce.setFixedWidth(60)
        lbl_reduce = QLabel(self.tr("level:"), self)
        _set_tip(self.tr("Shrinks stars. Level 0-10: higher = smaller stars. Typical 5."),
                 self.chk_px_reduce, self.spin_px_reduce, lbl_reduce)
        red_lay.addWidget(self.chk_px_reduce); red_lay.addWidget(lbl_reduce)
        red_lay.addWidget(self.spin_px_reduce); red_lay.addStretch(1)
        form.addRow("", red_row)

        deb_row = QWidget(self); deb_lay = QHBoxLayout(deb_row); deb_lay.setContentsMargins(0, 0, 0, 0)
        self.chk_px_deblur = QCheckBox(self.tr("Deblur (deconvolution)"), self)
        self.chk_px_deblur.setChecked(bool(self.settings.value("syqon/studio/px_deblur", True, type=bool)))
        self.spin_px_deblur = QDoubleSpinBox(self); self.spin_px_deblur.setRange(0.0, 1.0)
        self.spin_px_deblur.setSingleStep(0.05); self.spin_px_deblur.setDecimals(2)
        self.spin_px_deblur.setValue(float(self.settings.value("syqon/studio/px_deblur_strength", 0.5)))
        self.spin_px_deblur.setFixedWidth(70)
        lbl_deblur = QLabel(self.tr("strength:"), self)
        _set_tip(self.tr(
            "Sharpens detail by reversing blur (deconvolution). Strength 0-1: higher = sharper, "
            "with more risk of artifacts. Typical 0.5."),
            self.chk_px_deblur, self.spin_px_deblur, lbl_deblur)
        deb_lay.addWidget(self.chk_px_deblur); deb_lay.addWidget(lbl_deblur)
        deb_lay.addWidget(self.spin_px_deblur); deb_lay.addStretch(1)
        form.addRow("", deb_row)

        self.chk_px_reduce.toggled.connect(lambda on: self.spin_px_reduce.setEnabled(on))
        self.chk_px_deblur.toggled.connect(lambda on: self.spin_px_deblur.setEnabled(on))
        self.spin_px_reduce.setEnabled(self.chk_px_reduce.isChecked())
        self.spin_px_deblur.setEnabled(self.chk_px_deblur.isChecked())

        note = QLabel(self.tr("Order: correction → reduction → deblur · enable at least one."), self)
        note.setWordWrap(True); note.setStyleSheet("color:#8e8e93; font-size:11px;")
        form.addRow("", note)
        return w

    def _build_axiom_page(self) -> QWidget:
        w = QWidget(self)
        form = QFormLayout(w)

        self.cmb_ax_stretch = QComboBox(self)
        self.cmb_ax_stretch.addItem(self.tr("Auto"), userData="auto")
        self.cmb_ax_stretch.addItem(self.tr("Identity (already stretched)"), userData="identity")
        self.cmb_ax_stretch.addItem(self.tr("Custom"), userData="custom")
        s = self.cmb_ax_stretch.findData(str(self.settings.value("syqon/studio/ax_stretch", "auto", type=str) or "auto"))
        if s >= 0:
            self.cmb_ax_stretch.setCurrentIndex(s)
        form.addRow(self.tr("Axiom stretch:"), self.cmb_ax_stretch)
        _set_tip(self.tr(
            "How Axiom stretches the image for star removal. Auto: Axiom picks a stretch (for "
            "linear images). Identity: the image is already stretched. Custom: use the points below."),
            self.cmb_ax_stretch, form.labelForField(self.cmb_ax_stretch))

        cust_row = QWidget(self); cust_lay = QHBoxLayout(cust_row); cust_lay.setContentsMargins(0, 0, 0, 0)
        self.spin_ax_black = QDoubleSpinBox(self); self.spin_ax_black.setRange(0.0, 1.0)
        self.spin_ax_black.setDecimals(4); self.spin_ax_black.setSingleStep(0.001)
        self.spin_ax_black.setValue(float(self.settings.value("syqon/studio/ax_black", 0.0)))
        self.spin_ax_mid = QDoubleSpinBox(self); self.spin_ax_mid.setRange(0.0, 1.0)
        self.spin_ax_mid.setDecimals(4); self.spin_ax_mid.setSingleStep(0.001)
        self.spin_ax_mid.setValue(float(self.settings.value("syqon/studio/ax_mid", 0.25)))
        self.spin_ax_white = QDoubleSpinBox(self); self.spin_ax_white.setRange(0.0, 1.0)
        self.spin_ax_white.setDecimals(4); self.spin_ax_white.setSingleStep(0.001)
        self.spin_ax_white.setValue(float(self.settings.value("syqon/studio/ax_white", 1.0)))
        tip_points = self.tr(
            "Black point, midtone and white point of the Custom stretch, on a 0-1 scale. "
            "Used only when Axiom stretch is Custom.")
        for cap, sp in ((self.tr("black"), self.spin_ax_black), (self.tr("mid"), self.spin_ax_mid), (self.tr("white"), self.spin_ax_white)):
            cap_lbl = QLabel(cap, self)
            _set_tip(tip_points, cap_lbl, sp)
            cust_lay.addWidget(cap_lbl); cust_lay.addWidget(sp)
        cust_lay.addStretch(1)
        self._ax_custom_row = cust_row
        form.addRow(self.tr("Custom points:"), cust_row)
        _set_tip(tip_points, form.labelForField(cust_row))

        self.chk_ax_stars = QCheckBox(self.tr("Also create a Stars-Only document"), self)
        self.chk_ax_stars.setChecked(bool(self.settings.value("syqon/studio/ax_make_stars", True, type=bool)))
        self.chk_ax_stars.setToolTip(self.tr(
            "Also opens the removed stars as a new image, so you can add them back after "
            "processing the starless image."))
        form.addRow("", self.chk_ax_stars)

        def _toggle_custom(*_):
            on = (self.cmb_ax_stretch.currentData() == "custom")
            self._ax_custom_row.setEnabled(on)
        self.cmb_ax_stretch.currentIndexChanged.connect(_toggle_custom)
        _toggle_custom()

        note = QLabel(self.tr("Starless applied to this view; stars-only opens as a new view."), self)
        note.setWordWrap(True); note.setStyleSheet("color:#8e8e93; font-size:11px;")
        form.addRow("", note)
        return w

    def _build_gradient_page(self) -> QWidget:
        w = QWidget(self)
        form = QFormLayout(w)
        self.chk_dg_gradient = QCheckBox(self.tr("Also create the extracted-gradient document"), self)
        self.chk_dg_gradient.setChecked(bool(self.settings.value("syqon/studio/dg_make_gradient", False, type=bool)))
        self.chk_dg_gradient.setToolTip(self.tr(
            "Also opens the removed gradient as a new image, so you can check what was taken out."))
        form.addRow("", self.chk_dg_gradient)
        note = QLabel(self.tr("Fixed internal contract (tile/overlap managed by the CLI) · linear input."), self)
        note.setWordWrap(True); note.setStyleSheet("color:#8e8e93; font-size:11px;")
        form.addRow("", note)
        return w

    def _build_planet_page(self) -> QWidget:
        w = QWidget(self)
        form = QFormLayout(w)
        self.spin_pl_amount = QSpinBox(self); self.spin_pl_amount.setRange(1, 100)
        self.spin_pl_amount.setSuffix(" %")
        self.spin_pl_amount.setValue(int(self.settings.value("syqon/studio/pl_amount", 50)))
        form.addRow(self.tr("Amount:"), self.spin_pl_amount)
        _set_tip(self.tr(
            "How strongly detail is brought out, from 1 % to 100 %. Typical 50 %."),
            self.spin_pl_amount, form.labelForField(self.spin_pl_amount))
        self.chk_pl_ultra = QCheckBox(self.tr("Planet Ultra (slower)"), self)
        self.chk_pl_ultra.setChecked(bool(self.settings.value("syqon/studio/pl_ultra", False, type=bool)))
        self.chk_pl_ultra.setToolTip(self.tr(
            "Runs Studio's Planet Ultra model instead of the standard one. It takes much longer."))
        form.addRow("", self.chk_pl_ultra)
        note = QLabel(self.tr("For stacked planetary images."), self)
        note.setWordWrap(True); note.setStyleSheet("color:#8e8e93; font-size:11px;")
        form.addRow("", note)
        return w

    def _build_superres_page(self) -> QWidget:
        w = QWidget(self)
        form = QFormLayout(w)
        self._sr_want = int(self.settings.value("syqon/studio/sr_scale", 2))
        self.cmb_sr_scale = QComboBox(self)
        fill_sr_scales(self.cmb_sr_scale, "parallax-sr", self._sr_want)
        # only the user's own pick is remembered, not one a model change forced
        self.cmb_sr_scale.activated.connect(
            lambda *_: setattr(self, "_sr_want", int(self.cmb_sr_scale.currentData())))
        form.addRow(self.tr("Enlarge:"), self.cmb_sr_scale)
        _set_tip(self.tr(
            "How many times wider and taller the result is. 2x has 4 times as many pixels, 5x "
            "has 25 times, and the memory it takes grows with them."),
            self.cmb_sr_scale, form.labelForField(self.cmb_sr_scale))
        note = QLabel(self.tr(
            "The larger image replaces this one (Ctrl+Z undoes it), and its plate solution is "
            "updated. An active mask is not used."), self)
        note.setWordWrap(True); note.setStyleSheet("color:#8e8e93; font-size:11px;")
        form.addRow("", note)
        return w

    def _build_gui_page(self) -> QWidget:
        """
        Minimal explainer for the GUI editor path. All of the knobs are driven
        from inside the Studio editor window — SASpro just hands the image
        over and waits.
        """
        w = QWidget(self)
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 0, 0, 0)
        lbl = QLabel(
            self.tr("Click <b>Process</b> to open the SyQon Studio editor on the active "
            "image. In the editor, pick the model, choose a region of interest (ROI), "
            "toggle autostretch (display only — not baked into the result) and set the "
            "processing intensity.<br><br>"
            "Click <b>Done</b> in the editor to save and return. "
            "<b>Cancel</b> there (or Cancel here) returns to SASpro with the "
            "original image unchanged.<br><br>"
            "SyQon Tools waits until you close the editor."),
            self,
        )
        lbl.setTextFormat(Qt.TextFormat.RichText)
        lbl.setWordWrap(True); lbl.setStyleSheet("color:#8e8e93;")
        v.addWidget(lbl)

        # Same setting (and preset key) as the Axiom page's checkbox, so the
        # two always agree.
        self.chk_gui_stars = QCheckBox(self.tr("If the editor removes stars, also create a Stars-Only document"), self)
        self.chk_gui_stars.setToolTip(self.tr(
            "When the editor run removes stars, also opens the removed stars as a new image. "
            "Same setting as on the Axiom models."))
        self.chk_gui_stars.setChecked(self.chk_ax_stars.isChecked())
        self.chk_gui_stars.toggled.connect(self.chk_ax_stars.setChecked)
        self.chk_ax_stars.toggled.connect(self.chk_gui_stars.setChecked)
        v.addWidget(self.chk_gui_stars)
        note = QLabel(self.tr("Uses the layer Studio saves with Save star mask; without "
                      "one, the same layer is computed by unscreen."), self)
        note.setWordWrap(True); note.setStyleSheet("color:#8e8e93; font-size:11px;")
        v.addWidget(note)
        return w

    # ---- CLI helpers -------------------------------------------------------
    def _cli_path(self) -> str:
        return _resolve_bundle(self.edt_cli.text().strip())

    def _locate_cli(self):
        start = self._cli_path() or (studio_cli_candidates()[0] if studio_cli_candidates() else "")
        filt = "SyQon CLI (syqon-cli syqon-cli.exe);;Applications (*.app);;All Files (*)"
        path, _ = QFileDialog.getOpenFileName(self, self.tr("Locate syqon-cli"), start, filt)
        if not path:
            return
        path = _resolve_bundle(path)
        self.edt_cli.setText(path)
        self._validate_cli()

    def _validate_cli(self):
        path = self._cli_path()
        if not path:
            msg = self.tr("No file selected. Click Locate… and choose syqon-cli in the "
                          "SyQon Studio folder.")
            self.lbl_cli_status.setText(msg)
            point_at(self.btn_locate, msg)
            return
        ok, text = validate_studio_cli(path)
        if ok and not probe_studio(path)["cli"]:        # cached: not run again
            self.settings.setValue("syqon/studio/cli_path", path)
            self._show_app_status(path)
        elif ok:
            self.settings.setValue("syqon/studio/cli_path", path)
            avail = list_studio_models(path)
            extra = ""
            if avail:
                extra = self.tr("\nAvailable models: {0}").format(', '.join(sorted(avail)))
            self.lbl_cli_status.setStyleSheet("color:#2ed573;")
            self.lbl_cli_status.setText(f"✔  {text}{extra}")
        else:
            self.lbl_cli_status.setStyleSheet("color:#ff6b6b;")
            self.lbl_cli_status.setText(self.tr("✘  Could not validate: {0}").format(text))

    def _update_cli_status(self, initial=False):
        path = self._cli_path()
        if not path:
            self.lbl_cli_status.setStyleSheet("color:#ff6b6b;")
            self.lbl_cli_status.setText(self.tr(
                "SyQon Studio was not found. Click Get SyQon Studio… to download it, install "
                "it and sign in, then reopen SyQon Tools (or click Locate… and select syqon-cli)."
            ))
            return
        if initial:
            ok, text = validate_studio_cli(path)
            if ok and not probe_studio(path)["cli"]:
                self._show_app_status(path)
            elif ok:
                self.lbl_cli_status.setStyleSheet("color:#2ed573;")
                self.lbl_cli_status.setText(f"✔  {text}")
            else:
                self.lbl_cli_status.setStyleSheet("color:#8e8e93;")
                self.lbl_cli_status.setText(self.tr("Executable set — click Validate to confirm."))

    def _show_app_status(self, path: str):
        """Studio before 1.2 (probe_studio): usable, in the app."""
        ver = probe_studio(path)["version"] or "< 1.2"
        self.lbl_cli_status.setStyleSheet("color:#f0b429;")
        self.lbl_cli_status.setText("✔  " + self.tr(
            "SyQon Studio {0} has no command-line tool (it arrived in 1.2), so SASpro "
            "opens the image in the Studio app. Process it there and save it; SASpro "
            "imports what you save.").format(ver))

    # ---- model change ------------------------------------------------------
    def current_model(self) -> str:
        return str(self.cmb_model.currentData() or "prism-essential")

    def _on_model_changed(self, *_):
        mid = self.current_model()
        m = _MODEL_INDEX.get(mid)
        fam = studio_family_for(mid)
        self.settings.setValue("syqon/studio/model", mid)
        if fam == "axiom":
            self.settings.setValue("syqon/studio/axiom_model", mid)

        if m:
            access = m[2]; note = QCoreApplication.translate("SyQonStudio", m[4])
            if fam == "gui":
                self.lbl_contract.setText(
                    self.tr("Input contract: {0}  ·  editor is included with Studio.").format(note)
                )
            else:
                tag = {"Included": self.tr("included with your account"),
                       "Free": self.tr("free with a signed-in Studio account")}.get(
                           access, self.tr("requires a licensed entitlement"))
                self.lbl_contract.setText(self.tr("Input contract: {0}  ·  {1}.").format(note, tag))

        self.opt_stack.setCurrentIndex(self._family_page.get(fam, 0))

        # Application only applies to Prism; tile/overlap not used by
        # deep-gradient or by the GUI editor (which runs its own pipeline);
        # the GUI editor also owns the domain decision internally.
        is_prism = (fam == "prism")
        is_gui = (fam == "gui")
        self.lbl_app.setVisible(is_prism)
        self._app_row_widget.setVisible(is_prism)

        uses_tiles = fam in ("prism", "parallax")
        self.spin_tile.setEnabled(uses_tiles and not is_gui)
        self.spin_overlap.setEnabled(uses_tiles and not is_gui)
        self.cmb_domain.setEnabled(not is_gui)
        self.cmb_px_family.setEnabled(mid == "parallax")
        if fam == "superres":
            fill_sr_scales(self.cmb_sr_scale, mid, self._sr_want)

    # ---- preset ------------------------------------------------------------
    def get_preset(self) -> dict:
        return {
            "family": "studio",
            "studio_model": self.current_model(),
            "studio_domain": str(self.cmb_domain.currentData() or "auto"),
            "studio_tile": int(self.spin_tile.value()),
            "studio_overlap": int(self.spin_overlap.value()),
            "studio_application": float(self.spin_app.value()),
            "studio_px_family": str(self.cmb_px_family.currentData() or "aesthetics"),
            "studio_px_correct": bool(self.chk_px_correct.isChecked()),
            "studio_px_reduce": bool(self.chk_px_reduce.isChecked()),
            "studio_px_reduce_level": int(self.spin_px_reduce.value()),
            "studio_px_deblur": bool(self.chk_px_deblur.isChecked()),
            "studio_px_deblur_strength": float(self.spin_px_deblur.value()),
            "studio_ax_stretch": str(self.cmb_ax_stretch.currentData() or "auto"),
            "studio_ax_black": float(self.spin_ax_black.value()),
            "studio_ax_mid": float(self.spin_ax_mid.value()),
            "studio_ax_white": float(self.spin_ax_white.value()),
            "studio_ax_make_stars": bool(self.chk_ax_stars.isChecked()),
            "studio_dg_make_gradient": bool(self.chk_dg_gradient.isChecked()),
            "studio_pl_amount": int(self.spin_pl_amount.value()),
            "studio_pl_ultra": bool(self.chk_pl_ultra.isChecked()),
            "studio_sr_scale": int(self.cmb_sr_scale.currentData() or 2),
        }

    def seed_from_preset(self, preset: dict | None):
        p = dict(preset or {})
        if "studio_model" in p:
            i = self.cmb_model.findData(str(p["studio_model"]))
            if i >= 0:
                self.cmb_model.setCurrentIndex(i)
        if "studio_domain" in p:
            i = self.cmb_domain.findData(str(p["studio_domain"]))
            if i >= 0:
                self.cmb_domain.setCurrentIndex(i)

        def _seti(sp, key, lo, hi):
            if key in p:
                try:
                    sp.setValue(max(lo, min(hi, int(p[key]))))
                except (TypeError, ValueError):
                    pass

        def _setf(sp, key, lo, hi):
            if key in p:
                try:
                    sp.setValue(max(lo, min(hi, float(p[key]))))
                except (TypeError, ValueError):
                    pass

        _seti(self.spin_tile, "studio_tile", 256, 2048)
        _seti(self.spin_overlap, "studio_overlap", 0, 512)
        _setf(self.spin_app, "studio_application", 0.0, 1.0)
        if "studio_px_family" in p:
            i = self.cmb_px_family.findData(str(p["studio_px_family"]))
            if i >= 0:
                self.cmb_px_family.setCurrentIndex(i)
        if "studio_px_correct" in p:
            self.chk_px_correct.setChecked(bool(p["studio_px_correct"]))
        if "studio_px_reduce" in p:
            self.chk_px_reduce.setChecked(bool(p["studio_px_reduce"]))
        _seti(self.spin_px_reduce, "studio_px_reduce_level", 0, 10)
        if "studio_px_deblur" in p:
            self.chk_px_deblur.setChecked(bool(p["studio_px_deblur"]))
        _setf(self.spin_px_deblur, "studio_px_deblur_strength", 0.0, 1.0)
        if "studio_ax_stretch" in p:
            i = self.cmb_ax_stretch.findData(str(p["studio_ax_stretch"]))
            if i >= 0:
                self.cmb_ax_stretch.setCurrentIndex(i)
        _setf(self.spin_ax_black, "studio_ax_black", 0.0, 1.0)
        _setf(self.spin_ax_mid, "studio_ax_mid", 0.0, 1.0)
        _setf(self.spin_ax_white, "studio_ax_white", 0.0, 1.0)
        if "studio_ax_make_stars" in p:
            self.chk_ax_stars.setChecked(bool(p["studio_ax_make_stars"]))
        if "studio_dg_make_gradient" in p:
            self.chk_dg_gradient.setChecked(bool(p["studio_dg_make_gradient"]))
        _seti(self.spin_pl_amount, "studio_pl_amount", 1, 100)
        if "studio_pl_ultra" in p:
            self.chk_pl_ultra.setChecked(bool(p["studio_pl_ultra"]))
        if "studio_sr_scale" in p:
            self._sr_want = sr_scale("parallax-sr", p["studio_sr_scale"])
            fill_sr_scales(self.cmb_sr_scale, self.current_model(), self._sr_want)
        self._on_model_changed()

    def _reset_to_factory(self):
        # Where syqon-cli is stays as set.
        if thread_running(self.proc_thr):
            return
        self.seed_from_preset(STUDIO_DEFAULTS)
        self._persist()         # otherwise saved only on Process

    # ---- run ---------------------------------------------------------------
    def _persist(self):
        s = self.settings
        s.setValue("syqon/studio/model", self.current_model())
        s.setValue("syqon/studio/domain", str(self.cmb_domain.currentData() or "auto"))
        s.setValue("syqon/studio/tile", int(self.spin_tile.value()))
        s.setValue("syqon/studio/overlap", int(self.spin_overlap.value()))
        s.setValue("syqon/studio/application", float(self.spin_app.value()))
        s.setValue("syqon/studio/px_family", str(self.cmb_px_family.currentData() or "aesthetics"))
        s.setValue("syqon/studio/px_correct", bool(self.chk_px_correct.isChecked()))
        s.setValue("syqon/studio/px_reduce", bool(self.chk_px_reduce.isChecked()))
        s.setValue("syqon/studio/px_reduce_level", int(self.spin_px_reduce.value()))
        s.setValue("syqon/studio/px_deblur", bool(self.chk_px_deblur.isChecked()))
        s.setValue("syqon/studio/px_deblur_strength", float(self.spin_px_deblur.value()))
        s.setValue("syqon/studio/ax_stretch", str(self.cmb_ax_stretch.currentData() or "auto"))
        s.setValue("syqon/studio/ax_black", float(self.spin_ax_black.value()))
        s.setValue("syqon/studio/ax_mid", float(self.spin_ax_mid.value()))
        s.setValue("syqon/studio/ax_white", float(self.spin_ax_white.value()))
        s.setValue("syqon/studio/ax_make_stars", bool(self.chk_ax_stars.isChecked()))
        s.setValue("syqon/studio/dg_make_gradient", bool(self.chk_dg_gradient.isChecked()))
        s.setValue("syqon/studio/pl_amount", int(self.spin_pl_amount.value()))
        s.setValue("syqon/studio/pl_ultra", bool(self.chk_pl_ultra.isChecked()))
        s.setValue("syqon/studio/sr_scale", int(self._sr_want))

    def _collect_opts(self) -> dict:
        return dict(
            domain=str(self.cmb_domain.currentData() or "auto"),
            tile=int(self.spin_tile.value()),
            overlap=int(self.spin_overlap.value()),
            application=float(self.spin_app.value()),
            parallax_family=str(self.cmb_px_family.currentData() or "aesthetics"),
            parallax_correction=bool(self.chk_px_correct.isChecked()),
            parallax_reduction=bool(self.chk_px_reduce.isChecked()),
            parallax_reduction_level=int(self.spin_px_reduce.value()),
            parallax_deblur=bool(self.chk_px_deblur.isChecked()),
            parallax_deblur_strength=float(self.spin_px_deblur.value()),
            axiom_stretch=str(self.cmb_ax_stretch.currentData() or "auto"),
            axiom_black=float(self.spin_ax_black.value()),
            axiom_mid=float(self.spin_ax_mid.value()),
            axiom_white=float(self.spin_ax_white.value()),
            planet_amount=int(self.spin_pl_amount.value()),
            planet_ultra=bool(self.chk_pl_ultra.isChecked()),
            scale=int(self.cmb_sr_scale.currentData() or 2),
            precision="f32",
        )

    def process_document(self, doc, main):
        if doc is None or getattr(doc, "image", None) is None:
            from setiastro.saspro.widgets.action_prompt import offer_open_image
            offer_open_image(self, "SyQon Studio")
            return

        exe = self._cli_path()
        if not exe or not os.path.isfile(exe):
            point_at(self.btn_locate, self.tr(
                "SyQon Studio was not found. Click Locate… and select syqon-cli in the SyQon "
                "Studio folder, or click Get SyQon Studio… to install it first."))
            return

        mid = self.current_model()
        # Studio before 1.2 opens the image in the app: an editor run, whatever
        # model is picked here (the worker decides the same way).
        probe = probe_studio(exe)
        fam = "gui" if (probe["ok"] and not probe["cli"]) else studio_family_for(mid)
        self._run_fam = fam

        # Parallax needs at least one stage. GUI editor skips this check — the
        # user picks what to run inside the editor window.
        if fam == "parallax" and not any((
            self.chk_px_correct.isChecked(),
            self.chk_px_reduce.isChecked(),
            self.chk_px_deblur.isChecked(),
        )):
            point_at(self.chk_px_correct, self.tr(
                "Turn on at least one Parallax stage: Stellar correction, Star reduction or Deblur."))
            return

        refusal = "" if fam == "gui" else studio_preview_refusal(doc, mid)
        if refusal:
            point_at(self.cmb_model, refusal)
            return

        self.doc = doc
        self.main = main
        self._persist()

        # SyQon gets the image exactly as the document holds it -- no
        # normalisation by the maximum, no clipping, no mono-to-RGB -- and
        # handles the range itself (its models take linear RGB or mono).
        # Normalising here and multiplying back afterwards also clipped every
        # result to 1.0, so any image whose maximum exceeded 1 came back with
        # its highlights cut.
        src = np.asarray(doc.image, dtype=np.float32)
        orig_was_mono = (src.ndim == 2) or (src.ndim == 3 and src.shape[2] == 1)
        x_in = src[:, :, 0] if (src.ndim == 3 and src.shape[2] == 1) else src
        self._orig_was_mono = orig_was_mono
        # The result keeps the document's own range convention (see apply)
        try:
            self._doc_in_unit_range = bool(np.nanmin(src) >= 0.0 and np.nanmax(src) <= 1.0)
        except Exception:
            self._doc_in_unit_range = True
        # The image Studio is given and the mask as it is now: the result goes
        # back through them (studio_apply_mask).
        self._run_src = src
        self._run_mask, self._run_mask_id = studio_mask_snapshot(doc, src)

        # Secondary output selection. The editor takes no --stars-output, so
        # for it the worker finds the stars layer itself (no flag).
        want_secondary = False
        secondary_flag = None
        if fam == "axiom" and self.chk_ax_stars.isChecked():
            want_secondary = True; secondary_flag = "--stars-output"
        elif fam == "deep-gradient" and self.chk_dg_gradient.isChecked():
            want_secondary = True; secondary_flag = "--gradient-output"
        elif fam == "gui" and self.chk_ax_stars.isChecked():
            want_secondary = True

        try:
            if self.proc_thr is not None and self.proc_thr.isRunning():
                self.proc_thr.cancel(); self.proc_thr.wait(250)
        except Exception:
            pass

        self._set_busy(True)
        if fam == "gui":
            self.lbl_status.setText(self.tr("Opening editor…"))
        else:
            self.lbl_status.setText(self.tr("Processing…"))

        hdr_in, wcs_in = studio_input_headers(doc)
        self.proc_thr = _SyQonStudioCLIThread(
            input_image=x_in,
            exe=exe,
            model_id=mid,
            argv_opts=self._collect_opts(),
            want_secondary=want_secondary,
            secondary_flag=secondary_flag,
            header=hdr_in,
            wcs_header=wcs_in,
            parent=None,  # keep the worker out of the widget tree
        )
        self.proc_thr.progress.connect(self._on_worker_progress)
        self.proc_thr.result.connect(self._on_worker_finished)
        self.proc_thr.app_wait.connect(self._on_app_wait)
        start_owned_thread(self.proc_thr)

    def _on_app_wait(self, _run_dir: str):
        thr = getattr(self, "proc_thr", None)
        if thr is not None and thr.isRunning():
            self.btn_use_saved.setVisible(True)

    def _use_saved_file(self):
        thr = getattr(self, "proc_thr", None)
        if thr is None or not thr.isRunning():
            return
        path = pick_app_result(self)
        if path and thr is getattr(self, "proc_thr", None) and thr.isRunning():
            thr.use_file(path)

    def _cancel_processing(self):
        thr = getattr(self, "proc_thr", None)
        if thr is not None and thr.isRunning():
            thr.cancel()
            self.btn_cancel.setEnabled(False)
            self.lbl_status.setText(self.tr("Cancelling…"))

    def _set_busy(self, busy: bool):
        for w in (self.cmb_model, self.cmb_domain, self.spin_tile, self.spin_overlap,
                  self.sld_app, self.spin_app, self.opt_stack, self.btn_locate,
                  self.btn_validate, self.edt_cli):
            try:
                w.setEnabled(not busy)
            except Exception:
                pass
        self.pbar.setVisible(busy)
        self.btn_cancel.setVisible(busy)
        self.btn_cancel.setEnabled(busy)
        self.btn_use_saved.setVisible(False)        # shown by _on_app_wait
        if busy:
            # GUI editor doesn't emit percent progress — show an indeterminate
            # busy bar so the user doesn't stare at a stuck 10%.
            if self._busy_family() == "gui":
                self.pbar.setRange(0, 0)
            else:
                self.pbar.setRange(0, 100)
                self.pbar.setValue(0)
        else:
            self.pbar.setRange(0, 100)
            self.pbar.setValue(0)

    def _busy_family(self) -> str:
        """The running job's family ("gui" for Studio before 1.2)."""
        return getattr(self, "_run_fam", None) or studio_family_for(self.current_model())

    def _on_worker_progress(self, pct: int, stage: str):
        # Keep the bar indeterminate for GUI mode; otherwise reflect percent.
        if self._busy_family() != "gui":
            if self.pbar.maximum() == 0:
                self.pbar.setRange(0, 100)
            self.pbar.setValue(int(pct))
        if stage:
            self.lbl_status.setText(stage)

    def _on_worker_finished(self, primary, secondary, info: dict, err: str):
        if getattr(self, "proc_thr", None) is None and err == "__cancelled__":
            return

        if err == "__cancelled__":
            self._set_busy(False)
            self.lbl_status.setText(self.tr("Cancelled."))
            self.proc_thr = None
            self._run_src = self._run_mask = None
            return

        if err:
            self._set_busy(False)
            self.proc_thr = None
            self._run_src = self._run_mask = None
            QMessageBox.critical(self, "SyQon Studio", err)
            self.lbl_status.setText(self.tr("Failed."))
            return

        mid = self.current_model()
        fam = "gui" if info.get("mode") == "app" else studio_family_for(mid)
        orig_was_mono = self._orig_was_mono

        primary = np.asarray(primary, dtype=np.float32)
        if primary.ndim == 2:
            primary = np.stack([primary] * 3, axis=-1)

        orig = getattr(self, "_run_src", None)
        if orig is None:
            orig = self.doc.image
        orig = np.asarray(orig).astype(np.float32, copy=False)
        orig = np.nan_to_num(orig, nan=0.0, posinf=0.0, neginf=0.0)
        if orig.ndim == 2:
            orig_rgb = np.stack([orig] * 3, axis=-1)
        elif orig.ndim == 3 and orig.shape[2] == 1:
            orig_rgb = np.repeat(orig, 3, axis=2)
        else:
            orig_rgb = orig[..., :3]

        # Every family, the editor included, goes back through the mask
        # captured when the run started (studio_apply_mask).
        run_mask = getattr(self, "_run_mask", None)
        final_rgb, secondary, mask_used = studio_apply_mask(
            primary, orig_rgb, run_mask, secondary,
            stars_layer=bool(info.get("star_removal")))
        mask_skipped = run_mask is not None and not mask_used
        final_to_apply = final_rgb.mean(axis=2).astype(np.float32, copy=False) if orig_was_mono else final_rgb
        final_to_apply = np.asarray(final_to_apply, dtype=np.float32)
        # Clip only a document that was in [0, 1] to begin with; one that held
        # values beyond it gets SyQon's result as returned.
        if getattr(self, "_doc_in_unit_range", True):
            final_to_apply = np.clip(final_to_apply, 0.0, 1.0).astype(np.float32, copy=False)

        step_name = STUDIO_STEPS.get(fam, "SyQon Studio")

        meta = {
            **(studio_size_metadata(self.doc, orig.shape, final_to_apply.shape, step_name)
               if fam == "superres" else {}),
            "step_name": step_name,
            "command_id": "syqontools",
            "preset": self.get_preset(),
            "bit_depth": "32-bit floating point",
            "is_mono": bool(orig_was_mono),
            "masked": bool(mask_used),
            "mask_id": getattr(self, "_run_mask_id", None) if mask_used else None,
            "mask_blend": "m*out+(1-m)*src",
            "replay_last": {
                "op": "syqon_studio",
                "params": {**self.get_preset(), "label": f"SyQon Studio ({mid})"},
            },
        }

        # Apply the primary to the original doc FIRST, before pushing the
        # secondary as a new doc. If _push_as_new_doc shifts active-doc focus
        # or otherwise mutates state that apply_edit relies on, doing the
        # apply_edit first eliminates that as a variable.
        import sys as _sys
        print(f"[SyQon apply] fam={fam} secondary_present={secondary is not None} "
              f"final_shape={final_to_apply.shape} "
              f"stats=(min={float(final_to_apply.min()):.4f}, max={float(final_to_apply.max()):.4f}, mean={float(final_to_apply.mean()):.4f})",
              file=_sys.stderr, flush=True)
        try:
            self.doc.apply_edit(final_to_apply, metadata=meta, step_name=step_name)
            print("[SyQon apply] apply_edit returned normally", file=_sys.stderr, flush=True)
        except Exception as _ae:
            import traceback
            print(f"[SyQon apply] apply_edit RAISED: {_ae!r}", file=_sys.stderr, flush=True)
            traceback.print_exc(file=_sys.stderr); _sys.stderr.flush()
            self._set_busy(False)
            self.proc_thr = None
            self._run_src = self._run_mask = None
            self.lbl_status.setText(self.tr("Failed."))
            QMessageBox.critical(self, "SyQon Studio", str(_ae) or type(_ae).__name__)
            return

        # Now push the secondary as a new view (stars-only for Axiom or an
        # editor star removal, gradient for Deep Gradient). Done AFTER
        # apply_edit so nothing it does can interfere with the primary being
        # written to the original doc.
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
                _push_as_new_doc(self.main, self.doc, sec_push, title_suffix=suffix, source=source)
            except Exception as _se:
                print(f"[SyQon apply] secondary push failed: {_se!r}", file=_sys.stderr, flush=True)
        try:
            self.main._last_headless_command = {"command_id": "syqontools", "preset": self.get_preset()}
        except Exception:
            pass
        try:
            if hasattr(self.main, "_log"):
                self.main._log(f"SyQon Studio: {mid} (device={info.get('returncode')})")
        except Exception:
            pass

        self.proc_thr = None
        self._run_src = self._run_mask = None
        self._set_busy(False)
        if mask_skipped:
            try:
                if hasattr(self.main, "_log"):
                    self.main._log("SyQon Studio: the result is a different size from the image "
                                   "sent, so the active mask was not applied.")
            except Exception:
                pass
            self.lbl_status.setText(self.tr(
                "Complete. The active mask was not applied: SyQon Studio returned a "
                "different image size."))
        else:
            self.lbl_status.setText(self.tr("Complete!"))

    def closeEvent(self, ev):
        if not self._safe_to_close():
            ev.ignore()
            return
        super().closeEvent(ev)