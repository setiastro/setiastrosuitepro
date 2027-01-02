# src/setiastro/saspro/remove_stars.py
from __future__ import annotations
import os
import sys
import platform
import shutil
import stat
import tempfile
import numpy as np

from PyQt6.QtCore import QThread, pyqtSignal, Qt, QSettings, QCoreApplication, QT_TRANSLATE_NOOP
from PyQt6.QtWidgets import (
    QInputDialog,
    QDialog, QVBoxLayout, QTextEdit, QPushButton, QProgressBar,
    QLabel, QComboBox, QCheckBox, QFormLayout, QDialogButtonBox, QHBoxLayout,
)
from PyQt6.QtGui import QIcon, QPixmap


from setiastro.saspro.cosmicclarity_engines.darkstar_engine import (
    darkstar_starremoval_rgb01,
    DarkStarParams,
)
from setiastro.saspro.cosmicclarity_engines._backend_guard import directml_likely


def _darkstar_default_chunk() -> int:
    """Dark Star's Chunk Size default. With local channel attention
    (cosmicclarity_engines/_tlc.py) 1024 px tiles leave 3-13x fewer seam pixels
    than 512, at the same VRAM (the batch shrinks). DirectML keeps 512: it runs
    256 px tiles at most whatever is set."""
    return 512 if directml_likely() else 1024

# use your legacy I/O functions (as requested)
from setiastro.saspro.legacy.image_manager import save_image, load_image
import glob
try:
    import cv2
except Exception:
    cv2 = None

# Shared utilities
from setiastro.saspro.widgets.image_utils import extract_mask_from_document as _active_mask_array_from_doc
from setiastro.saspro.widgets.factory_reset import make_reset_button
from setiastro.saspro.resources import starnet_path, get_icons, rcastro_path, syqon_path


def _tr(text: str) -> str:
    return QCoreApplication.translate("RemoveStars", text)


# --- Star Removal tool registry ---
_STAR_REMOVAL_TOOLS = [
    # Opens SyQon Tools on its Axiom model (SyQon Studio runs it).
    {"key": "syqon", "label": "SyQon Studio (Axiom)", "runner": "_run_syqon", "icon_path": syqon_path},
    {"key": "starnet", "label": "StarNet", "runner": "_run_starnet", "icon_path": starnet_path},
    {"key": "darkstar", "label": "CosmicClarity Dark Star", "runner": "_run_darkstar", "icon_path": starnet_path},
    # Opens RC-Astro Tools on its StarXTerminator tab, as Dark Star is also a
    # mode of Cosmic Clarity: each engine reachable from its family's window too.
    {"key": "sxt", "label": "StarXTerminator (RC-Astro)", "runner": "_run_sxt", "icon_path": rcastro_path},
]

_MAD_NORM = 1.4826

# --------- deterministic, invertible stretch used for StarNet ----------
# ---------- stretch-like MTF (linked) pre-stretch for StarNet ----------
def _robust_peak_sigma(gray: np.ndarray) -> tuple[float, float]:
    gray = gray.astype(np.float32, copy=False)
    med = float(np.median(gray))
    mad = float(np.median(np.abs(gray - med)))
    sigma = 1.4826 * mad if mad > 0 else float(gray.std())
    try:
        hist, edges = np.histogram(gray, bins=2048, range=(gray.min(), gray.max()))
        peak = float(0.5 * (edges[np.argmax(hist)] + edges[np.argmax(hist)+1]))
    except Exception:
        peak = med
    return peak, max(sigma, 1e-8)

def _mtf_apply(x: np.ndarray, shadows: float, midtones: float, highlights: float) -> np.ndarray:
    s, m, h = float(shadows), float(midtones), float(highlights)
    denom = max(h - s, 1e-8)
    xp = (x - s) / denom
    xp = np.clip(xp, 0.0, 1.0)
    num = (m - 1.0) * xp
    den = ((2.0 * m - 1.0) * xp) - m
    y = np.divide(num, den, out=np.zeros_like(xp, dtype=np.float32), where=np.abs(den) > 1e-12)
    return np.clip(y, 0.0, 1.0).astype(np.float32, copy=False)

def _mtf_inverse(y: np.ndarray, shadows: float, midtones: float, highlights: float) -> np.ndarray:
    s = float(shadows)
    m = float(midtones)
    h = float(highlights)
    yp = np.clip(y.astype(np.float32, copy=False), 0.0, 1.0)
    num = (((s + h) * m - s) * yp - s * m + s)
    den = (2.0 * m - 1.0) * yp - m + 1.0
    x = np.divide(
        num, den,
        out=np.full_like(yp, s, dtype=np.float32),
        where=np.abs(den) > 1e-12
    )
    x = np.clip(x, s, h)
    return np.clip(x, 0.0, 1.0).astype(np.float32, copy=False)

def _mtf_params_linked(img_rgb01: np.ndarray, shadowclip_sigma: float = -2.8, targetbg: float = 0.25):
    x = np.asarray(img_rgb01, dtype=np.float32)
    bp = float(np.clip(x.min(), 0.0, 1.0 - 1e-6))
    denom = max(1.0 - bp, 1e-12)
    med_raw = float(np.median(x))
    med_rescaled = float(np.clip((med_raw - bp) / denom, 1e-6, 1.0 - 1e-6))
    tb = float(np.clip(targetbg, 1e-6, 1.0 - 1e-6))
    denom_m = (2.0 * tb - 1.0) * med_rescaled - tb
    if abs(denom_m) < 1e-12:
        denom_m = 1e-12
    m = med_rescaled * (tb - 1.0) / denom_m
    m = float(np.clip(m, 1e-4, 1.0 - 1e-4))
    return {"s": bp, "m": m, "h": 1.0}

def _apply_mtf_linked_rgb(img_rgb01: np.ndarray, p: dict) -> np.ndarray:
    if img_rgb01.ndim == 2:
        img_rgb01 = np.stack([img_rgb01]*3, axis=-1)
    y = np.empty_like(img_rgb01, dtype=np.float32)
    for c in range(3):
        y[..., c] = _mtf_apply(img_rgb01[..., c], p["s"], p["m"], p["h"])
    return np.clip(y, 0.0, 1.0)

def _invert_mtf_linked_rgb(img_rgb01: np.ndarray, p: dict) -> np.ndarray:
    y = np.empty_like(img_rgb01, dtype=np.float32)
    for c in range(3):
        y[..., c] = _mtf_inverse(img_rgb01[..., c], p["s"], p["m"], p["h"])
    return y

def _mtf_params_unlinked_noclip(img_rgb01: np.ndarray, targetbg: float = 0.25) -> dict:
    x = np.asarray(img_rgb01, dtype=np.float32)
    if x.ndim == 2:
        x_in = x[..., None]
        C_in = 1
    elif x.ndim == 3 and x.shape[2] == 1:
        x_in = x
        C_in = 1
    else:
        x_in = x[..., :3]
        C_in = x_in.shape[2]

    med = np.median(x_in, axis=(0, 1)).astype(np.float32)
    s_in = np.zeros(C_in, dtype=np.float32)
    m_in = np.zeros(C_in, dtype=np.float32)
    h_in = np.ones(C_in, dtype=np.float32)
    tb = float(np.clip(targetbg, 1e-6, 1.0 - 1e-6))
    for c in range(C_in):
        md = float(np.clip(med[c], 1e-6, 1.0 - 1e-6))
        m_in[c] = float(_mtf_scalar(md, tb, 0.0, 1.0))

    if C_in == 1:
        s = np.repeat(s_in, 3)
        m = np.repeat(m_in, 3)
        h = np.repeat(h_in, 3)
    else:
        s = s_in; m = m_in; h = h_in

    return {"s": s, "m": m, "h": h}

def _mtf_params_unlinked(img_rgb01, shadows_clipping=-2.8, targetbg=0.25):
    import numpy as np
 
    x = np.asarray(img_rgb01, dtype=np.float32)
    if x.ndim == 2:
        x_in = x[..., None]; C_in = 1
    elif x.ndim == 3 and x.shape[2] == 1:
        x_in = x; C_in = 1
    else:
        x_in = x; C_in = x.shape[2]
 
    s_in = np.zeros(C_in, dtype=np.float32)
    m_in = np.zeros(C_in, dtype=np.float32)
    h_in = np.ones(C_in, dtype=np.float32)
 
    tb = float(np.clip(targetbg, 1e-6, 1.0 - 1e-6))
 
    for c in range(C_in):
        ch = x_in[..., c]
        bp = float(np.clip(ch.min(), 0.0, 1.0 - 1e-6))
        denom = max(1.0 - bp, 1e-12)
        med_raw = float(np.median(ch))
        med_rescaled = float(np.clip((med_raw - bp) / denom, 1e-6, 1.0 - 1e-6))
        denom_m = (2.0 * tb - 1.0) * med_rescaled - tb
        if abs(denom_m) < 1e-12:
            denom_m = 1e-12
        m = med_rescaled * (tb - 1.0) / denom_m
        m = float(np.clip(m, 1e-4, 1.0 - 1e-4))
        s_in[c] = bp
        m_in[c] = m
        h_in[c] = 1.0
 
    if C_in == 1:
        s = np.repeat(s_in, 3); m_arr = np.repeat(m_in, 3); h = np.repeat(h_in, 3)
    else:
        s = s_in; m_arr = m_in; h = h_in
 
    return {"s": s, "m": m_arr, "h": h}


def _mtf_scalar(x: float, m: float, lo: float = 0.0, hi: float = 1.0) -> float:
    if x <= lo: return 0.0
    if x >= hi: return 1.0
    denom_range = hi - lo
    if abs(denom_range) < 1e-12: return 0.0
    xp = (x - lo) / denom_range
    num = (m - 1.0) * xp
    den = (2.0 * m - 1.0) * xp - m
    if abs(den) < 1e-12: return 0.5
    y = num / den
    return float(np.clip(y, 0.0, 1.0))


def _apply_mtf_unlinked_rgb(img_rgb01: np.ndarray, p: dict) -> np.ndarray:
    x = np.asarray(img_rgb01, dtype=np.float32)
    if x.ndim == 2:
        x = np.stack([x]*3, axis=-1)
    elif x.ndim == 3 and x.shape[2] == 1:
        x = np.repeat(x, 3, axis=2)
    out = np.empty_like(x, dtype=np.float32)
    for c in range(x.shape[2]):
        out[..., c] = _mtf_apply(x[..., c], float(p["s"][c]), float(p["m"][c]), float(p["h"][c]))
    return np.clip(out, 0.0, 1.0)


def _invert_mtf_unlinked_rgb(img_rgb01: np.ndarray, p: dict) -> np.ndarray:
    y = np.asarray(img_rgb01, dtype=np.float32)
    if y.ndim == 2:
        y = np.stack([y]*3, axis=-1)
    elif y.ndim == 3 and y.shape[2] == 1:
        y = np.repeat(y, 3, axis=2)
    out = np.empty_like(y, dtype=np.float32)
    for c in range(y.shape[2]):
        out[..., c] = _mtf_inverse(y[..., c], float(p["s"][c]), float(p["m"][c]), float(p["h"][c]))
    return np.clip(out, 0.0, 1.0)

# ------------------------------------------------------------
# Settings helper
# ------------------------------------------------------------
def _get_setting_any(settings, keys: tuple[str, ...], default: str = "") -> str:
    if not settings:
        return default
    for k in keys:
        try:
            v = settings.value(k, "", type=str)
        except Exception:
            v = settings.value(k, "")
        if isinstance(v, str) and v.strip():
            return v.strip()
    return default

def _bp_min_per_channel(img_rgb01: np.ndarray) -> np.ndarray:
    x = np.asarray(img_rgb01, dtype=np.float32)
    if x.ndim == 2:
        x = np.stack([x] * 3, axis=-1)
    elif x.ndim == 3 and x.shape[2] == 1:
        x = np.repeat(x, 3, axis=2)
    else:
        x = x[..., :3]
    return np.min(x, axis=(0, 1)).astype(np.float32)


def _subtract_bp_per_channel(img_rgb01: np.ndarray, bp3: np.ndarray) -> np.ndarray:
    x = np.asarray(img_rgb01, dtype=np.float32)
    if x.ndim == 2:
        x = np.stack([x] * 3, axis=-1)
    elif x.ndim == 3 and x.shape[2] == 1:
        x = np.repeat(x, 3, axis=2)
    else:
        x = x[..., :3]
    return np.clip(x - bp3.reshape((1, 1, 3)), 0.0, 1.0).astype(np.float32, copy=False)


def _add_bp_per_channel(img_rgb01: np.ndarray, bp3: np.ndarray) -> np.ndarray:
    x = np.asarray(img_rgb01, dtype=np.float32)
    if x.ndim == 2:
        x = np.stack([x] * 3, axis=-1)
    elif x.ndim == 3 and x.shape[2] == 1:
        x = np.repeat(x, 3, axis=2)
    else:
        x = x[..., :3]
    return np.clip(x + bp3.reshape((1, 1, 3)), 0.0, 1.0).astype(np.float32, copy=False)

# ================== HEADLESS, ARRAY-IN → STARLESS-ARRAY-OUT ==================
def starnet_starless_from_array(arr_rgb01: np.ndarray, settings, *, tmp_prefix="comet") -> np.ndarray:
    import os, platform, subprocess, numpy as np

    arr = np.asarray(arr_rgb01, dtype=np.float32)
    was_single = (arr.ndim == 2) or (arr.ndim == 3 and arr.shape[2] == 1)

    # paths/starnet is the Settings key; starnet/exe_path is the old one (read
    # only when that one is empty). A wrapper script is fine (starnet_cli).
    from setiastro.saspro import starnet_cli
    exe, set_as = starnet_cli.configured_program(settings)
    if not exe:
        raise RuntimeError("StarNet executable not configured (settings 'paths/starnet')"
                           + (f": {set_as} not found." if set_as else "."))

    # A temp folder, not the StarNet one (read-only on many installs).
    tmp_dir  = tempfile.mkdtemp(prefix="SASpro_StarNet_")
    in_path  = os.path.join(tmp_dir, f"{tmp_prefix}_in.tif")
    out_path = os.path.join(tmp_dir, f"{tmp_prefix}_out.tif")

    x_in = np.asarray(arr, dtype=np.float32)
    if x_in.ndim == 3 and x_in.shape[2] == 1:
        x_in = x_in[..., 0]
    x_in = np.nan_to_num(x_in, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)

    xmax = float(np.max(x_in)) if x_in.size else 1.0
    scale_factor = xmax if xmax > 1.01 else 1.0
    xin = (x_in / scale_factor) if scale_factor > 1.0 else x_in
    xin = np.clip(xin, 0.0, 1.0)

    if xin.ndim == 2:
        xin_rgb = np.stack([xin] * 3, axis=-1)
    elif xin.ndim == 3 and xin.shape[2] == 1:
        xin_rgb = np.repeat(xin, 3, axis=2)
    else:
        xin_rgb = xin[..., :3]

    bp3 = _bp_min_per_channel(xin_rgb)
    xin_bp = _subtract_bp_per_channel(xin_rgb, bp3)
    mtf_params = _mtf_params_unlinked_noclip(xin_bp, targetbg=0.25)
    x_for_starnet = _apply_mtf_unlinked_rgb(xin_bp, mtf_params).astype(np.float32, copy=False)

    save_image(
        x_for_starnet, in_path,
        original_format="tif", bit_depth="16-bit",
        original_header=None, is_mono=False, image_meta=None, file_meta=None
    )

    # StarNet2 2.5+ and StarNet++ v2 take different command lines (this always
    # sent v2's on Windows/Linux, so StarNet2 2.5+ failed here).
    _ensure_exec_bit(exe)
    cmd, workdir, note = starnet_cli.command(exe, in_path, out_path)
    print(f"[StarNet] {note}")

    rc = subprocess.call(cmd, cwd=workdir)
    if rc != 0 or not os.path.exists(out_path):
        _safe_rm(in_path); _safe_rm(out_path); _safe_rmdir(tmp_dir)
        raise RuntimeError(f"StarNet failed rc={rc}")

    starless_s, _, _, _ = load_image(out_path)
    _safe_rm(in_path); _safe_rm(out_path); _safe_rmdir(tmp_dir)

    if starless_s.ndim == 2:
        starless_s = np.stack([starless_s] * 3, axis=-1)
    elif starless_s.ndim == 3 and starless_s.shape[2] == 1:
        starless_s = np.repeat(starless_s, 3, axis=2)
    starless_s = np.clip(starless_s.astype(np.float32, copy=False), 0.0, 1.0)

    starless_bp = _invert_mtf_unlinked_rgb(starless_s, mtf_params)
    starless_lin01 = _add_bp_per_channel(starless_bp, bp3)

    if scale_factor > 1.0:
        starless_lin01 = starless_lin01 * scale_factor

    result = starless_lin01.astype(np.float32, copy=False)
    if was_single and result.ndim == 3:
        result = result.mean(axis=2)
    return result

# ------------------------------------------------------------
# Public entry
# ------------------------------------------------------------
def remove_stars(main, target_doc=None):
    if getattr(main, "_remove_stars_headless_running", False):
        return
    if getattr(main, "_remove_stars_guard", False):
        return

    # Check for an image first, so nobody picks a tool only to be told there is none.
    doc = target_doc
    if doc is None:
        doc = getattr(main, "_active_doc", None)
        if callable(doc):
            doc = doc()

    if doc is None or getattr(doc, "image", None) is None:
        # Offer File > Open (the main window's prompt); once an image is open,
        # carry on with it.
        prompt = getattr(main, "_prompt_open_image", None)
        if callable(prompt):
            if not prompt("Remove Stars"):
                return
            doc = getattr(main, "_active_doc", None)
            if callable(doc):
                doc = doc()
        if doc is None or getattr(doc, "image", None) is None:
            if not callable(prompt):
                from setiastro.saspro.widgets.action_prompt import offer_open_image
                offer_open_image(main, _tr("No Image"))
            return

    labels = [t["label"] for t in _STAR_REMOVAL_TOOLS]
    settings = QSettings()
    settings_key = "remove_stars/last_tool_label"
    last_label = str(settings.value(settings_key, labels[0] if labels else "", type=str))

    if last_label in labels:
        current_index = labels.index(last_label)
    else:
        current_index = 0

    label, ok = QInputDialog.getItem(
        main, _tr("Select Star Removal Tool"),
        # One line per tool: QInputDialog's label does not wrap.
        _tr("Choose a tool:\n"
            "• SyQon Studio (Axiom) needs the SyQon Studio app, and opens SyQon Tools on its Axiom model.\n"
            "• StarNet needs the separate StarNet program.\n"
            "• CosmicClarity Dark Star uses SASpro's own AI models. It is also a mode of Cosmic Clarity.\n"
            "• StarXTerminator needs RC-Astro's rc-astro program, and opens RC-Astro Tools on its "
            "StarXTerminator tab."),
        labels, current_index, False
    )
    if not ok:
        return

    try:
        settings.setValue(settings_key, label)
    except Exception:
        pass

    tool = next((t for t in _STAR_REMOVAL_TOOLS if t["label"] == label), None)
    if not tool:
        return

    fn = globals().get(tool["runner"])
    if callable(fn):
        fn(main, doc, icon_path=tool.get("icon_path"))


def _first_nonzero_bp_per_channel(img3: np.ndarray) -> np.ndarray:
    bps = np.zeros(3, dtype=np.float32)
    for c in range(3):
        ch = img3[..., c].reshape(-1)
        pos = ch[ch > 0.0]
        bps[c] = float(pos.min()) if pos.size else 0.0
    return bps


def _prepare_statstretch_input_for_starnet(img_rgb01: np.ndarray) -> tuple[np.ndarray, dict]:
    import numpy as np
    from setiastro.saspro.imageops.stretch import stretch_color_image

    x = np.asarray(img_rgb01, dtype=np.float32)
    if x.ndim == 2:
        x = np.stack([x]*3, axis=-1)
    elif x.ndim == 3 and x.shape[2] == 1:
        x = np.repeat(x, 3, axis=2)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    x = np.clip(x, 0.0, 1.0)

    bp = _first_nonzero_bp_per_channel(x)
    xin_ped = np.clip(x - bp.reshape((1, 1, 3)), 0.0, 1.0)
    m0 = np.array([float(np.median(xin_ped[..., c])) for c in range(3)], dtype=np.float32)

    x_for_starnet = stretch_color_image(
        xin_ped, target_median=0.25, linked=False,
        normalize=False, apply_curves=False, curves_boost=0.0
    ).astype(np.float32, copy=False)

    meta = {"statstretch": True, "bp": bp, "m0": m0}
    return x_for_starnet, meta

# -----------------------------------------------------------------------------
# SyQon: Axiom, in SyQon Studio
# -----------------------------------------------------------------------------

def _run_syqon(main, doc, icon_path=None):
    """Open SyQon Tools on the Axiom model used last (SyQon Studio runs it; the
    standalone Starless models and program are discontinued)."""
    from setiastro.saspro.syqon_tools import open_syqontools_with_preset
    from setiastro.saspro.syqon_studio import studio_axiom_model
    open_syqontools_with_preset(main, {"family": "studio", "studio_model": studio_axiom_model()})


def _detect_starnet_version(exe: str) -> str:
    """
    Returns 'v25' for StarNet2 2.5+ (new CLI), 'v2' for classic StarNet++ v2:
    by the file name of the StarNet program behind exe (through a wrapper
    script or symlink), then --version output (starnet_cli).
    """
    from setiastro.saspro.starnet_cli import starnet_version
    return starnet_version(exe)

def _starnet_stretch_state(doc) -> str:
    """"linear", "stretched" or "unsure" for the image StarNet is about to get
    (first_steps_tour.stretch_state, on the image scaled to 0..1 the way
    StarNet receives it). Documents carry no linear/stretched flag."""
    try:
        from setiastro.saspro.first_steps_tour import stretch_state
        a = np.asarray(doc.image)
        if a.size == 0:
            return "unsure"
        step = max(1, int(max(a.shape[:2]) // 512))   # stretch_state's own sampling
        s = a[::step, ::step].astype(np.float32)
        mx = float(np.nanmax(a))
        if np.isfinite(mx) and mx > 1.0:
            s = s / mx
        return stretch_state(s)
    except Exception:
        return "unsure"

def _run_starnet(main, doc, icon_path=None):
    import os
    import platform
    import numpy as np
    import re
    from PyQt6.QtWidgets import QFileDialog, QMessageBox

    # --- Resolve StarNet exe, persist in settings. paths/starnet is the key
    # Settings > Preferences edits, so it wins; starnet/exe_path is the old
    # key, read only when that one is empty (both are written when a program
    # is picked). A wrapper script, or a command on PATH, is fine (starnet_cli).
    from setiastro.saspro import starnet_cli
    exe, _set_as = starnet_cli.configured_program(getattr(main, "settings", None))
    if not exe:
        exe_path, _ = QFileDialog.getOpenFileName(
            main, _tr("Select the StarNet program you installed (StarNet++ or StarNet2)"), "",
            "Executable Files (*)"
        )
        if not exe_path:
            return
        exe = exe_path
        starnet_cli.remember_program(getattr(main, "settings", None), exe)

    if platform.system() in ("Darwin", "Linux"):
        _ensure_exec_bit(exe)

    sysname = platform.system()
    if sysname not in ("Windows", "Darwin", "Linux"):
        QMessageBox.critical(
            main, _tr("Unsupported OS"),
            _tr("The current operating system '{0}' is not supported.").format(sysname)
        )
        return

    # --- Linear or stretched? The answer only decides whether SASpro
    # stretches the image for StarNet and reverses that afterwards, so the
    # image answers it; the question is left for an image that does not say
    # (fairly bright highlights over a dark background: linear data with a
    # bright object in it, or a very light stretch; the temporary stretch is
    # the better run for both, hence Yes as the default there).
    state = _starnet_stretch_state(doc)
    if state == "unsure":
        reply = QMessageBox.question(
            main, _tr("Image Linearity"), _tr(
                "Is the current image linear (not stretched yet)?\n\n"
                "Yes: SASpro stretches it for StarNet and reverses the stretch afterwards, so the "
                "result stays linear.\n"
                "No: the image goes to StarNet as it is."),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes
        )
        is_linear = (reply == QMessageBox.StandardButton.Yes)
    else:
        is_linear = (state == "linear")
        try:
            if hasattr(main, "_log"):
                main._log(
                    "[StarNet] The image looks linear: stretching it for StarNet and "
                    "reversing the stretch afterwards." if is_linear else
                    "[StarNet] The image looks stretched: it goes to StarNet as it is.")
        except Exception:
            pass
    did_stretch = is_linear

    # stash params for replay-last
    try:
        main._last_remove_stars_params = {
            "engine": "StarNet",
            "is_linear": bool(is_linear),
            "did_stretch": bool(did_stretch),
            "label": "Remove Stars (StarNet)",
        }
    except Exception:
        pass

    # 🔁 Record headless command for Replay Last
    try:
        main._last_headless_command = {
            "command_id": "remove_stars",
            "preset": {
                "tool": "starnet",
                "linear": bool(is_linear),
            },
        }
        if hasattr(main, "_log"):
            main._log(
                f"[Replay] Recorded remove_stars (StarNet, linear="
                f"{'yes' if is_linear else 'no'})"
            )
    except Exception:
        pass

    # --- Ensure float32 and sane values (no forced RGB expansion yet)
    src = np.asarray(doc.image)
    if src.ndim == 3 and src.shape[2] == 1:
        processing_image = src[..., 0]
    else:
        processing_image = src

    processing_image = np.nan_to_num(
        processing_image.astype(np.float32, copy=False),
        nan=0.0, posinf=0.0, neginf=0.0
    )

    # --- Scale normalization if >1.0
    scale_factor = float(np.max(processing_image)) if processing_image.size else 1.0
    if scale_factor > 1.0:
        processing_norm = processing_image / scale_factor
    else:
        processing_norm = processing_image

    # --- Build input/output paths in a real temp directory (not the StarNet folder,
    #     which may be read-only on some installs, especially StarNet2 2.5+)
    _starnet_tmp_dir = tempfile.mkdtemp(prefix="SASpro_StarNet_")
    input_image_path = os.path.join(_starnet_tmp_dir, "imagetoremovestars.tif")
    output_image_path = os.path.join(_starnet_tmp_dir, "starless.tif")

    # --- Prepare input for StarNet 
    img_for_starnet = processing_norm
    if is_linear:
        mtf_params = _mtf_params_unlinked(processing_norm, shadows_clipping=-2.8, targetbg=0.25)
        img_for_starnet = _apply_mtf_unlinked_rgb(processing_norm, mtf_params)

        # 🔐 Stash EXACT params for inverse step later
        try:
            setattr(main, "_starnet_stat_meta", {
                "scheme": "stretch_mtf",
                "s": np.asarray(mtf_params["s"], dtype=np.float32),
                "m": np.asarray(mtf_params["m"], dtype=np.float32),
                "h": np.asarray(mtf_params["h"], dtype=np.float32),
                "scale": float(scale_factor),
            })
        except Exception:
            pass
    else:
        # non-linear: do not try to invert any pre-stretch later
        try:
            if hasattr(main, "_starnet_stat_meta"):
                delattr(main, "_starnet_stat_meta")
        except Exception:
            pass

    # --- Write TIFF for StarNet (16-bit)
    try:
        save_image(
            img_for_starnet, input_image_path,
            original_format="tif", bit_depth="16-bit",
            original_header=None, is_mono=False, image_meta=None, file_meta=None
        )
    except Exception as e:
        QMessageBox.critical(main, "StarNet", _tr("Failed to write input TIFF:\n{0}").format(e))
        return

    # --- Command: the CLI style of the StarNet behind exe (a wrapper's too),
    # run in that program's folder (classic StarNet++ reads its weights there)
    command, starnet_dir, run_note = starnet_cli.command(
        exe, input_image_path, output_image_path)

    # --- Progress dialog + worker
    dlg = _ProcDialog(main, title=_tr("StarNet Progress"))
    dlg.reset_progress(_tr("Starting StarNet…"))
    dlg.pbar.setRange(0, 100)
    dlg.pbar.setValue(0)
    dlg.pbar.setFormat("0%")
    dlg.append_text(run_note + "\n")
    dlg.append_text("Launching StarNet...\n")

    thr = _ProcThread(command, cwd=starnet_dir)

    # ---- Output parsing (stages + percent finished + tile count) ----
    _re_pct = re.compile(r"^\s*(\d{1,3})%\s+finished\s*$")
    _re_tiles = re.compile(r"Total number of tiles:\s*(\d+)\s*$")

    tile_total = {"n": 0}
    last_pct = {"v": -1}

    # The tests below match StarNet's own (English) stdout; only the returned
    # stage label is display text.
    def _stage_from_line(low: str) -> str | None:
        if "reading input image" in low:
            return _tr("Reading input image…")
        if ("bits per sample" in low) or ("samples per pixel" in low) or ("height:" in low) or ("width:" in low):
            return _tr("Inspecting input…")
        if "restoring neural network checkpoint" in low:
            return _tr("Loading model checkpoint…")
        if "created device" in low and "gpu" in low:
            return _tr("Initializing GPU…")
        if "loaded cudnn version" in low:
            return _tr("Initializing cuDNN…")
        if "total number of tiles" in low:
            return _tr("Tiling image…")
        if "% finished" in low:
            return _tr("Processing tiles…")
        if "writing" in low or "saving" in low:
            return _tr("Writing output…")
        return None

    def _is_noise(low: str) -> bool:
        # Keep progress + stage parsing, but optionally suppress spam in the log box.
        # You can loosen/tighten this anytime.
        return (
            (low.startswith("202") and "tensorflow/" in low) or
            ("cpu_feature_guard" in low) or
            ("mlir" in low) or
            ("ptxas" in low) or
            ("bfc_allocator" in low) or
            ("garbage collection" in low)
        )

    def _on_out(line: str):
        low = line.lower()

        # stage updates
        st = _stage_from_line(low)
        if st:
            try:
                dlg.lbl_stage.setText(st)
            except Exception:
                pass

        # tile total
        m = _re_tiles.search(line)
        if m:
            try:
                tile_total["n"] = int(m.group(1))
            except Exception:
                tile_total["n"] = 0

        # percent updates (throttled)
        m = _re_pct.match(line)
        if m:
            try:
                pct = int(m.group(1))
                pct = max(0, min(100, pct))
                if pct != last_pct["v"]:
                    last_pct["v"] = pct
                    if tile_total["n"] > 0:
                        done = int(round(tile_total["n"] * (pct / 100.0)))
                        dlg.set_progress(done, tile_total["n"], _tr("Processing tiles…"))
                    else:
                        dlg.set_progress(pct, 100, _tr("Processing…"))
            except Exception:
                pass

        # append (optionally suppress TF spam)
        if not _is_noise(low):
            dlg.append_text(line)

    thr.output_signal.connect(_on_out)

    # finished -> apply + cleanup
    def _on_finish(rc: int):
        try:
            # snap to 100% for UX (even if StarNet ended abruptly, it will be overwritten by error handling)
            dlg.set_progress(100, 100, _tr("StarNet finished. Loading output…"))
        except Exception:
            pass
        _on_starnet_finished(main, doc, rc, dlg, input_image_path, output_image_path, did_stretch)

    thr.finished_signal.connect(_on_finish)

    # cancel kills subprocess
    dlg.cancel_button.clicked.connect(thr.cancel)

    # Held until it finishes: `thr` is a local, dropped when this returns.
    from setiastro.saspro.thread_keeper import start_owned_thread
    start_owned_thread(thr)
    dlg.exec()

def _on_starnet_finished(main, doc, return_code, dialog, input_path, output_path, did_stretch):
    import os
    import numpy as np
    from PyQt6.QtWidgets import QMessageBox
    from setiastro.saspro.imageops.stretch import stretch_mono_image  # used for statistical inverse
    try:
        dialog.pbar.setRange(0, 100)
        dialog.set_progress(100, 100, _tr("StarNet finished. Loading output…"))
    except Exception:
        pass
    def _first_nonzero_bp_per_channel(img3: np.ndarray) -> np.ndarray:
        bps = np.zeros(3, dtype=np.float32)
        for c in range(3):
            ch = img3[..., c].reshape(-1)
            pos = ch[ch > 0.0]
            bps[c] = float(pos.min()) if pos.size else 0.0
        return bps

    dialog.append_text(f"\nProcess finished with return code {return_code}.\n")
    _tmp_dir = os.path.dirname(input_path)
    if return_code != 0:
        from setiastro.saspro.widgets.action_prompt import Action, ask_action
        choice = ask_action(main, _tr("StarNet Error"), _tr(
            "StarNet failed with return code {0}. Its own messages are in the StarNet Progress "
            "window behind this box."
        ).format(return_code), [
            Action("locate", _tr("Choose Another StarNet Program…"), "advanced",
                   _tr("Pick the StarNet command-line program (StarNet++ or StarNet2). "
                       "SASpro remembers it and runs StarNet again.")),
        ], icon="error", cancel_label=_tr("Close"))
        _safe_rm(input_path); _safe_rm(output_path)
        _safe_rmdir(_tmp_dir)
        dialog.close()
        if choice == "locate":
            from PyQt6.QtWidgets import QFileDialog
            exe_path, _ = QFileDialog.getOpenFileName(
                main, _tr("Select the StarNet program you installed (StarNet++ or StarNet2)"), "",
                "Executable Files (*)"
            )
            if exe_path:
                s = getattr(main, "settings", None)
                if s:
                    s.setValue("starnet/exe_path", exe_path)
                    s.setValue("paths/starnet", exe_path)
                _run_starnet(main, doc)
        return
    if not os.path.exists(output_path):
        QMessageBox.critical(main, _tr("StarNet Error"), _tr("Starless image was not created."))
        _safe_rm(input_path)
        _safe_rmdir(_tmp_dir)
        dialog.close()
        return
    dialog.append_text(f"Starless image found at {output_path}. Loading image...\n")
    starless_rgb, _, _, _ = load_image(output_path)
    _safe_rm(input_path); _safe_rm(output_path)
    _safe_rmdir(_tmp_dir)
    if starless_rgb is None:
        QMessageBox.critical(main, _tr("StarNet Error"), _tr("Failed to load starless image."))
        dialog.close()
        return

    # ensure 3ch float32 in [0..1]
    if starless_rgb.ndim == 2:
        starless_rgb = np.stack([starless_rgb] * 3, axis=-1)
    elif starless_rgb.ndim == 3 and starless_rgb.shape[2] == 1:
        starless_rgb = np.repeat(starless_rgb, 3, axis=2)
    starless_rgb = np.clip(starless_rgb.astype(np.float32, copy=False), 0.0, 1.0)

    # original image (from the doc) as 3ch float32, track if it was mono
    orig = np.asarray(doc.image)
    if orig.ndim == 2:
        original_rgb = np.stack([orig] * 3, axis=-1)
        orig_was_mono = True
    elif orig.ndim == 3 and orig.shape[2] == 1:
        original_rgb = np.repeat(orig, 3, axis=2)
        orig_was_mono = True
    else:
        original_rgb = orig
        orig_was_mono = False
    original_rgb = original_rgb.astype(np.float32, copy=False)


    # ---- Inversion back to the document’s domain ----
    if did_stretch:
        # Prefer the new MTF meta if present
        meta = getattr(main, "_starnet_stat_meta", None)
        mtf_params_legacy = getattr(main, "_starnet_last_mtf_params", None)

        if isinstance(meta, dict) and meta.get("scheme") == "stretch_mtf":
            dialog.append_text("Unstretching (stretch-style MTF pseudoinverse)...\n")
            try:
                s_vec = np.asarray(meta.get("s"), dtype=np.float32)
                m_vec = np.asarray(meta.get("m"), dtype=np.float32)
                h_vec = np.asarray(meta.get("h"), dtype=np.float32)
                scale_factor = float(meta.get("scale", 1.0))

                p = {"s": s_vec, "m": m_vec, "h": h_vec}
                inv = _invert_mtf_unlinked_rgb(starless_rgb, p)

                if scale_factor > 1.0:
                    inv = inv * scale_factor

                starless_rgb = np.clip(inv, 0.0, 1.0)
            except Exception as e:
                dialog.append_text(f"⚠️ stretch-style MTF inverse failed: {e}\n")

        elif isinstance(meta, dict) and meta.get("scheme") == "statstretch":
            # Back-compat: statistical round-trip with bp/m0
            dialog.append_text("Unstretching (statistical inverse w/ original BP/M0)...\n")

            bp_vec = np.asarray(meta.get("bp"), dtype=np.float32)
            m0_vec = np.asarray(meta.get("m0"), dtype=np.float32)
            scale_factor = float(meta.get("scale", 1.0))

            inv = np.empty_like(starless_rgb, dtype=np.float32)
            for c in range(3):
                inv[..., c] = stretch_mono_image(
                    starless_rgb[..., c],
                    target_median=float(m0_vec[c]),
                    normalize=False, apply_curves=False, curves_boost=0.0
                )

            inv += bp_vec.reshape((1, 1, 3))
            inv = np.clip(inv, 0.0, 1.0)
            if scale_factor > 1.0:
                inv *= scale_factor
            starless_rgb = np.clip(inv, 0.0, 1.0)

        elif mtf_params_legacy:
            # Very old MTF path (linked, single triple) – keep for safety
            dialog.append_text("Unstretching (legacy MTF inverse)...\n")
            try:
                starless_rgb = _invert_mtf_linked_rgb(starless_rgb, mtf_params_legacy)
                sc = float(mtf_params_legacy.get("scale", 1.0))
                if sc > 1.0:
                    starless_rgb = starless_rgb * sc
            except Exception as e:
                dialog.append_text(f"⚠️ Legacy MTF inverse failed: {e}\n")
            starless_rgb = np.clip(starless_rgb, 0.0, 1.0)

        # Clean up stashed meta so it can't leak to future ops
        try:
            if hasattr(main, "_starnet_stat_meta"):
                delattr(main, "_starnet_stat_meta")
        except Exception:
            pass



    # ---- Stars-Only = original − starless (linear-domain diff) ----
    dialog.append_text("Generating stars-only image...\n")
    stars_only = np.clip(original_rgb - starless_rgb, 0.0, 1.0)

    # apply active mask (doc-based)
    m3 = _active_mask3_from_doc(doc, stars_only.shape[1], stars_only.shape[0])
    if m3 is not None:
        stars_only *= m3
        dialog.append_text("✅ Applied active mask to the stars-only image.\n")
    else:
        dialog.append_text("ℹ️ No active mask for stars-only; skipping.\n")

    # If the original doc was mono, return a mono stars-only image
    if orig_was_mono:
        stars_to_push = stars_only.mean(axis=2).astype(np.float32, copy=False)
    else:
        stars_to_push = stars_only

    # mask-blend starless with original using active mask, then overwrite current view
    dialog.append_text("Preparing to update current view with starless (mask-blend)...\n")
    final_starless = _mask_blend_with_doc_mask(doc, starless_rgb, original_rgb)

    # If the original doc was mono, collapse back to single-channel
    if orig_was_mono:
        final_to_apply = final_starless.mean(axis=2).astype(np.float32, copy=False)
    else:
        final_to_apply = final_starless.astype(np.float32, copy=False)

    try:
        meta = {
            "step_name": "Stars Removed (StarNet)",
            "bit_depth": "32-bit floating point",
            "is_mono": bool(orig_was_mono),
        }

        # 🔹 Attach replay-last metadata
        rp = getattr(main, "_last_remove_stars_params", None)
        if isinstance(rp, dict):
            replay_params = dict(rp)  # shallow copy so we don't mutate the stored one
        else:
            replay_params = {
                "engine": "StarNet",
                "is_linear": bool(did_stretch),
                "did_stretch": bool(did_stretch),
                "label": "Remove Stars (StarNet)",
            }

        replay_params.setdefault("engine", "StarNet")
        replay_params.setdefault("label", "Remove Stars (StarNet)")

        meta["replay_last"] = {
            "op": "remove_stars",
            "params": replay_params,
        }

        # Clean up the stash so it can't leak to the next unrelated op
        try:
            if hasattr(main, "_last_remove_stars_params"):
                delattr(main, "_last_remove_stars_params")
        except Exception:
            pass

        _last = getattr(main, "_last_headless_command", None)
        if isinstance(_last, dict) and _last.get("command_id") == "remove_stars" \
                and isinstance(_last.get("preset"), dict):
            meta["command_id"] = "remove_stars"
            meta["preset"] = dict(_last["preset"])
        else:
            meta["command_id"] = "remove_stars"
            meta["preset"] = {"tool": "starnet", "linear": bool(did_stretch)}

        doc.apply_edit(
            final_to_apply,
            metadata=meta,
            step_name="Stars Removed (StarNet)"
        )
        if hasattr(main, "_log"):
            main._log("Stars Removed (StarNet)")
    except Exception as e:
        QMessageBox.critical(main, _tr("StarNet Error"), _tr("Failed to apply starless result:\n{0}").format(e))

    # Push Stars-Only after the apply so the new doc's copied history
    # includes this removal step.
    _push_as_new_doc(main, doc, stars_to_push, title_suffix="_stars", source="Stars-Only (StarNet)")
    dialog.append_text("Stars-only image pushed.\n")

    dialog.append_text("Temporary files cleaned up.\n")
    dialog.close()



# ------------------------------------------------------------
# CosmicClarityDarkStar
# ------------------------------------------------------------
def _darkstar_ai5_installed() -> bool:
    """A saved Cosmic Clarity 5 licence with its models on this computer: Dark Star's window
    can open without the AI4 Dark Star model (an AI4 run still asks for it, on OK)."""
    try:
        from setiastro.saspro import ai5_license
        st = ai5_license.status()
        return bool(st.get("licensed") and st.get("models_ready"))
    except Exception:
        return False


def _open_darkstar_config(main, doc, icon_path=None, preset=None):
    from PyQt6.QtWidgets import QMessageBox
    if not _darkstar_ai5_installed() and not _ensure_darkstar_model_available(main):
        return None
    cfg = DarkStarConfigDialog(main)
    try:
        cfg.setWindowIcon(QIcon(starnet_path))
    except Exception:
        pass
    cfg.setModal(False)
    if preset:
        try:
            cfg.seed_from_preset(preset)
        except Exception:
            pass
    try:
        main._darkstar_cfg_dialog = cfg   # retain against GC (non-modal .show())
    except Exception:
        pass
    # Non-blocking .show(): nobody reads .result(), so fire the run on `accepted`.
    cfg.accepted.connect(lambda: _darkstar_run_from_dialog(main, doc, cfg))
    cfg.show(); cfg.raise_(); cfg.activateWindow()
    _start_darkstar_warmup(cfg, doc)
    return cfg


def _start_darkstar_warmup(cfg, doc):
    """
    Warm Dark Star while its options are chosen (cosmicclarity_engines.warmup),
    and again when a choice changes the models or tile shapes it will use.
    Reads the widgets directly: get_values() also saves them, and that must
    wait for OK. Mirrors _darkstar_run_from_dialog's input: the image plus
    its reflect edge padding.
    """
    from PyQt6.QtCore import QTimer

    def _warm():
        try:
            img = getattr(doc, "image", None)
            if img is None or not cfg.isVisible():
                return
            if cfg.ai_picker.is_ai5():
                return                  # Cosmic Clarity 5 loads its own models when it runs
            shape = list(np.shape(img))
            pad = int(cfg.cmb_padding.currentData() or 0)
            if pad > 0:
                shape[0] += 2 * pad
                shape[1] += 2 * pad
            params = DarkStarParams(
                use_gpu=not cfg.chk_disable_gpu.isChecked(),
                chunk_size=int(cfg.cmb_chunk_size.currentData()),
                overlap_frac=float(cfg.cmb_overlap.currentData()),
                processing_path=str(cfg.cmb_processing.currentData()),
                compatibility_mode=bool(cfg.chk_compatibility.isChecked()),
            )
            from setiastro.saspro.cosmicclarity_engines.warmup import warm_darkstar
            warm_darkstar(params, tuple(shape))
        except Exception as e:
            print(f"[CC warm-up] not started ({type(e).__name__}: {e})")

    timer = QTimer(cfg)
    timer.setSingleShot(True)
    timer.setInterval(400)
    timer.timeout.connect(_warm)
    for sig in (cfg.cmb_processing.currentIndexChanged, cfg.cmb_chunk_size.currentIndexChanged,
                cfg.cmb_overlap.currentIndexChanged, cfg.cmb_padding.currentIndexChanged,
                cfg.chk_compatibility.toggled, cfg.chk_disable_gpu.toggled):
        sig.connect(lambda *_: timer.start())
    cfg.ai_picker.changed.connect(lambda *_: timer.start())     # back to AI4: warm it
    timer.start()


def _run_darkstar(main, doc, icon_path=None):
    _open_darkstar_config(main, doc, icon_path=icon_path, preset=None)


def open_darkstar_with_preset(main, doc, preset=None):
    return _open_darkstar_config(main, doc, icon_path=None, preset=preset)


def _darkstar_run_from_dialog(main, doc, cfg):
    try:
        main._darkstar_cfg_dialog = None
    except Exception:
        pass
    v = cfg.get_values()
    # (The window may have opened on Cosmic Clarity 5's models alone.)
    if not v.get("ai5") and not _ensure_darkstar_model_available(main):
        return
    _darkstar_run_with_values(main, doc, v)


def _darkstar_run_with_values(main, doc, v: dict):
    """Run Dark Star on doc with DarkStarConfigDialog.get_values()'s keys.
    Remove Stars' Dark Star window and Cosmic Clarity's Dark Star mode both
    run through here, so both record the same history step, stars-only image,
    mask blend and Replay Last Action.

    v["ai5"] True runs Cosmic Clarity 5's Dark Star models (ai5_engine): the same input,
    result handling and history step, but the engine tiles, pads and crops by itself, so
    chunk size, overlap, edge padding and compatibility mode are not used, and Cancel works.
    Without the licence or the models the licence window is offered and nothing runs."""
    import numpy as np
    from PyQt6.QtWidgets import QMessageBox

    disable_gpu = bool(v["disable_gpu"])
    use_gpu = not disable_gpu
    compatibility_mode = bool(v.get("compatibility_mode", False))
    mode = str(v["mode"])                         # "unscreen" | "additive"
    processing_path = str(v["processing_path"])   # "mono_per_channel" | "hybrid_luma_color" | "color_only"
    show_extracted_stars = bool(v["show_extracted_stars"])

    chunk_size = int(v.get("chunk_size", v.get("stride", 512)))
    overlap_frac = float(v.get("overlap_frac", 0.125))
    edge_padding = int(v.get("edge_padding", 64))
    output_stars_only = bool(show_extracted_stars)
    protect_galaxies = bool(v.get("protect_galaxies", True))

    ai5 = bool(v.get("ai5", False))
    if ai5:
        # Before anything is recorded for Replay: no licence or models = no run.
        from setiastro.saspro.ai5_license_dialog import ensure_ai5_ready
        from setiastro.saspro.cosmicclarity_engines import ai5_engine
        if not ensure_ai5_ready(main, ai5_engine.needs("darkstar")):
            return

    # 🔹 Stash parameters for replay-last (same structure as you had)
    try:
        ds_preset = {
            "tool": "darkstar",
            "disable_gpu": bool(disable_gpu),
            "compatibility_mode": bool(compatibility_mode),
            "mode": str(mode),
            "processing_path": str(processing_path),
            "show_extracted_stars": bool(show_extracted_stars),
            "chunk_size": int(chunk_size),
            "stride": int(chunk_size),  # legacy compatibility
            "edge_padding": int(edge_padding),
            "overlap_frac": float(overlap_frac),
            "protect_galaxies": bool(protect_galaxies),
        }
        if ai5:
            ds_preset["ai5"] = True
        remember = getattr(main, "_remember_last_headless_command", None)
        if callable(remember):
            # Also lists the run in Replay's history, as Cosmic Clarity's runs are.
            remember("remove_stars", ds_preset, description="Remove Stars (Dark Star)")
        else:
            main._last_headless_command = {"command_id": "remove_stars", "preset": ds_preset}
        if hasattr(main, "_log"):
            main._log(
                "[Replay] Recorded remove_stars (DarkStar, "
                f"mode={mode}, path={processing_path}, chunk_size={int(chunk_size)}, "
                f"gpu={'off' if disable_gpu else 'on'}, "
                f"compat={'on' if compatibility_mode else 'off'}, "
                f"stars={'on' if show_extracted_stars else 'off'}, "
                f"protect_galaxies={'on' if protect_galaxies else 'off'}"
                f"{', models=AI5' if ai5 else ''})"
            )
    except Exception:
        pass


    # --- Build input image for engine: float32 [0..1], HxWx3/1/mono ok ---
    src = np.asarray(doc.image)
    orig_was_mono = (src.ndim == 2) or (src.ndim == 3 and src.shape[2] == 1)

    x = np.nan_to_num(src.astype(np.float32, copy=False), nan=0.0, posinf=0.0, neginf=0.0)

    orig_h, orig_w = x.shape[:2]

    scale_factor = float(np.max(x)) if x.size else 1.0
    if scale_factor > 1.0:
        x = x / scale_factor
    x = np.clip(x, 0.0, 1.0).astype(np.float32, copy=False)

    # Reflect-pad whole image before sending to Dark Star to reduce edge artifacts
    # (Cosmic Clarity 5 pads and crops inside its own run.)
    pad_px = 0 if ai5 else int(edge_padding)
    if pad_px > 0:
        x = _pad_reflect(x, pad_px)

    params = DarkStarParams(
        use_gpu=bool(use_gpu),
        chunk_size=int(chunk_size),
        overlap_frac=float(overlap_frac),
        mode=str(mode),
        output_stars_only=bool(output_stars_only),
        processing_path=str(processing_path),
        edge_padding=int(edge_padding),
        compatibility_mode=bool(compatibility_mode),
    )
    
    dlg = _ProcDialog(main, title=_tr("Dark Star Progress"))
    dlg.append_text("Starting Dark Star (Cosmic Clarity 5 models)…\n" if ai5
                    else "Starting Dark Star (engine)…\n")

    shield = None
    if protect_galaxies:
        from setiastro.saspro.galaxy_protect import Shield
        shield = Shield(doc, pad=pad_px)

    # No Qt parent (CLAUDE.md): thread_keeper holds it until it finishes, so
    # closing the progress window mid-run can't destroy a running QThread.
    if ai5:
        thr = _DarkStarAI5Thread(x, processing_path, mode, use_gpu, output_stars_only, shield=shield, parent=None)
    else:
        thr = _DarkStarThread(x, params, shield=shield, parent=None)

    def _on_note(text):
        dlg.append_text(str(text) + "\n")
        if hasattr(main, "_log"):
            main._log(("Dark Star (Cosmic Clarity 5): " if ai5 else "Dark Star: ") + str(text).split(" | ")[0])

    def _on_stage(text):                        # the step the run is on; the bar keeps its place
        try:
            dlg.lbl_stage.setText(str(text))
        except Exception:
            pass

    thr.note_signal.connect(_on_note)
    thr.stage_signal.connect(_on_stage)

    def _on_prog(done, total, stage):
        dlg.set_progress(done, total, stage)

    def _on_done(starless, stars_only, was_mono, err):
        if err:
            if getattr(thr, "was_cancelled", False):
                dlg.append_text("Cancelled.\n")
                dlg.close()
                return
            QMessageBox.critical(main, _tr("Dark Star Error"), _tr("Dark Star failed:\n{0}").format(err))
            dlg.close()
            return
        # Remove UI-level reflect padding
        if pad_px > 0:
            try:
                starless = _crop_unpad(starless, pad_px, orig_h, orig_w)
                if stars_only is not None:
                    stars_only = _crop_unpad(stars_only, pad_px, orig_h, orig_w)
            except Exception as e:
                QMessageBox.critical(main, _tr("Dark Star Error"), _tr("Failed to crop padded result:\n{0}").format(e))
                dlg.close()
                return
        # Engine returns float32 [0..1]; if we normalized >1, restore scale if you want.
        # BUT you later clip to [0..1] for doc anyway, so this is mostly for consistency.
        if scale_factor > 1.0:
            try:
                starless = starless * scale_factor
                if stars_only is not None:
                    stars_only = stars_only * scale_factor
            except Exception:
                pass

        # Original as RGB for blending math
        orig = np.asarray(doc.image).astype(np.float32, copy=False)
        if orig.ndim == 2:
            original_rgb = np.stack([orig]*3, axis=-1)
        elif orig.ndim == 3 and orig.shape[2] == 1:
            original_rgb = np.repeat(orig, 3, axis=2)
        else:
            original_rgb = orig

        # Starless as RGB for blending math
        if starless.ndim == 2:
            starless_rgb = np.stack([starless]*3, axis=-1)
        elif starless.ndim == 3 and starless.shape[2] == 1:
            starless_rgb = np.repeat(starless, 3, axis=2)
        else:
            starless_rgb = starless

        starless_rgb = starless_rgb.astype(np.float32, copy=False)

        # ---- Mask-blend starless into current doc ----
        final_starless = _mask_blend_with_doc_mask(doc, starless_rgb, original_rgb)

        if orig_was_mono:
            final_to_apply = final_starless.mean(axis=2).astype(np.float32, copy=False)
        else:
            final_to_apply = final_starless.astype(np.float32, copy=False)

        # Clip to [0..1] because that’s what your pipeline expects almost everywhere
        final_to_apply = np.clip(final_to_apply, 0.0, 1.0).astype(np.float32, copy=False)

        try:
            meta = {
                "step_name": "Stars Removed (Dark Star)",
                "bit_depth": "32-bit floating point",
                "is_mono": bool(orig_was_mono),
            }

            rp = getattr(main, "_last_remove_stars_params", None)
            replay_params = dict(rp) if isinstance(rp, dict) else {"engine": "DarkStar", "label": "Remove Stars (DarkStar)"}
            replay_params.setdefault("engine", "DarkStar")
            replay_params.setdefault("label", "Remove Stars (DarkStar)")

            meta["replay_last"] = {"op": "remove_stars", "params": replay_params}

            try:
                if hasattr(main, "_last_remove_stars_params"):
                    delattr(main, "_last_remove_stars_params")
            except Exception:
                pass

            _last = getattr(main, "_last_headless_command", None)
            if isinstance(_last, dict) and _last.get("command_id") == "remove_stars" \
                    and isinstance(_last.get("preset"), dict):
                meta["command_id"] = "remove_stars"
                meta["preset"] = dict(_last["preset"])
            else:
                meta["command_id"] = "remove_stars"
                meta["preset"] = {"tool": "darkstar"}

            doc.apply_edit(final_to_apply, metadata=meta, step_name="Stars Removed (Dark Star)")
            if hasattr(main, "_log"):
                main._log("Stars Removed (DarkStar, Cosmic Clarity 5)" if ai5 else "Stars Removed (DarkStar)")
        except Exception as e:
            QMessageBox.critical(main, _tr("Dark Star Error"), _tr("Failed to apply result:\n{0}").format(e))

        # ---- Optional stars-only push (after the apply, so the new doc's
        # copied history includes this removal step) ----
        if show_extracted_stars:
            if stars_only is None:
                # Safety fallback if someone changes engine params later
                stars_only_rgb = np.clip(original_rgb - starless_rgb, 0.0, 1.0).astype(np.float32, copy=False)
            else:
                if stars_only.ndim == 2:
                    stars_only_rgb = np.stack([stars_only]*3, axis=-1)
                elif stars_only.ndim == 3 and stars_only.shape[2] == 1:
                    stars_only_rgb = np.repeat(stars_only, 3, axis=2)
                else:
                    stars_only_rgb = stars_only.astype(np.float32, copy=False)

            m3 = _active_mask3_from_doc(doc, stars_only_rgb.shape[1], stars_only_rgb.shape[0])
            if m3 is not None:
                stars_only_rgb *= m3
                dlg.append_text("✅ Applied active mask to stars-only image.\n")

            if orig_was_mono:
                stars_to_push = stars_only_rgb.mean(axis=2).astype(np.float32, copy=False)
            else:
                stars_to_push = stars_only_rgb

            _push_as_new_doc(main, doc, stars_to_push, title_suffix="_stars", source="Stars-Only (DarkStar)")
            dlg.append_text("Stars-only image pushed.\n")

        dlg.append_text("Done.\n")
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
    dlg.show()
    from setiastro.saspro.thread_keeper import start_owned_thread
    start_owned_thread(thr)
    dlg.exec()

# ------------------------------------------------------------
# Mask helpers (doc-centric)
# ------------------------------------------------------------
# _active_mask_array_from_doc is now imported from setiastro.saspro.widgets.image_utils


def _active_mask3_from_doc(doc, w, h) -> np.ndarray | None:
    """Return 3-channel mask resized to (h,w) if a doc-level mask exists; else None."""
    m = _active_mask_array_from_doc(doc)
    if m is None:
        return None
    if m.shape != (h, w):
        if cv2 is not None:
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
        else:
            yi = (np.linspace(0, m.shape[0] - 1, h)).astype(np.int32)
            xi = (np.linspace(0, m.shape[1] - 1, w)).astype(np.int32)
            m = m[yi][:, xi]
    return np.repeat(m[:, :, None], 3, axis=2).astype(np.float32, copy=False)


def _mask_blend_with_doc_mask(doc, starless_rgb: np.ndarray, original_rgb: np.ndarray) -> np.ndarray:
    """Blend using mask from doc if present: result = starless*m + original*(1-m)."""
    m = _active_mask_array_from_doc(doc)
    if m is None:
        return starless_rgb
    h, w = starless_rgb.shape[:2]
    if m.shape != (h, w):
        if cv2 is not None:
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
        else:
            yi = (np.linspace(0, m.shape[0] - 1, h)).astype(np.int32)
            xi = (np.linspace(0, m.shape[1] - 1, w)).astype(np.int32)
            m = m[yi][:, xi]
    m3 = np.repeat(m[:, :, None], 3, axis=2)
    return np.clip(starless_rgb * m3 + original_rgb * (1.0 - m3), 0.0, 1.0).astype(np.float32, copy=False)


def _derive_view_base_title(main, doc) -> str:
    """
    Prefer the active view's title (respecting per-view rename/override),
    fallback to the document display name, then to doc.name, and finally 'Image'.
    Also strips any decorations (mask glyph, 'Active View:' prefix) if available.
    """
    # 1) Ask main for a subwindow for this document, if it exposes a helper
    try:
        if hasattr(main, "_subwindow_for_document"):
            sw = main._subwindow_for_document(doc)
            if sw:
                w = sw.widget() if hasattr(sw, "widget") else sw
                # Preferred: view's effective title (includes per-view override)
                if hasattr(w, "_effective_title"):
                    t = w._effective_title() or ""
                else:
                    t = sw.windowTitle() if hasattr(sw, "windowTitle") else ""
                if hasattr(w, "_strip_decorations"):
                    t, _ = w._strip_decorations(t)
                if t.strip():
                    return t.strip()
    except Exception:
        pass

    # 2) Try scanning MDI for a subwindow whose widget holds this document
    try:
        mdi = (getattr(main, "mdi_area", None)
               or getattr(main, "mdiArea", None)
               or getattr(main, "mdi", None))
        if mdi and hasattr(mdi, "subWindowList"):
            for sw in mdi.subWindowList():
                w = sw.widget()
                if getattr(w, "document", None) is doc:
                    t = sw.windowTitle() if hasattr(sw, "windowTitle") else ""
                    if hasattr(w, "_strip_decorations"):
                        t, _ = w._strip_decorations(t)
                    if t.strip():
                        return t.strip()
    except Exception:
        pass

    # 3) Fallback to document's display name (then name, then generic)
    try:
        if hasattr(doc, "display_name"):
            t = doc.display_name()
            if t and t.strip():
                return t.strip()
    except Exception:
        pass
    return (getattr(doc, "name", "") or "Image").strip()


# ------------------------------------------------------------
# New document helper
# ------------------------------------------------------------
def _share_display_stretch(main, parent_doc, new_doc):
    """A star-removal by-product (the stars-only image, or the other half of a
    split) shows through the parent view's Display-Stretch: the parent's own
    stretch if it had one on, none if not. Never one measured from its own
    mostly-black pixels. Used by StarNet, DarkStar, SyQon and RC Astro."""
    try:
        find = getattr(main, "_find_subwindow_for_doc", None)
        if find is None or parent_doc is None or new_doc is None:
            return
        src_sw = find(parent_doc)
        if src_sw is None:                      # a view proxy: look up what it points at
            tgt = getattr(parent_doc, "_target", None)
            if callable(tgt):
                src_sw = find(tgt())
        dst_sw = find(new_doc)
        src = src_sw.widget() if src_sw is not None else None
        dst = dst_sw.widget() if dst_sw is not None else None
        if src is None or dst is None or src is dst:
            return
        if hasattr(dst, "borrow_display_stretch"):
            dst.borrow_display_stretch(src)
    except Exception:
        pass


def _push_as_new_doc(main, doc, arr: np.ndarray, title_suffix="_stars", source="Stars-Only"):
    dm = getattr(main, "docman", None)
    if not dm or not hasattr(dm, "open_array"):
        return
    try:
        # Use the current view's title if available (respects per-view rename)
        base = _derive_view_base_title(main, doc)

        # avoid double-suffix if user already named it with the suffix
        if title_suffix and base.endswith(title_suffix):
            title = base
        else:
            title = f"{base}{title_suffix}"

        meta = {
            "bit_depth": "32-bit floating point",
            "is_mono": (arr.ndim == 2),
            "source": source,
        }
        newdoc = dm.open_array(arr.astype(np.float32, copy=False), metadata=meta, title=title)
        # The by-product carries the source's history; callers push it after
        # the starless apply_edit so the removal step is in it too.
        from setiastro.saspro.doc_manager import inherit_history
        inherit_history(newdoc, doc)
        if hasattr(main, "_spawn_subwindow_for"):
            main._spawn_subwindow_for(newdoc)
        _share_display_stretch(main, doc, newdoc)
    except Exception:
        pass



# ------------------------------------------------------------
# Utilities
# ------------------------------------------------------------
def _ensure_exec_bit(path: str):
    if platform.system() == "Windows":
        return
    try:
        st = os.stat(path)
        os.chmod(path, st.st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    except Exception:
        pass


def _safe_rm(p):
    try:
        if p and os.path.exists(p):
            os.remove(p)
    except Exception:
        pass

def _safe_rmdir(p):
    try:
        if p and os.path.isdir(p):
            shutil.rmtree(p, ignore_errors=True)
    except Exception:
        pass

def _pad_reflect(img: np.ndarray, pad: int) -> np.ndarray:
    """
    Reflect-pad HxW or HxWxC image by `pad` pixels on all sides.
    """
    pad = int(max(0, pad))
    if pad <= 0:
        return img
    if img.ndim == 2:
        return np.pad(img, ((pad, pad), (pad, pad)), mode="reflect")
    if img.ndim == 3:
        return np.pad(img, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
    return img


def _crop_unpad(img: np.ndarray, pad: int, h: int, w: int) -> np.ndarray:
    """
    Crop back to original (h,w) after padding by `pad`.
    """
    pad = int(max(0, pad))
    if pad <= 0:
        return img
    if img.ndim == 2:
        return img[pad:pad + h, pad:pad + w]
    if img.ndim == 3:
        return img[pad:pad + h, pad:pad + w, :]
    return img


def _extract_stars_only(original_rgb: np.ndarray,
                        starless_rgb: np.ndarray,
                        mode: str = "subtract",
                        eps: float = 1e-6) -> np.ndarray:
    """
    Compute stars-only from (original, starless).

    mode="subtract":
        stars = clip(original - starless)

    mode="unscreen":
        assumes: original = screen(starless, stars)
        screen(A,B) = 1 - (1-A)*(1-B)
        => stars = 1 - (1-original)/(1-starless)

    Both inputs are expected float32 in [0..1] (RGB).
    """
    o = np.asarray(original_rgb, dtype=np.float32)
    s = np.asarray(starless_rgb, dtype=np.float32)

    if mode.lower() != "unscreen":
        return np.clip(o - s, 0.0, 1.0).astype(np.float32, copy=False)

    denom = np.clip(1.0 - s, eps, 1.0)               # avoid divide by 0 near white cores
    stars = 1.0 - (1.0 - o) / denom
    return np.clip(stars, 0.0, 1.0).astype(np.float32, copy=False)


# ------------------------------------------------------------
#sasproc runner & dialog (merged stdout/stderr)
# ------------------------------------------------------------
class _ProcThread(QThread):
    output_signal = pyqtSignal(str)
    finished_signal = pyqtSignal(int)

    def __init__(self, command: list[str], cwd: str | None = None, parent=None):
        super().__init__(parent)
        self.command = command
        self.cwd = cwd
        self.process = None

    def cancel(self):
        """Request the subprocess to stop."""
        if self.process:
            try:
                self.process.kill()
            except Exception:
                pass


    def run(self):
        import subprocess
        import os
        env = os.environ.copy()
        for k in ("PYTHONHOME","PYTHONPATH","DYLD_LIBRARY_PATH","DYLD_FALLBACK_LIBRARY_PATH","PYTHONEXECUTABLE"):
            env.pop(k, None)
        rc = -1
        try:
            self.process = subprocess.Popen(
                self.command, cwd=self.cwd,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                universal_newlines=True, text=True, start_new_session=True, env=env
            )
            for line in iter(self.process.stdout.readline, ""):
                if not line: break
                self.output_signal.emit(line.rstrip())
            try:
                self.process.stdout.close()
            except Exception:
                pass
            rc = self.process.wait()
        except Exception as e:
            self.output_signal.emit(str(e))
            rc = -1
        finally:
            self.process = None
        self.finished_signal.emit(rc)

class _ProcDialog(QDialog):
    def __init__(self, parent, title=None):
        super().__init__(parent)
        self.setWindowTitle(title if title is not None else self.tr("Process"))
        self.setMinimumSize(600, 460)

        self._last_pct = -1  # for throttling UI updates

        lay = QVBoxLayout(self)

        # --- status line + progress bar ---
        self.lbl_stage = QLabel("", self)
        self.lbl_stage.setWordWrap(True)
        self.lbl_stage.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        lay.addWidget(self.lbl_stage)

        self.pbar = QProgressBar(self)
        self.pbar.setRange(0, 100)
        self.pbar.setValue(0)
        self.pbar.setTextVisible(True)
        lay.addWidget(self.pbar)

        # --- log output ---
        self.text = QTextEdit(self)
        self.text.setReadOnly(True)
        lay.addWidget(self.text, 1)

        # --- cancel ---
        self.cancel_button = QPushButton(self.tr("Cancel"), self)
        lay.addWidget(self.cancel_button)

    def append_text(self, s: str):
        try:
            self.text.append(s)
        except Exception:
            pass

    def set_progress(self, done: int, total: int, stage: str = ""):
        """
        Update stage label + progress bar.
        `total<=0` puts the bar into an indeterminate-ish state (0%).
        Throttles updates when percent hasn't changed.
        """
        try:
            if stage:
                self.lbl_stage.setText(stage)

            if total and total > 0:
                pct = int(round(100.0 * float(done) / float(total)))
                pct = max(0, min(100, pct))
            else:
                pct = 0

            # throttle: only repaint if percent changed or we're at end
            if pct != self._last_pct or done == total:
                self._last_pct = pct
                self.pbar.setValue(pct)

                # keep the text helpful
                if total and total > 0:
                    self.pbar.setFormat(f"{pct}%  ({done}/{total})")
                else:
                    self.pbar.setFormat(f"{pct}%")
        except Exception:
            pass

    def reset_progress(self, stage: str = ""):
        self._last_pct = -1
        if stage:
            try:
                self.lbl_stage.setText(stage)
            except Exception:
                pass
        try:
            self.pbar.setValue(0)
            self.pbar.setFormat("0%")
        except Exception:
            pass

class _DarkStarThread(QThread):
    progress_signal = pyqtSignal(int, int, str)   # done, total, stage
    finished_signal = pyqtSignal(object, object, bool, str)  # starless, stars_only, was_mono, errstr
    note_signal = pyqtSignal(str)                 # a line for the progress window and the log
    stage_signal = pyqtSignal(str)                # the progress window's label before the tiles start

    def __init__(self, img_rgb01: np.ndarray, params: DarkStarParams, shield=None, parent=None):
        super().__init__(parent)
        self._img = img_rgb01
        self._params = params
        self._shield = shield                     # galaxy_protect.Shield, or None: galaxies are not protected

    def run(self):
        try:
            def prog(done, total, stage):
                self.progress_signal.emit(int(done), int(total), str(stage))

            x = self._img
            if self._shield is not None:
                self.stage_signal.emit(_tr("{0}: {1}…").format("Dark Star", _tr("protecting galaxies")))
                x = self._shield.take(x, self.note_signal.emit)

            # status_cb is optional; keep quiet or route to progress text if you want
            starless, stars_only, was_mono = darkstar_starremoval_rgb01(
                x,
                params=self._params,
                progress_cb=prog,
                status_cb=print,
            )
            if x is not self._img:
                starless, stars_only = _put_galaxies_back(
                    self._shield, self._img, starless, stars_only is not None, self._params.mode)
            self.finished_signal.emit(starless, stars_only, bool(was_mono), "")
        except Exception as e:
            self.finished_signal.emit(None, None, False, str(e))


def _put_galaxies_back(shield, image, starless, want_stars: bool, mode: str):
    """The end of a run that had the galaxies taken out -> (starless with them, stars-only without them or None)."""
    from setiastro.saspro.cosmicclarity_engines.darkstar_engine import _compute_stars_only
    starless = shield.put_back(starless)
    stars = None
    if want_stars:
        given = image.reshape(starless.shape) if image.size == starless.size else image.reshape(image.shape[:2] + (1,))
        stars = _compute_stars_only(given, starless, mode)
    return starless, stars


# What a Cosmic Clarity 5 Dark Star run is doing, shown after the stage's name in the progress
# window (ai5_engine's status keys). Between and after its tile passes the bar does not move.
_AI5_DS_STEP_LABELS = {
    "protect": QT_TRANSLATE_NOOP("RemoveStars", "protecting galaxies"),
    "prepare": QT_TRANSLATE_NOOP("RemoveStars", "preparing the image"),
    "load": QT_TRANSLATE_NOOP("RemoveStars", "loading the models"),
    "darkstar": QT_TRANSLATE_NOOP("RemoveStars", "removing stars"),
    "darkstar_luma": QT_TRANSLATE_NOOP("RemoveStars", "removing stars, luminance pass"),
    "darkstar_color": QT_TRANSLATE_NOOP("RemoveStars", "removing stars, color pass"),
    "stitch": QT_TRANSLATE_NOOP("RemoveStars", "joining the tiles"),
    "spike_clean": QT_TRANSLATE_NOOP("RemoveStars", "cleaning up spike leftovers"),
    "grain": QT_TRANSLATE_NOOP("RemoveStars", "matching the sky's grain"),
    "finish": QT_TRANSLATE_NOOP("RemoveStars", "finishing"),
}


class _DarkStarAI5Thread(QThread):
    """Dark Star with the Cosmic Clarity 5 models (ai5_engine.run_stage, the one AI5 run
    path), with _DarkStarThread's signals so one result handler serves both. The engine
    prepares, pads and crops the image itself. The stars-only image is Dark Star's own
    math for the chosen mode (darkstar_engine._compute_stars_only), on the 0-1 image this
    thread was given. Cancel: requestInterruption(); was_cancelled then says so."""
    progress_signal = pyqtSignal(int, int, str)   # done, total, stage
    finished_signal = pyqtSignal(object, object, bool, str)  # starless, stars_only, was_mono, errstr
    note_signal = pyqtSignal(str)                 # the engine's summary: 'short | details'
    stage_signal = pyqtSignal(str)                # the progress window's label: the step the run is on

    def __init__(self, img01: np.ndarray, processing_path: str, mode: str, use_gpu: bool,
                 want_stars: bool, shield=None, parent=None):
        super().__init__(parent)
        self._img = img01
        self._shield = shield                     # galaxy_protect.Shield, or None: galaxies are not protected
        self._path = str(processing_path)
        self._mode = str(mode)
        self._use_gpu = bool(use_gpu)
        self._want_stars = bool(want_stars)
        self.was_cancelled = False

    def run(self):
        try:
            from setiastro.saspro.cosmicclarity_engines import ai5_engine
            from setiastro.saspro.cosmicclarity_engines.darkstar_engine import _compute_stars_only
            x = np.asarray(self._img, dtype=np.float32)
            was_mono = (x.ndim == 2) or (x.ndim == 3 and x.shape[2] == 1)
            base = "Dark Star (Cosmic Clarity 5)"
            label = [base]                        # the progress calls repeat the step's label

            def _status(key, done=None, total=None):
                text = _AI5_DS_STEP_LABELS.get(str(key))
                if not text or self.isInterruptionRequested():
                    return
                text = _tr(text)
                if key == "darkstar" and done and total and int(total) > 1:   # Mono per channel
                    text = _tr("{0}, channel {1} of {2}").format(text, int(done), int(total))
                label[0] = _tr("{0}: {1}…").format(base, text)
                self.stage_signal.emit(label[0])

            given = x
            if self._shield is not None:
                _status("protect")
                x = self._shield.take(x, self.note_signal.emit, self.isInterruptionRequested)

            starless, _layer, info = ai5_engine.run_stage(
                "darkstar", x, {"processing_path": self._path}, use_gpu=self._use_gpu,
                progress=lambda d, t: self.progress_signal.emit(int(d), int(t), label[0]),
                cancelled=self.isInterruptionRequested, status=_status)
            starless = np.asarray(starless, dtype=np.float32)
            stars = None
            if x is not given:
                starless, stars = _put_galaxies_back(self._shield, given, starless, self._want_stars, self._mode)
            elif self._want_stars:
                stars = _compute_stars_only(x.reshape(starless.shape), starless, self._mode)
            self.note_signal.emit(str(info))
            self.finished_signal.emit(starless, stars, bool(was_mono), "")
        except Exception as e:
            self.was_cancelled = bool(self.isInterruptionRequested())
            self.finished_signal.emit(None, None, False, str(e) or type(e).__name__)


def protect_galaxies_tip() -> str:
    """The tooltip of "Protect catalogued galaxies", the same in every window that has the box."""
    return _tr("Keeps small galaxies from being removed as stars. HyperLEDA, a galaxy catalogue, says "
               "which ones are galaxies, so the image must be plate-solved. The list comes with the AI "
               "models. Without a plate solution, Dark Star runs without this and says so in the log.")


class DarkStarConfigDialog(QDialog):
    """
    SASv2-style config UI:
      - Disable GPU: Yes/No (default No)
      - Star Removal Mode: unscreen | additive (default unscreen)
      - Processing Path:
            mono_per_channel
            hybrid_luma_color
            color_only
      - Show Extracted Stars: Yes/No (default Yes)
      - Stride (powers of 2): 64,128,256,512,1024 (default 512)
      - Overlap (%): overlap between chunks
      - Edge Padding: reflected full-image border to reduce edge artifacts
    """
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("CosmicClarity Dark Star Settings"))

        settings = QSettings()
        self.icons = get_icons()

        self.chk_disable_gpu = QCheckBox(self.tr("Disable GPU"))
        self.chk_disable_gpu.setChecked(False)

        self.cmb_mode = QComboBox()
        self.cmb_mode.addItems(["unscreen", "additive"])
        self.cmb_mode.setCurrentText(str(settings.value("darkstar/mode", "unscreen")))

        self.cmb_processing = QComboBox()
        self.cmb_processing.addItem(self.tr("Mono AI per channel"), "mono_per_channel")
        self.cmb_processing.addItem(self.tr("Hybrid Luma + Color (best balance)"), "hybrid_luma_color")
        self.cmb_processing.addItem(self.tr("Color AI only"), "color_only")
        saved_processing = str(settings.value("darkstar/processing_path", "hybrid_luma_color"))
        idx = max(0, self.cmb_processing.findData(saved_processing))
        self.cmb_processing.setCurrentIndex(idx)

        self.chk_show_stars = QCheckBox(self.tr("Show Extracted Stars"))
        self.chk_show_stars.setChecked(bool(settings.value("darkstar/show_extracted_stars", True, type=bool)))

        self.cmb_chunk_size = QComboBox()
        for v in (64, 128, 256, 512, 1024):
            self.cmb_chunk_size.addItem(str(v), v)

        # Backward-compatible read: prefer chunk_size, fall back to old stride
        saved_chunk_size = int(settings.value(
            "darkstar/chunk_size",
            settings.value("darkstar/stride", _darkstar_default_chunk(), type=int),
            type=int
        ))
        idx = max(0, self.cmb_chunk_size.findData(saved_chunk_size))
        self.cmb_chunk_size.setCurrentIndex(idx)

        self.cmb_overlap = QComboBox()
        for pct in (0.05, 0.075, 0.10, 0.125, 0.15, 0.20, 0.25, 0.35, 0.50):
            label = f"{pct * 100:.1f}%"
            self.cmb_overlap.addItem(label, pct)
        saved_overlap = float(settings.value("darkstar/overlap_frac", 0.125, type=float))
        # match by closest value
        best_idx = 0
        best_err = 1e9
        for i in range(self.cmb_overlap.count()):
            v = float(self.cmb_overlap.itemData(i))
            err = abs(v - saved_overlap)
            if err < best_err:
                best_err = err
                best_idx = i
        self.cmb_overlap.setCurrentIndex(best_idx)

        self.cmb_padding = QComboBox()
        for v in (0, 16, 32, 64, 128, 256):
            self.cmb_padding.addItem(str(v), v)
        saved_padding = int(settings.value("darkstar/edge_padding", 64, type=int))
        idx = max(0, self.cmb_padding.findData(saved_padding))
        self.cmb_padding.setCurrentIndex(idx)

        self.chk_compatibility = QCheckBox(self.tr("GPU Compatibility Mode"))
        self.chk_compatibility.setChecked(bool(settings.value("darkstar/compatibility_mode", False, type=bool)))

        self.chk_galaxies = QCheckBox(self.tr("Protect catalogued galaxies"))
        self.chk_galaxies.setChecked(bool(settings.value("darkstar/protect_galaxies", True, type=bool)))

        # Cosmic Clarity generation: AI4 (free) or AI5 (Cosmic Clarity 5, licensed). One choice
        # for every Cosmic Clarity tool (cc/ai_version): shown as saved, saved on OK with the rest.
        from setiastro.saspro.ai5_license_dialog import AiModelPicker
        self.ai_picker = AiModelPicker(self, load=True, save=False)

        form = QFormLayout()
        self._form = form
        form.addRow(self.tr("AI Model:"), self.ai_picker)
        form.labelForField(self.ai_picker).setToolTip(self.ai_picker.cmb.toolTip())
        form.addRow(self.tr("Star Removal Mode:"), self.cmb_mode)
        form.addRow(self.tr("Processing Path:"), self.cmb_processing)
        form.addRow(self.tr("Chunk Size (power of two):"), self.cmb_chunk_size)
        form.addRow(self.tr("Overlap (%):"), self.cmb_overlap)
        form.addRow(self.tr("Edge Padding:"), self.cmb_padding)
        form.addRow("", self.chk_compatibility)
        form.addRow("", self.chk_disable_gpu)
        form.addRow("", self.chk_show_stars)
        form.addRow("", self.chk_galaxies)

        tip = self.tr("How the stars-only image is computed; the starless result is the same "
                      "either way. unscreen: for adding stars back with a Screen blend. "
                      "additive: original minus starless, for adding back with an Add blend.")
        self.cmb_mode.setToolTip(tip)
        form.labelForField(self.cmb_mode).setToolTip(tip)
        tip = self.tr("Mono AI per channel: the mono model on R, G and B (three passes, slowest). "
                      "Hybrid: mono-model brightness with the color model's color (two passes; three with AI5). "
                      "Color AI only: the color model once (fastest).")
        self.cmb_processing.setToolTip(tip)
        form.labelForField(self.cmb_processing).setToolTip(tip)
        tip = self.tr("Size in pixels of the tiles the model processes at a time. Larger = fewer "
                      "seams. 1024 is the default (512 with DirectML, which runs at most 256 "
                      "whatever is set).")
        self.cmb_chunk_size.setToolTip(tip)
        form.labelForField(self.cmb_chunk_size).setToolTip(tip)
        tip = self.tr("How much neighboring tiles overlap, as a percent of Chunk Size. Higher hides "
                      "seams better but is slower. 12.5% is the default.")
        self.cmb_overlap.setToolTip(tip)
        form.labelForField(self.cmb_overlap).setToolTip(tip)
        tip = self.tr("Mirrored border in pixels added around the image before processing and "
                      "cropped afterwards, so stars at the edges are removed cleanly. "
                      "64 is the default.")
        self.cmb_padding.setToolTip(tip)
        form.labelForField(self.cmb_padding).setToolTip(tip)
        self.chk_compatibility.setToolTip(self.tr(
            "Processes fewer tiles at a time. Slower, but uses less GPU memory; turn it on if a "
            "run fails with a GPU or out-of-memory error."))
        self.chk_show_stars.setToolTip(self.tr(
            "Also opens the removed stars as a new image (name ending in _stars), for adding back "
            "later with Add Stars."))
        self.chk_galaxies.setToolTip(protect_galaxies_tip())

        btns = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            parent=self
        )
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        self.btn_reset = make_reset_button(self)
        self.btn_reset.clicked.connect(self._reset_to_factory)
        btns.addButton(self.btn_reset, QDialogButtonBox.ButtonRole.ActionRole)

        layout = QVBoxLayout(self)
        self.lbl_logo = QLabel(self)
        self.lbl_logo.setAlignment(Qt.AlignmentFlag.AlignCenter)
        try:
            pm = QPixmap(self.icons.COSMICCLARITYDARK)
            if not pm.isNull():
                self.lbl_logo.setPixmap(
                    pm.scaledToWidth(280, Qt.TransformationMode.SmoothTransformation)
                )
                layout.addWidget(self.lbl_logo)
        except Exception:
            pass

        layout.addLayout(form)
        layout.addWidget(btns)
        self.ai_picker.changed.connect(self._apply_ai5)
        self._apply_ai5()

        # --- preset drag handle (grip) ---
        try:
            from setiastro.saspro.shortcuts import PresetDragHandle
            from setiastro.saspro.help_support import make_help_button
            try:
                _grip_icon = QIcon(starnet_path)
            except Exception:
                _grip_icon = QIcon()
            drag_row = QHBoxLayout()
            drag_row.setContentsMargins(0, 0, 0, 0)
            self.preset_drag_handle = PresetDragHandle(
                "remove_stars", self.get_preset, icon=_grip_icon,
                tooltip=self.tr(
                    "Drag to the canvas to create a Remove Stars (DarkStar) shortcut "
                    "with these exact settings.\n"
                    "Drop directly on an image to apply them headlessly."
                ),
                parent=self,
            )
            drag_row.addWidget(self.preset_drag_handle)
            drag_row.addStretch(1)
            self.btn_help = make_help_button("remove_stars", self)
            drag_row.addWidget(self.btn_help)
            layout.addLayout(drag_row)
        except Exception:
            pass

    def _apply_ai5(self, *_):
        """Cosmic Clarity 5 tiles, pads and crops by itself: the rows that only the AI4
        engine uses are hidden while AI5 is chosen."""
        ai5 = self.ai_picker.is_ai5()
        for w in (self.cmb_chunk_size, self.cmb_overlap, self.cmb_padding, self.chk_compatibility):
            try:
                self._form.setRowVisible(w, not ai5)        # Qt 6.4+
            except Exception:
                w.setVisible(not ai5)
                lbl = self._form.labelForField(w)
                if lbl is not None:
                    lbl.setVisible(not ai5)
        self.adjustSize()

    def _reset_to_factory(self):
        """Every setting back to its factory default. Each control reads its
        saved value while it is built, so these are the defaults those
        QSettings reads fall back to. Saved at once (the tool saves on OK).
        The AI4 / AI5 choice is not a setting of this tool and stays as it is."""
        def _pick(cmb, data):
            i = cmb.findData(data)
            if i >= 0:
                cmb.setCurrentIndex(i)
        self.cmb_mode.setCurrentText("unscreen")
        _pick(self.cmb_processing, "hybrid_luma_color")
        _pick(self.cmb_chunk_size, _darkstar_default_chunk())
        _pick(self.cmb_overlap, 0.125)
        _pick(self.cmb_padding, 64)
        self.chk_show_stars.setChecked(True)
        self.chk_compatibility.setChecked(False)
        self.chk_disable_gpu.setChecked(False)
        self.chk_galaxies.setChecked(True)
        self.get_values()          # saves them

    def get_preset(self) -> dict:
        """Limited schema by design (matches RemoveStarsPresetDialog.result_dict darkstar
        branch and the headless consumer). Advanced params follow QSettings, not the shortcut."""
        return {
            "tool": "darkstar",
            "disable_gpu": bool(self.chk_disable_gpu.isChecked()),
            "mode": self.cmb_mode.currentText(),
            "show_extracted_stars": bool(self.chk_show_stars.isChecked()),
            "stride": int(self.cmb_chunk_size.currentData()),
            "ai5": bool(self.ai_picker.is_ai5()),      # Cosmic Clarity 5's Dark Star models
            "protect_galaxies": bool(self.chk_galaxies.isChecked()),
        }

    def seed_from_preset(self, p: dict | None):
        p = dict(p or {})
        widgets = [self.chk_disable_gpu, self.cmb_mode, self.chk_show_stars, self.cmb_chunk_size, self.chk_galaxies]
        for w in widgets:
            try: w.blockSignals(True)
            except Exception: pass
        try:
            if "disable_gpu" in p:
                self.chk_disable_gpu.setChecked(bool(p.get("disable_gpu")))
            if p.get("mode"):
                self.cmb_mode.setCurrentText(str(p.get("mode")))
            if "show_extracted_stars" in p:
                self.chk_show_stars.setChecked(bool(p.get("show_extracted_stars")))
            if "protect_galaxies" in p:
                self.chk_galaxies.setChecked(bool(p.get("protect_galaxies")))
            stride = p.get("stride", p.get("chunk_size"))
            if stride is not None:
                idx = self.cmb_chunk_size.findData(int(stride))
                if idx >= 0:
                    self.cmb_chunk_size.setCurrentIndex(idx)
            if "ai5" in p:              # (a shortcut made before AI5 keeps the saved choice)
                self.ai_picker.cmb.blockSignals(True)
                try:
                    self.ai_picker.set_ai5(bool(p.get("ai5")))
                finally:
                    self.ai_picker.cmb.blockSignals(False)
                self.ai_picker.refresh()
                self._apply_ai5()
        finally:
            for w in widgets:
                try: w.blockSignals(False)
                except Exception: pass

    def get_values(self):
        vals = {
            "disable_gpu": self.chk_disable_gpu.isChecked(),
            "mode": self.cmb_mode.currentText(),
            "processing_path": str(self.cmb_processing.currentData()),
            "show_extracted_stars": self.chk_show_stars.isChecked(),
            "chunk_size": int(self.cmb_chunk_size.currentData()),
            "overlap_frac": float(self.cmb_overlap.currentData()),
            "edge_padding": int(self.cmb_padding.currentData()),
            "compatibility_mode": self.chk_compatibility.isChecked(),
            "ai5": self.ai_picker.is_ai5(),          # Cosmic Clarity 5's Dark Star models
            "protect_galaxies": self.chk_galaxies.isChecked(),
        }
        _save_darkstar_values(vals)   # Cosmic Clarity's Dark Star mode reads these too
        try:
            from setiastro.saspro.ai5_license_dialog import set_ai5_selected
            set_ai5_selected(vals["ai5"])            # the one AI choice of every Cosmic Clarity tool
        except Exception:
            pass
        return vals

def _darkstar_saved_values() -> dict:
    """Dark Star's saved settings (the darkstar/* keys), with the factory
    defaults for anything unset: DarkStarConfigDialog's keys, read by it and by
    Cosmic Clarity's Dark Star mode."""
    s = QSettings()

    def _val(key, default, typ):
        try:
            return typ(s.value(key, default, type=typ))
        except Exception:
            return default

    chunk = _val("darkstar/chunk_size", _val("darkstar/stride", _darkstar_default_chunk(), int), int)
    return {
        "mode": str(s.value("darkstar/mode", "unscreen")),
        "processing_path": str(s.value("darkstar/processing_path", "hybrid_luma_color")),
        "show_extracted_stars": _val("darkstar/show_extracted_stars", True, bool),
        "chunk_size": chunk,
        "overlap_frac": _val("darkstar/overlap_frac", 0.125, float),
        "edge_padding": _val("darkstar/edge_padding", 64, int),
        "compatibility_mode": _val("darkstar/compatibility_mode", False, bool),
        "protect_galaxies": _val("darkstar/protect_galaxies", True, bool),
    }


def _save_darkstar_values(vals: dict) -> None:
    """Save Dark Star's settings (get_values()'s keys) to the darkstar/* keys."""
    try:
        settings = QSettings()
        settings.setValue("darkstar/mode", vals["mode"])
        settings.setValue("darkstar/processing_path", vals["processing_path"])
        settings.setValue("darkstar/show_extracted_stars", vals["show_extracted_stars"])
        settings.setValue("darkstar/chunk_size", vals["chunk_size"])
        settings.setValue("darkstar/stride", vals["chunk_size"])  # legacy compatibility
        settings.setValue("darkstar/overlap_frac", vals["overlap_frac"])
        settings.setValue("darkstar/edge_padding", vals["edge_padding"])
        settings.setValue("darkstar/compatibility_mode", vals["compatibility_mode"])
        settings.setValue("darkstar/protect_galaxies", bool(vals.get("protect_galaxies", True)))
    except Exception:
        pass


def _ensure_darkstar_model_available(parent=None) -> bool:
    """
    Dark Star always requires the mono AI4 model.
    Return True if present, otherwise show a warning and return False.
    """
    from PyQt6.QtWidgets import QMessageBox
    from setiastro.saspro.resources import get_resources
    import os

    try:
        R = get_resources()
        mono_pth = str(R.CC_DARKSTAR_MONO_PTH)
    except FileNotFoundError:
        mono_pth = ""                    # the lookup raises when it isn't installed
    except Exception as e:
        QMessageBox.warning(
            parent,
            _tr("Dark Star Model Missing"),
            _tr("Could not resolve Dark Star model paths.\n\n{0}").format(e),
        )
        return False

    if not mono_pth or not os.path.exists(mono_pth):
        from setiastro.saspro.setup_center import offer_setup
        offer_setup(parent, "models", "Dark Star",
                    _tr("Dark Star needs its AI models, and they are not installed yet."),
                    str(mono_pth or ""))
        return False

    return True

def darkstar_starless_from_array(
    arr_rgb01: np.ndarray,
    *,
    use_gpu: bool = True,
    chunk_size: int = 512,
    overlap_frac: float = 0.125,
    mode: str = "unscreen",
    processing_path: str = "hybrid_luma_color",
    output_stars_only: bool = False,
    edge_padding: int = 64,
    compatibility_mode: bool = False,
    progress_cb=None,
    status_cb=None
) -> tuple[np.ndarray, np.ndarray | None, bool]:
    """
    Headless DarkStar:
      input: float32 [0..1], mono or RGB
      output: (starless, stars_only_or_None, was_mono)
    """
    x = np.asarray(arr_rgb01, dtype=np.float32)
    was_mono = (x.ndim == 2) or (x.ndim == 3 and x.shape[2] == 1)

    if x.ndim == 3 and x.shape[2] == 1:
        x = x[..., 0]

    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)
    x = np.clip(x, 0.0, 1.0)

    orig_h, orig_w = x.shape[:2]

    if edge_padding > 0:
        x = _pad_reflect(x, edge_padding)

    params = DarkStarParams(
        use_gpu=bool(use_gpu),
        chunk_size=int(chunk_size),
        overlap_frac=float(overlap_frac),
        mode=str(mode),
        output_stars_only=bool(output_stars_only),
        processing_path=str(processing_path),
        edge_padding=int(edge_padding),
        compatibility_mode=bool(compatibility_mode),
    )

    def _prog(done, total, stage):
        if callable(progress_cb):
            try:
                progress_cb(int(done), int(total), str(stage))
            except Exception:
                pass

    def _status(msg: str):
        if callable(status_cb):
            try:
                status_cb(str(msg))
            except Exception:
                pass

    starless, stars_only, engine_was_mono = darkstar_starremoval_rgb01(
        x,
        params=params,
        progress_cb=_prog if callable(progress_cb) else None,
        status_cb=_status if callable(status_cb) else None,
    )

    if edge_padding > 0:
        if starless is not None:
            starless = _crop_unpad(starless, edge_padding, orig_h, orig_w)
        if stars_only is not None:
            stars_only = _crop_unpad(stars_only, edge_padding, orig_h, orig_w)

    if starless is not None:
        starless = np.clip(np.asarray(starless, dtype=np.float32), 0.0, 1.0)

    if stars_only is not None:
        stars_only = np.clip(np.asarray(stars_only, dtype=np.float32), 0.0, 1.0)

    if was_mono and starless is not None and starless.ndim == 3:
        starless = starless.mean(axis=2).astype(np.float32, copy=False)

    if was_mono and stars_only is not None and stars_only.ndim == 3:
        stars_only = stars_only.mean(axis=2).astype(np.float32, copy=False)

    return starless, (stars_only if output_stars_only else None), bool(was_mono)


def darkstar_models_ready() -> str:
    """The Dark Star this computer can run: "AI5" (a Cosmic Clarity 5 licence with its
    models), else "AI4" (the free models), else ""."""
    try:
        from setiastro.saspro.cosmicclarity_engines import ai5_engine
        if ai5_engine.ready(ai5_engine.needs("darkstar"))[0]:
            return "AI5"
    except Exception as e:
        print(f"Dark Star: Cosmic Clarity 5 is not usable here ({type(e).__name__}: {e})")
    return "AI4" if _darkstar_ai4_installed() else ""


def _darkstar_ai4_installed() -> bool:
    from setiastro.saspro.resources import get_resources
    try:
        return os.path.exists(str(get_resources().CC_DARKSTAR_MONO_PTH))
    except Exception:
        return False                     # the lookup raises when it isn't installed


def darkstar_starless_plane(plane, models: str = "AI5", *, headers=None, use_gpu: bool = True,
                            progress=None, status=None, cancelled=None) -> np.ndarray:
    """One channel with its stars removed, on the scale it came in, for a tool that needs
    starless images on the way (Continuum Subtract). `models`: darkstar_models_ready()'s
    answer. Galaxies are protected as in Dark Star's own window, by the same saved setting;
    `headers` are the ones that may hold the plate solution for that. Blocking: call it
    from a worker thread. Raises when the run fails or `cancelled()` says to stop (AI4
    only looks between its own steps, so there the answer comes at the end)."""
    from setiastro.saspro.cosmicclarity_engines import ai5_engine
    cancelled = cancelled or (lambda: False)
    progress = progress or (lambda done, total: None)
    status = status or print
    v = _darkstar_saved_values()
    a = np.asarray(plane)
    if a.ndim == 3:
        a = a[..., 0]
    x = np.nan_to_num(a.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if a.dtype.kind in "ui":
        x /= np.float32(255.0 if a.dtype == np.uint8 else 65535.0)
    scale = max(1.0, float(x.max()) if x.size else 1.0)
    x = np.clip(x / np.float32(scale), 0.0, 1.0)

    given, shield = x, None
    if v["protect_galaxies"] and headers:
        from setiastro.saspro.galaxy_protect import Shield
        shield = Shield(headers=headers)
        x = shield.take(x, status, cancelled)
    if models == "AI5":
        out, _stars, info = ai5_engine.run_stage(
            "darkstar", x, {"processing_path": "mono_per_channel"}, use_gpu=use_gpu,
            progress=lambda d, t: progress(int(d), int(t)), cancelled=cancelled)
        status(str(info))
    else:
        out, _stars, _mono = darkstar_starless_from_array(
            x, use_gpu=use_gpu, chunk_size=v["chunk_size"], overlap_frac=v["overlap_frac"],
            processing_path="mono_per_channel", edge_padding=v["edge_padding"],
            compatibility_mode=v["compatibility_mode"],
            progress_cb=lambda d, t, _stage: progress(d, t), status_cb=status)
    if cancelled():
        raise ai5_engine.EngineCancelled("cancelled")
    out = np.asarray(out, dtype=np.float32).reshape(x.shape[:2] + (-1,)).mean(axis=2)
    if x is not given:
        out = shield.put_back(out)
    return np.clip(out, 0.0, 1.0).astype(np.float32, copy=False) * np.float32(scale)

def _run_sxt(main, doc, icon_path=None):
    """Open the RC-Astro dialog with the StarXTerminator tab pre-selected."""
    from setiastro.saspro.rcastro import open_rcastro_dialog
    from PyQt6.QtGui import QIcon

    # Check exe is configured first
    s = QSettings()
    exe = str(s.value("rcastro/exe_path", ""))
    if not exe or not os.path.exists(exe):
        from setiastro.saspro.widgets.action_prompt import Action, ask_action
        choice = ask_action(
            main, "StarXTerminator",
            _tr("StarXTerminator runs through RC-Astro's rc-astro program, and SASpro "
                "doesn't know where it is yet."),
            [Action("locate", _tr("Locate rc-astro…"), "recommended",
                    _tr("Pick rc-astro (rc-astro.exe on Windows). SASpro remembers it and "
                        "opens StarXTerminator.")),
             Action("open", _tr("Open RC-Astro Tools"), "advanced",
                    _tr("Opens RC-Astro Tools on the StarXTerminator tab, where Browse… "
                        "sets rc-astro."))],
            icon="info",
        )
        if choice == "locate":
            from PyQt6.QtWidgets import QFileDialog
            filt = ("Executable Files (*.exe);;All Files (*)" if os.name == "nt"
                    else "All Files (*)")
            fn, _ = QFileDialog.getOpenFileName(main, _tr("Select rc-astro Executable"), "", filt)
            if not fn:
                return
            # The same keys RC-Astro Tools' Browse… writes.
            s.setValue("rcastro/exe_path", fn)
            try:
                from setiastro.saspro.rcastro import _detect_cli_uses_device_flag
                s.setValue("rcastro/uses_device_flag", bool(_detect_cli_uses_device_flag(fn)))
            except Exception:
                pass
        elif choice != "open":
            return

    icon = QIcon(icon_path) if icon_path else None

    # Open the dialog (or raise it if already open)
    if hasattr(main, "_rcastro_dlg") and main._rcastro_dlg is not None:
        try:
            dlg = main._rcastro_dlg
            # Switch to the SXT tab (index 1)
            dlg.tabs.setCurrentIndex(1)
            dlg.raise_()
            dlg.activateWindow()
            return
        except RuntimeError:
            main._rcastro_dlg = None

    dlg = open_rcastro_dialog(main, doc=doc, rcastro_icon=icon)
    # Switch to SXT tab (index 1: BXT=0, SXT=1, NXT=2)
    dlg.tabs.setCurrentIndex(1)
    main._rcastro_dlg = dlg      # the same window the toolbar's RC-Astro Tools raises
    try:
        dlg.activateWindow()
    except Exception:
        pass
    dlg.destroyed.connect(lambda: setattr(main, "_rcastro_dlg", None))