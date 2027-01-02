#saspro.star_alignment.py
from __future__ import annotations

import os
import math
import random
import sys
from PyQt6.QtCore import QByteArray
from setiastro.saspro.help_support import make_help_button
from setiastro.saspro.file_utils import is_appledouble
from setiastro.saspro.widgets.factory_reset import make_reset_button


# ─────────────────────────────────────────────────────────────────────
# Hi-sharpness warp kernel (used by every warp site)
#
# Lanczos4 is objectively the sharpest OpenCV ships and also the ringiest
# — its negative lobes cause the dark-halo artifact on bright narrowband
# stars that bit us in 1.22.6. The anti-ring guard (`_warp_antiring`)
# contains most of the damage, but a user who still sees traces of
# ringing can swap to bicubic (a Mitchell-family cubic kernel with much
# shorter negative lobes) without a rebuild.
#
# Three ways to pick the kernel, in priority order:
#   1. QSettings  stacking/align/kernel  (written by the Star Alignment UI
#                                         dropdown and the Stacking Suite
#                                         settings dropdown — shared key)
#   2. Env var    SASPRO_WARP_KERNEL     (set once at launcher time)
#   3. Default    "lanczos"
#
# Allowed values (case-insensitive):
#   "lanczos" | "lanczos4"      → cv2.INTER_LANCZOS4 (sharpest, default)
#   "cubic" | "mitchell" | "bicubic"
#                               → cv2.INTER_CUBIC    (recommended if rings persist)
#   "linear" | "bilinear"       → cv2.INTER_LINEAR   (no sharpening at all)
#
# True Mitchell-Netravali (B=1/3, C=1/3) isn't in OpenCV; cv2.INTER_CUBIC
# is close enough (Catmull-Rom-ish) for a drop-in. Switching to CUBIC
# costs some perceived sharpness on well-aligned frames but is noticeably
# less ringy on bright stars than Lanczos4.
# ─────────────────────────────────────────────────────────────────────
# QSettings key shared with Stacking Suite's "Warp interpolation" dropdown.
# Both UIs read and write THIS key so the user's choice follows them around.
_WARP_KERNEL_SETTINGS_KEY = "stacking/align/kernel"

def _warp_kernel_name_to_cv2(name: str):
    """Map a string kernel name (case-insensitive) to a cv2 interpolation
    flag. Unknown names fall back to Lanczos4 so a typo in settings never
    crashes the warp — just silently uses the sharp default."""
    import cv2
    sel = str(name or "").strip().lower()
    if sel in ("cubic", "mitchell", "bicubic"):
        return cv2.INTER_CUBIC
    if sel in ("linear", "bilinear"):
        return cv2.INTER_LINEAR
    return cv2.INTER_LANCZOS4

def _warp_kernel_name() -> str:
    """Canonical name of the configured hi-sharpness kernel. Reads
    QSettings first, env var next, "lanczos" as a last-resort default.
    Returns one of {"lanczos", "cubic", "linear"}."""
    try:
        from PyQt6.QtCore import QSettings as _QS
        v = _QS().value(_WARP_KERNEL_SETTINGS_KEY, None)
        if v is not None:
            s = str(v).strip().lower()
            if s in ("lanczos", "lanczos4"):
                return "lanczos"
            if s in ("cubic", "mitchell", "bicubic"):
                return "cubic"
            if s in ("linear", "bilinear"):
                return "linear"
    except Exception:
        pass
    env = os.environ.get("SASPRO_WARP_KERNEL", "").strip().lower()
    if env in ("cubic", "mitchell", "bicubic"):
        return "cubic"
    if env in ("linear", "bilinear"):
        return "linear"
    return "lanczos"

def _warp_hi_interp():
    """
    Return the configured hi-sharpness interpolation flag.

    Resolved on every call (NOT cached) so that a UI change to the
    "Warp interpolation" dropdown takes effect on the next warp without a
    restart. The resolution is cheap (one QSettings.value + a string
    compare); the per-call cost is noise next to a Lanczos warp.
    """
    return _warp_kernel_name_to_cv2(_warp_kernel_name())
def _qs_raw(settings, key, default=None):
    try:
        return settings.value(key, default)
    except Exception:
        return default

def _qs_text(v):
    """Best-effort: convert QByteArray/bytes -> str, preserve strings, else None."""
    try:
        if isinstance(v, QByteArray):
            # PyQt6-safe
            v = bytes(v.data()).decode("utf-8", "ignore")
        elif isinstance(v, (bytes, bytearray)):
            v = bytes(v).decode("utf-8", "ignore")
        if isinstance(v, str):
            return v.strip()
    except Exception:
        pass
    return None

def _purge(settings, key):
    try:
        settings.remove(key)
    except Exception:
        pass

def qs_int(settings, key, default=0, *, purge_bad=True):
    v = _qs_raw(settings, key, default)
    try:
        if isinstance(v, bool):
            return int(v)
        if isinstance(v, int):
            return v
        if isinstance(v, float):
            return int(v)

        s = _qs_text(v)
        if s is not None:
            if s == "":
                return default
            s = s.replace(",", ".")   # locale fix
            return int(float(s))      # handles "3.0"

        # Last resort: try numeric conversion, but don't guess on random objects
        return int(v)
    except Exception:
        if purge_bad:
            _purge(settings, key)
        return default

def qs_float(settings, key, default=0.0, *, purge_bad=True):
    v = _qs_raw(settings, key, default)
    try:
        if isinstance(v, bool):
            return float(int(v))
        if isinstance(v, (int, float)):
            return float(v)

        s = _qs_text(v)
        if s is not None:
            if s == "":
                return default
            s = s.replace(",", ".")  # locale fix
            return float(s)

        return float(v)
    except Exception:
        if purge_bad:
            _purge(settings, key)
        return default

def qs_bool(settings, key, default=False, *, purge_bad=True):
    v = _qs_raw(settings, key, default)
    try:
        if isinstance(v, bool):
            return v
        if isinstance(v, (int, float)):
            return bool(int(v))

        s = _qs_text(v)
        if s is not None:
            s = s.lower()
            if s in ("1", "true", "yes", "on"):
                return True
            if s in ("0", "false", "no", "off"):
                return False
            return default

        # Do NOT guess truthiness of random objects; that's how weirdness spreads
        return default
    except Exception:
        if purge_bad:
            _purge(settings, key)
        return default


# ---------------------------------------------------------------------
# Executor helper: avoid ProcessPool in frozen (PyInstaller) builds
# ---------------------------------------------------------------------
_IS_FROZEN = bool(getattr(sys, "frozen", False))
# Frozen builds re-exec the EXE per worker; only enable process pools there
# after a test build confirms multiprocessing.freeze_support() (in __main__)
# catches the children instead of launching extra SASpro windows.
_ALIGN_USE_PROCS_FROZEN = True   # frozen spawn children are caught by freeze_support() at the top of gui_entry.main() (no splash, no GUI)


def _settings_identity():
    """(organization, domain, application, ini_dir) of this process's
    default-constructed QSettings store, for _align_worker_init. ini_dir is
    set only when that store is an INI file (the --firstrun / --upgraderun
    sandbox, test harnesses); the registry/plist needs only the names."""
    try:
        from PyQt6.QtCore import QCoreApplication, QSettings
        ini_dir = ""
        if QSettings.defaultFormat() == QSettings.Format.IniFormat:
            # User-scope INI files live at <dir>/<organization>/<application>.ini
            ini_dir = (os.environ.get("SASPRO_SETTINGS_SANDBOX", "")
                       or os.path.dirname(os.path.dirname(QSettings().fileName())))
        return (QCoreApplication.organizationName(),
                QCoreApplication.organizationDomain(),
                QCoreApplication.applicationName(), ini_dir)
    except Exception:
        return ("", "", "", "")


def _align_worker_init(org, domain, app, ini_dir):
    """Process-pool initializer: open the GUI's settings store in the worker.

    A spawned worker has no application identity, so a default-constructed
    QSettings() there read an EMPTY store and every switch came back as its
    default: turning GPU star detection or hardware acceleration off had no
    effect inside registration and finalize workers, and the detection slot
    count ignored the tuned value. Same idea as live_stack_worker.init_worker.
    """
    try:
        from PyQt6.QtCore import QCoreApplication, QSettings
        if ini_dir:
            QSettings.setDefaultFormat(QSettings.Format.IniFormat)
            QSettings.setPath(QSettings.Format.IniFormat,
                              QSettings.Scope.UserScope, ini_dir)
        if org:
            QCoreApplication.setOrganizationName(org)
        if domain:
            QCoreApplication.setOrganizationDomain(domain)
        if app:
            QCoreApplication.setApplicationName(app)
    except Exception:
        pass


def _make_executor(max_workers: int):
    """
    Return an appropriate executor.

    - In frozen builds (PyInstaller), we MUST avoid ProcessPoolExecutor
      because each worker spawns a full copy of the EXE (extra SASpro windows).
    - In dev (non-frozen), you can still use processes if you want. For
      now we keep it simple and always use threads – safer everywhere.
    """
    #sasprocesses give real multi-core; the thread pool serialized every solve
    # through the GIL + _AA_LOCK and pinned cv2 to one thread process-wide.
    # Frozen builds re-exec the EXE per worker, so they use processes only once
    # freeze_support() is wired in the entry AND _ALIGN_USE_PROCS_FROZEN is True.
    use_procs = (not _IS_FROZEN) or _ALIGN_USE_PROCS_FROZEN
    # A broken worker environment (NumPy/SciPy mismatch, or two mixed Python
    # envs on Windows) makes spawned workers die on import (BrokenProcessPool),
    # which would leave registration reporting 0 succeeded and aborting the
    # whole stack. Fall back to threads so registration still completes.
    try:
        from setiastro.saspro.worker_env import process_pools_ok
        if not process_pools_ok():
            use_procs = False
    except Exception:
        pass
    if use_procs:
        try:
            _ctx = multiprocessing.get_context("spawn")   # matches frozen + Qt-safe
            return ProcessPoolExecutor(max_workers=max_workers, mp_context=_ctx,
                                       initializer=_align_worker_init,
                                       initargs=_settings_identity())
        except Exception:
            pass
    return ThreadPoolExecutor(max_workers=max_workers)


import gc  # For explicit memory cleanup after heavy operations
import os as _os
import threading as _threading
import ctypes as _ctypes
import multiprocessing
# The main process. In a spawned worker these are already "1": the package's
# __init__ sets them before anything heavy loads (SASPRO_WORKER_THREADS_V1).
N = str(max(1, min( (os.cpu_count() or 8), 32 )))
os.environ.setdefault("OMP_NUM_THREADS", N)
os.environ.setdefault("OPENBLAS_NUM_THREADS", N)
os.environ.setdefault("MKL_NUM_THREADS", N)
os.environ.setdefault("NUMEXPR_NUM_THREADS", N)
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", N)  # macOS Accelerate
try:
    import cv2
    cv2.setNumThreads(int(N))   # let OpenCV parallelize internally
except Exception:
    pass

from concurrent.futures import (
    BrokenExecutor,
    ProcessPoolExecutor,
    ThreadPoolExecutor,
    as_completed,
    wait,
    FIRST_COMPLETED,
)
from itertools import combinations
from typing import Callable, Iterable, Tuple
import tempfile
import traceback
import numpy as np

import sep
sep.set_extract_pixstack(20000000)
import re
import warnings
import json
import time
from scipy.spatial import KDTree, Delaunay
from astropy.stats import sigma_clipped_stats
from astropy.io.fits import Header

from astropy.table import vstack
from astropy.io import fits
from astropy.time import Time
from astropy.coordinates import SkyCoord, EarthLocation, AltAz, get_body, get_sun
from astropy.wcs import FITSFixedWarning
import astropy.units as u
from astropy.wcs import WCS
from astropy.wcs.utils import skycoord_to_pixel
from setiastro.saspro.widgets.spinboxes import CustomDoubleSpinBox, CustomSpinBox
import numpy.ma as ma
from PyQt6.QtCore import Qt, QThread, QRunnable, QThreadPool, pyqtSignal, QObject, QTimer, QProcess, QPoint, QEvent, QSettings, QCoreApplication
from PyQt6.QtGui import QImage, QPixmap, QIcon, QMovie
from PyQt6.QtWidgets import (
    QDialog, QWidget, QLabel, QPushButton, QVBoxLayout, QHBoxLayout, QGroupBox, QAbstractItemView, QListWidget, QInputDialog, QApplication, QProgressBar, QProgressDialog, 
    QRadioButton, QFileDialog, QComboBox, QMessageBox, QTextEdit, QDialogButtonBox, QTreeWidget,QCheckBox, QFormLayout, QListWidgetItem, QScrollArea, QTreeWidgetItem, QSpinBox, QDoubleSpinBox
)

from skimage.transform import warp, PolynomialTransform 

# Memory management utilities
from setiastro.saspro.memory_utils import smart_zeros, should_use_memmap

# I/O & stretch (same stack we used for Plate Solver)
from setiastro.saspro.legacy.image_manager import (
    load_image, save_image, _normalize_format, _apply_roworder_flip,
)
try:
    from setiastro.saspro.imageops.stretch import stretch_mono_image, stretch_color_image
except Exception:
    stretch_mono_image = None
    stretch_color_image = None


from setiastro.saspro.widgets.themed_buttons import themed_toolbtn
from setiastro.saspro.widgets.guide_hint import point_at
from setiastro.saspro.widgets.action_prompt import Action, ask_action


def _tr(text: str) -> str:
    return QCoreApplication.translate("StarAlignment", text)


def _trigger_main_action(widget, name: str) -> bool:
    """Trigger the main window's QAction `name` (e.g. "act_plate_solve")
    from any child widget. False when there is no main window to ask."""
    from setiastro.saspro.plate_solution_check import _main_window_of
    act = getattr(_main_window_of(widget), name, None)
    if act is None:
        return False
    act.trigger()
    return True


def _prompt_open_images(widget, title: str):
    """No open image to pick from: offer File > Open (the main window's own
    prompt). True when an image is open afterwards, so the caller can show
    its picker again; False when not; None when there is no main window to
    offer it (the caller then just says so)."""
    from setiastro.saspro.plate_solution_check import _main_window_of
    prompt = getattr(_main_window_of(widget), "_prompt_open_image", None)
    if not callable(prompt):
        return None
    try:
        return bool(prompt(title))
    except Exception:
        return False

# ---------------------------------------------------------------------
# Small helpers to work with the *active view/document* (no slots)
# ---------------------------------------------------------------------

def _apply_affine_to_pts(A_2x3: np.ndarray, pts_xy: np.ndarray) -> np.ndarray:
    ones = np.ones((pts_xy.shape[0], 1), dtype=np.float32)
    P = np.hstack([pts_xy.astype(np.float32), ones])
    return (A_2x3.astype(np.float32) @ P.T).T  # (N,2)


# SASPRO_STALL_TIMEOUT_CAP_V1
# The Stacking Suite's hidden copy of the stall timeout sat in a spin box with
# no range, which Qt caps at 99: it read 300, held 99, and every OK in
# Stacking Settings wrote the 99 back; the Recommended profile carried the
# same 99. A run then gave up after 99 s without a finished frame (NH Astro,
# 2026-12-29, on a busy PC). A saved 99 is that cap and not a choice (the
# control steps by 30), so it reads as the default.
_STALL_TIMEOUT_DEFAULT = 300
_STALL_TIMEOUT_CAPPED = 99


def _stall_timeout_sec(value, default: int = _STALL_TIMEOUT_DEFAULT) -> int:
    """The stall timeout in seconds from a saved value."""
    try:
        v = int(value)
    except Exception:
        return int(default)
    return int(default) if v == _STALL_TIMEOUT_CAPPED else v


def _align_prefs(settings: QSettings | None = None) -> dict:
    """
    Read alignment prefs with sane defaults, supporting:
      • primary keys:  stacking/align/*
      • legacy keys:   align/*          (back-compat)
    Also migrates 'tps' → 'poly3'.
    """
    if settings is None:
        settings = QSettings()

    def _get(name: str, default, cast):
        # Prefer new path, fall back to legacy
        val = settings.value(f"stacking/align/{name}", None)
        if val is None:
            val = settings.value(f"align/{name}", None)
        if val is None:
            return default
        try:
            if cast is bool:
                s = str(val).strip().lower()
                return s in ("1", "true", "yes", "on")
            return cast(val)
        except Exception:
            return default

    # Model with back-compat for 'tps'
    model = (_get("model", "affine", str) or "affine").lower()
    if model == "tps":
        model = "poly3"
        settings.setValue("stacking/align/model", model)  # migrate to new key

    # Warp kernel (shared with Stacking Suite settings). Canonicalised to
    # one of {"lanczos", "cubic", "linear"} so callers that pass it back
    # to `_warp_kernel_name_to_cv2()` always get a resolvable flag. The
    # key is `stacking/align/kernel` — same key the Star Alignment UI's
    # dropdown writes and the Stacking Suite settings page writes.
    _k_raw = (_get("kernel", "lanczos", str) or "lanczos").strip().lower()
    if _k_raw in ("lanczos", "lanczos4"):
        kernel = "lanczos"
    elif _k_raw in ("cubic", "mitchell", "bicubic"):
        kernel = "cubic"
    elif _k_raw in ("linear", "bilinear"):
        kernel = "linear"
    else:
        kernel = "lanczos"

    prefs = {
        "model":       model,
        "max_cp":      _get("max_cp", 250, int),
        "downsample":  _get("downsample", 3, int),
        "h_reproj":    _get("h_reproj", 3.0, float),
        "det_sigma":   _get("det_sigma", 12.0, float),
        "limit_stars": _get("limit_stars", 500, int),
        "minarea":     _get("minarea", 10, int),
        "timeout_per_job_sec": _stall_timeout_sec(_get("timeout_per_job_sec", 300, int)),
        # Hot pixel rejection
        "min_fwhm":        _get("min_fwhm", 1.2, float),
        "max_ellipticity": _get("max_ellipticity", 0.6, float),
        # Warp kernel used by every anti-ring warp site. See _warp_hi_interp.
        "kernel":          kernel,
        # SASPRO_ALIGN_WORKERS_UI_V1
        # Processes the solve pass may use. 0 = Auto (resolved by
        # stacking_worker_tune.resolve_align_workers from the optimizer's
        # measurement, or from VRAM when nothing has been measured). Shared
        # with the Stacking Suite settings page, same as `kernel`.
        "workers":         _get("workers", 0, int),
    }

    return prefs


class _NoSavedSettings:
    """A settings store with nothing saved: every read returns its default.
    _align_prefs(_NoSavedSettings()) is the built-in alignment defaults,
    which the Stellar Alignment and Star Registration Reset buttons restore."""

    def value(self, key, default=None, type=None):
        return default

    def setValue(self, key, value):
        pass

# ---------- Shortcut / Headless integration ----------

STAR_ALIGN_CID = "star_alignment"

# Put this near the top (after imports is fine) — called once per run.
_NATIVE_THREAD_CAP_DONE = False
_AA_LOCK = _threading.Lock()
_CAP_DONE = False

def _cap_native_threads_once():
    global _CAP_DONE
    if _CAP_DONE:
        return
    # Env must be set before libs spin up their pools
    _os.environ.setdefault("OMP_NUM_THREADS", "1")
    _os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    _os.environ.setdefault("MKL_NUM_THREADS", "1")
    _os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
    _os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
    _os.environ.setdefault("OPENCV_OPENMP_DISABLE", "1")
    try:
        import numpy as _np
        # numpy does not expose thread cap directly; env is enough for BLAS backends
    except Exception:
        pass
    try:
        import cv2 as _cv2
        _cv2.setNumThreads(1)
    except Exception:
        pass
    _CAP_DONE = True

def _find_main_window_from_child(w):
    p = w
    while p is not None and not (hasattr(p, "doc_manager") or hasattr(p, "docman")):
        p = getattr(p, "parent", lambda: None)()
    return p

def _resolve_doc_and_sw_by_ptr(mw, doc_ptr: int):
    # Prefer helper if app exposes one
    if hasattr(mw, "_find_doc_by_id"):
        try:
            d, sw = mw._find_doc_by_id(int(doc_ptr))
            if d is not None:
                return d, sw
        except Exception:
            pass
    # Fallback: scan MDI
    try:
        for sw in mw.mdi.subWindowList():
            vw = sw.widget()
            d = getattr(vw, "document", None)
            if d is not None and id(d) == int(doc_ptr):
                return d, sw
    except Exception:
        pass
    return None, None

def _doc_from_sw(sw):
    try:
        return getattr(sw.widget(), "document", None)
    except Exception:
        return None

def _gray2d(a):
    return np.mean(a, axis=2) if a.ndim == 3 else a


def aa_find_transform_with_backoff(tgt_gray: np.ndarray, src_gray: np.ndarray):
    """
    Retry astroalign.find_transform() with progressively stricter detection,
    serializing SEP usage via _AA_LOCK; returns (transform_obj, (src_pts, tgt_pts)).
    """
    from setiastro.saspro import astroalign  # deferred: see tools/apply_import_fixes.py (astroalign)
    tgt32 = _masked(tgt_gray, _zero_ignore_mask(tgt_gray))
    src32 = _masked(src_gray, _zero_ignore_mask(src_gray))
    try:
        curr = sep.get_extract_pixstack()
        if curr < 1_500_000:
            sep.set_extract_pixstack(1_500_000)
    except Exception:
        pass

    tries = [
        dict(detection_sigma=15,  min_area=7,  max_control_points=75),
        dict(detection_sigma=25, min_area=9,  max_control_points=75),
        dict(detection_sigma=50, min_area=9,  max_control_points=75),
        dict(detection_sigma=80, min_area=11, max_control_points=75),
        dict(detection_sigma=120, min_area=11, max_control_points=75),
    ]
    last_exc = None
    for kw in tries:
        try:
            global _AA_LOCK
            with _AA_LOCK:
                return astroalign.find_transform(tgt32, src32, **kw)
        except Exception as e:
            last_exc = e
            if "internal pixel buffer full" in str(e).lower():
                try:
                    sep.set_extract_pixstack(int(sep.get_extract_pixstack() * 5))
                except Exception:
                    pass
            continue
    raise last_exc

# ---------------------------------------------------------------------
# WCS-based alignment (no stars): reproject TARGET onto the REFERENCE grid
# using each image's full WCS (SIP included), exactly like Mosaic Master's
# exact remap. Handles arbitrary scale / rotation / flip / FOV as long as
# both images carry a usable plate solve.
# ---------------------------------------------------------------------

def _coerce_to_fits_header(obj) -> "Header | None":
    """
    Normalise anything SASpro might store as "a header" into an
    astropy.io.fits.Header. Accepts a Header (passed through), a dict
    (built into cards), a FITS-serialized string (what shows up in
    metadata['wcs_header']), or None. Returns None when nothing usable
    can be built.

    Pulled out because both the WCS-building path (_wcs_from_header) and
    the view-spill writer (_write_view_to_fits) need the same tolerant
    conversion; keeping it in one place means a user whose live view only
    carries wcs_header gets the WCS preserved through both paths.
    """
    if obj is None:
        return None
    if isinstance(obj, Header):
        return obj
    if isinstance(obj, dict):
        hdr = Header()
        for k, v in obj.items():
            try:
                hdr[k] = v
            except Exception:
                pass
        return hdr if len(hdr) else None
    if isinstance(obj, (str, bytes)):
        s = obj.decode() if isinstance(obj, bytes) else obj
        s = s.strip()
        if not s:
            return None
        try:
            # Header.fromstring is strict about 80-column records; pad to
            # multiple of 80 when a stored string got trimmed on a
            # whitespace boundary.
            if "\n" not in s and len(s) % 80 != 0:
                s = s + " " * (80 - (len(s) % 80))
            return Header.fromstring(s)
        except Exception:
            try:
                # Fallback for human-formatted multi-line dumps.
                return Header.fromstring("\n".join(s.splitlines()), sep="\n")
            except Exception:
                return None
    return None


def _wcs_from_header(header):
    """Sanitize + build a usable WCS (SIP kept) or None. The header parsing
    lives in mosaic_master; import it lazily so there's no import cycle
    (mosaic_master imports qs_*/ASTROMETRY_API_URL back from here).

    Accepts an astropy.io.fits.Header, a dict of card name → value, or a
    raw FITS header string (what SASpro stores under meta['wcs_header']).
    All of those get normalised to Header first via _coerce_to_fits_header
    so get_wcs_from_header sees the shape it expects — the previous version
    silently returned None for the string form, which is why a view with a
    plate solve stored only under 'wcs_header' surfaced as "no WCS".
    """
    hdr = _coerce_to_fits_header(header)
    if hdr is None:
        return None
    try:
        from setiastro.saspro.mosaic_master import get_wcs_from_header
    except Exception:
        return None
    try:
        return get_wcs_from_header(hdr)
    except Exception:
        return None


def _doc_header_or_wcs(doc) -> "object | None":
    """
    Pull a usable FITS header off a SASpro document, checking every key
    the codebase has been seen to use. Returns None if nothing resembling
    a header is on the doc.

    Keys tried, in priority order:
      - metadata['original_header']   (the full FITS header, preferred)
      - metadata['header']            (older naming)
      - metadata['fits_header']       (even older naming)
      - metadata['wcs_header']        (WCS-only slice, what dumping shows
                                       on live SASpro views — valid for
                                       WCS-based tooling even though it
                                       drops the imaging cards)
      - doc.header / doc.fits_header  (attribute fallback — some doc
                                       implementations attach the header
                                       directly rather than through meta)

    This matches StellarAlignmentDialog._doc_header's intent but extends
    it with 'wcs_header' and the attribute fallbacks, which the WCS
    registration path needs — views carrying only wcs_header previously
    looked like "no plate solve".
    """
    if doc is None:
        return None
    try:
        meta = (doc.get_metadata() if hasattr(doc, "get_metadata")
                and callable(doc.get_metadata)
                else getattr(doc, "metadata", {}) or {})
    except Exception:
        meta = {}
    if isinstance(meta, dict):
        for k in ("original_header", "header", "fits_header", "wcs_header"):
            v = meta.get(k)
            if v:
                return v
    # Attribute-level fallback — some doc shapes carry the header directly.
    for attr in ("header", "fits_header", "original_header"):
        v = getattr(doc, attr, None)
        if v:
            return v
    return None


def _wcs_align_footprint_bbox(tgt_shape, tgt_wcs, ref_wcs, out_shape, pad=16, n=96):
    """Bounding box (x0,y0,x1,y1) of the target inside the reference grid.
    Target-boundary pixels -> world (forward SIP) -> reference pixels."""
    H, W = int(out_shape[0]), int(out_shape[1])
    h, w = int(tgt_shape[0]), int(tgt_shape[1])
    xs = np.linspace(0, w - 1, n); ys = np.linspace(0, h - 1, n)
    px = np.concatenate([xs, xs, np.zeros(n), np.full(n, w - 1)])
    py = np.concatenate([np.zeros(n), np.full(n, h - 1), ys, ys])
    try:
        ra, dec = tgt_wcs.all_pix2world(px, py, 0)   # forward SIP: exact
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            dx, dy = ref_wcs.all_world2pix(ra, dec, 0)
    except Exception:
        return (0, 0, W, H)
    good = np.isfinite(dx) & np.isfinite(dy)
    if not good.any():
        return None
    x0 = max(0, int(np.floor(dx[good].min())) - pad)
    y0 = max(0, int(np.floor(dy[good].min())) - pad)
    x1 = min(W, int(np.ceil(dx[good].max())) + pad + 1)
    y1 = min(H, int(np.ceil(dy[good].max())) + pad + 1)
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0, x1, y1)


def _wcs_pix_chain(ref_pix2world, tgt_wcs, xp, yp, tol_deg):
    """Exact reference-pixel -> target-pixel map for flat float64 arrays.

    Reference pixel -> world via `ref_pix2world` (a bound method such as
    ref_wcs.all_pix2world, or wcs_pix2world for a linear canvas) -> target
    pixel (astropy's iterative SIP inverse), then a forward round trip on the
    target WCS to catch diverged inverse solves. Returns (sx, sy, bad); bad
    marks non-finite results and round-trip errors above tol_deg.

    quiet=True: astropy otherwise RAISES NoConvergence (not a warning) when
    any point diverges, e.g. a high-order SIP from another solver in the
    corners of a canvas box, which killed the whole build. Quiet, diverged
    points come back finite but wrong, and the round trip flags them.
    """
    ra, dec = ref_pix2world(xp, yp, 0)
    sx, sy = tgt_wcs.all_world2pix(ra, dec, 0, quiet=True)
    fin = np.isfinite(sx) & np.isfinite(sy)
    ra2, dec2 = tgt_wcs.all_pix2world(np.where(fin, sx, 0.0),
                                      np.where(fin, sy, 0.0), 0)
    dra = ((ra2 - ra + 180.0) % 360.0 - 180.0) * np.cos(np.radians(dec))
    err = np.hypot(dra, dec2 - dec)
    bad = ~fin | ~np.isfinite(err) | (err > tol_deg)
    return sx, sy, bad


# The ref->target pixel map is TAN + low-order SIP composed twice: smooth over
# hundreds of pixels. Solving it exactly at every pixel (three astropy
# transforms, one of them iterative) was ~30 s of a 31 MP frame. Solving it on
# a node grid and interpolating reproduces it to ~1e-10 px on a real solve
# (LBN_531 TAN-SIP vs a shifted/rotated/re-distorted target), well inside
# cv2.remap's own 1/32 px coordinate quantisation, in ~0.05 s.
_WCS_GRID_STEP = 32        # px between exactly-solved map nodes
_WCS_GRID_TOL_PX = 1e-3    # max interpolation error accepted at a cell centre


def _catmull_rom_matrix(coords, origin, step):
    """Catmull-Rom weights for evaluating a node grid at `coords`.

    Node j sits at origin + (j - 1) * step, so the pixel at pos = (x -
    origin) / step lies in cell i = floor(pos) and reads nodes i .. i+3.
    Returns (M, cell, lo): M is (len(coords), n) with column c standing for
    node lo + c, and cell is each coordinate's cell index.
    """
    pos = (np.asarray(coords, np.float64) - origin) / step
    cell = np.floor(pos).astype(np.intp)
    t = pos - cell
    t2 = t * t
    t3 = t2 * t
    w = ((-t3 + 2.0 * t2 - t) * 0.5,
         (3.0 * t3 - 5.0 * t2 + 2.0) * 0.5,
         (-3.0 * t3 + 4.0 * t2 + t) * 0.5,
         (t3 - t2) * 0.5)
    lo = int(cell.min())
    M = np.zeros((cell.size, int(cell.max()) - lo + 4), np.float64)
    rows = np.arange(cell.size)
    for k in range(4):
        M[rows, cell - lo + k] = w[k]
    return M, cell, lo


def _wcs_grid_map(ref_pix2world, tgt_wcs, box, tol_deg, step=_WCS_GRID_STEP):
    """Solve the exact pixel chain (_wcs_pix_chain) on a node grid covering
    `box` = (x0, y0, x1, y1) in reference pixels.

    A cell is flagged for exact per-pixel solving when any of the 4x4 nodes
    it interpolates from failed the chain (non-finite / round trip), or when
    the interpolated map misses the exact chain by more than _WCS_GRID_TOL_PX
    at the cell centre. Everything else is interpolated.
    """
    bx0, by0, bx1, by1 = box
    ncx = (bx1 - 1 - bx0) // step + 1
    ncy = (by1 - 1 - by0) // step + 1
    gx = bx0 + step * np.arange(-1, ncx + 2, dtype=np.float64)
    gy = by0 + step * np.arange(-1, ncy + 2, dtype=np.float64)
    GX, GY = np.meshgrid(gx, gy)
    sx, sy, nbad = _wcs_pix_chain(ref_pix2world, tgt_wcs, GX.ravel(), GY.ravel(), tol_deg)
    # Bad nodes are zeroed so they cannot spread NaN through the matrix
    # products; every cell that reads one is solved exactly anyway.
    NX = np.where(nbad, 0.0, sx).reshape(GX.shape)
    NY = np.where(nbad, 0.0, sy).reshape(GX.shape)
    nbad = nbad.reshape(GX.shape)

    cell_bad = np.zeros((ncy, ncx), bool)
    for a in range(4):
        for b in range(4):
            cell_bad |= nbad[a:a + ncy, b:b + ncx]

    cx = bx0 + step * (np.arange(ncx) + 0.5)
    cy = by0 + step * (np.arange(ncy) + 0.5)
    CX, CY = np.meshgrid(cx, cy)
    ex, ey, cbad = _wcs_pix_chain(ref_pix2world, tgt_wcs, CX.ravel(), CY.ravel(), tol_deg)
    Wx, _, lox = _catmull_rom_matrix(cx, bx0, step)
    Wy, _, loy = _catmull_rom_matrix(cy, by0, step)
    blk = (slice(loy, loy + Wy.shape[1]), slice(lox, lox + Wx.shape[1]))
    err = np.hypot(Wy @ NX[blk] @ Wx.T - ex.reshape(CX.shape),
                   Wy @ NY[blk] @ Wx.T - ey.reshape(CX.shape))
    ok_err = np.isfinite(err) & ~cell_bad & ~cbad.reshape(CX.shape)
    max_err = float(err[ok_err].max()) if ok_err.any() else 0.0
    cell_bad |= cbad.reshape(CX.shape) | ~np.isfinite(err) | (err > _WCS_GRID_TOL_PX)
    return {"NX": NX, "NY": NY, "cell_bad": cell_bad, "step": step,
            "origin": (bx0, by0), "n_nodes": int(GX.size), "max_err": max_err}


def _wcs_grid_tile(grid, x0, x1, y0, y1):
    """Interpolated float64 maps for output tile [y0:y1, x0:x1], plus the
    mask of pixels whose cell must be solved exactly instead."""
    step = grid["step"]
    ox, oy = grid["origin"]
    Wx, cellx, lox = _catmull_rom_matrix(np.arange(x0, x1), ox, step)
    Wy, celly, loy = _catmull_rom_matrix(np.arange(y0, y1), oy, step)
    blk = (slice(loy, loy + Wy.shape[1]), slice(lox, lox + Wx.shape[1]))
    mx = Wy @ grid["NX"][blk] @ Wx.T
    my = Wy @ grid["NY"][blk] @ Wx.T
    exact = grid["cell_bad"][celly[:, None], cellx[None, :]]
    return mx, my, exact


def wcs_reproject_align(tgt_img, tgt_wcs, ref_wcs, out_shape,
                        tile=512, progress_cb=None, log=None):
    """
    Resample tgt_img onto the reference pixel grid so output pixel (x,y) sees
    the same sky as reference pixel (x,y). Inverse mapping, tiled, footprint-
    limited, with a forward round-trip check to drop diverged SIP solves.
    The map is solved exactly on a node grid and interpolated in between
    (see _wcs_grid_map); cells that fail its self-check are solved per pixel.

    tgt_img   : HxW or HxWxC float
    tgt_wcs   : WCS of tgt_img (SIP kept)
    ref_wcs   : WCS defining the OUTPUT grid (the reference image's own WCS)
    out_shape : (H, W) of the reference image
    Returns float32 (H, W[,C]).
    """
    _log = log or (lambda *_a, **_k: None)

    H, W = int(out_shape[0]), int(out_shape[1])
    is_color = (tgt_img.ndim == 3)
    nch = tgt_img.shape[2] if is_color else 1
    sh, sw = tgt_img.shape[:2]
    src = np.ascontiguousarray(tgt_img.astype(np.float32, copy=False))
    # Colour (<=4 channels) is remapped as ONE HWC call per tile, so
    # _warp_antiring builds its star mask from the brightest channel. The old
    # per-channel loop masked each channel on its own -- a star bright only in
    # Ha went unmasked in G/B (see _warp_antiring's PER-CHANNEL CALL BUG) --
    # and passed cv2 src[..., c], a strided view that cv2 copied WHOLE on every
    # call: 720 full-channel copies on a 31 MP RGB frame, ~52 s of 92 s.
    # >4 channels need the per-channel path; give it contiguous planes.
    planes = ([np.ascontiguousarray(src[..., c]) for c in range(nch)]
              if is_color and nch > 4 else None)

    dst = (np.zeros((H, W, nch), np.float32) if is_color
           else np.zeros((H, W), np.float32))

    box = _wcs_align_footprint_bbox(tgt_img.shape, tgt_wcs, ref_wcs, (H, W))
    if box is None:
        _log("[WCS-align] target footprint falls outside the reference frame.")
        return dst
    bx0, by0, bx1, by1 = box
    frac = ((bx1 - bx0) * (by1 - by0)) / float(max(1, W * H))
    _log(f"[WCS-align] footprint x[{bx0}:{bx1}] y[{by0}:{by1}] "
         f"({frac * 100:.1f}% of reference)")

    try:
        from astropy.wcs.utils import proj_plane_pixel_scales
        scale_deg = float(np.mean(proj_plane_pixel_scales(tgt_wcs)))
    except Exception:
        scale_deg = 1.0 / 3600.0
    tol_deg = 0.25 * scale_deg

    rejected = 0
    n_tiles = (max(1, -(-(by1 - by0) // tile)) *
               max(1, -(-(bx1 - bx0) // tile)))
    done_tiles = 0

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*all_world2pix.*")
        warnings.filterwarnings("ignore", message=".*failed to converge.*")

        try:
            grid = _wcs_grid_map(ref_wcs.all_pix2world, tgt_wcs, box, tol_deg)
            _log(f"[WCS-align] map grid {grid['step']}px: {grid['n_nodes']} nodes, "
                 f"max cell-centre error {grid['max_err']:.1e} px, "
                 f"{int(grid['cell_bad'].sum())}/{grid['cell_bad'].size} cells "
                 f"solved per pixel")
        except Exception as e:
            # Same per-pixel solve as before the grid existed.
            _log(f"[WCS-align] map grid unavailable ({e}); solving every pixel.")
            grid = None

        for y0 in range(by0, by1, tile):
            y1 = min(y0 + tile, by1); hh = y1 - y0
            ys = np.arange(y0, y1, dtype=np.float64)[:, None]
            for x0 in range(bx0, bx1, tile):
                x1 = min(x0 + tile, bx1); ww = x1 - x0
                xs = np.arange(x0, x1, dtype=np.float64)[None, :]

                rt_bad = np.zeros((hh, ww), bool)
                if grid is not None:
                    mx64, my64, exact = _wcs_grid_tile(grid, x0, x1, y0, y1)
                else:
                    mx64 = np.empty((hh, ww), np.float64)
                    my64 = np.empty((hh, ww), np.float64)
                    exact = np.ones((hh, ww), bool)
                if exact.any():
                    sx, sy, rtb = _wcs_pix_chain(
                        ref_wcs.all_pix2world, tgt_wcs,
                        np.broadcast_to(xs, (hh, ww))[exact],
                        np.broadcast_to(ys, (hh, ww))[exact], tol_deg)
                    mx64[exact] = sx
                    my64[exact] = sy
                    rt_bad[exact] = rtb

                mapx = mx64.astype(np.float32)
                mapy = my64.astype(np.float32)

                bad = ~(np.isfinite(mapx) & np.isfinite(mapy))
                bad |= (mapx < -1.0) | (mapx > sw) | (mapy < -1.0) | (mapy > sh)
                bad |= rt_bad

                if bad.any():
                    rejected += int(bad.sum())
                    mapx = np.where(bad, np.float32(-1.0), mapx)
                    mapy = np.where(bad, np.float32(-1.0), mapy)

                if is_color and nch <= 4:
                    # cv2 drops a single channel's axis; reshape puts it back.
                    dst[y0:y1, x0:x1] = _warp_antiring(
                        lambda: cv2.remap(
                            src, mapx, mapy,
                            interpolation=cv2.INTER_LANCZOS4,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=0.0),
                        lambda: cv2.remap(
                            src, mapx, mapy,
                            interpolation=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=0.0),
                    ).reshape(hh, ww, nch)
                elif is_color:
                    dst[y0:y1, x0:x1] = _warp_hwc_antiring(
                        nch,
                        lambda c: cv2.remap(
                            planes[c], mapx, mapy,
                            interpolation=cv2.INTER_LANCZOS4,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=0.0),
                        lambda c: cv2.remap(
                            planes[c], mapx, mapy,
                            interpolation=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=0.0))
                else:
                    dst[y0:y1, x0:x1] = _warp_antiring(
                        lambda: cv2.remap(
                            src, mapx, mapy,
                            interpolation=cv2.INTER_LANCZOS4,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=0.0),
                        lambda: cv2.remap(
                            src, mapx, mapy,
                            interpolation=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=0.0))

                done_tiles += 1
                if progress_cb is not None and (done_tiles % 8) == 0:
                    progress_cb(done_tiles / max(1, n_tiles))

    if rejected:
        tot = (bx1 - bx0) * (by1 - by0)
        _log(f"[WCS-align] rejected {rejected}/{tot} mapped pixels "
             f"({100.0 * rejected / max(1, tot):.1f}% of footprint)")
    return dst

def _warp_like_ref(target_img: np.ndarray, M_2x3: np.ndarray, ref_shape_hw: tuple[int,int]) -> np.ndarray:
    H, W = ref_shape_hw
    def _wa(ch, flags):
        return cv2.warpAffine(ch, M_2x3, (W, H),
                              flags=flags, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    if target_img.ndim == 2:
        if not target_img.flags['C_CONTIGUOUS']:
            target_img = np.ascontiguousarray(target_img)
        return _warp_antiring(lambda: _wa(target_img, cv2.INTER_LANCZOS4),
                              lambda: _wa(target_img, cv2.INTER_LINEAR))

    # RGB/BGR (<=4 ch): warpAffine handles n-channel natively, and cv2 dilate/erode
    # inside _warp_antiring operate per-channel, so the envelope clamp is correct.
    C = target_img.shape[2]
    if C <= 4:
        if not target_img.flags['C_CONTIGUOUS']:
            target_img = np.ascontiguousarray(target_img)
        return _warp_antiring(lambda: _wa(target_img, cv2.INTER_LANCZOS4),
                              lambda: _wa(target_img, cv2.INTER_LINEAR))

    # Fallback for >4 channels (warpAffine can't do them natively) — per-
    # channel loop with a shared cross-channel star mask (see
    # _warp_hwc_antiring; replaces the old per-channel _warp_antiring stack
    # whose per-channel mask missed narrowband stars in the dim channels).
    return _warp_hwc_antiring(
        C,
        lambda c: _wa(np.ascontiguousarray(target_img[..., c]), cv2.INTER_LANCZOS4),
        lambda c: _wa(np.ascontiguousarray(target_img[..., c]), cv2.INTER_LINEAR),
    )

def run_star_alignment_headless(mw, target_sw, preset: dict) -> bool:
    """
    Headless align the TARGET view (target_sw) to a chosen REFERENCE, as per preset.
    Preset schema (all optional except a reference):
      {
        "reference": {"type":"view_ptr","doc_ptr":123456}
                     | {"type":"view_name","name":"Some View"}
                     | {"type":"active"}
                     | {"type":"file","path":"/abs/path/file.fit"}
        "overwrite": false,          # False => create new view
        "downsample": 2,             # 1,2,3,... speed vs precision
        "title_suffix": "Aligned",   # appended to new view title (if creating)
      }
    """
    try:
        # ---------- resolve target doc & image ----------
        target_doc = _doc_from_sw(target_sw) if target_sw else None
        if target_doc is None or getattr(target_doc, "image", None) is None:
            return False
        tgt_img = np.ascontiguousarray(np.asarray(target_doc.image, dtype=np.float32))

        # ---------- resolve reference image ----------
        ref_spec = (preset or {}).get("reference", {"type": "active"})
        ref_type = (ref_spec or {}).get("type", "active")
        ref_img = None
        ref_name = "Reference"

        if ref_type == "view_ptr":
            doc_ptr = int(ref_spec.get("doc_ptr", 0))
            ref_doc, _ = _resolve_doc_and_sw_by_ptr(mw, doc_ptr)
            if ref_doc is None or getattr(ref_doc, "image", None) is None:
                raise RuntimeError("reference view_ptr not found or has no image")
            ref_img = np.ascontiguousarray(np.asarray(ref_doc.image, dtype=np.float32))
            # nice name
            try:
                ref_name = ref_doc.display_name() if callable(getattr(ref_doc, "display_name", None)) else (getattr(ref_doc, "title", None) or "Reference")
            except Exception:
                pass

        elif ref_type == "view_name":
            wanted = str(ref_spec.get("name", "")).strip().lower()
            if not wanted:
                raise RuntimeError("reference view_name missing 'name'")
            ref_doc = None
            if hasattr(mw, "mdi"):
                for sw in mw.mdi.subWindowList():
                    d = getattr(sw.widget(), "document", None)
                    if d is None: continue
                    t = ""
                    try:
                        t = d.display_name() if callable(getattr(d, "display_name", None)) else getattr(d, "title", "") or ""
                    except Exception:
                        pass
                    if str(t).strip().lower() == wanted:
                        ref_doc = d; break
            if ref_doc is None or getattr(ref_doc, "image", None) is None:
                raise RuntimeError(f"reference view_name '{wanted}' not found")
            ref_img = np.ascontiguousarray(np.asarray(ref_doc.image, dtype=np.float32))
            ref_name = wanted

        elif ref_type == "file":
            p = ref_spec.get("path")
            if not p or not os.path.exists(p):
                raise RuntimeError("reference file does not exist")
            ref_img, _, _, _ = load_image(p)
            if ref_img is None:
                raise RuntimeError("failed to load reference file")
            ref_name = os.path.basename(p)

        else:  # "active"
            # fall back to the app’s active view
            act_doc = target_doc
            if act_doc is None:
                return False
            ref_img = np.ascontiguousarray(np.asarray(act_doc.image, dtype=np.float32))
            try:
                ref_name = act_doc.display_name() if callable(getattr(act_doc, "display_name", None)) else (getattr(act_doc, "title", None) or "Reference")
            except Exception:
                pass

        # ---------- downsample (optional) ----------
        #ds = int(max(1, (preset or {}).get("downsample", 2)))
        ref_gray = _gray2d(ref_img)
        tgt_gray = _gray2d(tgt_img)
        #if ds > 1:
        #    new_hw_ref = (max(1, ref_gray.shape[1] // ds), max(1, ref_gray.shape[0] // ds))
        #    new_hw_tgt = (max(1, tgt_gray.shape[1] // ds), max(1, tgt_gray.shape[0] // ds))
        #    ref_small = cv2.resize(ref_gray, new_hw_ref, interpolation=cv2.INTER_AREA)
        #    tgt_small = cv2.resize(tgt_gray, new_hw_tgt, interpolation=cv2.INTER_AREA)
        #else:
        #    ref_small, tgt_small = ref_gray, tgt_gray
        ref_small, tgt_small = ref_gray, tgt_gray
        # ---------- find transform ----------
        transform_obj, _pts = aa_find_transform_with_backoff(tgt_small, ref_small)
        M2 = np.array(transform_obj.params[0:2, :], dtype=np.float64)  # keep full precision
        #if ds > 1:
        #    M2 = M2.copy()
        #    M2[0, 2] *= ds
        #    M2[1, 2] *= ds

        # Meridian-flip pre-rotate (headless path).
        # If the solve reports a rotation in the 180° window OR a
        # translation large enough (|tx|>frac*W AND |ty|>frac*H) that it
        # can only be explained by a point reflection in the canvas,
        # physically rotate the target buffers with np.rot90(..., 2)
        # (bit-exact) and redo the solve. The downstream warp then only
        # resamples a sub-pixel residual instead of a full 180° rotation,
        # which is where the per-frame PSF drift on flipped stacks comes
        # from. src_shape of the TARGET (what we're warping) is what the
        # test needs; tgt_gray.shape = target source canvas.
        if _is_near_180(M2, src_shape=tgt_gray.shape[:2]):
            tgt_img = np.ascontiguousarray(tgt_img[::-1, ::-1]) if tgt_img.ndim == 2 \
                        else np.ascontiguousarray(tgt_img[::-1, ::-1, :])
            tgt_gray = np.ascontiguousarray(tgt_gray[::-1, ::-1])
            tgt_small = tgt_gray
            transform_obj, _pts = aa_find_transform_with_backoff(tgt_small, ref_small)
            M2 = np.array(transform_obj.params[0:2, :], dtype=np.float64)

        # ---------- warp target like reference size ----------
        ref_h, ref_w = ref_gray.shape[:2]
        aligned = _warp_like_ref(tgt_img, M2, (ref_h, ref_w)).astype(np.float32, copy=False)

        # ---------- overwrite or create new ----------
        overwrite = bool((preset or {}).get("overwrite", False))
        if overwrite:
            # push pixels into target doc
            if hasattr(target_doc, "set_image"):
                target_doc.set_image(aligned, step_name=f"Star Alignment → {ref_name}")
            else:
                target_doc.image = aligned
            # nudge UI
            try:
                if hasattr(target_doc, "changed"):
                    target_doc.changed.emit()
            except Exception:
                pass
        else:
            dm = getattr(mw, "docman", None) or getattr(mw, "doc_manager", None)
            if dm is None:
                raise RuntimeError("document manager not available to create a new view")
            base_title = getattr(target_doc, "display_name", None)
            base = base_title() if callable(base_title) else (base_title or "Image")
            suffix = str((preset or {}).get("title_suffix", "Aligned"))
            title = f"{base} [{suffix} → {ref_name}]"
            meta = {
                "step_name": "Star Alignment",
                "description": f"Aligned to {ref_name}",
                "is_mono": bool(aligned.ndim == 2 or (aligned.ndim == 3 and aligned.shape[2] == 1)),
            }
            newdoc = dm.open_array(aligned, metadata=meta, title=title)
            if hasattr(mw, "_spawn_subwindow_for"):
                mw._spawn_subwindow_for(newdoc)

        return True

    except Exception as e:
        # You can log here if you like
        print(f"[StarAlign headless] error: {e}")
        return False

def compute_pairs_astroalign(source_img: np.ndarray, reference_img: np.ndarray):
    """
    Lock astroalign, return (transform_obj, src_pts(float32), tgt_pts(float32)).
    """
    # Ensure contiguous arrays for astroalign/sep
    from setiastro.saspro import astroalign  # deferred: see tools/apply_import_fixes.py (astroalign)
    source_img = np.ascontiguousarray(source_img)
    reference_img = np.ascontiguousarray(reference_img)

    global _AA_LOCK
    with _AA_LOCK:
        transform_obj, (src_pts, tgt_pts) = astroalign.find_transform(source_img, reference_img)
    return transform_obj, np.asarray(src_pts, np.float32), np.asarray(tgt_pts, np.float32)


def handle_shortcut(payload: dict, mw, target_sw) -> bool:
    """
    Entry point for MainWindow._handle_command_drop.
    Returns True if this module handled the payload.
    """
    try:
        cmd = (payload or {}).get("command_id", "")
        if cmd != STAR_ALIGN_CID:
            return False
        preset = (payload or {}).get("preset", {}) or {}
        return run_star_alignment_headless(mw, target_sw, preset)
    except Exception as e:
        print(f"[StarAlign shortcut] {e}")
        return False

def _fmt_doc_title(doc, widget=None) -> str:
    """
    Best-effort human title for a document/view.
    - calls display_name()/displayName() if callable
    - falls back to widget.windowTitle(), doc.title/name, basename(path)
    """
    # 1) callable attributes
    for attr in ("display_name", "displayName", "title", "name"):
        val = getattr(doc, attr, None)
        if callable(val):
            try:
                s = val()
                if s: return str(s)
            except Exception:
                pass
        elif isinstance(val, (str, bytes)):
            s = val.decode() if isinstance(val, bytes) else val
            if s: return s

    # 2) widget/window title
    if widget is not None and hasattr(widget, "windowTitle"):
        try:
            s = widget.windowTitle()
            if s: return str(s)
        except Exception:
            pass

    # 3) path-ish
    for attr in ("path", "file_path", "filepath", "filename"):
        p = getattr(doc, attr, None)
        if isinstance(p, str) and p:
            return os.path.basename(p)

    return "Untitled"


def _list_open_docs_fallback(parent) -> list[tuple[str, object]]:
    """Fallback when parent._list_open_docs isn't available."""
    items = []
    mdi = getattr(parent, "mdi", None)
    if mdi and hasattr(mdi, "subWindowList"):
        for sub in mdi.subWindowList():
            try:
                w = sub.widget()
                doc = getattr(w, "document", None) or getattr(w, "doc", None)
                if doc is None:
                    continue
                title = _fmt_doc_title(doc, widget=w)
                items.append((title, doc))
            except Exception:
                pass
    return items

def _doc_image(doc):
    """Best-effort to fetch numpy image from a doc."""
    if doc is None:
        return None
    img = getattr(doc, "image", None)
    if img is None and hasattr(doc, "get_image"):
        try: img = doc.get_image()
        except Exception: img = None
    return img


_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _safe_filename_base(name: str) -> str:
    """
    Reduce a display name to a safe filesystem basename (no extension).
    Collapses runs of unusual characters to a single underscore, trims
    leading/trailing dots & underscores, and falls back to "view" if the
    result is empty. Used when spilling views to temp FITS so the output
    filename stays recognisably tied to the view name.
    """
    if not name:
        return "view"
    s = _SAFE_NAME_RE.sub("_", str(name)).strip("._")
    return s or "view"


# Extensions the registration workers can open directly. Everything the Add
# Files dialog offers beyond this list -- TIFF, PNG, JPEG, XISF -- has to be
# converted to a temp FITS first; see _spill_file_to_fits.
_WORKER_FITS_EXTS = (".fit", ".fits", ".fts", ".fz",
                     ".fit.gz", ".fits.gz", ".fts.gz")


def _is_worker_readable_fits(path: str) -> bool:
    """True when the registration workers can read this file as-is.

    They open inputs with fits.open, so anything else arrives as
    "No SIMPLE card found" and is reported as an alignment failure.
    """
    return str(path).lower().endswith(_WORKER_FITS_EXTS)


def _read_aligned_fits(path: str) -> tuple[np.ndarray, "Header | None"]:
    """
    Read an aligned FITS the worker wrote so we can route it back into a
    SASpro document, as (H, W) / (H, W, C) float32 plus the header (WCS,
    filter, etc.) so overwritten / newly-opened docs keep that metadata.

    Delegates to load_image rather than reading hdul[0].data raw, because
    the two registration methods do NOT write the same channel layout:

      * stellar  -> finalises through legacy save_image, which writes the
                    FITS-standard (C, H, W) for colour
      * wcs      -> writes its in-memory (H, W, C) straight out

    Reading raw therefore handed a document a (3, H, W) array for every
    colour frame the stellar path produced; SASpro read that as a 3-row
    image with W channels. load_image is the single place in SASpro that
    already resolves both layouts -- along with the NAXIS squeeze,
    uint8/uint16 scaling and the ROWORDER flip -- so routing through it
    keeps "HWC in memory, agnostic on read" true here instead of keeping
    a second, divergent copy of the layout rules in this module.
    """
    img, hdr, _bit_depth, _is_mono = load_image(path)
    if img is None:
        raise RuntimeError(f"FITS at {path} could not be read as an image")
    return np.asarray(img, dtype=np.float32), hdr


def _apply_aligned_to_doc(doc, aligned_img: np.ndarray,
                          aligned_hdr: "Header | None") -> None:
    """
    Overwrite a doc's pixels with the aligned result and nudge its
    metadata so WCS/filter stay in sync. Prefers doc.set_image() (which
    gives SASpro a hook for undo and change notification); falls back to
    direct attribute assignment the way _push_image_to_active_view does.
    """
    if hasattr(doc, "set_image"):
        try:
            # Pass a step_name so the history tracks what happened.
            doc.set_image(aligned_img, step_name="Star Registration")
        except TypeError:
            doc.set_image(aligned_img)
    else:
        doc.image = aligned_img

    # Merge header into doc.metadata['original_header'] when the doc holds
    # a dict-shaped metadata (SASpro convention). Don't invent one — a doc
    # that doesn't carry metadata stays as-is.
    md = getattr(doc, "metadata", None)
    if isinstance(md, dict) and aligned_hdr is not None:
        md["original_header"] = aligned_hdr
        md["step_name"] = "Star Registration"

    # Nudge any observers watching the doc.
    try:
        if hasattr(doc, "changed"):
            doc.changed.emit()
    except Exception:
        pass


def _open_aligned_as_new_doc(parent_window, dm,
                             aligned_img: np.ndarray,
                             aligned_hdr: "Header | None",
                             source_title: str) -> None:
    """
    Create a new SASpro document for the aligned result, using the same
    pattern the stellar-alignment headless path uses: dm.open_array +
    parent._spawn_subwindow_for.
    """
    title = f"{source_title} [Registered]"
    meta = {
        "step_name": "Star Registration",
        "description": f"Aligned from view: {source_title}",
        "is_mono": bool(aligned_img.ndim == 2 or
                        (aligned_img.ndim == 3 and aligned_img.shape[2] == 1)),
    }
    if aligned_hdr is not None:
        meta["original_header"] = aligned_hdr
    newdoc = dm.open_array(aligned_img, metadata=meta, title=title)
    if parent_window is not None and hasattr(parent_window, "_spawn_subwindow_for"):
        try:
            parent_window._spawn_subwindow_for(newdoc)
        except Exception:
            pass


def _write_view_to_fits(doc, img, out_path: str) -> None:
    """
    Write a view's in-memory image to a FITS file for the registration
    workers to read. Preserves the original header when the doc carries
    one (so WCS, filter, exposure etc. survive into the aligned output)
    and normalises the pixel layout to what astroalign/the solve path
    expects (mono: HxW; RGB: HxWxC, native astropy order).

    This runs on the GUI thread briefly — intentional: the thread/worker
    processes only consume paths, so the spill has to happen before the
    thread starts. For typical frame sizes the write is well under a
    second; for very large stacks it's a few seconds and the progress
    label already says "Status: Running…" by then.
    """
    arr = np.asarray(img)
    if arr.dtype == np.uint16:
        arr = arr.astype(np.float32) / 65535.0
    elif arr.dtype == np.uint8:
        arr = arr.astype(np.float32) / 255.0
    elif arr.dtype != np.float32:
        arr = arr.astype(np.float32, copy=False)

    # Preserve whatever header the doc carries so downstream WCS lookups
    # work on the aligned output. Uses the same multi-key resolver the
    # WCS registration path uses — original_header → header → fits_header
    # → wcs_header (as a string) → attribute fallback. Converts non-Header
    # shapes to Header via _coerce_to_fits_header. Previously only
    # original_header was tried; views whose plate solve was stored as the
    # 'wcs_header' string lost their WCS at spill time, making the
    # downstream WCS registration refuse the target.
    hdr = None
    try:
        raw_hdr = _doc_header_or_wcs(doc)
        hdr = _coerce_to_fits_header(raw_hdr)
    except Exception:
        hdr = None
    hdr = _top_down_header_for_spill(hdr)

    hdu = fits.PrimaryHDU(data=arr, header=hdr)
    # overwrite=True so a stale spill from a crashed previous run can't
    # block this write.
    hdu.writeto(out_path, overwrite=True)


# ---------------------------------------------------------------------------
# Row order of the files the Star Registration window hands its threads
# ---------------------------------------------------------------------------
# load_image turns a BOTTOM-UP FITS top-down (image_manager._apply_roworder_flip:
# ROWORDER='BOTTOM-UP', or no ROWORDER and a Siril/IRIS writer stamp). The
# Stellar thread loads its REFERENCE that way, but its workers read every
# TARGET raw (see _hwc_from_fits_data), so a bottom-up target was matched
# upside down against a top-down reference. The workers are shared with the
# Stacking Suite and Dither Analysis, whose inputs are SASpro's own top-down
# intermediates, so the window fixes this on its side: a bottom-up FITS target
# goes to the workers as a top-down temp copy (_write_top_down_copy), and a
# temp FITS of pixels already top-down in memory never carries a header that
# would make load_image flip it again (_top_down_header_for_spill).

_ROWORDER_PROBE = np.array([[0.0], [1.0]], dtype=np.float32)


def _header_loads_flipped(hdr) -> bool:
    """Would load_image flip a FITS with this header? Asked, not reimplemented.

    Runs the real _apply_roworder_flip over a two-row sentinel (the same probe
    as blink_fast_read._needs_vertical_flip), so the ROWORDER rule and the
    Siril/IRIS writer-stamp inference stay in image_manager alone.
    """
    if not isinstance(hdr, Header):
        return False
    try:
        probe, _ = _apply_roworder_flip(_ROWORDER_PROBE.copy(), hdr.copy())
        return bool(probe[0, 0] == 1.0)
    except Exception:
        return False


def _top_down_header_for_spill(hdr):
    """The header to write beside pixels that are already top-down.

    A document's image is top-down in memory whatever its file was. If its
    header still says BOTTOM-UP -- or has no ROWORDER and a Siril stamp --
    load_image would flip the temp file on the way back in: the WCS methods
    read targets that way, the Stellar method reads its reference that way,
    and aligned results are read back that way. Retag those as TOP-DOWN.
    Every other header is returned unchanged (same object).
    """
    if not _header_loads_flipped(hdr):
        return hdr
    out = hdr.copy()
    out["ROWORDER"] = ("TOP-DOWN", "Row order of the pixels in this file")
    return out


def _fits_loads_flipped(path: str) -> bool:
    """True when load_image would flip this FITS file and the registration
    workers, which read hdul[0] raw, would not."""
    try:
        with fits.open(path, memmap=True) as hdul:
            hdr = hdul[0].header
            if int(hdr.get("NAXIS", 0) or 0) < 2:
                return False        # no image in the primary HDU: workers can't read it anyway
            return _header_loads_flipped(hdr)
    except Exception:
        return False


def _write_top_down_copy(src_path: str, out_path: str) -> bool:
    """Write a BOTTOM-UP FITS as the top-down file load_image would make of it.

    The pixels keep the dtype and values the workers would have read from the
    source (raw, with only astropy's BZERO/BSCALE scaling), in the same
    channel layout, with the rows reversed along the axis load_image reverses.
    The header gets exactly load_image's treatment: WCS flipped and ROWORDER
    set to TOP-DOWN with the comment that lets a later document save write it
    back BOTTOM-UP. So the workers, the reference loader and anything reading
    the aligned output all see the same orientation as SASpro's own viewer.

    Returns False when the source has no image the workers could use.
    """
    with _open_frame_fits(src_path) as hdul:
        raw = hdul[0].data
        if raw is None:
            return False
        data = np.array(raw, copy=True)
        hdr = hdul[0].header.copy()

    # Same layout rule as _hwc_from_fits_data / load_image: squeeze, then a
    # leading 3 with both other axes > 1 is channels-first.
    a = np.squeeze(data) if data.ndim > 2 else data
    if a.ndim == 2:
        h_axis = 0
    elif a.ndim == 3 and a.shape[0] == 3 and a.shape[1] > 1 and a.shape[2] > 1:
        h_axis = 1
    elif a.ndim == 3:
        h_axis = 0
    else:
        return False

    # load_image's own retag, on a stand-in of the right height (CRPIX2 is
    # reflected about it). The stand-in also confirms it really flipped.
    rows = np.zeros((a.shape[h_axis], 1), dtype=np.float32)
    rows[-1, 0] = 1.0
    rows, hdr = _apply_roworder_flip(rows, hdr)
    if rows[0, 0] != 1.0:
        return False
    flipped = np.ascontiguousarray(np.flip(a, axis=h_axis))

    # The values are already scaled; astropy adds its own BZERO back for
    # unsigned integers on write. Checksums no longer match the pixels.
    for k in ("BZERO", "BSCALE", "CHECKSUM", "DATASUM"):
        hdr.remove(k, ignore_missing=True, remove_all=True)
    if flipped.dtype.kind == "f":
        hdr.remove("BLANK", ignore_missing=True, remove_all=True)

    fits.PrimaryHDU(data=flipped, header=hdr).writeto(out_path, overwrite=True)
    return True


def _active_doc_from_parent(parent) -> object | None:
    """Try your helpers to get the active document (same pattern as Plate Solver)."""
    if hasattr(parent, "_active_doc"):
        try:
            return parent._active_doc()
        except Exception:
            pass
    sw = getattr(parent, "mdi", None)
    if sw and hasattr(sw, "activeSubWindow"):
        asw = sw.activeSubWindow()
        if asw:
            w = asw.widget()
            return getattr(w, "document", None)
    return None

def _get_image_from_active_view(parent) -> tuple[np.ndarray | None, dict | None, bool]:
    """
    Return (image_array, metadata_dict, is_mono) from the active view.
    is_mono is True if the image is 2-D.
    """
    doc = _active_doc_from_parent(parent)
    if not doc:
        return None, None, False
    img = getattr(doc, "image", None)
    meta = getattr(doc, "metadata", None)
    if img is None:
        return None, meta, False
    return img, (meta if isinstance(meta, dict) else {}), (img.ndim == 2)

def _push_image_to_active_view(parent, new_image: np.ndarray, metadata_update: dict | None = None):
    """
    Overwrite the active view's pixels + (optionally) metadata.
    Emits doc.changed if available so views refresh immediately.
    """
    doc = _active_doc_from_parent(parent)
    if not doc:
        raise RuntimeError("No active view/document to push result into.")

    # Replace pixels
    setattr(doc, "image", new_image)

    # Merge metadata
    md = getattr(doc, "metadata", None)
    if not isinstance(md, dict):
        md = {}
        setattr(doc, "metadata", md)
    if metadata_update:
        md.update(metadata_update)

    # Notify UI
    if hasattr(doc, "changed"):
        try:
            doc.changed.emit()
        except Exception:
            pass

    # Give the main window a chance to refresh any side panels
    if hasattr(parent, "_refresh_header_viewer"):
        try:
            parent._refresh_header_viewer(doc)
        except Exception:
            pass
    if hasattr(parent, "currentDocumentChanged"):
        try:
            parent.currentDocumentChanged.emit(doc)
        except Exception:
            pass

ASTROMETRY_API_URL = "http://nova.astrometry.net/api/"

# Flip to True to log NaN carry-through at the alignment checkpoints (per frame).
NAN_PROBE = False

def _cap_points(src_pts: np.ndarray, tgt_pts: np.ndarray, max_cp: int) -> tuple[np.ndarray,np.ndarray]:
    if src_pts.shape[0] <= max_cp:
        return src_pts, tgt_pts
    idx = np.linspace(0, src_pts.shape[0]-1, max_cp, dtype=int)
    return src_pts[idx], tgt_pts[idx]

def _zero_ignore_mask(gray2d: np.ndarray, edge_trim: int = 8) -> np.ndarray | None:
    """SEP 'ignore' mask (True = skip) for the border-fill left by WCS
    reprojection: exact-zero pixels, dilated inward a few px to also swallow
    the Lanczos ringing fringe at the footprint edge. None if nothing to mask."""
    m = (gray2d == 0.0) | ~np.isfinite(gray2d)   # trail no-data may be 0.0 or NaN
    if not m.any():
        return None
    if edge_trim > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*edge_trim+1, 2*edge_trim+1))
        m = cv2.dilate(m.astype(np.uint8), k).astype(bool)   # grow the ignore region
    return m

def _masked(gray2d: np.ndarray, mask: np.ndarray | None):
    g = np.ascontiguousarray(gray2d.astype(np.float32))
    if mask is None:
        return g
    # full 2-D bool mask avoids the ma.nomask scalar that _mask() chokes on
    return np.ma.MaskedArray(g, mask=np.asarray(mask, bool), fill_value=0.0)

# ---------------------------------------------------------------------
# Stellar Alignment (Dialog) — uses Active View or File (no slots)
# ---------------------------------------------------------------------
class StellarAlignmentDialog(QDialog):
    def __init__(self, parent, settings, doc_manager=None, list_open_docs_fn=None):

        super().__init__(parent)
        self.setWindowTitle(self.tr("Stellar Alignment"))
        self.setWindowFlag(Qt.WindowType.Window, True)
        import platform
        if platform.system() == "Darwin":
            self.setWindowFlag(Qt.WindowType.Tool, True)  
        self.setWindowModality(Qt.WindowModality.NonModal)
        self.setModal(False)
        try:
            self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        except Exception:
            pass  # older PyQt6 versions

        self.settings = settings

        self.parent_window = parent
        self._docman = doc_manager or getattr(parent, "doc_manager", None)

        # allow caller to pass same helper used by RGBCombinationDialogPro
        if list_open_docs_fn is None:
            cand = getattr(parent, "_list_open_docs", None)
            self._list_open_docs_fn = cand if callable(cand) else None
        else:
            self._list_open_docs_fn = list_open_docs_fn

        self.stellar_source = None
        self.stellar_target = None
        self.aligned_image = None
        self.stretched_image = None
        self.autostretch_enabled = False
        self.source_was_mono = False
        self.target_was_mono = False
        self.source_header = None
        self.target_header = None
        self.source_wcs = None
        self.target_wcs = None
        self.source_file_path = None
        self.target_file_path = None
        # What Select File loaded, per side (True = source): (image, header,
        # was_mono). Kept apart from stellar_source/target, which a From View
        # run overwrites, so ticking From File again gets the file back.
        self._file_side = {}
        self._align_progress_in_slot = False

        self.initUI()

    def initUI(self):
        L = QHBoxLayout(self)

        # left controls
        controls = QVBoxLayout()

        # SOURCE
        src_box = QGroupBox(self.tr("Source Image (Reference)"))
        src_l = QVBoxLayout(src_box)

        src_radios = QHBoxLayout()
        self.source_from_file_radio = QRadioButton(self.tr("From File"))
        self.source_from_view_radio = QRadioButton(self.tr("From View"))
        self.source_from_view_radio.setChecked(True)
        self.source_from_file_radio.setToolTip(self.tr(
            "Use an image file from disk as the reference. Choose it with Select File below."))
        self.source_from_view_radio.setToolTip(self.tr(
            "Use an image that is open in SASpro as the reference. Pick it in the list below."))
        src_radios.addWidget(self.source_from_file_radio)
        src_radios.addWidget(self.source_from_view_radio)
        src_l.addLayout(src_radios)

        src_file_row = QHBoxLayout()
        self.btn_source_file = QPushButton(self.tr("Select File"))
        self.lbl_source_file = QLabel(self.tr("No file selected"))
        self.btn_source_file.setToolTip(self.tr(
            "Choose the reference image file. The aligned result gets this image's size and "
            "pixel grid. Tick From File above to use it."))
        self.btn_source_file.clicked.connect(self.select_source_file)
        src_file_row.addWidget(self.btn_source_file)
        src_file_row.addWidget(self.lbl_source_file)
        src_l.addLayout(src_file_row)

        # view picker (any view – not only active)
        self.source_view_combo = QComboBox()
        self.source_view_combo.setToolTip(self.tr(
            "Open image to use as the reference; the aligned result gets its size and pixel "
            "grid. Click Refresh if you opened it after this window."))
        src_view_row = QHBoxLayout()
        src_view_row.addWidget(self.source_view_combo, 1)
        btn_src_refresh = QPushButton(self.tr("Refresh"))
        _refresh_tip = self.tr(
            "Reload both lists of open images (Source and Target) after opening or closing images.")
        btn_src_refresh.setToolTip(_refresh_tip)
        btn_src_refresh.clicked.connect(self._populate_view_combos)
        src_view_row.addWidget(btn_src_refresh)
        src_l.addLayout(src_view_row)

        controls.addWidget(src_box)

        # TARGET
        tgt_box = QGroupBox(self.tr("Target Image (To be Aligned)"))
        tgt_l = QVBoxLayout(tgt_box)

        tgt_radios = QHBoxLayout()
        self.target_from_file_radio = QRadioButton(self.tr("From File"))
        self.target_from_view_radio = QRadioButton(self.tr("From View"))
        self.target_from_view_radio.setChecked(True)
        self.target_from_file_radio.setToolTip(self.tr(
            "Align an image file from disk. Choose it with Select File below."))
        self.target_from_view_radio.setToolTip(self.tr(
            "Align an image that is open in SASpro. Pick it in the list below."))
        tgt_radios.addWidget(self.target_from_file_radio)
        tgt_radios.addWidget(self.target_from_view_radio)
        tgt_l.addLayout(tgt_radios)

        tgt_file_row = QHBoxLayout()
        self.btn_target_file = QPushButton(self.tr("Select File"))
        self.lbl_target_file = QLabel(self.tr("No file selected"))
        self.btn_target_file.setToolTip(self.tr(
            "Choose the image file to align onto the source. Tick From File above to use it."))
        self.btn_target_file.clicked.connect(self.select_target_file)
        tgt_file_row.addWidget(self.btn_target_file)
        tgt_file_row.addWidget(self.lbl_target_file)
        tgt_l.addLayout(tgt_file_row)

        self.target_view_combo = QComboBox()
        self.target_view_combo.setToolTip(self.tr(
            "Open image to align onto the source. Click Refresh if you opened it after this window."))
        tgt_view_row = QHBoxLayout()
        tgt_view_row.addWidget(self.target_view_combo, 1)
        btn_tgt_refresh = QPushButton(self.tr("Refresh"))
        btn_tgt_refresh.setToolTip(_refresh_tip)
        btn_tgt_refresh.clicked.connect(self._populate_view_combos)
        tgt_view_row.addWidget(btn_tgt_refresh)
        tgt_l.addLayout(tgt_view_row)

        controls.addWidget(tgt_box)

        xform_box = QGroupBox(self.tr("Transform / Distortion"))
        xf = QFormLayout(xform_box)
        # Alignment method
        self.xf_method = QComboBox()
        self.xf_method.addItems([
            self.tr("Stellar (star matching)"),
            self.tr("WCS / SIP (plate solve, no stars)"),
            self.tr("WCS → Stellar refinement"),
        ])
        self.xf_method.setToolTip(self.tr(
            "Stellar: astroalign star matching (best when both frames are the same scope).\n"
            "WCS/SIP: reproject via each image's plate solve — handles arbitrary scale,\n"
            "  rotation, flip/mirror, FOV. Needs both images plate-solved.\n"
            "WCS → Stellar: WCS gets cross-instrument frames onto the same grid, then a\n"
            "  star pass refines the residual for sub-pixel accuracy. Best of both."
        ))
        _saved_method = self.settings.value("stacking/align/method", "stellar", type=str)
        self.xf_method.setCurrentIndex(
            {"stellar": 0, "wcs": 1, "wcs_stellar": 2}.get(str(_saved_method).lower(), 0))
        xf.addRow(self.tr("Method:"), self.xf_method)

        # WCS plate-solve status row (used by the WCS / WCS→Stellar methods)
        wcs_status_row = QHBoxLayout()
        self.btn_check_wcs = QPushButton(self.tr("Check WCS"))
        self.btn_check_wcs.setFixedHeight(26)
        self.btn_check_wcs.setToolTip(self.tr(
            "Report whether the current source and target carry a usable plate solve."
        ))
        self.btn_check_wcs.clicked.connect(self._refresh_wcs_status)
        self._lbl_wcs_status = QLabel("")
        self._lbl_wcs_status.setStyleSheet("color:#888;font-size:10px;")
        self._lbl_wcs_status.setWordWrap(True)
        wcs_status_row.addWidget(self.btn_check_wcs)
        wcs_status_row.addWidget(self._lbl_wcs_status, 1)
        xf.addRow("", wcs_status_row)

        self.xf_model = QComboBox()
        self.xf_model.addItems([
            self.tr("Affine (fast)"),
            self.tr("Homography (projective)"),
            self.tr("Polynomial (order 3)"),
            self.tr("Polynomial (order 4)"),
        ])
        # map saved value to index
        prefs = _align_prefs(self.settings)
        _model = prefs["model"]
        idx = 0 if _model=="affine" else 1 if _model=="homography" else 2 if _model=="poly3" else 3
        self.xf_model.setCurrentIndex(idx)
        _model_tip = self.tr(
            "Shape of the fitted transform. Affine (shift, rotation, scale, shear) suits almost "
            "every pair from one setup. Homography adds perspective (tilt). Polynomial 3/4 adds "
            "a curved fit for wide-field edge distortion.")
        self.xf_model.setToolTip(_model_tip)
        xf.addRow(self.tr("Model:"), self.xf_model)

        self.xf_maxcp = QSpinBox(); self.xf_maxcp.setRange(20, 2000); self.xf_maxcp.setValue(prefs["max_cp"])
        self.xf_maxcp.setToolTip(self.tr(
            "Most star matches used to fit the transform. Default 250; 500-1000 helps wide "
            "fields with many stars and the Polynomial models, 100 is enough for Affine."))
        xf.addRow(self.tr("Max control points:"), self.xf_maxcp)

        self.xf_downsample = QSpinBox(); self.xf_downsample.setRange(1, 8); self.xf_downsample.setValue(prefs["downsample"])
        self.xf_downsample.setToolTip(self.tr(
            "Shrink factor for star matching in Stacking Suite, Star Registration and drag-grip "
            "shortcuts. Higher = faster, less precise; default 3. This window itself matches "
            "at full size."))
        xf.addRow(self.tr("Solve downsample:"), self.xf_downsample)
        # This window always matches at full size (the downsample is used by
        # Stacking Suite and Star Registration), so the row is hidden rather
        # than shown doing nothing here. The widget stays: drag-grip presets
        # still carry the saved value. Neither Run nor Reset writes it.
        try:
            xf.setRowVisible(self.xf_downsample, False)
        except AttributeError:          # Qt < 6.4
            self.xf_downsample.hide()
            _ds_lab = xf.labelForField(self.xf_downsample)
            if _ds_lab is not None:
                _ds_lab.hide()

        self.xf_h_reproj = QDoubleSpinBox(); self.xf_h_reproj.setRange(0.1, 10.0); self.xf_h_reproj.setDecimals(2)
        self.xf_h_reproj.setValue(prefs["h_reproj"])
        _hreproj_tip = self.tr(
            "Match tolerance in pixels: a star farther than this from the fitted position is "
            "ignored as a bad match. Used by every model. Default 3; raise for large, soft stars.")
        self.xf_h_reproj.setToolTip(_hreproj_tip)
        xf.addRow(self.tr("RANSAC reproj (px):"), self.xf_h_reproj)
        self.xf_det_sigma = QDoubleSpinBox()
        self.xf_det_sigma.setRange(1.0, 200.0)
        self.xf_det_sigma.setDecimals(1)
        self.xf_det_sigma.setSingleStep(1.0)
        self.xf_det_sigma.setValue(prefs["det_sigma"])
        self.xf_det_sigma.setToolTip(self.tr(
            "Detection threshold in sigma above background.\n"
            "Lower = more stars detected (may include noise).\n"
            "Higher = only bright stars (more robust on crowded fields).\n"
            "Use Trial Detect to test before aligning."
        ))
        xf.addRow(self.tr("Detection threshold (σ):"), self.xf_det_sigma)

        # Trial detect row
        trial_row = QHBoxLayout()
        self.btn_trial_detect = QPushButton(self.tr("🔍 Trial Detect"))
        self.btn_trial_detect.setFixedHeight(26)
        self.btn_trial_detect.setToolTip(self.tr(
            "Run star detection on both source and target with the current\n"
            "threshold and report how many stars were found in each."
        ))
        self.btn_trial_detect.clicked.connect(self._run_trial_detect)
        self._lbl_trial_result = QLabel("")
        self._lbl_trial_result.setStyleSheet("color:#888;font-size:10px;")
        self._lbl_trial_result.setWordWrap(True)
        trial_row.addWidget(self.btn_trial_detect)
        trial_row.addWidget(self._lbl_trial_result, 1)
        xf.addRow("", trial_row)
        sync_note = QLabel(self.tr("ℹ  Detection settings are shared with Stacking Suite."))
        sync_note.setStyleSheet("color:#888;font-size:10px;font-style:italic;")
        xf.addRow("", sync_note)

        def _method_key():
            return ("stellar", "wcs", "wcs_stellar")[self.xf_method.currentIndex()]

        def _toggle_method(_=None):
            m = _method_key()
            uses_stars = (m != "wcs")           # star controls used by stellar + refinement
            uses_wcs   = (m != "stellar")       # WCS status relevant unless pure stellar
            # The RANSAC tolerance is used by every model (affine and the
            # polynomial base fit too), so it follows the star controls.
            for wdg in (self.xf_model, self.xf_maxcp, self.xf_downsample,
                        self.xf_h_reproj, self.xf_det_sigma, self.btn_trial_detect):
                wdg.setEnabled(uses_stars)
            lab = xf.labelForField(self.xf_h_reproj)
            if lab is not None:
                lab.setEnabled(uses_stars)
            self.btn_check_wcs.setEnabled(uses_wcs)
        self._method_key = _method_key
        self.xf_method.currentIndexChanged.connect(_toggle_method)
        _toggle_method()

        # Each row label carries its control's tooltip too.
        for _w in (self.xf_method, self.xf_model, self.xf_maxcp, self.xf_downsample,
                   self.xf_h_reproj, self.xf_det_sigma):
            _lab = xf.labelForField(_w)
            if _lab is not None:
                _lab.setToolTip(_w.toolTip())

        controls.addWidget(xform_box)

        # run + status
        run_row = QHBoxLayout()
        self.btn_run = QPushButton(self.tr("Run Alignment"))
        self.btn_run.setToolTip(self.tr(
            "Align the target onto the source with these settings. The result appears in the "
            "preview on the right."))
        self.btn_run.clicked.connect(self.run_alignment)
        run_row.addWidget(self.btn_run, 1)
        self.btn_reset = make_reset_button(self)
        self.btn_reset.clicked.connect(self._reset_to_factory)
        run_row.addWidget(self.btn_reset)
        controls.addLayout(run_row)

        # Drag-to-canvas grip (PI-style "new instance"). Deferred import
        # avoids an import cycle (shortcuts.py imports things back from this
        # file). Lives on its own row at the bottom of the controls column
        # so it's unmistakably a drag handle, not a run button. Dropping on
        # empty canvas creates a shortcut carrying the dialog's current
        # settings; dropping on an image view runs the tool headlessly
        # against that view, same wiring every other tool uses.
        try:
            from setiastro.saspro.shortcuts import PresetDragHandle
            # Icon comes from the shared resources module via staralign_path
            # — same pattern ABE, Stat Stretch, etc. use (abeicon_path /
            # statstretchicon_path). Wrapped in try/except because an older
            # SASpro install that predates the staralign asset shouldn't
            # crash the dialog; the grip just falls back to its default
            # glyph when the icon can't be loaded.
            try:
                from setiastro.saspro.resources import staralign_path
                _grip_icon = QIcon(staralign_path)
                if _grip_icon.isNull():
                    _grip_icon = QIcon()
            except Exception:
                _grip_icon = QIcon()

            drag_row = QHBoxLayout()
            drag_row.setContentsMargins(0, 0, 0, 0)
            self.preset_drag_handle = PresetDragHandle(
                "star_align",
                self._collect_preset_for_grip,
                icon=_grip_icon,
                tooltip=self.tr(
                    "Drag to the canvas to create a Star Alignment shortcut\n"
                    "with these exact settings.\n"
                    "Drop directly on an image view to apply them headlessly."
                ),
                parent=self,
            )
            drag_row.addWidget(self.preset_drag_handle)
            drag_row.addStretch(1)
        except Exception:
            # If shortcuts.py isn't importable in this host (e.g. test
            # harness), silently skip the grip — the rest of the dialog
            # still works.
            drag_row = None

        self.status_label = QLabel(self.tr("Status: Ready"))
        self.status_label.setAlignment(Qt.AlignmentFlag.AlignLeft)
        controls.addWidget(self.status_label)

        # Grip + help: the last row of the controls column
        if drag_row is None:
            drag_row = QHBoxLayout()
            drag_row.addStretch(1)
        drag_row.addWidget(make_help_button("star_alignment", self))
        controls.addLayout(drag_row)

        L.addLayout(controls)

        # right: preview + actions
        right = QVBoxLayout()
        grp = QGroupBox(self.tr("Aligned Image"))
        rg = QVBoxLayout(grp)

        self.result_preview_label = QLabel()
        self.result_preview_label.setFixedSize(400, 400)
        self.result_preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        rg.addWidget(self.result_preview_label)

        self.btn_autostretch = QPushButton(self.tr("AutoStretch: OFF"))
        self.btn_autostretch.setToolTip(self.tr(
            "Stretch the preview so faint detail is visible. Changes only the preview, not the "
            "aligned image."))
        self.btn_autostretch.clicked.connect(self.toggle_autostretch)
        rg.addWidget(self.btn_autostretch)

        # actions
        actions_row = QHBoxLayout()
        self.btn_apply_active = QPushButton(self.tr("Apply to Active View"))
        self.btn_create_view = QPushButton(self.tr("Create New View"))
        self.btn_apply_active.setToolTip(self.tr(
            "Replace the pixels of the active image (the image window you last clicked) with "
            "the aligned result, then close this window."))
        self.btn_create_view.setToolTip(self.tr(
            "Open the aligned result as a new image named after the target and source, then "
            "close this window."))
        self.btn_apply_active.clicked.connect(self.apply_to_active_view)
        self.btn_create_view.clicked.connect(self.create_new_view)
        actions_row.addWidget(self.btn_apply_active)
        actions_row.addWidget(self.btn_create_view)
        rg.addLayout(actions_row)

        right.addWidget(grp)
        L.addLayout(right)

        # populate combos initially
        self._populate_view_combos()

        # A view's ⧉ tab dropped on either list picks that image there. A view
        # opened after the lists were filled refills both first; the refill
        # keeps the other list's pick, which a plain Refresh would reset.
        from setiastro.saspro.view_drop import install_combo_view_drop

        def _refill_keeping_picks():
            picks = [(c, c.currentData()) for c in (self.source_view_combo, self.target_view_combo)]
            self._populate_view_combos()
            for c, d in picks:
                for i in range(c.count()):
                    if d is not None and c.itemData(i) is d:
                        c.setCurrentIndex(i)
                        break

        # dropping a view means use it, as choosing a file ticks From File
        for _cmb, _radio in ((self.source_view_combo, self.source_from_view_radio),
                             (self.target_view_combo, self.target_from_view_radio)):
            install_combo_view_drop(_cmb, repopulate=_refill_keeping_picks,
                                    on_selected=lambda _i, _dv, r=_radio: r.setChecked(True))

    def _collect_preset_for_grip(self) -> dict:
        """
        Snapshot the dialog's current UI into the preset dict the headless
        runner (star_alignment_preset.run_star_alignment_via_preset) expects.
        Called by the PresetDragHandle at drag-start time, so the shortcut /
        headless apply uses whatever the user has set up THIS SESSION — not
        a stale saved preset.

        Reference-side mapping (Stellar Alignment is a two-image dialog but
        the preset model is single-reference → dropped-target):
          source_from_file_radio checked → ref_mode="file",  ref_file=<path>
          source_from_view_radio checked → ref_mode="view_name", ref_name=<combo title>
        When From-View is checked but the combo is empty, fall back to
        "active" so the headless resolver uses whatever view is active at
        drop time (safer than emitting an unresolvable view name).
        """
        # Reference mapping -------------------------------------------------
        ref_mode = "active"
        ref_name = ""
        ref_file = ""
        try:
            if getattr(self, "source_from_file_radio", None) is not None and \
                    self.source_from_file_radio.isChecked():
                ref_mode = "file"
                ref_file = str(getattr(self, "source_file_path", "") or "")
            elif getattr(self, "source_from_view_radio", None) is not None and \
                    self.source_from_view_radio.isChecked():
                title = ""
                try:
                    title = str(self.source_view_combo.currentText() or "").strip()
                except Exception:
                    title = ""
                if title:
                    ref_mode = "view_name"
                    ref_name = title
                else:
                    ref_mode = "active"
        except Exception:
            pass

        # Advanced mapping — read directly off the xf_* widgets since those
        # are the live source of truth, and the two combos (method, model)
        # are indexed the same way the headless runner's _IDX_TO_* arrays
        # are.
        try:
            method = ("stellar", "wcs", "wcs_stellar")[self.xf_method.currentIndex()]
        except Exception:
            method = "stellar"
        try:
            model = ("affine", "homography", "poly3", "poly4")[self.xf_model.currentIndex()]
        except Exception:
            model = "affine"

        try:
            det_sigma = float(self.xf_det_sigma.value())
        except Exception:
            det_sigma = 12.0
        try:
            max_cp = int(self.xf_maxcp.value())
        except Exception:
            max_cp = 250
        try:
            downsample = int(self.xf_downsample.value())
        except Exception:
            downsample = 2
        try:
            h_reproj = float(self.xf_h_reproj.value())
        except Exception:
            h_reproj = 3.0

        # min_area, limit_stars, min_fwhm, max_ellipticity aren't exposed as
        # dialog widgets (they live only in the stacking/align/* QSettings
        # path). Pull them from the live settings so a shortcut carries the
        # user's current defaults, not hard-coded 10/500/1.2/0.6 placeholders.
        try:
            prefs = _align_prefs(self.settings) if hasattr(self, "settings") else _align_prefs(QSettings())
        except Exception:
            prefs = {}
        min_area        = int(prefs.get("minarea",         10))
        limit_stars     = int(prefs.get("limit_stars",     500))
        min_fwhm        = float(prefs.get("min_fwhm",        1.2))
        max_ellipticity = float(prefs.get("max_ellipticity", 0.6))

        return {
            # Reference + output
            "ref_mode":   ref_mode,
            "ref_name":   ref_name,
            "ref_file":   ref_file,
            # Default a drag-born preset to Overwrite = False (safer — the
            # user can toggle it by right-clicking the shortcut and editing
            # the preset). Matches other tools' grip-born defaults.
            "overwrite":  False,
            "downsample": downsample,
            # Advanced — full set the preset dialog can also edit later.
            "method":              method,
            "model":               model,
            "det_sigma":           det_sigma,
            "min_area":            min_area,
            "max_control_points":  max_cp,
            "h_reproj":            h_reproj,
            "limit_stars":         limit_stars,
            "min_fwhm":            min_fwhm,
            "max_ellipticity":     max_ellipticity,
        }

    def _doc_header(self, doc):
        try:
            meta = (doc.get_metadata() if hasattr(doc, "get_metadata") and callable(doc.get_metadata)
                    else getattr(doc, "metadata", {}) or {})
        except Exception:
            meta = {}
        if not isinstance(meta, dict):
            return None
        return meta.get("original_header") or meta.get("header") or meta.get("fits_header")

    def _run_trial_detect(self):
        import sep
        import numpy as np
        from PyQt6.QtWidgets import QApplication

        thresh = float(self.xf_det_sigma.value())

        # Load source and target images on demand from current selections
        src_img = None
        tgt_img = None

        try:
            if self.source_from_view_radio.isChecked():
                doc = self.source_view_combo.currentData()
                src_img = _doc_image(doc)
            elif self._file_side.get(True) is not None:
                src_img = self._file_side[True][0]

            if self.target_from_view_radio.isChecked():
                doc = self.target_view_combo.currentData()
                tgt_img = _doc_image(doc)
            elif self._file_side.get(False) is not None:
                tgt_img = self._file_side[False][0]
        except Exception as e:
            self._lbl_trial_result.setText(self.tr("⚠  Could not load images: {0}").format(e))
            return

        if src_img is None and tgt_img is None:
            self._lbl_trial_result.setText("")
            self._point_at_picker(source=True)
            return

        self.btn_trial_detect.setEnabled(False)
        self._lbl_trial_result.setText(self.tr("Detecting…"))
        QApplication.processEvents()

        def _count_stars(img):
            if img is None:
                return None, None
            gray = np.mean(img, axis=2).astype(np.float32) if img.ndim == 3 else img.astype(np.float32)
            gray = np.ascontiguousarray(gray)
            try:
                sep.set_extract_pixstack(5000000)
                bkg = sep.Background(gray)
                objs = sep.extract(gray - bkg.back(), thresh * float(bkg.globalrms))
                return len(objs), None
            except Exception as e:
                err = str(e)
                if "pixel buffer full" in err or "pixstack" in err.lower():
                    return None, self.tr("too many pixels at σ={0:.1f} — raise threshold").format(thresh)
                return None, err

        parts = []
        src_n, src_err = _count_stars(src_img)
        tgt_n, tgt_err = _count_stars(tgt_img)

        def _fmt(label, n, err):
            if err:
                return f"⚠ {label}: {err}"
            if n is None:
                return f"{label}: —"
            if n == 0:
                return self.tr("⚠ {0}: 0 stars — lower threshold").format(label)
            if n > 50000:
                return self.tr("⚠ {0}: {1:,} (very high — raise threshold)").format(label, n)
            if n > 10000:
                return self.tr("⚠ {0}: {1:,} (high — consider raising threshold)").format(label, n)
            return self.tr("✓ {0}: {1:,} stars").format(label, n)

        msg = "  |  ".join(filter(None, [
            _fmt(self.tr("Source"), src_n, src_err) if src_img is not None else None,
            _fmt(self.tr("Target"), tgt_n, tgt_err) if tgt_img is not None else None,
        ]))

        has_warning = "⚠" in msg
        self._lbl_trial_result.setStyleSheet(
            f"color:{'#ffc107' if has_warning else '#4caf50'};font-size:10px;"
        )
        self._lbl_trial_result.setText(msg)
        self.btn_trial_detect.setEnabled(True)

    def _persist_xform_from_dialog(self):
        idx = self.xf_model.currentIndex()
        model = "affine" if idx==0 else ("homography" if idx==1 else ("poly3" if idx==2 else "poly4"))
        s = self.settings
        s.setValue("stacking/align/model", model)
        s.setValue("stacking/align/max_cp", int(self.xf_maxcp.value()))
        # downsample: not editable here (row hidden), so not written
        s.setValue("stacking/align/h_reproj", float(self.xf_h_reproj.value()))
        s.setValue("stacking/align/det_sigma", float(self.xf_det_sigma.value()))
        s.setValue("stacking/align/method",
                   ("stellar", "wcs", "wcs_stellar")[self.xf_method.currentIndex()])

    def _reset_to_factory(self):
        """Method and transform settings back to the built-in defaults (what
        _align_prefs reads with nothing saved). Source, target, the result
        and its preview stretch are left alone. The keys are shared with the
        Stacking Suite, so like any edit here they are saved on the next Run."""
        if getattr(self, "_busy_off_gui", False):
            return
        p = _align_prefs(_NoSavedSettings())
        self.xf_method.setCurrentIndex(0)           # stacking/align/method default: "stellar"
        self.xf_model.setCurrentIndex(
            {"affine": 0, "homography": 1, "poly3": 2, "poly4": 3}.get(p["model"], 0))
        self.xf_maxcp.setValue(int(p["max_cp"]))
        # downsample: hidden here and never written, so left as saved
        self.xf_h_reproj.setValue(float(p["h_reproj"]))
        self.xf_det_sigma.setValue(float(p["det_sigma"]))

    # ------------------------
    # Source/Target loaders (File / Active View)
    # ------------------------
    # inside StellarAlignmentDialog
    def _iter_docs(self) -> list[tuple[str, object]]:
        if self._list_open_docs_fn:
            try:
                return [(str(t), d) for (t, d) in self._list_open_docs_fn()]
            except Exception:
                pass
        return _list_open_docs_fallback(self.parent_window)

    def _populate_view_combos(self):
        items = self._iter_docs()

        def fill(cmb: QComboBox):
            cmb.blockSignals(True)
            cmb.clear()
            for title, doc in items:
                cmb.addItem(title, userData=doc)
            cmb.blockSignals(False)

        fill(self.source_view_combo)
        fill(self.target_view_combo)


    def _point_at_picker(self, source: bool) -> None:
        """Take the user to the Source (or Target) picker, saying what to do there."""
        from_file = (self.source_from_file_radio if source else self.target_from_file_radio).isChecked()
        if from_file:
            widget = self.btn_source_file if source else self.btn_target_file
            text = (self.tr("Click Select File and choose the reference image.") if source
                    else self.tr("Click Select File and choose the image to align."))
        else:
            widget = self.source_view_combo if source else self.target_view_combo
            text = (self.tr("Pick the reference image in this list. If it is empty, open the "
                            "image (File > Open), then click Refresh.") if source
                    else self.tr("Pick the image to align in this list. If it is empty, open the "
                                 "image (File > Open), then click Refresh."))
        point_at(widget, text)

    def load_source_from_view(self):
        doc = self.source_view_combo.currentData()
        img = _doc_image(doc)
        if img is None:
            self._point_at_picker(source=True)
            return
        self.source_was_mono = (img.ndim == 2)
        if self.source_was_mono:
            img = np.stack([img]*3, axis=-1)
        self.stellar_source = img
        self.source_header = self._doc_header(doc)
        self.source_wcs = _wcs_from_header(self.source_header)        
        self.lbl_source_file.setText(self.source_view_combo.currentText())

    def load_target_from_view(self):
        doc = self.target_view_combo.currentData()
        img = _doc_image(doc)
        if img is None:
            self._point_at_picker(source=False)
            return
        self.target_was_mono = (img.ndim == 2)
        if self.target_was_mono:
            img = np.stack([img]*3, axis=-1)
        self.stellar_target = img
        self.target_header = self._doc_header(doc)
        self.target_wcs = _wcs_from_header(self.target_header)        
        self.lbl_target_file.setText(self.target_view_combo.currentText())

    def select_source_file(self):
        default_dir = self.settings.value("working_directory", "")
        path, _ = QFileDialog.getOpenFileName(self, self.tr("Select Source Image"), default_dir,
                    "Images (*.fits *.fit *.xisf *.tif *.tiff *.png *.jpg);;All Files (*)")
        if not path:
            return
        image, header, bit_depth, is_mono = load_image(path)
        if image is None:
            QMessageBox.warning(self, self.tr("Error"), self.tr("Failed to load source image."))
            return
        self.source_was_mono = bool(is_mono or image.ndim == 2)
        if image.ndim == 2:
            image = np.stack([image]*3, axis=-1)
        self.stellar_source = image
        self.source_header = header
        self.source_wcs = _wcs_from_header(header)        
        self.lbl_source_file.setText(os.path.basename(path))
        self.source_file_path = path
        self._file_side[True] = (image, header, self.source_was_mono)
        self.source_from_file_radio.setChecked(True)   # choosing a file means use it

    def select_target_file(self):
        default_dir = self.settings.value("working_directory", "")
        path, _ = QFileDialog.getOpenFileName(self, self.tr("Select Target Image"), default_dir,
                    "Images (*.fits *.fit *.xisf *.tif *.tiff *.png *.jpg);;All Files (*)")
        if not path:
            return
        image, header, bit_depth, is_mono = load_image(path)
        if image is None:
            QMessageBox.warning(self, self.tr("Error"), self.tr("Failed to load target image."))
            return
        self.target_was_mono = bool(is_mono or image.ndim == 2)
        if image.ndim == 2:
            image = np.stack([image]*3, axis=-1)
        self.stellar_target = image
        self.target_header = header
        self.target_wcs = _wcs_from_header(header)        
        self.lbl_target_file.setText(os.path.basename(path))
        self.target_file_path = path
        self._file_side[False] = (image, header, self.target_was_mono)
        self.target_from_file_radio.setChecked(True)   # choosing a file means use it

    def _ensure_side_loaded(self, source: bool) -> bool:
        """Load the source (or target) from what its radio says now. From View
        re-reads the picked view every time, so a later pick in the list
        counts; From File restores what Select File loaded. False when there
        is nothing to load (the user has been pointed at the picker)."""
        if (self.source_from_view_radio if source else self.target_from_view_radio).isChecked():
            if source:
                self.stellar_source = None
                self.load_source_from_view()          # points at the list itself on failure
                return self.stellar_source is not None
            self.stellar_target = None
            self.load_target_from_view()
            return self.stellar_target is not None
        got = self._file_side.get(source)
        if got is None:
            if source:
                self.stellar_source = None
            else:
                self.stellar_target = None
            self._point_at_picker(source=source)
            return False
        image, header, was_mono = got
        path = self.source_file_path if source else self.target_file_path
        if source:
            self.stellar_source, self.source_header, self.source_was_mono = image, header, was_mono
            self.source_wcs = _wcs_from_header(header)
            self.lbl_source_file.setText(os.path.basename(path or ""))
        else:
            self.stellar_target, self.target_header, self.target_was_mono = image, header, was_mono
            self.target_wcs = _wcs_from_header(header)
            self.lbl_target_file.setText(os.path.basename(path or ""))
        return True

    def _refresh_wcs_status(self):
        """Report source/target plate-solve availability without popping warnings."""
        def _wcs_for(is_source):
            if is_source:
                from_view, combo, hdr = (self.source_from_view_radio.isChecked(),
                                         self.source_view_combo, self.source_header)
            else:
                from_view, combo, hdr = (self.target_from_view_radio.isChecked(),
                                         self.target_view_combo, self.target_header)
            if from_view:
                doc = combo.currentData()
                hdr = self._doc_header(doc) if doc is not None else None
            return _wcs_from_header(hdr)

        self.source_wcs = _wcs_for(True)
        self.target_wcs = _wcs_for(False)
        s_ok, t_ok = self.source_wcs is not None, self.target_wcs is not None
        both = s_ok and t_ok
        self._lbl_wcs_status.setStyleSheet(
            f"color:{'#4caf50' if both else '#ffc107'};font-size:10px;")
        self._lbl_wcs_status.setText(
            self.tr("{0} Source WCS   |   {1} Target WCS").format(
                '✓' if s_ok else '⚠', '✓' if t_ok else '⚠'))
        return both
    
    def _resolve_both_wcs(self) -> bool:
        """Make sure images + both WCS objects are populated from current
        selections. Returns True if both WCS are usable."""
        try:
            if self.source_from_view_radio.isChecked():
                self.load_source_from_view()
            if self.target_from_view_radio.isChecked():
                self.load_target_from_view()
        except Exception:
            pass
        if self.source_wcs is None and self.source_header is not None:
            self.source_wcs = _wcs_from_header(self.source_header)
        if self.target_wcs is None and self.target_header is not None:
            self.target_wcs = _wcs_from_header(self.target_header)
        return (self.source_wcs is not None) and (self.target_wcs is not None)

    def _plate_solve_side(self, source: bool) -> tuple[bool, str]:
        """Plate-solve the source (or target) where it comes from. An open
        view is solved in place and keeps the solution, as with the Plate
        Solver; a file is solved in memory for this alignment and the file
        itself is left alone. Returns (ok, error text)."""
        from setiastro.saspro.plate_solver import (
            plate_solve_doc_inplace, plate_solve_numpy_headless)
        from_view = (self.source_from_view_radio if source
                     else self.target_from_view_radio).isChecked()
        try:
            if from_view:
                doc = (self.source_view_combo if source else self.target_view_combo).currentData()
                if _doc_image(doc) is None:
                    return False, self.tr("The image is no longer open.")
                ok, res = plate_solve_doc_inplace(self, doc, self.settings)
                return (True, "") if ok else (False, str(res))
            img = self.stellar_source if source else self.stellar_target
            hdr = self.source_header if source else self.target_header
            if img is None:
                return False, self.tr("The image could not be loaded.")
            ok, res = plate_solve_numpy_headless(
                self, self.settings, img, hdr if isinstance(hdr, Header) else None)
            if not ok:
                return False, str(res)
            if source:
                self.source_header, self.source_wcs = res, _wcs_from_header(res)
            else:
                self.target_header, self.target_wcs = res, _wcs_from_header(res)
            got = self._file_side.get(source)
            if got is not None and got[0] is img:      # keep the solve for later runs
                self._file_side[source] = (got[0], res, got[2])
            return True, ""
        except Exception as e:
            return False, str(e)

    def _offer_wcs_plate_solve(self) -> str:
        """The source and/or target has no plate solution. Offer the fixes.
        Returns "solved" (both usable now), "stellar" (align by stars
        instead) or "cancel"."""
        missing = [s for s, w in ((True, self.source_wcs), (False, self.target_wcs)) if w is None]
        names = self.tr(" and ").join(self.tr("source") if s else self.tr("target") for s in missing)
        choice = ask_action(
            self, self.tr("WCS Alignment"),
            self.tr("The {0} image has no plate solution, so the WCS stage can't place it "
                    "on the sky.").format(names),
            [Action("solve", self.tr("Plate Solve and Retry"), "recommended",
                    self.tr("Solves the {0} image with the Plate Solver, then runs the "
                            "alignment again.").format(names)),
             Action("stellar", self.tr("Align by Stars Instead"), "neutral",
                    self.tr("Matches stars between the two images; needs no plate solution.")),
             Action("open", self.tr("Open the Plate Solver"), "advanced",
                    self.tr("Opens the Plate Solver window, to pick the solver and its "
                            "settings yourself."))],
            icon="info")
        if choice == "open":
            _trigger_main_action(self, "act_plate_solve")
            return "cancel"
        if choice == "stellar":
            return "stellar"
        if choice != "solve":
            return "cancel"
        for source in missing:
            self.status_label.setText(self.tr("Plate solving the {0} image…").format(
                self.tr("source") if source else self.tr("target")))
            QApplication.processEvents()
            ok, err = self._plate_solve_side(source)
            if not ok:
                self.status_label.setText(self.tr("Status: Ready"))
                QMessageBox.warning(
                    self, self.tr("Plate Solve Failed"),
                    self.tr("The Plate Solver could not solve the {0} image:\n\n{1}").format(
                        self.tr("source") if source else self.tr("target"), err))
                return "cancel"
        return "solved" if self._resolve_both_wcs() else "cancel"

    def _offer_wcs_after_star_failure(self, err) -> bool:
        """Star matching failed in Stellar mode. Offer to align by plate
        solution instead; True = Method switched, run the alignment again."""
        have_wcs = self.source_wcs is not None and self.target_wcs is not None
        choice = ask_action(
            self, self.tr("Alignment Error"),
            self.tr("Star matching could not line up the two images ({0}).\n\n"
                    "This happens when they share too few stars, or differ a lot in scale or "
                    "field (different telescopes or cameras).").format(err),
            [Action("wcs", self.tr("Align by Plate Solution"),
                    "recommended" if have_wcs else "advanced",
                    self.tr("Puts the target on the source's grid using both plate solutions, "
                            "then refines on stars.") if have_wcs else
                    self.tr("Needs both images plate-solved (offered next). Then puts the target "
                            "on the source's grid and refines on stars."))])
        if choice != "wcs":
            return False
        self.xf_method.setCurrentIndex(2)        # WCS → Stellar refinement
        return True

    def _wcs_prealign_target(self):
        """Reproject the target onto the source grid via WCS/SIP and return the
        buffer (source-sized, target's channel layout). None on failure."""
        # Load images + WCS from the current selections FIRST. "Check WCS" only
        # populates the WCS objects, not the pixel buffers, so the buffers can
        # still be None here even when both plate solves are good.
        # _wcs_skip tells the callers why None came back: "cancel" (the user
        # stopped), "stellar" (the user chose star matching), None (failed).
        self._wcs_skip = None
        if not self._resolve_both_wcs():
            choice = self._offer_wcs_plate_solve()
            if choice != "solved":
                self._wcs_skip = choice
                return None

        if self.stellar_source is None or self.stellar_target is None:
            QMessageBox.warning(
                self, self.tr("WCS Alignment"),
                self.tr("Source or target image could not be loaded."))
            return None

        H, W = self.stellar_source.shape[:2]
        self.status_label.setText(self.tr("WCS stage: reprojecting target onto source…"))
        QApplication.processEvents()
        tgt, tgt_wcs, src_wcs = self.stellar_target, self.target_wcs, self.source_wcs
        try:
            return self._run_off_gui_thread(
                lambda progress: wcs_reproject_align(
                    tgt, tgt_wcs, src_wcs, (H, W),
                    tile=512, progress_cb=progress, log=print),
                self.tr("WCS stage"),
            ).astype(np.float32, copy=False)
        except Exception as e:
            QMessageBox.warning(self, self.tr("WCS Alignment"), self.tr("WCS reprojection failed: {0}").format(e))
            return None

    def _run_off_gui_thread(self, fn, label):
        """Run fn(progress_cb) on a plain worker thread while the dialog keeps
        painting; return its result here, or re-raise its exception here.

        The worker never touches a widget: progress_cb only stores a fraction
        that a GUI-thread timer shows. Run is disabled and closing is refused
        until it finishes (see closeEvent/reject), because the caller resumes
        on this dialog afterwards.
        """
        from PyQt6.QtCore import QEventLoop

        state = {"frac": None, "result": None, "error": None}

        def _progress(f):
            state["frac"] = f

        def _work():
            try:
                state["result"] = fn(_progress)
            except BaseException as e:   # re-raised on the GUI thread below
                state["error"] = e

        worker = _threading.Thread(target=_work, name="StellarAlignWCS", daemon=True)
        loop = QEventLoop()
        timer = QTimer()
        timer.setInterval(100)

        def _tick():
            if state["frac"] is not None:
                self.status_label.setText(f"{label}… {state['frac'] * 100:.0f}%")
            if not worker.is_alive():
                timer.stop()
                loop.quit()

        timer.timeout.connect(_tick)
        run_was_enabled = self.btn_run.isEnabled()
        self.btn_run.setEnabled(False)
        self._busy_off_gui = True
        try:
            worker.start()
            timer.start()
            loop.exec()
        finally:
            timer.stop()
            self._busy_off_gui = False
            self.btn_run.setEnabled(run_was_enabled)
        if state["error"] is not None:
            raise state["error"]
        return state["result"]

    def closeEvent(self, event):
        if getattr(self, "_busy_off_gui", False):
            self.status_label.setText(self.tr("Please wait — WCS stage still running…"))
            event.ignore()
            return
        super().closeEvent(event)

    def reject(self):
        if getattr(self, "_busy_off_gui", False):
            self.status_label.setText(self.tr("Please wait — WCS stage still running…"))
            return
        super().reject()

    def run_alignment_wcs(self):
        aligned = self._wcs_prealign_target()
        if aligned is None:
            # hard fail for WCS-only mode → offer stellar (unless the user
            # already chose in the missing-plate-solution prompt)
            skip = getattr(self, "_wcs_skip", None)
            if skip == "cancel":
                self.status_label.setText(self.tr("Status: Ready"))
                return
            if skip == "stellar" or ask_action(
                self, self.tr("WCS Alignment"),
                self.tr("The WCS stage could not align these images."),
                [Action("stellar", self.tr("Align by Stars Instead"), "recommended",
                        self.tr("Switches Method to Stellar and matches stars between the two "
                                "images; needs no plate solution."))],
            ) == "stellar":
                self.xf_method.setCurrentIndex(0)
                return self.run_alignment()
            return

        self.aligned_image = aligned
        self.stretched_image = None
        if self.autostretch_enabled:
            self.apply_autostretch()
        disp = self.stretched_image if (self.autostretch_enabled and self.stretched_image is not None) else self.aligned_image
        self.update_preview(self.result_preview_label, disp)
        self.status_label.setText(self.tr("WCS alignment complete."))
        QApplication.processEvents()
        QMessageBox.information(self, self.tr("Alignment Complete"), self.tr("Alignment completed using full WCS (SIP)."))

    # ------------------------
    # Preview + stretch
    # ------------------------
    def toggle_autostretch(self):
        if self.aligned_image is None:
            point_at(self.btn_run, self.tr(
                "Click Run Alignment first. AutoStretch then brightens the preview of the result."))
            return
        self.autostretch_enabled = not self.autostretch_enabled
        self.btn_autostretch.setText(self.tr("AutoStretch: ON") if self.autostretch_enabled else self.tr("AutoStretch: OFF"))
        # recompute stretched version when turning on
        if self.autostretch_enabled:
            self.apply_autostretch()
        # draw
        img = self.stretched_image if self.autostretch_enabled and self.stretched_image is not None else self.aligned_image
        self.update_preview(self.result_preview_label, img)

    def apply_autostretch(self):
        if self.aligned_image is None:
            return
        a = self.aligned_image.astype(np.float32, copy=False)

        # Downsample 4x for the preview only — the label is 400x400 anyway,
        # and the stretch statistics (median, robust sigma) are unchanged by
        # a 4x area-average. Full frame, no crop: the black border from the
        # shift is the thing you're looking at.
        if a.shape[0] > 1600 or a.shape[1] > 1600:
            small = cv2.resize(
                a, (max(1, a.shape[1] // 4), max(1, a.shape[0] // 4)),
                interpolation=cv2.INTER_AREA)
        else:
            small = a

        try:
            if small.ndim == 3 and small.shape[2] == 3:
                if stretch_color_image is None:
                    raise RuntimeError("stretch_color_image unavailable")
                out = stretch_color_image(
                    small, target_median=0.25, linked=True,
                    normalize=False, apply_curves=False,
                    blackpoint_sigma=5.0, no_black_clip=False)
            else:
                if stretch_mono_image is None:
                    raise RuntimeError("stretch_mono_image unavailable")
                out = stretch_mono_image(
                    small.squeeze(), target_median=0.25,
                    normalize=False, apply_curves=False,
                    blackpoint_sigma=5.0, no_black_clip=False)
            self.stretched_image = np.clip(out, 0.0, 1.0).astype(np.float32, copy=False)
        except Exception:
            m = float(np.nanmax(small)) if small.size else 1.0
            if not np.isfinite(m) or m <= 0:
                m = 1.0
            self.stretched_image = np.clip(small / m, 0.0, 1.0)

    def update_preview(self, label, image):
        if image is None:
            return
        disp = image
        if disp.dtype != np.uint8:
            # simple preview scale to 8-bit
            m = float(np.nanmax(disp)) if disp.size else 1.0
            m = m if np.isfinite(m) and m > 0 else 1.0
            disp = np.clip(disp / m * 255.0, 0, 255).astype(np.uint8, copy=False)

        if disp.ndim == 3 and disp.shape[2] == 3:
            h, w, _ = disp.shape
            qimg = QImage(disp.data, w, h, 3*w, QImage.Format.Format_RGB888)
        else:
            h, w = disp.shape[:2]
            qimg = QImage(disp.data, w, h, w, QImage.Format.Format_Grayscale8)
        scaled = qimg.scaled(label.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        label.setPixmap(QPixmap.fromImage(scaled))

    # -----------------------------
    # Triangle helpers (kept from your version)
    # -----------------------------
    @staticmethod
    def compute_triangle_invariant(tri_points):
        d1 = np.linalg.norm(tri_points[0] - tri_points[1])
        d2 = np.linalg.norm(tri_points[1] - tri_points[2])
        d3 = np.linalg.norm(tri_points[2] - tri_points[0])
        sides = sorted([d1, d2, d3])
        if sides[0] == 0:
            return None
        return (sides[1] / sides[0], sides[2] / sides[0])

    @staticmethod
    def build_triangle_dict(coords):
        tri = Delaunay(coords)
        tri_dict = {}
        for simplex in tri.simplices:
            pts = coords[simplex]
            inv = StellarAlignmentDialog.compute_triangle_invariant(pts)
            if inv is None:
                continue
            inv_key = (round(inv[0], 2), round(inv[1], 2))
            tri_dict.setdefault(inv_key, []).append(simplex)
        return tri_dict

    @staticmethod
    def match_triangles(src_dict, tgt_dict, tol=0.1):
        matches = []
        for inv_src, src_tris in src_dict.items():
            for inv_tgt, tgt_tris in tgt_dict.items():
                if abs(inv_src[0] - inv_tgt[0]) < tol and abs(inv_src[1] - inv_tgt[1]) < tol:
                    for s in src_tris:
                        for t in tgt_tris:
                            matches.append((s, t))
        return matches

    @staticmethod
    def ransac_affine(src_coords, tgt_coords, matches, ransac_iter=500, inlier_thresh=3.0, update_callback=None):
        best_inliers = 0
        best_transform = None
        tgt_tree = KDTree(tgt_coords)
        total = ransac_iter
        for i in range(ransac_iter):
            src_tri, tgt_tri = random.choice(matches)
            pts_src = np.float32([src_coords[j] for j in src_tri])
            pts_tgt = np.float32([tgt_coords[j] for j in tgt_tri])
            transform, _ = cv2.estimateAffine2D(pts_src.reshape(-1, 1, 2),
                                                pts_tgt.reshape(-1, 1, 2),
                                                method=cv2.LMEDS)
            if transform is None:
                continue
            src_aug = np.hstack([src_coords, np.ones((src_coords.shape[0], 1))])
            transformed = (transform @ src_aug.T).T
            inliers = 0
            for pt in transformed:
                dist, _ = tgt_tree.query(pt)
                if dist < inlier_thresh:
                    inliers += 1
            if inliers > best_inliers:
                best_inliers = inliers
                best_transform = np.eye(3, dtype=np.float32)
                best_transform[:2] = transform

            if update_callback is not None and (i % 10 == 0 or i == total - 1):
                progress = int(100 * i / total)
                update_callback(_tr("RANSAC progress: {0}% (Best inliers: {1})").format(progress, best_inliers))
        return best_transform, best_inliers

    def estimate_transform_ransac(self, source_stars, target_stars):
        src_coords = np.array([[s[0], s[1]] for s in source_stars])
        tgt_coords = np.array([[s[0], s[1]] for s in target_stars])
        self.status_label.setText(self.tr("Computing Delaunay triangulation..."))
        src_tri_dict = self.build_triangle_dict(src_coords)
        tgt_tri_dict = self.build_triangle_dict(tgt_coords)
        self.status_label.setText(self.tr("Matching triangles..."))
        matches = self.match_triangles(src_tri_dict, tgt_tri_dict, tol=0.1)
        if len(matches) == 0:
            self.status_label.setText(self.tr("No triangle matches found!"))
            return None, 0
        self.status_label.setText(self.tr("Found {0} candidate triangle matches. Running RANSAC...").format(len(matches)))
        update_callback = lambda msg: self.status_label.setText(msg)
        best_transform, best_inliers = self.ransac_affine(
            src_coords, tgt_coords, matches, ransac_iter=1000, inlier_thresh=3.0, update_callback=update_callback
        )
        return best_transform, best_inliers

    # -----------------------------
    # Astroalign (with backoff) + warp
    # -----------------------------
    def aa_find_transform_with_backoff(self, tgt_gray: np.ndarray, src_gray: np.ndarray):
        """
        Retry astroalign.find_transform() with progressively stricter detection,
        serializing SEP usage via _AA_LOCK; returns (transform_obj, (src_pts, tgt_pts)).
        """
        from setiastro.saspro import astroalign  # deferred: see tools/apply_import_fixes.py (astroalign)
        tgt32 = _masked(tgt_gray, _zero_ignore_mask(tgt_gray))
        src32 = _masked(src_gray, _zero_ignore_mask(src_gray))
        try:
            curr = sep.get_extract_pixstack()
            if curr < 1_500_000:
                sep.set_extract_pixstack(1_500_000)
        except Exception:
            pass

        tries = [
            dict(detection_sigma=5,  min_area=7,  max_control_points=75),
            dict(detection_sigma=12, min_area=9,  max_control_points=75),
            dict(detection_sigma=20, min_area=9,  max_control_points=75),
            dict(detection_sigma=30, min_area=11, max_control_points=75),
            dict(detection_sigma=50, min_area=11, max_control_points=75),
        ]
        last_exc = None
        for kw in tries:
            try:
                global _AA_LOCK
                with _AA_LOCK:
                    return astroalign.find_transform(tgt32, src32, **kw)
            except Exception as e:
                last_exc = e
                if "internal pixel buffer full" in str(e).lower():
                    try:
                        sep.set_extract_pixstack(int(sep.get_extract_pixstack() * 2))
                    except Exception:
                        pass
                continue
        raise last_exc

    def _accept_wcs_fallback(self, wcs_prealigned, reason: str):
        """WCS→Stellar refinement failed but the WCS stage produced a good
        buffer — keep it instead of bailing."""
        self.aligned_image = np.asarray(wcs_prealigned, np.float32)
        self.stretched_image = None
        if self.autostretch_enabled:
            self.apply_autostretch()
        disp = (self.stretched_image if (self.autostretch_enabled and self.stretched_image is not None)
                else self.aligned_image)
        self.update_preview(self.result_preview_label, disp)
        self.status_label.setText(self.tr("Star refinement failed — kept WCS alignment."))
        QApplication.processEvents()
        QMessageBox.information(
            self, self.tr("Alignment Complete"),
            self.tr("Star refinement failed ({0}); kept the WCS (SIP) alignment.").format(reason))

    def run_alignment(self):
        self.status_label.setText(self.tr("Starting Alignment…"))
        QApplication.processEvents()

        method = self._method_key()
        try:
            self._persist_xform_from_dialog()
        except Exception:
            pass

        # Both images chosen? Load each from what its radio says now (a view
        # picked after an earlier run counts). If one is missing, the user has
        # been taken to its picker instead of running the WCS stage on nothing.
        if not self._ensure_side_loaded(True) or not self._ensure_side_loaded(False):
            self.status_label.setText(self.tr("Status: Ready"))
            return

        if method == "wcs":
            return self.run_alignment_wcs()

        # For pure stellar, target is the raw target. For refinement, we first
        # WCS-reproject the target onto the source grid, then star-align that.
        wcs_prealigned = None
        if method == "wcs_stellar":
            wcs_prealigned = self._wcs_prealign_target()
            if wcs_prealigned is None and getattr(self, "_wcs_skip", None) == "cancel":
                self.status_label.setText(self.tr("Status: Ready"))
                return
            if wcs_prealigned is None:
                # couldn't WCS-prealign; _wcs_prealign_target already messaged.
                # fall through to plain stellar on the original target.
                self.status_label.setText(self.tr("WCS prealign unavailable — running stellar only…"))
                QApplication.processEvents()

        # Ensure sources are loaded
        if self.source_from_view_radio.isChecked() and self.stellar_source is None:
            self.load_source_from_view()
        if self.target_from_view_radio.isChecked() and self.stellar_target is None:
            self.load_target_from_view()

        if self.stellar_source is None:
            self._point_at_picker(source=True)
            return
        if self.stellar_target is None:
            self._point_at_picker(source=False)
            return

        # Local helpers (self-contained)
        def _cap_points(src_pts: np.ndarray, tgt_pts: np.ndarray, max_cp: int):
            if src_pts.shape[0] <= max_cp:
                return src_pts, tgt_pts
            idx = np.linspace(0, src_pts.shape[0] - 1, max_cp, dtype=int)
            return src_pts[idx], tgt_pts[idx]

        def _estimate_transform_from_pairs(model: str,
                                        src_xy: np.ndarray,
                                        tgt_xy: np.ndarray,
                                        h_reproj: float) -> tuple[str, object]:
            """
            Returns (kind, transform):
            kind="affine"      -> 2x3 float32
            kind="homography"  -> 3x3 float32
            kind="poly3|poly4" -> callable(img, out_hw)->img  (base warp + polynomial residual)
            """
            model = (model or "affine").lower()

            # Base model first (affine or homography)
            if model == "homography":
                H, _ = cv2.findHomography(src_xy, tgt_xy, method=cv2.RANSAC,
                                        ransacReprojThreshold=float(h_reproj))
                if H is None:
                    raise RuntimeError("Homography estimation failed.")
                base_kind, base_X = "homography", np.array(H, dtype=np.float64)
            else:
                A, _ = cv2.estimateAffine2D(src_xy, tgt_xy, method=cv2.RANSAC,
                                            ransacReprojThreshold=float(h_reproj))
                if A is None:
                    raise RuntimeError("Affine estimation failed.")
                base_kind, base_X = "affine", np.array(A, dtype=np.float64)

            if model not in ("poly3", "poly4"):
                return base_kind, base_X

            # Predict with base model
            if base_kind == "affine":
                ones = np.ones((src_xy.shape[0], 1), dtype=np.float32)
                P = np.hstack([src_xy, ones])
                pred_on_ref = (base_X @ P.T).T
            else:
                ones = np.ones((src_xy.shape[0], 1), dtype=np.float32)
                P = np.hstack([src_xy, ones]).T
                Q = (base_X @ P)
                pred_on_ref = (Q[:2, :] / Q[2:3, :]).T

            # Inlier selection for stable poly residual fit
            resid = np.linalg.norm(pred_on_ref - tgt_xy, axis=1)
            r_thresh = max(2.0, h_reproj * 1.5)
            inliers = resid < r_thresh
            if inliers.sum() < 20:
                return base_kind, base_X

            P_ref  = tgt_xy[inliers].astype(np.float32)
            P_pred = pred_on_ref[inliers].astype(np.float32)

            # Normalize to [0,1] domain for conditioning
            Hh, Ww = self.stellar_source.shape[:2]  # or use reference size if you prefer
            scale = np.array([Ww, Hh], dtype=np.float32)
            P_ref_n  = P_ref / scale
            P_pred_n = P_pred / scale

            order = 3 if model == "poly3" else 4
            t_poly = PolynomialTransform()
            ok = t_poly.estimate(P_ref_n, P_pred_n, order=order)  # ref_n -> basewarped_n
            if not ok:
                return base_kind, base_X

            def _warp_poly_residual(img: np.ndarray, out_hw: tuple[int,int]) -> np.ndarray:
                Hout, Wout = out_hw

                # Pass A: base warp to reference grid (anti-ring clamped).
                # Color case batches the per-channel call into one HWC warp
                # so the star mask is computed max-across-channels (see
                # _warp_antiring docstring for the OSC regression this fixes).
                if base_kind == "affine":
                    def _wa(ch, flags):
                        return cv2.warpAffine(ch, base_X, (Wout, Hout),
                                              flags=flags, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                    if img.ndim == 2:
                        if not img.flags['C_CONTIGUOUS']:
                            img = np.ascontiguousarray(img)
                        base_img = _warp_antiring(lambda: _wa(img, cv2.INTER_LANCZOS4),
                                                  lambda: _wa(img, cv2.INTER_LINEAR))
                    elif img.shape[2] <= 4:
                        _img = img if img.flags['C_CONTIGUOUS'] else np.ascontiguousarray(img)
                        base_img = _warp_antiring(lambda: _wa(_img, cv2.INTER_LANCZOS4),
                                                  lambda: _wa(_img, cv2.INTER_LINEAR))
                    else:
                        base_img = _warp_hwc_antiring(
                            img.shape[2],
                            lambda c: _wa(np.ascontiguousarray(img[..., c]), cv2.INTER_LANCZOS4),
                            lambda c: _wa(np.ascontiguousarray(img[..., c]), cv2.INTER_LINEAR),
                        )
                else:
                    def _wp(ch, flags):
                        return cv2.warpPerspective(ch, base_X, (Wout, Hout),
                                                   flags=flags, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                    if img.ndim == 2:
                        if not img.flags['C_CONTIGUOUS']:
                            img = np.ascontiguousarray(img)
                        base_img = _warp_antiring(lambda: _wp(img, cv2.INTER_LANCZOS4),
                                                  lambda: _wp(img, cv2.INTER_LINEAR))
                    elif img.shape[2] <= 4:
                        _img = img if img.flags['C_CONTIGUOUS'] else np.ascontiguousarray(img)
                        base_img = _warp_antiring(lambda: _wp(_img, cv2.INTER_LANCZOS4),
                                                  lambda: _wp(_img, cv2.INTER_LINEAR))
                    else:
                        base_img = _warp_hwc_antiring(
                            img.shape[2],
                            lambda c: _wp(np.ascontiguousarray(img[..., c]), cv2.INTER_LANCZOS4),
                            lambda c: _wp(np.ascontiguousarray(img[..., c]), cv2.INTER_LINEAR),
                        )

                # Pass B: polynomial residual via inverse_map (ref->basewarped), with normalization
                class _InvMap:
                    def __call__(self, coords):
                        coords_n = coords.astype(np.float32) / scale
                        mapped_n = t_poly(coords_n)
                        return mapped_n * scale

                inv = _InvMap()
                try:
                    out = warp(base_img.astype(np.float32, copy=False),
                            inverse_map=inv,
                            output_shape=(Hout, Wout),
                            preserve_range=True,
                            channel_axis=(-1 if base_img.ndim == 3 else None))
                except TypeError:
                    # older skimage: per-channel
                    if base_img.ndim == 2:
                        out = warp(base_img.astype(np.float32), inverse_map=inv,
                                output_shape=(Hout, Wout), preserve_range=True)
                    else:
                        out = np.stack([warp(np.ascontiguousarray(base_img[..., c].astype(np.float32)), inverse_map=inv,
                                            output_shape=(Hout, Wout), preserve_range=True)
                                        for c in range(base_img.shape[2])], axis=2)
                return out.astype(np.float32, copy=False)

            return f"poly{order}", _warp_poly_residual


        # Prepare grayscale for detection
        src = self.stellar_source
        tgt = wcs_prealigned if wcs_prealigned is not None else self.stellar_target
        src_gray = np.mean(src, axis=2) if src.ndim == 3 else src
        tgt_gray = np.mean(tgt, axis=2) if tgt.ndim == 3 else tgt

        # Read dialog prefs
        model = ["affine", "homography", "poly3", "poly4"][self.xf_model.currentIndex()]
        max_cp = int(self.xf_maxcp.value())
        #ds = int(self.xf_downsample.value())
        h_reproj = float(self.xf_h_reproj.value())

        # Downsample for faster star matching (solve stage only)
        #if ds > 1:
        ##    new_ref = (max(1, src_gray.shape[1] // ds), max(1, src_gray.shape[0] // ds))
        #    new_tgt = (max(1, tgt_gray.shape[1] // ds), max(1, tgt_gray.shape[0] // ds))
        #    src_small = cv2.resize(src_gray, new_ref, interpolation=cv2.INTER_AREA)
        #    tgt_small = cv2.resize(tgt_gray, new_tgt, interpolation=cv2.INTER_AREA)
        #else:
        #    src_small, tgt_small = src_gray, tgt_gray
        src_small, tgt_small = src_gray, tgt_gray

        pairs = None
        if wcs_prealigned is not None:
            _minarea = int(_align_prefs(self.settings).get("minarea", 10))
            pairs = _proximity_match_pairs(
                tgt_small, src_small,
                det_sigma=float(self.xf_det_sigma.value()),
                minarea=_minarea, tol_px=5.0)

        if pairs is not None:
            src_xy, tgt_xy = pairs
            self.status_label.setText(
                self.tr("Matched {0} stars by proximity (WCS pre-aligned).").format(len(src_xy)))
        else:
            try:
                transform_obj, (src_pts_s, tgt_pts_s) = \
                    self.aa_find_transform_with_backoff(tgt_small, src_small)
            except Exception as e:
                if wcs_prealigned is not None:
                    return self._accept_wcs_fallback(wcs_prealigned, f"astroalign: {e}")
                if method == "stellar":
                    if self._offer_wcs_after_star_failure(e):
                        return self.run_alignment()
                    self.status_label.setText(self.tr("Star matching failed."))
                    return
                QMessageBox.warning(self, self.tr("Alignment Error"), self.tr("Astroalign failed: {0}").format(e))
                return
            src_xy = np.asarray(src_pts_s, dtype=np.float32)
            tgt_xy = np.asarray(tgt_pts_s, dtype=np.float32)

            # Meridian-flip pre-rotate.
            # Astroalign finds correct ~180° correspondences for a flipped
            # pair, but its similarity LS fit then carries a fractional-
            # degree rotation residual pulled by sub-pixel centroid noise.
            # The downstream Lanczos warp of that near-180° rotation is
            # what gives the "almost right" ghosting on stacked, flipped
            # halves. Fix: if the solve reports a rotation in the 180°
            # window, physically rotate the target buffers with
            # np.rot90(..., 2) (bit-exact, no interpolation) and redo the
            # solve. The downstream warp then only resamples a sub-pixel
            # residual.
            try:
                _P = np.asarray(transform_obj.params, dtype=np.float64)
                _A = _P[:2, :3] if _P.shape == (3, 3) else np.asarray(_P, np.float64).reshape(2, 3)
            except Exception:
                _A = None
            # Both signals active: rotation window OR huge translation. The
            # second signal is what catches the case where the solver fell
            # back to a translation-dominated solution and the rotation
            # reading alone would miss it.
            if _A is not None and _is_near_180(_A, src_shape=tgt_gray.shape[:2]):
                self.status_label.setText(self.tr(
                    "Meridian flip detected — pre-rotating target 180° and re-solving…"))
                QApplication.processEvents()
                tgt = np.ascontiguousarray(tgt[::-1, ::-1]) if tgt.ndim == 2 \
                        else np.ascontiguousarray(tgt[::-1, ::-1, :])
                tgt_gray = np.ascontiguousarray(tgt_gray[::-1, ::-1])
                tgt_small = tgt_gray  # downsample stage currently off in dialog
                try:
                    transform_obj, (src_pts_s, tgt_pts_s) = \
                        self.aa_find_transform_with_backoff(tgt_small, src_small)
                except Exception as e:
                    QMessageBox.warning(
                        self, self.tr("Alignment Error"),
                        self.tr("Re-solve after meridian pre-rotation failed: {0}").format(e))
                    return
                src_xy = np.asarray(src_pts_s, dtype=np.float32)
                tgt_xy = np.asarray(tgt_pts_s, dtype=np.float32)

        src_xy, tgt_xy = _cap_points(src_xy, tgt_xy, max_cp)

        # If we solved on a downsampled pair, re-fit transform at full resolution for accuracy
        #if ds > 1:
        #    src_xy *= ds
        #    tgt_xy *= ds

        # Estimate chosen transform on (possibly rescaled) full-res pairs
        try:
            kind, X = _estimate_transform_from_pairs(model, src_xy, tgt_xy, h_reproj)
        except Exception as e:
            if wcs_prealigned is not None:
                return self._accept_wcs_fallback(wcs_prealigned, self.tr("transform estimation: {0}").format(e))
            QMessageBox.warning(self, self.tr("Alignment Error"), self.tr("Transform estimation failed: {0}").format(e))
            return

        self.status_label.setText(self.tr("Warping target image…"))
        QApplication.processEvents()
        H, W = src.shape[:2]

        # Apply the transform.
        # Color case: ONE batched call so _warp_antiring builds the mask from
        # max-across-channels (fixes the OSC narrowband dark-ring regression).
        if kind == "affine":
            def _wa(ch, flags):
                return cv2.warpAffine(ch, X, (W, H), flags=flags,
                                      borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            if tgt.ndim == 2:
                warped_target = _warp_antiring(lambda: _wa(tgt, cv2.INTER_LANCZOS4),
                                               lambda: _wa(tgt, cv2.INTER_LINEAR))
            elif tgt.shape[2] <= 4:
                _tgt = tgt if tgt.flags['C_CONTIGUOUS'] else np.ascontiguousarray(tgt)
                warped_target = _warp_antiring(lambda: _wa(_tgt, cv2.INTER_LANCZOS4),
                                               lambda: _wa(_tgt, cv2.INTER_LINEAR))
            else:
                warped_target = _warp_hwc_antiring(
                    tgt.shape[2],
                    lambda i: _wa(np.ascontiguousarray(tgt[..., i]), cv2.INTER_LANCZOS4),
                    lambda i: _wa(np.ascontiguousarray(tgt[..., i]), cv2.INTER_LINEAR),
                )
            transform_3x3 = np.eye(3, dtype=np.float32); transform_3x3[:2] = X
            _note = (self.tr("NOTE: WCS/SIP reprojection was applied first; this matrix is\n"
                             "only the residual star-refinement on top of that alignment.")
                     if wcs_prealigned is not None else None)
            self.show_transform_info(transform_3x3, stage_note=_note)

        elif kind == "homography":
            def _wp(ch, flags):
                return cv2.warpPerspective(ch, X, (W, H), flags=flags,
                                           borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            if tgt.ndim == 2:
                warped_target = _warp_antiring(lambda: _wp(tgt, cv2.INTER_LANCZOS4),
                                               lambda: _wp(tgt, cv2.INTER_LINEAR))
            elif tgt.shape[2] <= 4:
                _tgt = tgt if tgt.flags['C_CONTIGUOUS'] else np.ascontiguousarray(tgt)
                warped_target = _warp_antiring(lambda: _wp(_tgt, cv2.INTER_LANCZOS4),
                                               lambda: _wp(_tgt, cv2.INTER_LINEAR))
            else:
                warped_target = _warp_hwc_antiring(
                    tgt.shape[2],
                    lambda i: _wp(np.ascontiguousarray(tgt[..., i]), cv2.INTER_LANCZOS4),
                    lambda i: _wp(np.ascontiguousarray(tgt[..., i]), cv2.INTER_LINEAR),
                )
            # Optional: show homography info as well
            try:
                _note = (self.tr("NOTE: WCS/SIP reprojection was applied first; this matrix is\n"
                                 "only the residual star-refinement on top of that alignment.")
                         if wcs_prealigned is not None else None)
                self.show_transform_info(np.array(X, dtype=np.float64, copy=False), stage_note=_note)
            except Exception:
                pass

        else:  # polynomial residual callable
            try:
                warped_target = X(tgt, (H, W))
            except Exception as e:
                QMessageBox.warning(self, self.tr("Alignment Error"), self.tr("Polynomial warp failed ({0}); falling back to affine.").format(e))


        # Store + preview (with optional AutoStretch)
        self.aligned_image = warped_target.astype(np.float32, copy=False)
        self.stretched_image = None
        if self.autostretch_enabled:
            self.apply_autostretch()

        disp = self.stretched_image if (self.autostretch_enabled and self.stretched_image is not None) else self.aligned_image
        self.update_preview(self.result_preview_label, disp)

        if wcs_prealigned is not None:
            _resid_txt = self.tr("a residual correction")   # poly: no single scalar
            try:
                if kind == "affine":
                    A = np.asarray(X, np.float64).reshape(2, 3)
                    _resid_txt = self.tr("a {0:.1f}px residual correction").format(
                        float(np.hypot(A[0, 2], A[1, 2])))
                elif kind == "homography":
                    Hm = np.asarray(X, np.float64).reshape(3, 3)
                    w = Hm[2, 2] if abs(Hm[2, 2]) > 1e-12 else 1.0
                    _resid_txt = self.tr("a {0:.1f}px residual correction").format(
                        float(np.hypot(Hm[0, 2] / w, Hm[1, 2] / w)))
            except Exception:
                pass
            _label = self.tr("WCS/SIP reprojection + {0} refinement").format(model)
            _detail = self.tr("WCS/SIP reprojection did the primary alignment "
                              "(scale, rotation, orientation, field of view); the {0} "
                              "star pass then applied {1}.").format(model, _resid_txt)
        else:
            _label = model
            _detail = self.tr("Aligned using {0} star matching.").format(model)

        self.status_label.setText(self.tr("Alignment complete ({0}).").format(_label))
        QApplication.processEvents()
        QMessageBox.information(self, self.tr("Alignment Complete"), _detail)



    def show_transform_info(self, matrix, *, stage_note: str | None = None):
        a, b, tx = matrix[0]
        c, d, ty = matrix[1]
        translation = (tx, ty)
        scale_x = np.sqrt(a * a + c * c)
        rotation_rad = np.arctan2(c, a)
        rotation_deg = np.degrees(rotation_rad)
        shear = (a * b + c * d) / (a * a + c * c) if (a * a + c * c) != 0 else 0.0
        det = a * d - b * c
        scale_y = det / scale_x if scale_x != 0 else 0.0

        info_text = self.tr(
            "Transformation Matrix:\n\n"
            "[{0:.3f}  {1:.3f}  {2:.3f}]\n"
            "[{3:.3f}  {4:.3f}  {5:.3f}]\n"
            "[0.000  0.000  1.000]\n\n"
            "Translation: (tx, ty) = ({2:.3f}, {5:.3f})\n"
            "Scaling: scale_x = {6:.3f}, scale_y = {7:.3f}\n"
            "Rotation: {8:.2f}°\n"
            "Skew (shear): {9:.3f}\n"
        ).format(a, b, tx, c, d, ty, scale_x, scale_y, rotation_deg, shear)
        if stage_note:
            info_text += f"\n{stage_note}\n"

        info_dialog = QDialog(self)
        info_dialog.setWindowTitle(self.tr("Transformation Matrix Details"))
        layout = QVBoxLayout(info_dialog)

        text_edit = QTextEdit(info_dialog)
        text_edit.setReadOnly(True)
        text_edit.setText(info_text)
        layout.addWidget(text_edit)

        button_box = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok, info_dialog)
        button_box.accepted.connect(info_dialog.accept)
        layout.addWidget(button_box)

        info_dialog.show()

    def _output_image(self) -> np.ndarray | None:
        if self.aligned_image is None:
            point_at(self.btn_run, self.tr(
                "Click Run Alignment first, then send the result with Apply to Active View or "
                "Create New View."))
            return None
        img = self.aligned_image
        # if original target was mono and we produced a 3-channel array, collapse back
        if self.target_was_mono and img.ndim == 3 and img.shape[2] >= 1:
            img = img[..., 0]
        if img.dtype != np.float32:
            img = img.astype(np.float32, copy=False)
        return img

    def apply_to_active_view(self):
        img = self._output_image()
        if img is None:
            return
        if not self._docman:
            QMessageBox.warning(self, self.tr("Stellar Alignment"), self.tr("No document manager available."))
            return
        self._docman.update_active_document(
            img, metadata={"description": "Stellar aligned image"},
            step_name="Stellar Alignment"
        )
        QMessageBox.information(self, self.tr("Stellar Alignment"), self.tr("Applied to active view."))
        self.accept()

    def _proposed_title(self) -> str:
        # Base the title on the TARGET (the image that was aligned),
        # with a suffix indicating what it was aligned to.
        target_name = ""
        source_name = ""

        # Get target name
        if self.target_from_view_radio.isChecked():
            try:
                doc = self.target_view_combo.currentData()
                target_name = doc.display_name() if callable(getattr(doc, "display_name", None)) else getattr(doc, "display_name", None)
                if not isinstance(target_name, str):
                    target_name = _fmt_doc_title(doc)
            except Exception:
                target_name = ""
        elif self.target_file_path:
            target_name = os.path.splitext(os.path.basename(self.target_file_path))[0]

        # Get source name (for the suffix)
        if self.source_from_view_radio.isChecked():
            try:
                doc = self.source_view_combo.currentData()
                source_name = doc.display_name() if callable(getattr(doc, "display_name", None)) else getattr(doc, "display_name", None)
                if not isinstance(source_name, str):
                    source_name = _fmt_doc_title(doc)
            except Exception:
                source_name = ""
        elif self.source_file_path:
            source_name = os.path.splitext(os.path.basename(self.source_file_path))[0]

        if target_name and source_name:
            return f"{target_name}_aligned_to_{source_name}"
        if target_name:
            return f"{target_name}_aligned"
        if source_name:
            return f"aligned_to_{source_name}"
        return "Aligned"

    def create_new_view(self):
        img = self._output_image()
        if img is None:
            return
        if not self._docman:
            QMessageBox.warning(self, self.tr("Stellar Alignment"), self.tr("No document manager available."))
            return
        meta = {"step_name": "Stellar Alignment", "description": "Stellar aligned image",
                "is_mono": bool(self.target_was_mono)}
        newdoc = self._docman.open_array(img, metadata=meta, title=self._proposed_title())
        if hasattr(self.parent_window, "_spawn_subwindow_for"):
            self.parent_window._spawn_subwindow_for(newdoc)
        QMessageBox.information(self, self.tr("Stellar Alignment"), self.tr("Created a new view."))
        self.accept()


# ---------------------------------------------------------------------
# Registration (batch) — unchanged behavior; no slots, only files or view as ref
# ---------------------------------------------------------------------
class RegistrationWorkerSignals(QObject):
    progress = pyqtSignal(str)
    result = pyqtSignal(str)
    error = pyqtSignal(str)
    result_transform = pyqtSignal(str, object)  # (orig_file_path, transform_matrix)


# Identity transform (2x3)
IDENTITY_2x3 = np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float64)

def _to3x3_affine(A2x3: np.ndarray) -> np.ndarray:
    A = np.asarray(A2x3, np.float64).reshape(2,3)
    return np.vstack([A, [0,0,1]])

def _from3x3_affine(A3: np.ndarray) -> np.ndarray:
    return np.asarray(A3, np.float64)[:2,:]

def _S(ds: float, full_wh=None, ds_wh=None) -> np.ndarray:
    """
    Full-res -> DS pixel coordinates (3x3), matching cv2.resize's pixel-centre
    mapping:  x_full = sx * (x_ds + 0.5) - 0.5,  sx = W / W_ds.

    full_wh: (W, H) of the full-res image. ds_wh: (W_ds, H_ds) it was resized
    to; defaults to (W // ds, H // ds). Without full_wh the scale is taken as
    exactly ds. The true scale and the half-pixel term matter: dropping them
    shifts frames rotated ~180° vs the reference (meridian flip) by a few px.
    """
    ds = float(ds)
    if full_wh is None:
        sx = sy = ds
    else:
        W, H = float(full_wh[0]), float(full_wh[1])
        if ds_wh is None:
            ds_wh = (max(1, int(W // ds)), max(1, int(H // ds)))
        sx, sy = W / float(ds_wh[0]), H / float(ds_wh[1])
    return np.array([[1.0/sx, 0, 0.5/sx - 0.5],
                     [0, 1.0/sy, 0.5/sy - 0.5],
                     [0, 0, 1]], np.float64)

# The lift/downscale helpers take the DS transform as mapping the source DS grid
# onto the reference DS grid. S_ref / S_src are _S() matrices for each image;
# S_src defaults to S_ref (e.g. a delta solved between two reference-grid images).

def lift_affine_2x3_from_ds(A_ds_2x3: np.ndarray, ds: float,
                            S_ref: np.ndarray | None = None,
                            S_src: np.ndarray | None = None) -> np.ndarray:
    S_ref = _S(ds) if S_ref is None else S_ref
    S_src = S_ref if S_src is None else S_src
    A3_full = np.linalg.inv(S_ref) @ _to3x3_affine(A_ds_2x3) @ S_src
    return _from3x3_affine(A3_full)

def downscale_affine_2x3_to_ds(A_full_2x3: np.ndarray, ds: float,
                               S_ref: np.ndarray | None = None,
                               S_src: np.ndarray | None = None) -> np.ndarray:
    S_ref = _S(ds) if S_ref is None else S_ref
    S_src = S_ref if S_src is None else S_src
    A3_ds = S_ref @ _to3x3_affine(A_full_2x3) @ np.linalg.inv(S_src)
    return _from3x3_affine(A3_ds)

def lift_homography_from_ds(H_ds: np.ndarray, ds: float,
                            S_ref: np.ndarray | None = None,
                            S_src: np.ndarray | None = None) -> np.ndarray:
    S_ref = _S(ds) if S_ref is None else S_ref
    S_src = S_ref if S_src is None else S_src
    return np.linalg.inv(S_ref) @ np.asarray(H_ds, np.float64) @ S_src


# ─────────────────────────────────────────────────────────────────────
# Meridian-flip aware solve
#
# A GEM meridian flip is a pure 180° rotation (det=+1, no reflection).
# Astroalign's invariants + parity-aware RANSAC find the correct
# correspondences, but the final similarity LS fit is biased by
# sub-pixel centroid noise: for θ≈180° the sin(θ) component is tiny
# and gets pulled by noise, giving a fractional-degree rotation
# residual. Lanczos resampling of a near-180° rotation then imprints
# a per-frame PSF variation across the frame (bigger at the edges
# than at the center), which stacks into the "almost right" ghosting
# we see on flipped halves.
#
# Fix: if the solve reports a rotation in a 180° window, redo the
# solve on np.rot90(src, 2) — a bit-exact point reflection — and
# compose T_final = T_residual @ T_180. Astroalign then only has to
# recover a small residual, and the finalize warp performs a single
# sub-pixel resample instead of a full 180° rotation on top of the
# refinement.
# ─────────────────────────────────────────────────────────────────────

# Rotation window (deg) that triggers meridian-flip pre-rotate. Widened
# from the original [150, 210] to [135, 225] because the OSC narrowband
# dark-ring regression showed real-world flips landing at ~140° / ~220°
# when the imaging train isn't perfectly orthogonal — those fell outside
# the old window, so the solver's near-180° result ran through the final
# Lanczos warp (which is where the ring artifact actually gets imprinted).
# A false trigger costs one extra solve pass; the composed transform is
# numerically identical to the direct solve, so correctness is unaffected.
_MERIDIAN_LOW_DEG  = 135.0
_MERIDIAN_HIGH_DEG = 225.0

# Quarter-turn window (deg) that triggers 90°/270° bit-exact pre-rotate.
# Rare in GEM imaging — mostly a cover for users who rotated the imaging
# train 90° between sessions, or alt-az rigs where field rotation chewed
# through a quarter turn across a long run. Same half-width as the
# meridian window (±45°) so the three quarter-turn buckets (90, 180, 270)
# cover the circle without overlap and without leaving gaps.
_QUARTER_TURN_HALF_WIDTH_DEG = 45.0

# Fraction of (W, H) that |tx|, |ty| must EACH exceed for the translation
# test to flag a flip. A pure 180° point reflection in an H×W canvas
#sasproduces tx ≈ (W - 1) and ty ≈ (H - 1), so magnitudes close to 1.0*W/H.
# A normal frame-to-frame drift is a few hundred px — well under 0.5
# fractions of the canvas even on short-focal rigs. 0.5 is wide enough
# to catch borderline cases where the solver absorbed part of the flip
# into translation and the rotation reading is weak, and narrow enough
# that a real wide drift (dithering, re-centering between runs) will
# not false-trigger.
_MERIDIAN_TRANSLATION_FRAC = 0.5


def _rot_angle_deg_2x3(T2x3: np.ndarray) -> float:
    """
    Dominant rotation angle (deg, signed) of a 2x3 affine. Robust to
    uniform scale; for a mild shear the atan2 of the (sin, cos)
    components still returns a value close to the true orientation,
    which is all we need for the 180° window test.
    """
    A = np.asarray(T2x3, np.float64).reshape(2, 3)
    return float(np.degrees(np.arctan2(A[1, 0], A[0, 0])))


def _translation_magnitudes(T2x3: np.ndarray) -> tuple[float, float]:
    """Return (|tx|, |ty|) from a 2x3 affine."""
    A = np.asarray(T2x3, np.float64).reshape(2, 3)
    return float(abs(A[0, 2])), float(abs(A[1, 2]))


def _is_near_180(T2x3: np.ndarray,
                 src_shape: tuple | None = None,
                 translation_frac: float = _MERIDIAN_TRANSLATION_FRAC) -> bool:
    """
    True iff T encodes a near-180° rotation OR a translation large enough
    that it can only be explained by one.

    Two orthogonal signals, OR-ed together:

    1. Rotation window. |atan2(a10, a00)| in [150°, 210°] catches the
       straightforward case: solver recovered the ~180° rotation cleanly.
       The LS fit's sub-pixel residual on sin(θ)/cos(θ) does not move the
       dominant angle out of this window — a near-180° result reads near
       180° in atan2 regardless of the fractional-degree bias.

    2. Translation-magnitude test (only when src_shape is provided).
       A 2x3 that maps source pixel x -> ref pixel y via y = A·x + t,
       applied to the image center (W/2, H/2) with a point reflection
       (a00 ≈ -1, a11 ≈ -1), gives y_center ≈ -x_center + t, so the
       translation vector must be roughly (W, H) in magnitude to bring
       the reflected image back onto the ref canvas. A normal frame-pair
       alignment has |t| of order a few hundred px even for aggressive
       dithering — nowhere near 0.5*W or 0.5*H on real sensors.

       The translation-magnitude test is the backup signal for the case
       the user described: when the solver gets confused on a flipped
       pair and returns something where the rotation reading is weak or
       absorbed into translation. If |tx| > frac*W AND |ty| > frac*H
       (both axes), it's a meridian flip and nothing else — no legitimate
       frame-pair alignment produces that.

    When src_shape is None, only the rotation window applies (back-
    compatible with earlier call sites and with cases where we don't
    know the canvas size for ratio-ing).
    """
    if T2x3 is None:
        return False
    try:
        # Signal 1: rotation window
        if _MERIDIAN_LOW_DEG <= abs(_rot_angle_deg_2x3(T2x3)) <= _MERIDIAN_HIGH_DEG:
            return True
        # Signal 2: translation that can only be explained by a point
        # reflection in the canvas. Both axes must be well above the
        # threshold — a wide one-axis drift (e.g. a mosaic step) will
        # fail the AND and not false-trigger.
        if src_shape is not None:
            H = int(src_shape[0]); W = int(src_shape[1])
            tx, ty = _translation_magnitudes(T2x3)
            if tx > translation_frac * W and ty > translation_frac * H:
                return True
        return False
    except Exception:
        return False


def _rot180_affine_2x3(H: int, W: int) -> np.ndarray:
    """
    2x3 that reproduces np.rot90(img, 2) exactly for an H×W image:
    new_x = (W-1) - x, new_y = (H-1) - y.

    This is a bit-exact point reflection — no interpolation, no bias.
    Composing a solver's near-180° result with this inverse means the
    downstream Lanczos warp performs a single sub-pixel resample
    instead of a near-180° rotation that would carry per-frame PSF
    drift across the stack.
    """
    return np.array([[-1.0, 0.0, float(W - 1)],
                     [0.0, -1.0, float(H - 1)]], dtype=np.float64)


def _compose_affine_2x3(A2x3: np.ndarray, B2x3: np.ndarray) -> np.ndarray:
    """Return A ∘ B as 2x3 (apply B first, then A)."""
    A3 = np.vstack([np.asarray(A2x3, np.float64).reshape(2, 3), [0, 0, 1]])
    B3 = np.vstack([np.asarray(B2x3, np.float64).reshape(2, 3), [0, 0, 1]])
    return (A3 @ B3)[:2, :]


def _rotk_affine_2x3(k: int, H: int, W: int) -> np.ndarray:
    """
    2x3 that reproduces np.rot90(img, k) exactly for an H×W image.

    k is taken mod 4:
      0 : identity        (new_x = x,         new_y = y)
      1 : 90° CCW         (new_x = y,         new_y = (W-1) - x)   shape -> (W, H)
      2 : 180°            (new_x = (W-1) - x, new_y = (H-1) - y)
      3 : 270° CCW / 90° CW
                          (new_x = (H-1) - y, new_y = x)           shape -> (W, H)

    Bit-exact point reflections (no interpolation, no bias). Composing a
    solver's near-quarter-turn result with the inverse of the matching
    rot-k means the downstream Lanczos warp performs a single sub-pixel
    resample instead of a near-quarter-turn rotation that would carry
    per-frame PSF drift across the stack — same reasoning as _rot180_affine_2x3,
    extended to the full quarter-turn family.
    """
    k = int(k) & 3
    if k == 0:
        return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    if k == 1:
        return np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, float(W - 1)]], dtype=np.float64)
    if k == 2:
        return np.array([[-1.0, 0.0, float(W - 1)], [0.0, -1.0, float(H - 1)]], dtype=np.float64)
    # k == 3
    return np.array([[0.0, -1.0, float(H - 1)], [1.0, 0.0, 0.0]], dtype=np.float64)


def _nearest_quarter_turn(T2x3: np.ndarray,
                          src_shape: tuple | None = None,
                          half_width_deg: float = _QUARTER_TURN_HALF_WIDTH_DEG,
                          translation_frac: float = _MERIDIAN_TRANSLATION_FRAC) -> int:
    """
    Return the quarter-turn count k ∈ {0, 1, 2, 3} that best matches the
    rotation component of T, or 0 if T is close to identity (no pre-rotate
    needed). Only non-zero values trigger the bit-exact pre-rotate path.

    Rotation signal: wrap the signed atan2 angle to [-180, 180) and bucket
    it by nearest multiple of 90°. k is returned only when the angle is
    within ±half_width_deg of its bucket centre; otherwise 0.

    Translation backup (180° only, when src_shape is given): a solve that
    absorbed the flip into translation reads near-zero rotation but has
    |tx|≈W AND |ty|≈H. Covers the same case the previous _is_near_180
    guarded against so this function is a drop-in replacement.
    """
    if T2x3 is None:
        return 0
    try:
        ang = _rot_angle_deg_2x3(T2x3)
        # Nearest multiple of 90°, folded onto the circle.
        k = int(round(ang / 90.0)) & 3    # 0, 1, 2, or 3
        if k != 0 and abs(ang - 90.0 * (k if k <= 2 else k - 4)) <= half_width_deg:
            return k
        # Also check the k==2 (180°) bucket via the explicit meridian window
        # — tolerant to a 1-degree slop between round() and the half-width check.
        if _MERIDIAN_LOW_DEG <= abs(ang) <= _MERIDIAN_HIGH_DEG:
            return 2
        # Translation backup (180° only — the k=1/3 point reflections produce
        # swapped-axis translations that are hard to disambiguate from mosaic
        # steps without matching the solver's recovered shape).
        if src_shape is not None:
            H = int(src_shape[0]); W = int(src_shape[1])
            tx, ty = _translation_magnitudes(T2x3)
            if tx > translation_frac * W and ty > translation_frac * H:
                return 2
        return 0
    except Exception:
        return 0


def _solve_with_meridian_check(src_gray: np.ndarray,
                               ref_gray: np.ndarray,
                               solver,
                               *,
                               log=None) -> np.ndarray | None:
    """
    Run `solver(src, ref) -> 2x3 or None`. If the result is a near-
    quarter-turn rotation (90°, 180°, or 270°), redo the solve on the
    matching bit-exact np.rot90(src, k) and fold the pre-rotation back
    in so the returned 2x3 still maps ORIGINAL src coords -> ref coords.

    Rationale: the triangle+vote stage recovers the correct quarter-turn
    correspondences, but a least-squares similarity fit biased by sub-
    pixel centroid noise leaves a fractional-degree rotation residual.
    Lanczos resampling of a near-quarter-turn rotation then imprints a
    position-dependent PSF variation per frame that stacks into visible
    ringing on bright stars (the OSC dark-ring regression we chased
    through 1.22.6). Pre-rotating the source with a bit-exact np.rot90
    collapses the final warp to a sub-pixel residual correction, which
    the resampler handles cleanly and uniformly across the stack.

    Covers 90° / 270° in addition to the original 180° meridian flip:
    rare for GEM runs but exactly the case a user who rotated the
    imaging train between sessions, or an alt-az rig with heavy field
    rotation, falls into. For those angles a Lanczos warp rings just as
    badly as it does near 180°; the bit-exact rot90 fixes all three.

    Returns a 2x3 (same contract as `solver`) or None if both
    attempts fail.
    """
    Hs, Ws = src_gray.shape[:2]
    T = solver(src_gray, ref_gray)
    # Pass the SOURCE canvas size so the translation-magnitude backup
    # signal is active for the 180° case. The translation test catches
    # the case where the solver absorbed the flip into translation and
    # the rotation reading alone is weak — for example, a huge |tx|≈W,
    # |ty|≈H transform with a00, a11 that read closer to 0° than 180°
    # because of RANSAC bias.
    k = _nearest_quarter_turn(T, src_shape=(Hs, Ws)) if T is not None else 0
    if T is None or k == 0:
        return T

    # Bit-exact rotation: no kernel, no interpolation, no bias. For k=2
    # (meridian flip) this is the familiar [::-1, ::-1]; for k=1/3 the
    # output shape swaps H and W, which numpy and the solver both handle.
    src_rot = np.ascontiguousarray(np.rot90(src_gray, k))
    T_resid = solver(src_rot, ref_gray)
    if T_resid is None:
        # Pre-rotate path couldn't find a solve at all — keep the
        # original. We don't want to turn a solved frame into a
        # dropped one just because the fallback path failed.
        if log:
            try:
                _tag = {1: "quarter-turn 90°", 2: "meridian-flip",
                        3: "quarter-turn 270°"}.get(k, f"quarter-turn k={k}")
                log(f"[{_tag}] detected, but pre-rotated solve "
                    "failed; keeping original transform")
            except Exception:
                pass
        return T

    T_rotk = _rotk_affine_2x3(k, Hs, Ws)
    T_final = _compose_affine_2x3(T_resid, T_rotk)

    if log:
        try:
            orig_ang  = _rot_angle_deg_2x3(T)
            orig_tx, orig_ty = _translation_magnitudes(T)
            resid_ang = _rot_angle_deg_2x3(T_resid)
            _tag = {1: "quarter-turn 90°", 2: "meridian-flip",
                    3: "quarter-turn 270°"}.get(k, f"quarter-turn k={k}")
            log(f"[{_tag}] detected (rot={orig_ang:+.2f}°, "
                f"|t|=({orig_tx:.0f}, {orig_ty:.0f}) px on {Ws}x{Hs} canvas); "
                f"residual after pre-rot = {resid_ang:+.3f}°, "
                f"translation = ({T_resid[0,2]:+.2f}, {T_resid[1,2]:+.2f}) px")
        except Exception:
            pass
    return T_final


# ── SASPRO_REFDET_CACHE_V1 ───────────────────────────────────────────────────
# The reference frame's star list, detected once per worker process.
#
# The cropped solvers below detect stars on BOTH images every call. The source
# changes every frame; the reference is the same ref_ds_npy for the whole run,
# so its detection was being repeated 1150 x 3 times for an identical answer.
# One detection at ds=2 on an 8288x5644 frame measures 324 ms, half of it in
# sep.Background alone, against a measured pass solve of 1.06 s.
#
# Set this to False to disable without reverting the patch.
_REF_PTS_CACHE_ON = True

# Entries are tiny -- at most max_control_points x 2 float32, a few KB -- so
# the bound is about not leaking across a long session with many references,
# not about memory pressure. Oldest out first.
_REF_PTS_CACHE: dict = {}
_REF_PTS_CACHE_MAX = 8

# Each fill announces itself so a run can be checked at a glance: one line per
# worker process is the healthy picture. A churning key would announce itself
# too, which is the point -- but it would also flood the log, so it goes quiet
# after a few and says so.
_REF_PTS_CACHE_SAID = [0]
_REF_PTS_CACHE_SAY_MAX = 3


def _ref_file_key(path):
    """Identity of a reference file: path + size + mtime_ns, or None.

    None disables caching for that call, which is the right answer when we
    cannot prove the file is the one we cached. Rewriting the reference
    in place during a run would otherwise serve a stale star list.
    """
    import os as _os
    try:
        st = _os.stat(path)
        return (_os.path.realpath(path), int(st.st_size), int(st.st_mtime_ns))
    except Exception:
        return None


# ── SASPRO_SEP_SEED_V1 ───────────────────────────────────────────────────────
# SEP's deblender draws from the C runtime's rand(), so the same frame could
# come back with a slightly different star list depending on what the process
# detected before it -- and which frames a worker gets differs every run. On
# one array, 8 sep.extract calls gave 2 distinct results; reseeding before
# each gave 1. Reseeding before every detection on the registration path
# makes a frame's star list, and so its transform, the same on every run.
# Quick Stack does the same (quick_stack_worker._seed_detection).
#
# The CRT's rand() state is per thread on Windows, so this must run on the
# thread that calls SEP -- every caller below seeds immediately before its
# own detection.
_SEP_SRAND: list = []        # [] untried, [None] unavailable, [fn] srand


def _seed_sep_rng():
    """srand(1) in the C runtime SEP links against; silently a no-op if not found."""
    if not _SEP_SRAND:
        fn = None
        try:
            import ctypes
            lib = ctypes.cdll.ucrtbase if _os.name == "nt" else ctypes.CDLL(None)
            fn = lib.srand
        except Exception:
            fn = None
        _SEP_SRAND.append(fn)
    fn = _SEP_SRAND[0]
    if fn is not None:
        try:
            fn(1)
        except Exception:
            pass


def _ref_pts_cached(ref_crop, ref_key, box, det_sigma, minarea, max_total,
                    min_fwhm, max_ellipticity):
    """`_detect_stars_uniform(ref_crop, ...)`, memoized on the reference file.

    `ref_key` of None means detect and do not cache -- that is the path every
    caller outside the delta pass takes, so their behaviour is unchanged.

    `box` is the crop rectangle (y0, x0, h, w). It belongs in the key because
    _solve_with_meridian_check re-solves a quarter-turn case on a rot90 of the
    source, and the swapped H/W select a different crop of the same reference.

    Exceptions are deliberately NOT caught: the callers below wrap this in a
    try/except that falls back to image-based astroalign, and swallowing a
    detection failure here would skip that fallback.
    """
    import numpy as np

    def _detect():
        _seed_sep_rng()      # SASPRO_SEP_SEED_V1
        return _detect_stars_uniform(ref_crop, det_sigma, minarea,
                                     grid=(4, 4), max_per_cell=25,
                                     max_total=max_total,
                                     min_fwhm=min_fwhm,
                                     max_ellipticity=max_ellipticity)

    if not _REF_PTS_CACHE_ON or ref_key is None:
        return _detect()

    key = (ref_key, tuple(box), float(det_sigma), int(minarea), int(max_total),
           float(min_fwhm), float(max_ellipticity))
    hit = _REF_PTS_CACHE.get(key)
    if hit is None:
        hit = np.ascontiguousarray(_detect())
        if len(_REF_PTS_CACHE) >= _REF_PTS_CACHE_MAX:
            _REF_PTS_CACHE.pop(next(iter(_REF_PTS_CACHE)))
        _REF_PTS_CACHE[key] = hit
        _REF_PTS_CACHE_SAID[0] += 1
        said = _REF_PTS_CACHE_SAID[0]
        if said <= _REF_PTS_CACHE_SAY_MAX:
            print(f"[AA] reference star list cached: {hit.shape[0]} points "
                  f"({box[3]}x{box[2]} crop) — reused for the rest of this "
                  f"worker")
        elif said == _REF_PTS_CACHE_SAY_MAX + 1:
            print(f"[AA] reference star list re-detected more than "
                  f"{_REF_PTS_CACHE_SAY_MAX} times in this worker — the cache "
                  f"key is churning, so it is saving nothing. Staying quiet "
                  f"from here.")
    # A copy: the cache must not be reachable from anything downstream.
    return hit.copy()


def compute_affine_transform_astroalign_cropped(source_img, reference_img,
                                                scale: float = 1.20,
                                                limit_stars: int | None = None,
                                                det_sigma: float = 12.0,
                                                minarea: int = 10,
                                                min_fwhm: float = 1.2,
                                                max_ellipticity: float = 0.6,
                                                ref_key=None):
    """
    Solve affine on a ~1.2x center crop of reference and lift into full-ref coords.
    Returns a 2x3 affine matrix in float64, or None.
    """
    import numpy as np
    from setiastro.saspro import astroalign

    # Optional global AA lock (if present in your module)
    try:
        _lock = _AA_LOCK
    except NameError:
        from contextlib import nullcontext
        _lock = nullcontext()

    Hs, Ws = source_img.shape[:2]
    Hr, Wr = reference_img.shape[:2]

    h = min(int(round(Hs * scale)), Hr)
    w = min(int(round(Ws * scale)), Wr)
    y0 = max(0, (Hr - h) // 2)
    x0 = max(0, (Wr - w) // 2)
    ref_crop = reference_img[y0:y0+h, x0:x0+w]

    kwargs = {"detection_sigma": float(det_sigma), "min_area": int(minarea)}
    if limit_stars is not None:
        kwargs["max_control_points"] = int(limit_stars)

    with _lock:
        try:
            # ---- NEW: uniform control points ----
            _seed_sep_rng()      # SASPRO_SEP_SEED_V1
            src_pts = _detect_stars_uniform(source_img, det_sigma, minarea,
                                            grid=(4,4), max_per_cell=25,
                                            max_total=(limit_stars or 500),
                                            min_fwhm=min_fwhm,
                                            max_ellipticity=max_ellipticity)
            # Same reference every frame of the run: detect it once per
            # worker. ref_key=None (every caller outside the delta pass)
            # detects exactly as before. See SASPRO_REFDET_CACHE_V1.
            ref_pts = _ref_pts_cached(ref_crop, ref_key, (y0, x0, h, w),
                                      det_sigma, minarea,
                                      (limit_stars or 500),
                                      min_fwhm, max_ellipticity)

            cov_src = _coverage_fraction(src_pts, Hs, Ws, grid=(4,4))
            cov_ref = _coverage_fraction(ref_pts, h,  w,  grid=(4,4))
            if cov_src < 0.5 or cov_ref < 0.5:
                # only log; don't fail
                # (use whatever logger/progress emitter you have)
                # print is fine in worker context
                print(f"[AA] low coverage src={cov_src:.2f}, ref={cov_ref:.2f} for crop solve")

            if src_pts.shape[0] >= 8 and ref_pts.shape[0] >= 8:
                # When passing points, some AA versions ignore detection kwargs;
                # keep max_control_points only.
                pt_kwargs = {}
                if "max_control_points" in kwargs:
                    pt_kwargs["max_control_points"] = kwargs["max_control_points"]

                tform, _ = astroalign.find_transform(src_pts, ref_pts, **pt_kwargs)
            else:
                raise RuntimeError("Too few uniform points, falling back to images.")

        except Exception as e:
            if _is_memory_error(e):
                raise              # the fallback needs more memory still
            # ---- fallback: original image-based AA ----
            try:
                _seed_sep_rng()      # SASPRO_SEP_SEED_V1
                tform, _ = astroalign.find_transform(
                    np.ascontiguousarray(source_img.astype(np.float32)),
                    np.ascontiguousarray(ref_crop.astype(np.float32)),
                    **kwargs
                )
            except TypeError:
                legacy_kwargs = {}
                if "max_control_points" in kwargs:
                    legacy_kwargs["max_control_points"] = kwargs["max_control_points"]
                _seed_sep_rng()      # SASPRO_SEP_SEED_V1
                tform, _ = astroalign.find_transform(
                    np.ascontiguousarray(source_img.astype(np.float32)),
                    np.ascontiguousarray(ref_crop.astype(np.float32)),
                    **legacy_kwargs
                )

    P = np.asarray(tform.params, dtype=np.float64)
    T = np.array([[1, 0, x0], [0, 1, y0], [0, 0, 1]], dtype=np.float64)

    if P.shape == (3, 3):
        return (T @ P)[0:2, :]
    elif P.shape == (2, 3):
        A3 = np.vstack([P, [0, 0, 1]])
        return (T @ A3)[0:2, :]
    return None

def _coverage_fraction(pts, H, W, grid=(4,4)):
    gy, gx = grid
    if len(pts) == 0:
        return 0.0
    cell_w = W / gx; cell_h = H / gy
    occ = np.zeros((gy,gx), bool)
    for x,y in pts:
        cx = int(x / cell_w); cy = int(y / cell_h)
        if 0 <= cx < gx and 0 <= cy < gy:
            occ[cy,cx] = True
    return occ.mean()

def _points_spread_ok(tgt_xy: np.ndarray, Wref: int, Href: int,
                      frac_span: float = 0.35,
                      grid: int = 3,
                      min_cells: int = 6,
                      _dbg=None) -> bool:
    if tgt_xy is None or len(tgt_xy) < 8:
        if _dbg: _dbg("[spread] too few points")
        return False

    xy = np.asarray(tgt_xy, np.float32)
    x = xy[:, 0]; y = xy[:, 1]

    p05x, p95x = np.percentile(x, [5, 95])
    p05y, p95y = np.percentile(y, [5, 95])
    span_x = float(p95x - p05x)
    span_y = float(p95y - p05y)

    gx = np.clip((x / max(Wref,1) * grid).astype(int), 0, grid-1)
    gy = np.clip((y / max(Href,1) * grid).astype(int), 0, grid-1)
    cells = set(zip(gx.tolist(), gy.tolist()))

    if _dbg:
        _dbg(f"[spread] N={len(xy)} span_x={span_x:.1f} ({span_x/Wref:.2f}W) span_y={span_y:.1f} ({span_y/Href:.2f}H) cells={len(cells)}/{grid*grid}")

    if span_x < frac_span * Wref or span_y < frac_span * Href:
        if _dbg: _dbg("[spread] fail span")
        return False
    if len(cells) < min_cells:
        if _dbg: _dbg("[spread] fail grid occupancy")
        return False
    return True

def _poly_powers(order: int):
    """(i, j) exponents of every x^i * y^j term with i + j <= order."""
    return [(i, j) for i in range(order + 1) for j in range(order + 1 - i)]


def _poly_norm(W: int, H: int):
    """Centre and half-size that bring reference pixels into about [-1, 1].

    In raw pixel units the cubic and quartic terms of a full-frame sensor
    reach 1e11 to 1e15, far more than a least-squares solve can keep apart
    from the constant and linear terms.
    """
    return 0.5 * float(W), 0.5 * float(H), 0.5 * float(max(W, H, 1))


def _fit_poly_ref_to_src(ref_xy, src_xy, W, H, order=3, base_inv=None,
                         stats=None):
    """Polynomial that takes a REFERENCE pixel to its pixel in the RAW frame.

    That is the direction cv2.remap needs: for every output pixel, where to
    read. `src_xy` must be raw-frame positions, so the polynomial is the whole
    registration (its linear terms are the base transform) and the frame is
    resampled once, from its own pixels.

    Robust: a star whose residual stands out from the rest (median + 3 MAD)
    is dropped and the fit repeated.

    `base_inv` is the 3x3 that takes a reference pixel to the raw frame under
    the base (affine) registration. With it the polynomial is also checked at
    the frame's corners and edge centres, where no star may sit: if it leaves
    the base transform there by far more than it does at any star, it is
    extrapolating, and it is refused.

    Returns ((cx, cy), note) or (None, reason). `stats`, a dict, is given
    the numbers behind the note: n, kept, rms.
    """
    import numpy as np

    ref = np.asarray(ref_xy, np.float64).reshape(-1, 2)
    src = np.asarray(src_xy, np.float64).reshape(-1, 2)
    good = np.isfinite(ref).all(axis=1) & np.isfinite(src).all(axis=1)
    ref, src = ref[good], src[good]
    pw = _poly_powers(order)
    need = max(20, 2 * len(pw))
    n = len(ref)
    if n < need:
        return None, f"{n} star pairs, {need} needed"

    x0, y0, half = _poly_norm(W, H)

    def _design(xy):
        nx = (xy[:, 0] - x0) / half
        ny = (xy[:, 1] - y0) / half
        return np.stack([(nx ** i) * (ny ** j) for i, j in pw], axis=1)

    M = _design(ref)
    keep = np.ones(n, bool)
    cx = cy = r = None
    for it in range(6):
        cx = np.linalg.lstsq(M[keep], src[keep, 0], rcond=None)[0]
        cy = np.linalg.lstsq(M[keep], src[keep, 1], rcond=None)[0]
        r = np.hypot(M @ cx - src[:, 0], M @ cy - src[:, 1])
        if it == 5:
            break
        med = float(np.median(r[keep]))
        mad = 1.4826 * float(np.median(np.abs(r[keep] - med)))
        new = r <= med + 3.0 * max(mad, 0.05)
        if int(new.sum()) < need:
            return None, f"only {int(new.sum())} of {n} star pairs agree, {need} needed"
        if np.array_equal(new, keep):
            break
        keep = new
    if not (np.all(np.isfinite(cx)) and np.all(np.isfinite(cy))):
        return None, "the fit did not solve"

    n_kept = int(keep.sum())
    rms = float(np.sqrt(np.mean(r[keep] ** 2)))
    if stats is not None:
        stats.update(n=int(n), kept=n_kept, rms=rms)

    if base_inv is not None:
        B = np.asarray(base_inv, np.float64).reshape(3, 3)

        def _off_base(xy, Mxy):
            px = Mxy @ cx - (xy[:, 0] * B[0, 0] + xy[:, 1] * B[0, 1] + B[0, 2])
            py = Mxy @ cy - (xy[:, 0] * B[1, 0] + xy[:, 1] * B[1, 1] + B[1, 2])
            return np.hypot(px, py)

        at_stars = float(_off_base(ref[keep], M[keep]).max())
        xs = (0.0, 0.5 * (W - 1), float(W - 1))
        ys = (0.0, 0.5 * (H - 1), float(H - 1))
        rim = np.array([(x, y) for y in ys for x in xs
                        if not (x == xs[1] and y == ys[1])], np.float64)
        at_rim = float(_off_base(rim, _design(rim)).max())
        if at_rim > 3.0 * at_stars + 1.0:
            return None, (f"it moves the frame edge {at_rim:.1f} px off the base "
                          f"transform but no star more than {at_stars:.1f} px")

    return (cx, cy), f"{n_kept} of {n} star pairs, rms {rms:.3f} px"


def _poly_eval_map(cx, cy, W, H, order=3, rows=256):
    """float32 (map_x, map_y) of a _fit_poly_ref_to_src polynomial on a W x H grid.

    Each term x^i * y^j is a column times a row, so a strip of the map is one
    small matrix product. The evaluator this replaces stacked every term at
    full frame size first: 10 terms x 240 MB for a cubic on a 60 MP frame, in
    every worker process.
    """
    import numpy as np

    x0, y0, half = _poly_norm(W, H)
    nx = (np.arange(W, dtype=np.float64) - x0) / half
    ny = (np.arange(H, dtype=np.float64) - y0) / half
    U = np.stack([nx ** i for i in range(order + 1)], axis=0)     # (order+1, W)
    V = np.stack([ny ** j for j in range(order + 1)], axis=1)     # (H, order+1)
    Cx = np.zeros((order + 1, order + 1), np.float64)             # [j, i]
    Cy = np.zeros_like(Cx)
    for k, (i, j) in enumerate(_poly_powers(order)):
        Cx[j, i] = cx[k]
        Cy[j, i] = cy[k]
    VCx, VCy = V @ Cx, V @ Cy                                     # (H, order+1)
    map_x = np.empty((H, W), np.float32)
    map_y = np.empty((H, W), np.float32)
    rows = max(1, int(rows))
    for r0 in range(0, H, rows):
        r1 = min(H, r0 + rows)
        map_x[r0:r1] = VCx[r0:r1] @ U
        map_y[r0:r1] = VCy[r0:r1] @ U
    return map_x, map_y


# ── SASPRO_POLY_FULLRES_STARS_V1 ─────────────────────────────────────────────
# The star pairs a polynomial was fitted on came off the solve grid: both
# frames shrunk by `ds` (3 by default). There only the largest stars still
# cover `minarea` pixels, and a centroid is known to a third of the precision.
# So a poly3 with its 10 terms per axis was resting on two or three dozen
# stars, and with fewer than 20 it fell back to a homography.
#
# That first fit is still good enough to say where every star of the
# reference lies in the raw frame, to within a pixel or two. Each reference
# star is therefore measured there, on the full-size pixels of both frames
# and with the same windowed centroid, and the polynomial is fitted again on
# all of them. With no first fit, the pairs' affine (or the base transform)
# does for a start and the search is wider.
_POLY_REF_STARS: dict = {}
_POLY_REF_LOCK = _threading.Lock()


def _poly_design(xy, W, H, order):
    """Design matrix of _fit_poly_ref_to_src for reference pixels `xy`."""
    import numpy as np

    x0, y0, half = _poly_norm(W, H)
    xy = np.asarray(xy, np.float64).reshape(-1, 2)
    nx = (xy[:, 0] - x0) / half
    ny = (xy[:, 1] - y0) / half
    return np.stack([(nx ** i) * (ny ** j) for i, j in _poly_powers(order)], axis=1)


def _win_centroids(img, xy0, sig, search=0.0, iters=14, moments=None):
    """Gaussian-windowed centroids of the stars near `xy0` (pixel-index
    coordinates, x first), on a 2-D image.

    The window is a Gaussian the size of the star, moved until the star's
    weighted first moment inside it is zero. That is the centre an isophotal
    barycentre only approaches, and it is bent far less by a neighbour or by
    the noise in the wings. `search` > 0 first moves each start to the
    brightest spot (3x3 mean) within that many pixels, for starts that may be
    a few pixels off.

    Returns (xy, snr). xy is NaN where there is nothing to measure: off the
    frame, no-data (0.0 or non-finite) in the star's core, or a centre that
    ran away from its start. `moments`, a dict, is given "s2": each star's
    windowed second moment (px^2), for sizing the window.
    """
    import numpy as np

    xy0 = np.asarray(xy0, np.float64).reshape(-1, 2)
    n = len(xy0)
    out = np.full((n, 2), np.nan, np.float64)
    snr = np.zeros(n, np.float64)
    if moments is not None:
        moments["s2"] = np.full(n, np.nan, np.float64)
    if n == 0 or img is None or getattr(img, "ndim", 0) != 2:
        return out, snr
    H, W = img.shape
    sig = float(min(max(float(sig), 0.8), 6.0))
    search = float(max(0.0, search))
    r = int(math.ceil(3.0 * sig + search)) + 2
    S = 2 * r + 1
    fin0 = np.isfinite(xy0).all(axis=1)
    safe = np.where(fin0[:, None], xy0, 0.0)
    ix = np.rint(safe[:, 0]).astype(np.int64)
    iy = np.rint(safe[:, 1]).astype(np.int64)
    idx = np.flatnonzero(fin0 & (ix - r >= 0) & (ix + r < W)
                         & (iy - r >= 0) & (iy + r < H))
    if idx.size == 0:
        return out, snr
    off = np.arange(-r, r + 1)
    win = np.asarray(img[iy[idx, None, None] + off[None, :, None],
                         ix[idx, None, None] + off[None, None, :]], np.float64)
    nodata = ~np.isfinite(win) | (win == 0.0)
    win = np.where(np.isfinite(win), win, 0.0)

    # local sky and noise from the window's two-pixel rim
    rim = np.ones((S, S), bool)
    rim[2:-2, 2:-2] = False
    edge = win[:, rim]
    sky = np.median(edge, axis=1)
    noise = 1.4826 * np.median(np.abs(edge - sky[:, None]), axis=1)
    win -= sky[:, None, None]

    ox = off[None, None, :].astype(np.float64)
    oy = off[None, :, None].astype(np.float64)
    px = xy0[idx, 0] - ix[idx]                  # the start, inside the window
    py = xy0[idx, 1] - iy[idx]
    cx, cy = px.copy(), py.copy()
    if search > 0.0:
        sm = np.zeros_like(win)
        for a in (-1, 0, 1):
            for c in (-1, 0, 1):
                sm[:, 1:-1, 1:-1] += win[:, 1 + a:S - 1 + a, 1 + c:S - 1 + c]
        d2 = (ox - px[:, None, None]) ** 2 + (oy - py[:, None, None]) ** 2
        sm[d2 > search * search] = -np.inf
        flat = sm.reshape(len(idx), -1).argmax(axis=1)
        cy = off[flat // S].astype(np.float64)
        cx = off[flat % S].astype(np.float64)

    inv = 1.0 / (2.0 * sig * sig)
    s = np.zeros(len(idx), np.float64)
    w = None
    for _ in range(int(iters)):
        w = np.exp(-((ox - cx[:, None, None]) ** 2
                     + (oy - cy[:, None, None]) ** 2) * inv)
        wi = w * win
        s = wi.sum(axis=(1, 2))
        den = np.where(s > 0.0, s, 1.0)
        # twice the weighted offset: a window the size of the star halves it
        dx = np.where(s > 0.0, 2.0 * (wi * (ox - cx[:, None, None])).sum(axis=(1, 2)) / den, 0.0)
        dy = np.where(s > 0.0, 2.0 * (wi * (oy - cy[:, None, None])).sum(axis=(1, 2)) / den, 0.0)
        np.clip(dx, -1.0, 1.0, out=dx)
        np.clip(dy, -1.0, 1.0, out=dy)
        cx += dx
        cy += dy
        if float(max(np.abs(dx).max(), np.abs(dy).max())) < 2e-4:
            break

    w = np.exp(-((ox - cx[:, None, None]) ** 2 + (oy - cy[:, None, None]) ** 2) * inv)
    wi = w * win
    s = wi.sum(axis=(1, 2))
    wn = noise * np.sqrt((w * w).sum(axis=(1, 2)))
    q = np.where(s > 0.0, s / np.where(wn > 0.0, wn, 1e-30), 0.0)
    if moments is not None:
        m2 = (wi * ((ox - cx[:, None, None]) ** 2
                    + (oy - cy[:, None, None]) ** 2)).sum(axis=(1, 2))
        moments["s2"][idx] = np.where(s > 0.0, 0.5 * m2 / np.where(s > 0.0, s, 1.0), np.nan)

    lim = search + 1.0
    good = (s > 0.0) & (np.abs(cx - px) <= lim) & (np.abs(cy - py) <= lim)
    # no-data under the star itself: its 3x3 core
    jx = np.clip(np.rint(cx).astype(np.int64) + r, 1, S - 2)
    jy = np.clip(np.rint(cy).astype(np.int64) + r, 1, S - 2)
    k = np.arange(len(idx))
    core_bad = np.zeros(len(idx), bool)
    for a in (-1, 0, 1):
        for c in (-1, 0, 1):
            core_bad |= nodata[k, jy + a, jx + c]
    good &= ~core_bad
    out[idx[good], 0] = ix[idx[good]] + cx[good]
    out[idx[good], 1] = iy[idx[good]] + cy[good]
    snr[idx[good]] = q[good]
    return out, snr


def _poly_ref_stars(ref_npy_path, ref2d, det_sigma=6.0):
    """(xy, sigma): the reference's stars on its full-size pixels and their
    Gaussian sigma. Memoized per process, like _finalize_ref_ds: one
    reference per run, and every frame of it asks for the same list.

    Candidates are the peaks of a copy shrunk 3x that stand `det_sigma` above
    its noise; each is then measured on the full-size pixels. (SEP on the
    full-size frame would do, at 33 s for 61 MP; this is about a second.)
    Kept: the brightest of each cell of an 8 x 8 grid, so the corners carry
    as many as the centre, that are the size of a star -- not a hot pixel,
    a galaxy or a blend -- and have no listed neighbour close enough to
    share their window. Saturated stars drop out with the blends.
    """
    import cv2
    import numpy as np

    fk = _ref_file_key(ref_npy_path)
    key = None if fk is None else (fk, float(det_sigma))
    if key is not None:
        hit = _POLY_REF_STARS.get(key)
        if hit is not None:
            return hit

    with _POLY_REF_LOCK:
        if key is not None:
            hit = _POLY_REF_STARS.get(key)
            if hit is not None:
                return hit
        ref = np.asarray(ref2d)
        H, W = ref.shape[:2]
        f = 3 if min(H, W) >= 600 else 1
        small = (cv2.resize(ref, (W // f, H // f), interpolation=cv2.INTER_AREA)
                 if f > 1 else np.array(ref, np.float32))
        small = np.nan_to_num(small.astype(np.float32, copy=False), nan=0.0,
                              posinf=0.0, neginf=0.0)
        hs, ws = small.shape
        tile = 64
        if hs >= 2 * tile and ws >= 2 * tile:
            th, tw = hs // tile, ws // tile
            med = np.median(small[:th * tile, :tw * tile]
                            .reshape(th, tile, tw, tile).swapaxes(1, 2)
                            .reshape(th, tw, tile * tile), axis=2)
            bg = cv2.resize(med.astype(np.float32), (ws, hs), interpolation=cv2.INTER_LINEAR)
        else:
            bg = np.float32(np.median(small))
        hp = small - bg
        sub_ = hp[::3, ::3]
        noise = 1.4826 * float(np.median(np.abs(sub_ - np.median(sub_))))
        thr = max(4.0, float(det_sigma)) * max(noise, 1e-12)
        peak = (hp >= cv2.dilate(hp, np.ones((5, 5), np.uint8))) & (hp > thr)
        ys, xs = np.nonzero(peak)
        sig = 2.0
        xy = np.empty((0, 2), np.float64)
        if len(xs):
            order = np.argsort(hp[ys, xs])[::-1]
            pts = _grid_balance_uniform(xs[order].astype(np.float32),
                                        ys[order].astype(np.float32),
                                        hs, ws, (8, 8), 40, 2400)
            # shrunk pixel -> full-size pixel, centres on centres
            pts = (np.asarray(pts, np.float64).reshape(-1, 2) + 0.5) * f - 0.5
            reach = float(f) + 1.0
            # the stars' own size: the windowed second moment of a Gaussian
            # star of sigma s under a window of sigma w is s^2 w^2 / (s^2 + w^2)
            s2 = None
            for _ in range(4):
                mo = {}
                c, q = _win_centroids(ref, pts, sig, search=reach, moments=mo)
                ok = np.isfinite(c).all(axis=1) & (q >= 20.0) & np.isfinite(mo["s2"])
                if int(ok.sum()) < 8:
                    break
                m2 = np.clip(mo["s2"], 1e-3, 0.98 * sig * sig)
                s2 = m2 * sig * sig / (sig * sig - m2)
                new = float(min(max(np.sqrt(np.median(s2[ok])), 0.8), 5.0))
                done = abs(new - sig) < 0.03 * sig
                sig = new
                if done:
                    break
            mo = {}
            c, q = _win_centroids(ref, pts, sig, search=reach, moments=mo)
            ok = np.isfinite(c).all(axis=1) & (q >= 15.0) & np.isfinite(mo["s2"])
            if ok.any():
                # the size of a star, within a factor: 0.5 sigma^2 is what a
                # star of the window's own size measures
                rel = np.sqrt(np.clip(mo["s2"], 0.0, None) / (0.5 * sig * sig))
                ok &= (rel > 0.7) & (rel < 1.35)
            xy = c[ok]
            if len(xy) > 1:
                # one star per window: the peak search can bring two starts
                # to one star, and two stars can share a window
                d = np.hypot(xy[:, None, 0] - xy[None, :, 0],
                             xy[:, None, 1] - xy[None, :, 1])
                np.fill_diagonal(d, np.inf)
                dup = d < 0.5
                first = ~np.triu(dup, 1).any(axis=0)      # one of each duplicate
                d[dup] = np.inf
                xy = xy[first & (d.min(axis=1) > max(6.0, 5.0 * sig))]
            if len(xy) > 1200:
                xy = xy[:1200]
        hit = (np.ascontiguousarray(xy), float(sig))
        if key is not None:
            _POLY_REF_STARS.clear()         # one reference per run; keep only it
            _POLY_REF_STARS[key] = hit
        return hit


def _poly_refit_fullres(ref_npy_path, ref2d, src_gray, first_fit, ref_pairs,
                        raw_pairs, base_inv, W, H, order, det_sigma=6.0):
    """Refit a registration polynomial (reference pixel -> raw pixel) on the
    reference's stars as measured on the full-size frames.

    first_fit: the (cx, cy) fitted on the solve-grid pairs, or None when that
    fit had too few of them. ref_pairs / raw_pairs: those pairs, full-size
    pixels. base_inv: the 3x3 of the base (affine) registration, reference
    pixel -> raw pixel. Returns ((cx, cy), note) or (None, reason).

    A measurement always lies within the search radius of where the model
    said the star would be, so a model that runs wild outside its support
    would "confirm" itself on whatever it lands near. Two things stop that:
    no star is looked for further from the base transform than real stars are
    seen to sit (`cap`), and every fit, not only the last, has to pass
    _fit_poly_ref_to_src's check at the frame's rim.
    """
    import numpy as np

    ref_xy, sig = _poly_ref_stars(ref_npy_path, ref2d, det_sigma)
    need = max(20, 2 * len(_poly_powers(order)))
    if len(ref_xy) < need:
        return None, f"{len(ref_xy)} usable stars on the full-size reference, {need} needed"

    B = np.asarray(base_inv, np.float64).reshape(3, 3)
    base_xy = ref_xy @ B[:2, :2].T + B[:2, 2]
    D = _poly_design(ref_xy, W, H, order)

    # How far off the base transform a real star may sit: three times what
    # the solve-grid pairs show, and never less than 10 px.
    cap = 10.0
    try:
        rp = np.asarray(ref_pairs, np.float64).reshape(-1, 2)
        sp = np.asarray(raw_pairs, np.float64).reshape(-1, 2)
        if len(rp) >= 8 and len(rp) == len(sp):
            dev = np.hypot(*(sp - (rp @ B[:2, :2].T + B[:2, 2])).T)
            cap = max(cap, 3.0 * float(np.percentile(dev, 95)) + 4.0)
    except Exception:
        pass

    def _grow(pred, search):
        fit, note, st, n_prev = None, "", {}, 0
        for _ in range(6):
            near = np.hypot(pred[:, 0] - base_xy[:, 0], pred[:, 1] - base_xy[:, 1]) <= cap
            xy, q = _win_centroids(src_gray, np.where(near[:, None], pred, np.nan),
                                   sig, search=search)
            ok = np.isfinite(xy).all(axis=1) & (q >= 8.0)
            n_ok = int(ok.sum())
            if n_ok < need:
                return None, (f"only {n_ok} of {len(ref_xy)} reference stars could be "
                              f"measured in the frame, {need} needed")
            st = {}
            fit, note = _fit_poly_ref_to_src(ref_xy[ok], xy[ok], W, H, order=order,
                                             base_inv=B, stats=st)
            if fit is None:
                return None, note
            if search <= 1.0:
                break
            pred = np.stack([D @ fit[0], D @ fit[1]], axis=1)
            # wide, then 2 px for as long as that still reaches more stars,
            # then one tight pass
            if search > 2.0:
                search = 2.0
            elif n_ok <= 1.02 * n_prev:
                search = 1.0
            n_prev = n_ok
        # Hundreds of stars across the frame agreeing to a fraction of a pixel
        # cannot be a wrong registration; a fit most of them reject can.
        if st.get("kept", 0) < 0.5 * st.get("n", 1) or st.get("rms", 9.0) > 0.75:
            return None, (f"the full-frame stars do not agree ({st.get('kept', 0)} of "
                          f"{st.get('n', 0)}, rms {st.get('rms', 0.0):.2f} px)")
        return fit, note.replace("star pairs", "stars measured on the full frame")

    why = ""
    if first_fit is not None:
        fit, note = _grow(np.stack([D @ first_fit[0], D @ first_fit[1]], axis=1), 2.0)
        if fit is not None:
            return fit, note
        why = note
    # From the base transform itself: it cannot run away, only be a few
    # pixels off where the distortion is, so the search is wider.
    fit, note = _grow(base_xy.copy(), 6.0)
    if fit is None and why:
        note = f"{note}; from the first fit: {why}"
    return fit, note


def _subsample_points_spatially(src_xy: np.ndarray,
                                tgt_xy: np.ndarray,
                                max_points: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Deterministic farthest-point subsampling.
    Keeps spatial coverage much better than random choice.
    """
    import numpy as np

    src_xy = np.asarray(src_xy, np.float32)
    tgt_xy = np.asarray(tgt_xy, np.float32)

    n = len(src_xy)
    if n <= max_points or max_points <= 0:
        return src_xy, tgt_xy

    # Start from point farthest from centroid for stability
    centroid = src_xy.mean(axis=0)
    d0 = np.sum((src_xy - centroid) ** 2, axis=1)
    first = int(np.argmax(d0))

    selected = [first]
    selected_mask = np.zeros(n, dtype=bool)
    selected_mask[first] = True

    # Distance to nearest selected point
    min_dist2 = np.sum((src_xy - src_xy[first]) ** 2, axis=1)

    while len(selected) < max_points:
        # Never re-pick selected points
        min_dist2[selected_mask] = -1.0
        nxt = int(np.argmax(min_dist2))
        if nxt < 0 or selected_mask[nxt]:
            break

        selected.append(nxt)
        selected_mask[nxt] = True

        d2 = np.sum((src_xy - src_xy[nxt]) ** 2, axis=1)
        min_dist2 = np.minimum(min_dist2, d2)

    sel = np.array(selected, dtype=int)
    return src_xy[sel], tgt_xy[sel]


def _aa_find_pairs_multitile(src_gray: np.ndarray,
                             ref2d: np.ndarray,
                             scale: float = 1.20,
                             tile_positions=None,
                             tiles: int = 1,
                             det_sigma: float = 12.0,
                             minarea: int = 10,
                             max_control_points: int | None = 40,
                             *, _dbg=None):
    """
    Run astroalign on 1x1 (center), 5-tile (corners+center), or NxN tiles of the reference.
    Return merged (src_xy, tgt_xy_full, best_tform_params, best_offsets).

    tiles=1 => center crop only.
    tiles=5 => corners + center.
    tiles=3 => 3x3 grid (center+edges+corners).
    tile_positions => explicit [(x0,y0), ...] overrides tiles.

    max_control_points:
      - passed to astroalign (limits detections per crop)
      - ALSO used as a per-tile cap after detection to balance tiles
        (if you want only AA limiting, set tiles=1).
    """
    import numpy as np
    from setiastro.saspro import astroalign
    try:
        _lock = _AA_LOCK
    except NameError:
        from contextlib import nullcontext
        _lock = nullcontext()

    def dbg(msg):
        if _dbg:
            try: _dbg(msg)
            except Exception as e:
                import logging
                logging.debug(f"Exception suppressed: {type(e).__name__}: {e}")

    src = np.ascontiguousarray(src_gray.astype(np.float32))
    ref = np.ascontiguousarray(ref2d.astype(np.float32))
    Hs, Ws = src.shape[:2]
    Hr, Wr = ref.shape[:2]

    # crop size same as today
    h = min(int(round(Hs * scale)), Hr)
    w = min(int(round(Ws * scale)), Wr)

    # if crop almost full ref, no need to tile
    if tiles <= 1 or h >= Hr * 0.95 or w >= Wr * 0.95:
        tiles = 1

    # sanitize max_control_points
    mcp = None
    try:
        if max_control_points is not None and int(max_control_points) > 0:
            mcp = int(max_control_points)
    except Exception:
        mcp = None

    kwargs = {"detection_sigma": float(det_sigma), "min_area": int(minarea)}
    if mcp is not None:
        kwargs["max_control_points"] = mcp

    # --- helper to clamp tile top-lefts ---
    def _clamp_xy0(x0, y0):
        x0 = int(np.clip(x0, 0, max(0, Wr - w)))
        y0 = int(np.clip(y0, 0, max(0, Hr - h)))
        return x0, y0

    # --- pick tile positions (top-lefts in full ref coords) ---
    positions = []

    if tile_positions is not None:
        # explicit override
        for (x0, y0) in tile_positions:
            positions.append(_clamp_xy0(x0, y0))

    elif tiles == 1:
        positions = [_clamp_xy0((Wr - w) // 2, (Hr - h) // 2)]

    elif tiles == 5:
        # corners + center
        positions = [
            _clamp_xy0((Wr - w) // 2, (Hr - h) // 2),  # center
            _clamp_xy0(0, 0),                          # TL
            _clamp_xy0(Wr - w, 0),                     # TR
            _clamp_xy0(0, Hr - h),                     # BL
            _clamp_xy0(Wr - w, Hr - h),                # BR
        ]

        # de-dupe in case w/h ~= Wr/Hr (clamp collapses positions)
        positions = list(dict.fromkeys(positions))

    else:
        # NxN grid (tiles x tiles)
        ys = np.linspace(0, max(0, Hr - h), tiles).astype(int).tolist()
        xs = np.linspace(0, max(0, Wr - w), tiles).astype(int).tolist()
        for y0 in ys:
            for x0 in xs:
                positions.append(_clamp_xy0(x0, y0))

        positions = list(dict.fromkeys(positions))

    all_src, all_tgt = [], []
    best_n = -1
    best_P, best_xy0 = None, (0, 0)

    tile_idx = 0
    for (x0, y0) in positions:
        tile_idx += 1
        ref_crop = ref[y0:y0+h, x0:x0+w]

        try:
            with _lock:
                _seed_sep_rng()      # SASPRO_SEP_SEED_V1
                tform, (src_pts_s, tgt_pts_s) = astroalign.find_transform(src, ref_crop, **kwargs)
        except TypeError:
            # legacy AA without det_sigma/min_area
            legacy = {}
            if "max_control_points" in kwargs:
                legacy["max_control_points"] = kwargs["max_control_points"]
            with _lock:
                _seed_sep_rng()      # SASPRO_SEP_SEED_V1
                tform, (src_pts_s, tgt_pts_s) = astroalign.find_transform(src, ref_crop, **legacy)
        except Exception as e:
            dbg(f"[AA tile {tile_idx}] fail x0={x0} y0={y0}: {e}")
            continue

        src_xy = np.asarray(src_pts_s, np.float32)
        tgt_xy = np.asarray(tgt_pts_s, np.float32)

        if len(src_xy) == 0:
            dbg(f"[AA tile {tile_idx}] 0 matches x0={x0} y0={y0}")
            continue

        # lift crop coords to full ref coords
        tgt_xy[:, 0] += x0
        tgt_xy[:, 1] += y0

        # ---- per-tile balancing cap ----
        if len(positions) > 1 and mcp is not None and len(src_xy) > mcp:
            src_xy, tgt_xy = _subsample_points_spatially(src_xy, tgt_xy, mcp)

        all_src.append(src_xy)
        all_tgt.append(tgt_xy)

        dbg(f"[AA tile {tile_idx}] matches={len(src_xy)} x0={x0} y0={y0}")

        if len(src_xy) > best_n:
            best_n = len(src_xy)
            best_P = np.asarray(tform.params, np.float64)
            best_xy0 = (x0, y0)

    if not all_src:
        return None, None, None, None

    src_all = np.vstack(all_src)
    tgt_all = np.vstack(all_tgt)

    return src_all, tgt_all, best_P, best_xy0

def compute_similarity_transform_astroalign_cropped(source_img, reference_img,
                                                   scale: float = 1.20,
                                                   limit_stars: int | None = None,
                                                   det_sigma: float = 12.0,
                                                   minarea: int = 10,
                                                   h_reproj: float = 3.0,
                                                   min_fwhm: float = 1.2,
                                                   max_ellipticity: float = 0.6,
                                                   ref_key=None):
    import numpy as np
    from setiastro.saspro import astroalign
    import cv2

    try:
        _lock = _AA_LOCK
    except NameError:
        from contextlib import nullcontext
        _lock = nullcontext()

    Hs, Ws = source_img.shape[:2]
    Hr, Wr = reference_img.shape[:2]
    h = min(int(round(Hs * scale)), Hr)
    w = min(int(round(Ws * scale)), Wr)
    y0 = max(0, (Hr - h) // 2)
    x0 = max(0, (Wr - w) // 2)
    ref_crop = reference_img[y0:y0+h, x0:x0+w]

    kwargs = {"detection_sigma": float(det_sigma), "min_area": int(minarea)}
    if limit_stars is not None:
        kwargs["max_control_points"] = int(limit_stars)

    with _lock:
        try:
            _seed_sep_rng()      # SASPRO_SEP_SEED_V1
            src_pts = _detect_stars_uniform(source_img, det_sigma, minarea,
                                            grid=(4,4), max_per_cell=25,
                                            max_total=(limit_stars or 500),
                                            min_fwhm=min_fwhm,
                                            max_ellipticity=max_ellipticity)
            # Same reference every frame of the run: detect it once per
            # worker. ref_key=None (every caller outside the delta pass)
            # detects exactly as before. See SASPRO_REFDET_CACHE_V1.
            ref_pts = _ref_pts_cached(ref_crop, ref_key, (y0, x0, h, w),
                                      det_sigma, minarea,
                                      (limit_stars or 500),
                                      min_fwhm, max_ellipticity)

            cov_src = _coverage_fraction(src_pts, Hs, Ws, grid=(4,4))
            cov_ref = _coverage_fraction(ref_pts, h,  w,  grid=(4,4))
            if cov_src < 0.5 or cov_ref < 0.5:
                print(f"[AA] low coverage src={cov_src:.2f}, ref={cov_ref:.2f} for crop similarity")

            if src_pts.shape[0] >= 8 and ref_pts.shape[0] >= 8:
                pt_kwargs = {}
                if limit_stars is not None:
                    pt_kwargs["max_control_points"] = int(limit_stars)
                tform, (src_pts_s, tgt_pts_s) = astroalign.find_transform(
                    src_pts, ref_pts, **pt_kwargs
                )
            else:
                raise RuntimeError("Too few uniform points, falling back to images.")
        except Exception as e:
            if _is_memory_error(e):
                raise              # the fallback needs more memory still
            _seed_sep_rng()      # SASPRO_SEP_SEED_V1
            tform, (src_pts_s, tgt_pts_s) = astroalign.find_transform(
                np.ascontiguousarray(source_img.astype(np.float32)),
                np.ascontiguousarray(ref_crop.astype(np.float32)),
                **kwargs
            )

    src_xy = np.asarray(src_pts_s, dtype=np.float32)
    tgt_xy = np.asarray(tgt_pts_s, dtype=np.float32)
    tgt_xy[:, 0] += x0
    tgt_xy[:, 1] += y0

    A, inl = cv2.estimateAffinePartial2D(
        src_xy, tgt_xy, method=cv2.RANSAC,
        ransacReprojThreshold=float(h_reproj)
    )
    if A is not None:
        return np.asarray(A, np.float64).reshape(2, 3)

    P = np.asarray(tform.params, dtype=np.float64)
    if P.shape == (3, 3):
        base = (np.array([[1,0,x0],[0,1,y0],[0,0,1]]) @ P)[0:2, :]
    else:
        A3 = np.vstack([P[0:2, :], [0,0,1]])
        base = (np.array([[1,0,x0],[0,1,y0],[0,0,1]]) @ A3)[0:2, :]
    return project_affine_to_similarity(base)

def project_affine_to_similarity(A2x3: np.ndarray) -> np.ndarray:
    """
    Take a 2x3 affine and remove shear by projecting to nearest similarity transform.
    Keeps translation, preserves best rotation+uniform scale.
    """
    import numpy as np
    A = np.asarray(A2x3, np.float64).reshape(2, 3)
    M = A[:, :2]
    t = A[:, 2]

    # polar/SVD
    U, S, Vt = np.linalg.svd(M)
    R = U @ Vt
    s = float(np.mean(S))  # uniform scale
    M_sim = s * R

    out = np.zeros((2,3), np.float64)
    out[:, :2] = M_sim
    out[:, 2] = t
    return out


# ── SASPRO_SCRUB_FASTPATH_V1 ─────────────────────────────────────────────────
# Non-finite scrubbing, asked once instead of done blindly.
#
# `np.nan_to_num` over a 178 MB frame costs ~200 ms and the alignment run did
# it four times per frame (once per refinement pass, twice in finalize) for
# 31% of the total wall clock. On a calibrated frame it is pure waste, so
# these two helpers test first and only pay when there is something to fix.
#
# The test is a sum. It is non-finite if any element is: NaN propagates
# through addition, inf propagates, and +inf meeting -inf yields NaN. A frame
# holding both +inf and -inf is exactly the case that an `isnan`-only test
# would pass as clean, and the sum catches it.


def _own_f32(a):
    """A C-contiguous float32 array this function owns outright.

    The copy is not optional for a memmap: `np.array(..., copy=False)` hands
    the memmap straight back when the dtype already matches, and the astropy
    HDU is closed by the time the warp reads it, so every tap downstream
    would be a page fault against a closed file. For an array we allocated
    ourselves a moment ago -- the uint16/uint8 rescale -- the copy is pure
    waste, which is why this tests ownership rather than copying blindly.
    """
    import numpy as np
    if (isinstance(a, np.ndarray) and a.dtype == np.float32
            and a.flags.c_contiguous and a.flags.owndata and a.flags.writeable
            and not isinstance(a, np.memmap)):
        return a
    return np.array(a, dtype=np.float32, order="C")


def _open_frame_fits(path):
    """Open one registration input frame, memmap'd where astropy allows it.

    The workers want the memmap: it is the fast path for the float32
    intermediates the stacking pipeline feeds in, and `_own_f32` already
    knows how to detach from one. But astropy flatly refuses to memmap an
    image carrying BZERO/BSCALE/BLANK --

        ValueError: Cannot load a memory-mapped image: BZERO/BSCALE/BLANK
        header keywords present. Set memmap=False.

    -- and that is EVERY unsigned-integer FITS, so every 16-bit camera frame
    and every 16-bit TIFF->FITS conversion. The worker caught that as
    "Astroalign failed for <file>", so a "Select Files" run over such frames
    reported all of them unalignable and wrote nothing, while "From Views..."
    on the same images worked (views go through load_image, which reads with
    memmap=False).

    So: try the memmap, and fall back to a plain read when astropy says no.
    Nothing that works today changes -- the fallback only runs where the
    alternative was an exception -- and load_image already reads this way
    (one read() of the pixel block, measured equal-or-faster, and safe to do
    from several processes at once).

    Touching .data here is what forces astropy's memmap decision; it caches
    the result, so the caller's own access does not re-read.
    """
    try:
        hdul = fits.open(path, memmap=True)
    except Exception:
        return fits.open(path, memmap=False)
    try:
        _ = hdul[0].data
        return hdul
    except ValueError:
        try:
            hdul.close()
        except Exception:
            pass
        return fits.open(path, memmap=False)


def _hwc_from_fits_data(arr):
    """Raw FITS pixel block -> SASpro's in-memory (H, W) / (H, W, C).

    The registration workers read their inputs with a bare `fits.open` rather
    than `load_image`: one pass over the frame, satellite-trail NaN kept
    verbatim, no ROWORDER flip (the warp and the write-back have to stay in
    register with the pixels exactly as they sit on disk). The cost of that is
    they also inherit whatever channel order the producer used, and producers
    disagree:

      * SASpro's own stacking intermediates (Calibrated/, Normalized_Images/)
        are raw `fits.PrimaryHDU` writes of the in-memory array -> (H, W, C)
      * everything else -- legacy save_image, PixInsight, Siril, a TIFF->FITS
        conversion -- writes the FITS standard, NAXIS3=channels -> (C, H, W)

    Handed one of the latter, a worker reduced `np.mean(arr, axis=2)` over the
    WIDTH axis: a (3, H, W) colour frame became a 3 x H strip, SEP found no
    stars in it, and every frame failed to align while "From Views..." on the
    same images worked (views go through load_image). That is what this fixes.

    The rule mirrors load_image's FITS branch exactly (image_manager.py
    ~L2253): squeeze singleton axes, then treat a leading axis of 3 with both
    trailing axes > 1 as channels-first. A 4-plane cube is left alone on
    purpose -- load_image rejects those outright, and silently accepting one
    here would make the two paths disagree about what is a valid image.

    Returns a view when it can (a transpose is free, and the already-correct
    (H, W, C) case is untouched); every consumer below funnels through
    _own_f32, which materialises a C-contiguous copy when it needs one.
    """
    import numpy as np
    a = np.asarray(arr)
    if a.ndim > 2:
        a = np.squeeze(a)
    if a.ndim == 3 and a.shape[0] == 3 and a.shape[1] > 1 and a.shape[2] > 1:
        a = np.transpose(a, (1, 2, 0))
    return a


def _scrub_for_detect(a):
    """One frame for detection: non-finite filled with 0.

    Replaces `np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)`, bit for bit.
    """
    import numpy as np
    g = _own_f32(a)
    with np.errstate(invalid="ignore", over="ignore"):
        clean = np.isfinite(float(g.sum()))
    if clean:
        return g
    np.copyto(g, 0.0, where=~np.isfinite(g))
    return g


def _scrub_for_warp(img):
    """Warp frame only (skip grayscale detection reduction): keep NaN, drop +/-inf."""
    import numpy as np
    g = _own_f32(img)
    with np.errstate(invalid="ignore", over="ignore"):
        clean = np.isfinite(float(g.sum()))
    if not clean:
        np.copyto(g, 0.0, where=np.isinf(g))
    return g


def _scrub_detect_and_warp(img):
    """`(for_detection, for_warping)` from one read of the frame.

    Detection wants non-finite filled with 0. The warp frame keeps NaN -- a
    satellite trail is no-data, it blooms through the Lanczos kernel to cover
    the ring halo, and `isfinite()` drops it at integration -- but still needs
    +/-inf gone. Replaces the pair of `nan_to_num` calls, bit for bit.

    On a finite frame both returns are the SAME buffer. Every use of either
    below this point is a cv2 call, a `.shape`, or a warp -- read-only -- so
    the aliasing is invisible. If that stops being true, split them.
    """
    import numpy as np
    is_mono = (img.ndim == 2)
    g = _own_f32(img)
    with np.errstate(invalid="ignore", over="ignore"):
        clean = np.isfinite(float(g.sum()))
    if clean:
        return (g if is_mono
                else np.mean(g, axis=2).astype(np.float32, copy=False)), g
    # Build the detection frame before touching `g`: it needs the NaN still
    # in place to fill them with 0.
    src = np.nan_to_num(g if is_mono else np.mean(g, axis=2),
                        nan=0.0, posinf=0.0,
                        neginf=0.0).astype(np.float32, copy=False)
    np.copyto(g, 0.0, where=np.isinf(g))     # keep NaN, drop +/-inf
    return src, g


# ── SASPRO_DS_PROXY_V1 ───────────────────────────────────────────────────────
# The solve passes need only a frame's solve-grid gray image and its full
# size, but every pass read the whole frame to get them: 187 MB for a 46.8 MP
# mono _n.fit (3x for colour), averaged over channels, scrubbed and
# INTER_AREA-shrunk by `ds` -- once per pass, so 2-3 full reads a frame.
#
# Normalization has the frame in memory when it writes the _n.fit, so it also
# writes that solve-grid image beside it ("<frame>.sasds.npz"), computed by
# the same function from the same big-endian array astropy writes. A solve
# job uses it only when it was made for the job's `ds` and the frame's size
# and mtime still match what was recorded. Anything else -- no proxy (the
# standalone Stellar Alignment window, dither analysis, frames from
# elsewhere), a rerun that rewrote the frame, a changed downsample -- reads
# the frame exactly as before.
_SOLVE_PROXY_SUFFIX = ".sasds.npz"
_SOLVE_PROXY_VERSION = 1


def _solve_gray_ds(arr, ds):
    """`(gray_ds, (H, W))`: the solve-grid detection frame from raw FITS pixels.

    The one definition of what a solve pass works on, applied to the frame as
    read from disk (_solve_delta_job) and to the array normalization writes
    (write_solve_proxy), so the two cannot drift apart.
    """
    import numpy as np
    import cv2
    # Channels-first inputs (save_image / PixInsight / Siril / a TIFF->FITS
    # conversion) would otherwise reduce over width.
    arr = _hwc_from_fits_data(arr)
    gray = arr if arr.ndim == 2 else np.mean(arr, axis=2)
    # Was an unconditional nan_to_num: 0.74 s/frame, 38.7% of the pass,
    # repeated for every pass. Now one reduction decides it.
    gray = _scrub_for_detect(gray)
    H, W = int(gray.shape[0]), int(gray.shape[1])
    ds = max(1, int(ds))
    if ds > 1:
        gray_ds = cv2.resize(gray, (max(1, W // ds), max(1, H // ds)),
                             interpolation=cv2.INTER_AREA)
    else:
        gray_ds = gray
    return gray_ds, (H, W)


def _solve_proxy_path(frame_path):
    return os.path.splitext(frame_path)[0] + _SOLVE_PROXY_SUFFIX


def _proxy_anchor(frame_path):
    """The file a proxy's size/mtime stamp refers to: the frame itself or, for
    a virtual normalized frame (SASPRO_VIRTUAL_NORM_V1), its recipe."""
    if os.path.exists(frame_path):
        return frame_path
    try:
        from setiastro.saspro.normalized_recipe import recipe_path
        rp = recipe_path(frame_path)
        if os.path.exists(rp):
            return rp
    except Exception:
        pass
    return frame_path


# ── SASPRO_VIRTUAL_NORM_V1 ───────────────────────────────────────────────────
# Stacking normalization may leave a MONO frame virtual: no _n.fit, just a
# recipe beside where it would be (normalized_recipe.py). Every read of a
# normalized frame in here goes through _open_normalized, which reads the file
# when it exists -- exactly as before -- and otherwise rebuilds the identical
# big-endian pixels and header from the recipe, raising StaleRecipeError if it
# cannot. Callers with no recipes (the Stellar Alignment window, dither
# analysis) never reach the second branch.
import contextlib as _contextlib


@_contextlib.contextmanager
def _open_normalized(path):
    """`(data, header)` of a normalized frame, from the file or its recipe."""
    if not os.path.exists(path):
        from setiastro.saspro import normalized_recipe as _nr
        if _nr.has_recipe(path):
            data, header = _nr.regenerate(path)
            yield data, header
            return
    with _open_frame_fits(path) as hdul:
        yield hdul[0].data, hdul[0].header


def write_solve_proxy(frame_path, data, ds) -> bool:
    """Store beside `frame_path` the solve-grid image its solve jobs would compute.

    `data` must be the array just written to `frame_path` -- the big-endian
    one handed to astropy -- so the channel mean runs through the same dtype
    path as a read of the file. Call it AFTER the write: the frame's size and
    mtime are recorded, and a proxy whose frame has changed since is ignored.

    Never raises. False means there is no usable proxy for the frame, and any
    stale one from an earlier run has been removed.
    """
    proxy = _solve_proxy_path(frame_path)
    tmp = proxy + ".part"
    try:
        ds = max(1, int(ds))
        if ds > 1:
            import numpy as np
            a = np.asarray(data)
            if not a.flags.c_contiguous:
                a = np.ascontiguousarray(a)      # a read of the file is C-ordered
            gray_ds, (H, W) = _solve_gray_ds(a, ds)
            st = os.stat(_proxy_anchor(frame_path))
            meta = np.array([_SOLVE_PROXY_VERSION, H, W, ds,
                             int(st.st_size), int(st.st_mtime_ns)], dtype=np.int64)
            with open(tmp, "wb") as f:
                np.savez(f, gray_ds=np.ascontiguousarray(gray_ds, dtype=np.float32),
                         meta=meta)
            os.replace(tmp, proxy)
            return True
    except Exception:
        pass
    for p in (tmp, proxy):
        try:
            os.remove(p)
        except OSError:
            pass
    return False


def _read_solve_proxy(frame_path, ds):
    """`(gray_ds, (H, W))` from a proxy made for this frame as it is now, at `ds`; else None."""
    proxy = _solve_proxy_path(frame_path)
    try:
        import numpy as np
        if not os.path.isfile(proxy):
            return None
        anchor = _proxy_anchor(frame_path)
        if anchor != frame_path:
            # Virtual frame: the proxy is only as good as the recipe's source.
            # A changed or missing calibrated frame raises here, the proxy is
            # not used, and the full path's regeneration reports it loudly.
            from setiastro.saspro import normalized_recipe as _nr
            _nr.check_source(_nr.read_recipe(frame_path), frame_path)
        st = os.stat(anchor)
        with np.load(proxy, allow_pickle=False) as z:
            meta = np.asarray(z["meta"])
            if meta.dtype != np.int64 or meta.shape != (6,):
                return None
            ver, H, W, pds, size, mtime = (int(v) for v in meta)
            if (ver != _SOLVE_PROXY_VERSION or pds != int(ds)
                    or size != int(st.st_size) or mtime != int(st.st_mtime_ns)):
                return None
            g = z["gray_ds"]
        if (g.dtype != np.float32 or g.ndim != 2
                or g.shape != (max(1, H // pds), max(1, W // pds))):
            return None
        return np.ascontiguousarray(g), (H, W)
    except Exception:
        return None


# SASPRO_MEMORY_RETRY_V1
# A worker that cannot get memory says nothing about its frame: with 32 workers
# loaded at once the PC is full, with a few of them the same frame solves. Such
# frames used to be dropped with one "Error:" line each and the run went on
# (562 of 827 in Spec-Chum's stack, 2026-12-30). Both passes now set them aside
# and run them once more, after the rest, on a few fresh workers. A pool that
# broke counts as well: on Linux the system ends a worker that takes too much,
# and that fails every frame still waiting.
_NO_MEMORY = "no memory"        # _finalize_write_job's last field for such a frame


def _is_memory_error(e) -> bool:
    if isinstance(e, MemoryError):
        return True
    s = str(e).lower()
    return any(w in s for w in ("unable to allocate", "failed to allocate", "out of memory",
                                "insufficient memory", "cannot allocate memory", "paging file is too small"))


def _retry_workers(procs: int) -> int:
    """How many workers the second try gets: a quarter, four at most."""
    return max(1, min(4, int(procs) // 4))


def _solve_delta_job(args):
    """
    Worker: compute incremental affine/similarity delta for one frame against the ref preview.
    args =
        (orig_path, current_transform_2x3,
         ref_ds_npy, Wref_ds, Href_ds,
         resample_flag, det_sigma, limit_stars, minarea,
         model, h_reproj, ds,
         min_fwhm, max_ellipticity, ref_full_wh) = args
    ref_full_wh is the full-res reference (W, H); optional (older 14-tuples).
    """
    try:
        import os
        import numpy as np
        import cv2
        from astropy.io import fits

        (orig_path, current_transform_2x3,
         ref_ds_npy, Wref_ds, Href_ds,
         resample_flag, det_sigma, limit_stars, minarea,
         model, h_reproj, ds,
         min_fwhm, max_ellipticity) = args[:14]
        ref_full_wh = tuple(args[14]) if len(args) > 14 and args[14] is not None else None

        try:
            cv2.setNumThreads(1)
            try: cv2.ocl.setUseOpenCL(False)
            except Exception:
                pass
        except Exception:
            pass

        # NOTE: `ds` is already provided in args (matches self.solve_downsample,
        # which was also used to build ref_small_ds/Wref_ds/Href_ds). Previously
        # this was hardcoded/recomputed here, ignoring the passed-in value and
        # the user-configured downsample — that override has been removed;
        # `ds` from args is used as-is below.
        ds = max(1, int(ds))

        # 1-2) gray float32 on the DS solve grid, plus the full-res size.
        # From the solve-grid proxy normalization wrote beside the frame when
        # there is a valid one for this ds, else from a read of the full
        # frame -- the same array either way. See SASPRO_DS_PROXY_V1.
        _proxy = _read_solve_proxy(orig_path, ds) if ds > 1 else None
        if _proxy is not None:
            gray_ds, (H_full, W_full) = _proxy
        else:
            # The file, or a virtual frame rebuilt from its recipe
            # (SASPRO_VIRTUAL_NORM_V1) -- the same array either way.
            with _open_normalized(orig_path) as (arr, _hdr):
                if arr is None:
                    return (orig_path, None, f"Could not load {os.path.basename(orig_path)}")
                gray_ds, (H_full, W_full) = _solve_gray_ds(arr, ds)

        # 3) pre-warp in DS space using downscaled transform
        T_prev_full = np.asarray(current_transform_2x3, np.float64).reshape(2, 3)
        if ds > 1:
            S_src = _S(ds, (W_full, H_full), (gray_ds.shape[1], gray_ds.shape[0]))
            S_ref = _S(ds, ref_full_wh, (int(Wref_ds), int(Href_ds))) if ref_full_wh else _S(ds)
        else:
            S_src = S_ref = np.eye(3)
        T_prev_ds = downscale_affine_2x3_to_ds(T_prev_full, ds, S_ref, S_src).astype(np.float32)

        # Warp DS source into DS ref geometry
        src_for_match_ds = cv2.warpAffine(
            gray_ds, T_prev_ds, (int(Wref_ds), int(Href_ds)),
            flags=resample_flag, borderMode=cv2.BORDER_REFLECT_101
        )

        # 4) denoise sparse islands in DS space (cheaper)
        # fast hot pixel suppression — 3x3 median replaces only extreme spikes,
        # no SEP background estimation needed
        #src_for_match_ds = _suppress_hotpx_fast(src_for_match_ds)
        # memmap the DS reference (persisted once in run()); the OS page-cache
        # is shared across workers and only the crop is materialized downstream.
        ref_for_match_ds = np.load(ref_ds_npy, mmap_mode="r")
        # Identity of the reference so the solver can cache its star list
        # across the frames this worker handles. See SASPRO_REFDET_CACHE_V1.
        _ref_key = _ref_file_key(ref_ds_npy)

        # 5) AA delta solve in DS space (with meridian-flip pre-rotate).
        #    A GEM meridian flip stacks the "near-180° residual bias" on top
        #    of whatever this refinement pass would otherwise contribute, so
        #    we wrap the solve call: if the solver reports a rotation in the
        #    180° window, we redo the solve on np.rot90(src, 2) and compose
        #    the result with a bit-exact 180° matrix. The returned 2x3 still
        #    maps original src -> ref, so the lift-to-full-res code below
        #    needs no change. See _solve_with_meridian_check.
        m = (model or "affine").lower()
        if m in ("no_distortion", "nodistortion"):
            m = "similarity"

        _limit = int(limit_stars) if limit_stars is not None else None

        if m == "similarity":
            def _solver(_src, _ref):
                return compute_similarity_transform_astroalign_cropped(
                    _src, _ref,
                    limit_stars=_limit,
                    det_sigma=float(det_sigma),
                    minarea=int(minarea),
                    h_reproj=float(h_reproj),
                    min_fwhm=float(min_fwhm),
                    max_ellipticity=float(max_ellipticity),
                    ref_key=_ref_key,
                )
        else:
            def _solver(_src, _ref):
                return compute_affine_transform_astroalign_cropped(
                    _src, _ref,
                    limit_stars=_limit,
                    det_sigma=float(det_sigma),
                    minarea=int(minarea),
                    min_fwhm=float(min_fwhm),
                    max_ellipticity=float(max_ellipticity),
                    ref_key=_ref_key,
                )

        # Silent meridian-flip handling. _solve_with_meridian_check performs
        # the solve, inspects the rotation, and if it's near-180° redoes it
        # on a bit-exact np.rot90 of the DS source then returns the composed
        # transform. No logging callback — the orchestrator's existing per-
        # frame progress line (dx/dy of the delta) is what the stacking UI
        # displays; the flip is baked into the returned 2x3 and lifted to
        # full-res below, so the stored transform IS the complete
        # source->ref mapping. Drizzle and the .sasd writer read this
        # composed matrix downstream, never the pre-flip residual.
        tform_ds = _solve_with_meridian_check(
            src_for_match_ds, ref_for_match_ds, _solver,
        )

        if tform_ds is None:
            return (orig_path, None,
                    f"Astroalign failed for {os.path.basename(orig_path)} – skipping (no transform returned)")

        # 6) lift DS delta back to full-res coords. S_ref uses the true
        # resize scale and pixel-centre offset, so a composed near-180°
        # (meridian-flip) transform lifts exactly; a pure ds scale would
        # leave it a few px off.
        T_new_full = lift_affine_2x3_from_ds(np.asarray(tform_ds, np.float64).reshape(2, 3), ds, S_ref)

        _bad = transform_problem(T_new_full, W_full, H_full)      # SASPRO_COLLAPSE_GUARD_V1
        if _bad:
            return (orig_path, None,
                    f"Astroalign failed for {os.path.basename(orig_path)} – skipping ({_bad})")

        # V1 marked these phases and never wrote them, so three passes a
        # frame produced no rows at all and every published percentage was
        # finalize alone.
        # 4th element: True when the solve grid came from the proxy (counted
        # for the pass summary). An error's 5th: True when the worker could
        # not get memory (SASPRO_MEMORY_RETRY_V1).
        return (orig_path, np.asarray(T_new_full, np.float64).reshape(2, 3), None,
                _proxy is not None)

    except Exception as e:
        try:
            base = os.path.basename(args[0]) if args else "<unknown>"
        except Exception:
            base = "<unknown>"
        if type(e).__name__ == "StaleRecipeError":
            return (args[0] if args else "<unknown>", None,
                    f"Normalized frame {base} cannot be rebuilt: {e}")
        return (args[0] if args else "<unknown>", None,
                f"Astroalign failed for {base}: {str(e) or type(e).__name__}",
                False, _is_memory_error(e))



# ─────────────────────────────────────────────────────────────
# Final warp+save worker (process-safe)
# ─────────────────────────────────────────────────────────────
# ── SASPRO_ANTIRING_NUMPY_V1 ─────────────────────────────────────────────────
# The anti-ring warp's single-threaded half.
#
# `warp` is 63% of the finalize frame and 81% of the anti-ring work is numpy,
# which `cv2.setNumThreads(4)` cannot touch -- that is why four cv2 threads
# bought only 1.49x on the warp. Half of that numpy time was two full-frame
# np.median calls setting one scalar threshold.
#
# Pixels sampled for the median/MAD, as a stride in both axes. 3 keeps 1 pixel
# in 9 -- 5.2 million of a 46.8 MP frame. Set to 1 for the exact full-frame
# median (slower, bit-identical to the pre-patch threshold).
_ANTIRING_MEDIAN_STRIDE = 3

# Below this many finite samples the subsample is not trusted and the full
# frame is used instead -- covers a frame that is mostly no-data, where a
# stride could land entirely on NaN.
_ANTIRING_MEDIAN_MIN_SAMPLES = 1024


def _median_mad_sampled(ref, stride=None):
    """`(median, MAD)` of the finite pixels, from a strided subsample.

    These two numbers set exactly one thing -- the star-mask threshold
    `med + star_sigma * 1.4826 * mad` -- and that does not need 46.8 million
    samples. Measured on a 5644x8288 frame with 4000 planted stars:

        full 46.8 MP   2040.8 ms   thr 0.06217337   mask 423822 px
        stride 3        113.6 ms   thr 0.06217370   mask 423810 px   18.0x

    18x for a threshold 5 parts per million different and 12 mask pixels out
    of 423,822 -- and the mask is then grown 6 px and Gaussian feathered, so
    the difference is far below anything the blend can express.

    The stride is FIXED, not random: the same frame always gives the same
    threshold, so a rerun reproduces its output exactly.

    Returns (0.0, 0.0) when nothing is finite, matching the behaviour of the
    code this replaces (threshold 0, and `ref > 0` is False everywhere on an
    all-NaN frame).
    """
    import numpy as np

    s = int(_ANTIRING_MEDIAN_STRIDE if stride is None else stride)
    s = max(1, s)
    sub = np.asarray(ref)[::s, ::s].ravel()
    sub = sub[np.isfinite(sub)]
    if sub.size < _ANTIRING_MEDIAN_MIN_SAMPLES:
        # Too sparse to trust -- fall back to every finite pixel. At stride 1
        # this is also the exact path, identical to the original expression.
        full = np.asarray(ref).ravel()
        sub = full[np.isfinite(full)]
    if sub.size == 0:
        return 0.0, 0.0
    med = float(np.median(sub))
    mad = float(np.median(np.abs(sub - med)))
    return med, mad


# SASPRO_ANTIRING_SAT_FRAC_V1
# Where the star disk starts. It used to start 3 sigma above the sky, which
# after the 6 px grow put about a quarter of a frame under the soft bilinear
# warp and left every star in a registered frame 3-6 % wider than Lanczos
# draws it (NH Astro against PixInsight on two targets, 2026-12-25 and 12-28,
# and our own synthetic runs). Only a star that is clipped, or close to it,
# rings hard enough to need the disk; the envelope clamp deals with the rest.
# So the disk starts this fraction of the way from the sky up to the frame's
# saturation level (_antiring_core_level), and never below the sigma
# threshold: every pixel under the disk now was under it before. 0 gives the
# sigma-only rule back. gpu_warp carries the same number.
_ANTIRING_SAT_FRAC = 0.5

# SASPRO_ANTIRING_FLOOR_ONLY_V1
# The envelope clamp's upper limit, off by default since 2026-12-28. It held
# every pixel under the brightest bilinear value of its 3x3 neighbourhood,
# and the bilinear warp draws a star's peak lower than it is, by an amount
# that follows the sub-pixel shift. While the 3 sigma disk covered every
# star that never showed: the stars were bilinear anyway. With the disk only
# at stars near saturation (above), the limit cut the top off every other
# star. Measured on one real frame (3.75 px stars, 12 sub-pixel shifts, 7 px
# aperture): a registered star lost 2.1-2.9 % of its light, with 1.2 %
# scatter from shift to shift, against 0.0 % and 0.1-0.6 % for plain Lanczos;
# NH Astro saw the same in his stacks. The lower limit is the half that stops
# pits and dark rings, and it stays on. `ceiling=True` gives the full clamp
# back for a caller that keeps the 3 sigma disk (RGB Align, and the Variable
# Star tool's alignment, where the stars are measured). gpu_warp carries the
# same switch.
_ANTIRING_CEILING = False

# SASPRO_ANTIRING_FLOOR_SIGMA_V1
# How far under the bilinear minimum the lower limit sits, in sigma of the
# frame's sky noise. At the minimum itself (0, the rule until 2026-12-29) the
# limit also cut the sky's own negative noise: the Lanczos result is noisier
# than the bilinear minimum it was held above. That lifted the sky by a fixed
# amount per frame (16 real frames with 3.75 px stars: +2.8 ADU, 0.22 sigma
# of the stack, and in stack sigma it grows with the square root of the frame
# count), left a faint dark halo at every star disk, which is bilinear and so
# not lifted, and moved faint stars against bright ones by 0.4 % (NH Astro
# found it in his stacks, 0.7 % there, and proposed this rule). Three sigma
# under the minimum the limit never meets the noise: sky, noise and star
# light equal plain Lanczos to two decimals on the same frames, as they do at
# 2 sigma. It still stops what it is there for, the pit beside a hot pixel or
# a cosmic ray: about -4 sigma of the frame beside a 10,000 ADU hit (-2 at
# the minimum), against -27, down to zero and so to no-data, with no limit.
# Only for the lower limit alone: with `ceiling` the minimum itself stays,
# as released. gpu_warp carries the same numbers.
_ANTIRING_FLOOR_SIGMA = 3.0

# SASPRO_ANTIRING_REAL_FLOOR_V1
# 0.0 means no-data everywhere in SASpro. With the lower limit sitting under
# the sky noise, a real sky pixel of a frame whose sky is only 2-3 sigma above
# zero can come out of the warp below 0, and flooring it at exactly 0.0 made it
# no-data: integration left it out (the sky of a stack came out up to 0.3 sigma
# high) and AFN dropped every star with one such pixel in its outer ring (NH
# Astro, 2026-12-30: 34 of 270 OIII frames had too few stars left; on Frank's
# IC 410 OIII crop 83 of 800 stars were kept, 800 with this). A pixel whose
# whole 3x3 bilinear neighbourhood holds data is real and is floored here
# instead, the value AFN's own floor uses; beside a border or a gap 0.0 stays
# 0.0, so the edge of a frame does not turn into near-black "sky".
_ANTIRING_REAL_FLOOR = 1e-7
# The noise is measured on pairs of pixels this many pixels apart on both
# axes, about this many of them. A difference drops nebulosity and gradients,
# which a spread about the frame's median would count as noise.
_ANTIRING_NOISE_LAG = 4
_ANTIRING_NOISE_SAMPLES = 250_000
_ANTIRING_NOISE_MIN_PAIRS = 1024


def _antiring_noise_stride(h: int, w: int) -> int:
    """Step between the sampled pixels. Fixed by the frame size, so the same
    frame always gives the same number."""
    return max(1, int(round((float(h) * float(w) / _ANTIRING_NOISE_SAMPLES) ** 0.5)))


def _antiring_noise_from_pairs(a, b) -> float:
    """Sigma of the sky noise of one plane, from two samples of it taken
    `_ANTIRING_NOISE_LAG` pixels apart: 1.4826 * MAD of the differences, over
    sqrt(2). A pair with a NaN or a 0.0 (no-data) in it is left out. 0.0 when
    too few pairs are left, which puts the limit back at the minimum."""
    import numpy as np

    a = np.asarray(a, dtype=np.float32).ravel()
    b = np.asarray(b, dtype=np.float32).ravel()
    ok = np.isfinite(a) & np.isfinite(b) & (a != 0) & (b != 0)
    if int(np.count_nonzero(ok)) < _ANTIRING_NOISE_MIN_PAIRS:
        return 0.0
    d = a[ok] - b[ok]
    mad = float(np.median(np.abs(d - np.median(d))))
    s = 1.4826 * mad / (2.0 ** 0.5)
    return s if np.isfinite(s) else 0.0


def _antiring_sky_noise(plane2d) -> float:
    """Sigma of the sky noise of a 2D plane (see _antiring_noise_from_pairs)."""
    h, w = plane2d.shape[:2]
    lag = int(_ANTIRING_NOISE_LAG)
    if h <= lag or w <= lag:
        return 0.0
    s = _antiring_noise_stride(h, w)
    return _antiring_noise_from_pairs(plane2d[:h - lag:s, :w - lag:s],
                                      plane2d[lag::s, lag::s])


def _antiring_core_level(ref2d, eroded=None) -> float:
    """The frame's saturation level as the warp can see it: the brightest
    value that holds over a whole 3x3 patch, i.e. the maximum of the 3x3
    minimum of `ref2d` (the bilinear warp).

    A clipped star core is such a patch. A cosmic ray, a hot pixel and the
    peak of an unclipped star are not, so none of them can lift the level. In
    a frame with no clipped star it lands a little under the brightest star's
    peak, which only puts that one star under the disk.

    `eroded`: the 3x3 minimum of `ref2d`, when the caller already has it.
    NaN when nothing is finite."""
    import cv2
    import numpy as np

    try:
        if eroded is None:
            k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
            eroded = cv2.erode(np.ascontiguousarray(ref2d, dtype=np.float32), k)
        m = float(eroded.max())
        if not (np.isfinite(m) and m < 1e38):
            # No-data in the frame. cv2.erode skips a NaN, and hands back the
            # largest float for a patch that is NaN throughout: neither is a
            # level, and the second would put the threshold out of reach.
            ok = np.isfinite(eroded) & (eroded < 1e38)
            m = float(eroded[ok].max()) if ok.any() else float("nan")
        return m
    except Exception:
        return float("nan")


def _antiring_star_threshold(med: float, mad: float, star_sigma: float,
                             core_level, sat_frac) -> float:
    """The level above which a pixel seeds the star disk: the higher of
    `med + star_sigma * 1.4826 * MAD` and `med + sat_frac * (core_level - med)`.
    With sat_frac 0 / None, or no usable core level, the first alone."""
    import numpy as np

    thr = med + float(star_sigma) * 1.4826 * mad   # 1.4826 = MAD→sigma
    if sat_frac and float(sat_frac) > 0.0 and core_level is not None \
            and np.isfinite(core_level):
        thr = max(thr, med + float(sat_frac) * (float(core_level) - med))
    return thr


def _warp_antiring(warp_hi, warp_lo, star_sigma: float = 3.0,
                   grow_px: int = 6, feather_px: float = 2.0,
                   envelope: bool = True,
                   envelope_pad_px: int = 1,
                   ref_mask: np.ndarray | None = None,
                   sat_frac: float | None = None,
                   ceiling: bool | None = None,
                   floor_sigma: float | None = None):
    """
    Selective anti-ring resampling for HDR point sources (saturated stars).

    Three layers of defence against Lanczos ringing, applied in this order:

      1. ENVELOPE CLAMP (always on by default). For every pixel, compute the
         per-channel minimum of the bilinear warp over a (2*envelope_pad_px+1)
         neighbourhood and hold the Lanczos result at or above it, less
         `floor_sigma` sigma of the frame's sky noise so that the limit
         never meets the noise itself (see _ANTIRING_FLOOR_SIGMA). This
         stops the pits the kernel's negative lobes dig beside anything sharp,
         EVERYWHERE in the frame — not just near flagged stars. With
         `ceiling` the result is held under the neighbourhood's maximum as
         well, and at the minimum itself (the full envelope; see
         _ANTIRING_CEILING for why that is no longer the default). Cheap: a
         cv2 min filter on an array we already have.

      2. STAR-DISK BLEND (on when stars are present). Lanczos everywhere
         EXCEPT a grown, feathered disk around the stars that are clipped
         or close to it (see _ANTIRING_SAT_FRAC), where the ring-free
         bilinear warp is blended in. Catches the residual rosette/"petal"
         facets the envelope clamp can leave around a bright PSF when the
         Lanczos lobes approach the envelope wall.

      3. FINAL ZERO FLOOR. Any pixel still below zero (very rare after
         envelope + blend) is clamped to zero so stacking can't amplify
         a negative artefact.

    PER-CHANNEL CALL BUG (the one that caused the dark-ring regression on
    OSC narrowband data): when `_warp_antiring` is called inside a per-
    channel loop, the `lo` array is 2D and the star mask is computed from
    only that single channel's intensity. A star bright in Hα (R) but dim
    in G/B would mask correctly in R and MISS in G/B, letting Lanczos
    rings through in two of three channels — exactly the greenish dark
    halos the user saw. Two fixes available:
      a) Call the warp with the full HWC image (cv2.warpAffine/
         warpPerspective handle up to 4 channels natively), so `lo.ndim==3`
         and `lo.max(axis=2)` runs. Preferred — single-call per frame.
      b) When a per-channel loop is unavoidable (>4 channels or a
         resampler that doesn't handle multi-channel), pass a cross-
         channel `ref_mask` computed once up front. See
         `_warp_hwc_antiring` below for the batched helper.

    star_sigma      : robust threshold in sigmas above background (median + k·MAD);
                      the floor under the saturation rule below
    sat_frac        : the disk starts this fraction of the way from the sky to
                      the frame's saturation level. None = _ANTIRING_SAT_FRAC;
                      0 = the sigma threshold alone
    grow_px         : dilate the star mask this many px to cover the ring zone
    feather_px      : Gaussian feather so the Lanczos↔bilinear seam is invisible
    envelope        : enable the per-pixel bilinear clamp (recommended on)
    ceiling         : also hold the result under the bilinear maximum.
                      None = _ANTIRING_CEILING (off)
    floor_sigma     : how far under the bilinear minimum the lower limit
                      sits, in sigma of the frame's sky noise. None =
                      _ANTIRING_FLOOR_SIGMA, or 0 (the minimum itself) with
                      `ceiling`
    envelope_pad_px : neighbourhood radius for the envelope filter (1 = 3x3)
    ref_mask        : if given, use this 2D float32 mask [0..1] instead of
                      computing one from `lo`. Lets per-channel callers inject
                      a mask built from the max-across-channels luminance.
    """
    import cv2
    import numpy as np

    hi = warp_hi()   # Lanczos (or configured hi-sharpness kernel): sharp, rings
    lo = warp_lo()   # bilinear: soft, no ring

    # ─── 1. ENVELOPE CLAMP ────────────────────────────────────────────────
    # Clip the Lanczos result to the local min/max of the bilinear warp.
    # cv2.erode = per-pixel minimum, cv2.dilate = per-pixel maximum over the
    # structuring element. Works on 2D or HWC (cv2 broadcasts per channel).
    # outside the `try`: a missing constant must be an error, not a silently
    # skipped clamp
    _ceil = _ANTIRING_CEILING if ceiling is None else bool(ceiling)
    _sf = _ANTIRING_SAT_FRAC if sat_frac is None else sat_frac
    # How far under the bilinear minimum the lower limit sits
    # (SASPRO_ANTIRING_FLOOR_SIGMA_V1): one number for a mono frame, one per
    # channel for colour. None = at the minimum itself.
    _fs = ((0.0 if _ceil else _ANTIRING_FLOOR_SIGMA) if floor_sigma is None
           else float(floor_sigma))
    _off = None
    if envelope and envelope_pad_px > 0 and _fs > 0.0:
        try:
            if lo.ndim == 2:
                _sig = _antiring_sky_noise(lo)
                if _sig > 0.0:
                    _off = np.float32(_fs * _sig)
            else:
                _sig = np.asarray([_antiring_sky_noise(lo[..., c])
                                   for c in range(lo.shape[2])], dtype=np.float32)
                if float(_sig.max()) > 0.0:
                    _off = _sig * np.float32(_fs)
        except Exception:
            _off = None      # no noise figure: the minimum itself, as before
    _core_pre, _have_core, _lo_min_lowered = None, False, False
    lo_min = None
    if envelope and envelope_pad_px > 0:
        try:
            ksz = int(2 * envelope_pad_px + 1)
            kern = cv2.getStructuringElement(cv2.MORPH_RECT, (ksz, ksz))
            lo_min = cv2.erode(lo,  kern)
            lo_max = cv2.dilate(lo, kern) if _ceil else None
            # One ufunc, in place. Bit-identical to
            # np.minimum(np.maximum(hi, lo_min), lo_max) and 1.26x faster,
            # because that form allocated two 178 MB temporaries to build a
            # result it then assigned straight back over `hi`.
            #
            # np.asarray does not copy when `hi` is already float32, so the
            # clip writes into the warp output -- which is a fresh array from
            # warp_hi() that nothing else holds. A non-float32 `hi` (HWC
            # inputs) gets converted first, preserving the old dtype
            # behaviour. Deliberately ONE call: a shape mismatch then raises
            # before anything is written, so the `except` below can never see
            # a half-clamped frame.
            hi = np.asarray(hi, dtype=np.float32)
            if _off is not None:
                # The star disk's core level wants the minimum itself, so it
                # is read before the plane is lowered.
                if (ref_mask is None and _sf and _sf > 0 and lo.ndim == 2
                        and int(envelope_pad_px) == 1):
                    _core_pre, _have_core = _antiring_core_level(None, lo_min), True
                _lo_min_lowered = True
                if lo_min.dtype.kind == "f":
                    # `lo_min` is ours (cv2.erode made it): lowered in place,
                    # no third full-size plane
                    np.subtract(lo_min, _off, out=lo_min)
                else:
                    lo_min = lo_min.astype(np.float32) - _off
            if _ceil:
                np.clip(hi, lo_min, lo_max, out=hi)
            else:
                # the lower limit alone (SASPRO_ANTIRING_FLOOR_ONLY_V1). A NaN
                # in `hi` stays NaN, as it did under np.clip.
                np.maximum(hi, lo_min, out=hi)
        except Exception:
            # Envelope clamp is best-effort — on failure fall through to the
            # blend-only path (never worse than the pre-envelope behaviour).
            pass

    # ─── 2. STAR-DISK BLEND ───────────────────────────────────────────────
    if ref_mask is not None:
        # Caller handed us the mask (per-channel loop computed it against
        # the full-channel luminance). Just reuse it.
        ref = None
        mask = np.ascontiguousarray(ref_mask, dtype=np.float32)
    else:
        # Compute the mask from `lo`. For HWC this is max-over-channels so a
        # star bright in only one channel still masks correctly in all three.
        ref = lo if lo.ndim == 2 else lo.max(axis=2)
        # Was a full-frame np.isfinite, a ref[finite] copy and two 46.8 MP
        # np.median calls -- 50% of the anti-ring cost -- to produce the one
        # scalar on the next line. See SASPRO_ANTIRING_NUMPY_V1.
        med, mad = _median_mad_sampled(ref)
        core = None
        if _have_core:
            core = _core_pre      # read before the clamp lowered `lo_min`
        elif _sf and _sf > 0:
            # the clamp's own 3x3 minimum is the plane this needs (mono only:
            # for colour `ref` is the max over channels, a different plane)
            core = _antiring_core_level(
                ref, lo_min if (lo.ndim == 2 and int(envelope_pad_px) == 1
                                and not _lo_min_lowered) else None)
        thr = _antiring_star_threshold(med, mad, star_sigma, core, _sf)
        mask = (ref > thr).astype(np.float32)

    blended_clamped = False
    if mask.any():
        if ref_mask is None:
            # Only grow+feather an INTERNALLY-computed mask. A caller-supplied
            # mask is assumed to be already grown/feathered the way they want.
            if grow_px > 0:
                k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                              (2 * grow_px + 1, 2 * grow_px + 1))
                mask = cv2.dilate(mask, k)
            if feather_px and feather_px > 0:
                ksz = int(2 * round(feather_px) + 1)
                mask = cv2.GaussianBlur(mask, (ksz, ksz), float(feather_px))
        try:
            from setiastro.saspro.legacy.numba_utils import antiring_blend_clamp_f32
            out = antiring_blend_clamp_f32(hi, lo, mask)
            blended_clamped = True
        except Exception as _e_ar:
            if not getattr(_warp_antiring, "_nb_warned", False):
                _warp_antiring._nb_warned = True
                print(f"[antiring] Numba blend fallback to NumPy: {type(_e_ar).__name__}: {_e_ar}")
            if lo.ndim == 3 and mask.ndim == 2:
                mask = mask[..., None]
            out = hi * (1.0 - mask) + lo * mask
    else:
        out = hi

    # ─── 3. FINAL ZERO FLOOR ──────────────────────────────────────────────
    if blended_clamped:
        # antiring_blend_clamp_f32 already clamped < 0.0 to 0.0 (preserving NaN),
        # so out <= 0.0 selects the exact same pixels as before clamping.
        low = out <= 0.0
    else:
        out = np.asarray(out, np.float32)
        low = out <= 0.0          # a NaN is not
        np.maximum(out, 0.0, out=out)
    if low.any():
        # real sky never becomes 0.0 (SASPRO_ANTIRING_REAL_FLOOR_V1)
        try:
            low &= (cv2.erode(lo, np.ones((3, 3), np.uint8)) > 0.0).reshape(low.shape)
            out[low] = _ANTIRING_REAL_FLOOR
        except Exception:
            pass
    return out


def _build_antiring_mask(ref2d: np.ndarray,
                         star_sigma: float = 3.0,
                         grow_px: int = 6,
                         feather_px: float = 2.0,
                         sat_frac: float | None = None) -> np.ndarray:
    """
    Build the grown + feathered star mask from a 2D luminance reference.

    Factored out of `_warp_antiring` so per-channel callers can compute ONE
    mask against the max-across-channels luminance, then feed it to each
    per-channel `_warp_antiring` call via the `ref_mask` parameter. That
    closes the OSC narrowband hole where a star bright only in Hα would be
    masked in R but miss in G/B, letting Lanczos rings through in two of
    three channels (the dark-ring symptom).
    """
    import cv2
    import numpy as np

    # Same subsampled median/MAD as _warp_antiring; see
    # SASPRO_ANTIRING_NUMPY_V1 for the measurements.
    med, mad = _median_mad_sampled(ref2d)
    _sf = _ANTIRING_SAT_FRAC if sat_frac is None else sat_frac
    core = _antiring_core_level(ref2d) if (_sf and _sf > 0) else None
    thr = _antiring_star_threshold(med, mad, star_sigma, core, _sf)
    mask = (ref2d > thr).astype(np.float32)
    if not mask.any():
        return mask
    if grow_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                      (2 * grow_px + 1, 2 * grow_px + 1))
        mask = cv2.dilate(mask, k)
    if feather_px and feather_px > 0:
        ksz = int(2 * round(feather_px) + 1)
        mask = cv2.GaussianBlur(mask, (ksz, ksz), float(feather_px))
    return mask


def _warp_hwc_antiring(nch: int,
                      warp_hi_ch,     # callable(c) -> 2D Lanczos warp of channel c
                      warp_lo_ch,     # callable(c) -> 2D bilinear warp of channel c
                      *,
                      star_sigma: float = 3.0,
                      grow_px: int = 6,
                      feather_px: float = 2.0,
                      envelope: bool = True,
                      envelope_pad_px: int = 1,
                      sat_frac: float | None = None,
                      ceiling: bool | None = None,
                      floor_sigma: float | None = None) -> np.ndarray:
    """
    Per-channel anti-ring warp with a CROSS-CHANNEL star mask.

    Use this when the per-channel loop is unavoidable (>4 channels, or a
    custom resampler that cannot be fed HWC in one shot). It:
      1. Runs the bilinear warp for every channel first.
      2. Builds the star mask ONCE from the max-across-channels luminance.
      3. Runs the Lanczos warp per channel and blends it with the bilinear
         result through the shared mask + envelope clamp.

    For <=4 channel data the simpler path is to call `_warp_antiring`
    directly with the full HWC image — cv2.warpAffine/warpPerspective
    handle up to 4 channels natively and `_warp_antiring` already computes
    the max-across-channels mask internally. This helper exists for the
    cases where the single-call path isn't available.
    """
    import numpy as np

    # Pass 1: bilinear warps for every channel (needed for the mask AND the
    # final blend). These are cheap compared to Lanczos.
    lo_planes = [np.ascontiguousarray(warp_lo_ch(c)) for c in range(nch)]
    lo_hwc = np.stack(lo_planes, axis=2)
    # Max-across-channels luminance for the mask. A star bright in one
    # channel (narrowband Hα on an OSC) shows up here and masks correctly
    # in ALL channels in the per-channel blend below.
    ref2d = lo_hwc.max(axis=2)
    mask = _build_antiring_mask(ref2d, star_sigma=star_sigma,
                                grow_px=grow_px, feather_px=feather_px,
                                sat_frac=sat_frac)

    # Pass 2: Lanczos warps + per-channel blend using the shared mask.
    out_planes = []
    for c in range(nch):
        hi = warp_hi_ch(c)
        lo = lo_planes[c]
        out = _warp_antiring(
            lambda hi=hi: hi,
            lambda lo=lo: lo,
            star_sigma=star_sigma,
            grow_px=grow_px,
            feather_px=feather_px,
            envelope=envelope,
            envelope_pad_px=envelope_pad_px,
            ref_mask=mask,
            ceiling=ceiling,
            floor_sigma=floor_sigma,
        )
        out_planes.append(out)
    return np.stack(out_planes, axis=2)

# SASPRO_GPU_WARP_V3
# The anti-ring warp, on the GPU.
#
# Profiling put 58% of _finalize_write_job in this warp — 5.15 s a frame at
# 8288x5644 — against 8% in the write. It is the biggest single cost in
# registration and it was all CPU: cv2.ocl.setUseOpenCL(False) disables
# OpenCV's own GPU path on purpose, so none of that 58% was accelerated.
#
# The takeover is deliberately narrow. `_gpu_antiring` returns None unless it
# can reproduce the CPU path's intent exactly, and the cv2 code then runs
# untouched — so the fallback is the current behaviour, not an approximation
# of it. It declines when:
#
#   * the frame is not mono        (gpu_warp does one plane; colour stays cv2)
#   * the hi kernel is not Lanczos4
#         stacking/align/kernel can be set to cubic or linear, and serving a
#         different kernel than the user picked would be worse than being slow
#   * gpu_warp will not import, no GPU resolves, or the frame will not fit
#
# The poly3/poly4 branch is not wired up at all: it warps through explicit
# cv2.remap coordinate maps rather than a matrix.
#
# Off with QSettings "stacking/align/gpu_warp" or SASPRO_GPU_WARP=0.
#
# NOTE gpu_warp computes the bilinear half exactly while cv2 carries its
# sample coordinate in float32, so blended star cores can differ from the CPU
# path by ~2e-3 at full frame width, with the GPU the accurate side. See
# gpu_warp.py's module docstring for the measurements.
_GPU_WARP_SETTINGS_KEY = "stacking/align/gpu_warp"
_GPU_WARP_MOD: list = []        # import cache: [] untried, [None] unavailable


def _gpu_warp_enabled() -> bool:
    """QSettings first, env var next — the order `_warp_kernel_name` uses.

    V2 had this the other way round, which was wrong and quietly harmful: a
    SASPRO_GPU_WARP left over from a testing session overrides whatever the
    optimizer measured and wrote, so Optimize... reports a verdict and the
    run ignores it. The stored setting is the source of truth; the env var
    is the escape hatch for a machine that has no stored setting yet, and
    for forcing the issue from a shell.

    Default OFF. Whether the card beats one finalize worker is a per-machine
    question — the same one the optimizer answers — and on a strong CPU it
    usually does not.
    """
    try:
        from PyQt6.QtCore import QSettings as _QS
        v = _QS().value(_GPU_WARP_SETTINGS_KEY, None)
        if v is not None and str(v).strip() != "":
            if isinstance(v, bool):
                return v
            return str(v).strip().lower() not in ("0", "false", "no", "off")
    except Exception:
        # no QApplication in a spawned worker is normal; fall through
        pass
    env = os.environ.get("SASPRO_GPU_WARP")
    if env is not None and env.strip() != "":
        return env.strip().lower() not in ("0", "false", "no", "off")
    return False


def _gpu_warp_mod():
    """Import gpu_warp once per process; remember failure so it is not retried.

    Worth keeping cheap: this runs in every finalize worker, and an import
    that can shell out to pip has already hung a spawned pool once in this
    project's history.
    """
    if not _GPU_WARP_MOD:
        try:
            from setiastro.saspro import gpu_warp as _gw
            _GPU_WARP_MOD.append(_gw)
        except Exception:
            _GPU_WARP_MOD.append(None)
    return _GPU_WARP_MOD[0]


def _gpu_antiring(img, M, out_wh, perspective, hi_flag):
    """The GPU anti-ring warp, or None meaning "use the cv2 path below"."""
    try:
        import cv2 as _cv2
        if hi_flag != _cv2.INTER_LANCZOS4:
            return None
        if getattr(img, "ndim", 0) != 2:
            return None
        if not _gpu_warp_enabled():
            return None
        gw = _gpu_warp_mod()
        if gw is None:
            return None
        return gw.warp_antiring_gpu(img, M, out_wh, perspective=perspective)
    except Exception:
        return None


# ── SASPRO_FINALIZE_REFDS_V1 ─────────────────────────────────────────────────
# A non-affine finalize solves on the solve grid against the reference shrunk
# by `ds`, and that was an INTER_AREA resize of the full-res reference -- a
# read of the whole 187 MB ref2d.npy -- for every frame, always giving the
# same answer. Now each worker process computes it once, with the same call
# on the same file, and hands out copies.
#
# Not the ref_ds.npy the solve passes memmap: that one is the same resize,
# but done in the parent under different cv2 threading, and "provably the
# same array" is a stronger claim than this needs to make.
_FINALIZE_REF_DS: dict = {}


def _finalize_ref_ds(ref_npy_path, ref2d, ds, Wref, Href):
    """`cv2.resize(ref2d, (Wref//ds, Href//ds), INTER_AREA)`, memoized per process.

    Keyed on the reference file's path + size + mtime (_ref_file_key), so a
    later run -- or a rewritten file -- never gets a stale answer; a key of
    None just computes. Returns a fresh copy each call, so nothing downstream
    can reach the cached array.
    """
    import cv2

    def _compute():
        return cv2.resize(ref2d, (max(1, Wref // ds), max(1, Href // ds)),
                          interpolation=cv2.INTER_AREA)

    fk = _ref_file_key(ref_npy_path)
    if fk is None:
        return _compute()
    key = (fk, int(ds), int(Wref), int(Href))
    hit = _FINALIZE_REF_DS.get(key)
    if hit is None:
        hit = _compute()
        _FINALIZE_REF_DS.clear()        # one reference per run; keep only it
        _FINALIZE_REF_DS[key] = hit
    return hit.copy()


# ── SASPRO_COLLAPSE_GUARD_V1 ─────────────────────────────────────────────────
# Finalize solves every non-affine frame once more, from the brightest objects
# of the frame and the reference. On a bright nebula many of those are knots of
# gas, and short subs give few stars, so that solve can find a wrong answer for
# a frame the passes had registered correctly. The worst one squashes the whole
# frame onto a clump of knots: the registered frame is then a fan of rays from
# one point, which shows as coloured streaks wherever no good frame covers the
# canvas, and drizzle piles the frame's pixels hundreds deep on that spot.
# (Astrolv's Veil, 2027-01-01.) Nothing checked that solve. Now it has to look
# like the small correction it is; else the stars are matched in place, which
# the passes' alignment makes possible; else that alignment stands.
_TRANSFORM_MIN_SCALE = 0.2      # no pair of real frames differs by more
_TRANSFORM_MAX_TAPER = 2.0      # scale at one corner over scale at another
_FINALIZE_MAX_MOVE = 0.02       # of the frame's diagonal
_FINALIZE_FEW_PAIRS = 20        # below this, matching in place may do better
_FINALIZE_SETTLED_PX = 2.0      # last pass moved the frame by less: it is right


def transform_problem(X, w, h) -> str | None:
    """Why this raw -> reference transform (2x3 or 3x3) cannot be the
    registration of a w x h frame, or None when it can be."""
    M = np.asarray(X, np.float64)
    if M.size == 6:
        M = np.vstack([M.reshape(2, 3), [0.0, 0.0, 1.0]])
    elif M.size == 9:
        M = M.reshape(3, 3)
    else:
        return None
    if not np.isfinite(M).all():
        return "it is not a number"
    gx, gy = np.meshgrid(np.linspace(0.0, float(w), 5), np.linspace(0.0, float(h), 5))
    z = M[2, 0] * gx + M[2, 1] * gy + M[2, 2]
    if z.min() <= 0.0 <= z.max():
        return "it folds the frame over"
    scale = np.sqrt(abs(np.linalg.det(M)) / np.abs(z) ** 3)     # linear, at each point
    lo, hi = float(scale.min()), float(scale.max())
    if lo < _TRANSFORM_MIN_SCALE:
        return f"it squashes the frame to {100.0 * lo:.1f} % of its size"
    if hi > 1.0 / _TRANSFORM_MIN_SCALE:
        return f"it blows the frame up {hi:.1f} times"
    if hi > _TRANSFORM_MAX_TAPER * lo:
        return "it tapers the frame"
    return None


def _finalize_pairs_problem(src_xy, tgt_xy, model, hth, hw) -> str | None:
    """Why finalize must not use these star pairs, or None. The frame was
    already put on the reference by the passes, so what is left is small."""
    if src_xy is None or len(src_xy) < 8:
        return "astroalign produced too few matches"
    n_diff = len(np.unique(np.asarray(tgt_xy, np.float32), axis=0))
    if n_diff < 8:
        return f"only {n_diff} different reference stars"
    if model == "similarity":
        M, inl = cv2.estimateAffinePartial2D(src_xy, tgt_xy, method=cv2.RANSAC,
                                             ransacReprojThreshold=hth)
        M = None if M is None else np.vstack([M, [0.0, 0.0, 1.0]])
    else:
        M, inl = cv2.findHomography(src_xy, tgt_xy, cv2.RANSAC, ransacReprojThreshold=hth)
    if M is None:
        return "no consistent star match"
    h, w = hw
    why = transform_problem(M, w, h)
    if why:
        return why
    g = np.array([[x, y, 1.0] for x in (0, w / 2, w) for y in (0, h / 2, h)]).T
    q = M @ g
    move = float(np.linalg.norm(q[:2] / q[2] - g[:2], axis=0).max()) / float(np.hypot(w, h))
    if move <= _FINALIZE_MAX_MOVE:
        return None
    # More than a correction: the passes were wrong, or this is. Only a match
    # carried by many different stars, and by nearly all of its pairs, is
    # believed over them (star lists with nothing in common reach 17 stars, and
    # 28 on half the pairs when the field is crowded).
    good = np.asarray(tgt_xy, np.float32)[np.asarray(inl).ravel().astype(bool)]
    n_good = len(np.unique(good, axis=0)) if len(good) else 0
    if n_good >= _FINALIZE_FEW_PAIRS and 4 * n_good >= 3 * len(src_xy):
        return None
    return f"it moves the frame by {100.0 * move:.0f} % of its size on {n_good} stars"


def _finalize_pairs_in_place(src_pre, ref, det_sigma, minarea, min_fwhm,
                             max_ellipticity, model, hth):
    """Star pairs of a frame the passes already put on the reference: each star
    with the one at the same place. Needs no pattern, so it works where the
    brightest objects of the two frames have little in common. None when the
    stars do not line up clearly better than chance."""
    for sg in dict.fromkeys(min(float(det_sigma), s) for s in (float(det_sigma), 8.0, 5.0)):
        p = _proximity_match_pairs(src_pre, ref, det_sigma=sg, minarea=min(int(minarea), 5),
                                   tol_px=3.0, min_fwhm=min_fwhm,
                                   max_ellipticity=max_ellipticity, beat_chance=3.0)
        if (p is not None and len(p[0]) >= 12
                and _finalize_pairs_problem(p[0], p[1], model, hth, ref.shape[:2]) is None):
            return p
    return None


def _finalize_write_job(args):
    """
    Process-safe worker: read full-res, choose model, warp, save.
    Also propagates satellite rejection sidecar mask if present.

    Returns (orig_path, out_path or "", msg, success, drizzle_tuple or None)
    drizzle_tuple = (kind, matrix_or_None)

    A 14th argument, 1, measures the shift of red and blue against green on
    a colour frame and folds it into the warp (stacking_rgb_align, "frames");
    2 also measures it on the frame's raw CFA samples (the _n_cfa.fit sibling
    CFA drizzle deposits) and stamps that too.
    """
    # A 15th, True: the passes settled on affine_2x3 (the last one barely moved
    # the frame), so it may stand when the solve here finds nothing usable.
    rgb_frames, passes_settled = 0, False
    if isinstance(args, (tuple, list)) and len(args) >= 14:
        rgb_frames = int(args[13] or 0)
        passes_settled = len(args) > 14 and bool(args[14])
        args = tuple(args[:13])
    try:
        (orig_path, align_model, ref_shape, ref_npy_path,
         affine_2x3, h_reproj, output_directory,
         det_sigma, minarea, limit_stars,
         min_fwhm, max_ellipticity, solve_downsample) = args
    except ValueError:
        try:
            # format without solve_downsample (default to 3, matching the
            # previous fixed-ds behavior)
            (orig_path, align_model, ref_shape, ref_npy_path,
             affine_2x3, h_reproj, output_directory,
             det_sigma, minarea, limit_stars,
             min_fwhm, max_ellipticity) = args
            solve_downsample = 3
        except ValueError:
            # oldest-format args without hot pixel params or solve_downsample
            (orig_path, align_model, ref_shape, ref_npy_path,
             affine_2x3, h_reproj, output_directory,
             det_sigma, minarea, limit_stars) = args
            min_fwhm, max_ellipticity = 1.2, 0.6
            solve_downsample = 3

    import os
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

    import numpy as np
    from astropy.io import fits
    import cv2

    try:
        _ft = int(os.environ.get("SASPRO_FINALIZE_CV2_THREADS", "1"))
        cv2.setNumThreads(max(1, _ft))   # fill cores on the warp; parent bounds this to cores/workers
        try:
            cv2.ocl.setUseOpenCL(False)
        except Exception:
            pass
    except Exception:
        pass

    debug_lines = []
    def dbg(s: str):
        debug_lines.append(str(s))

    def _A3(A2x3):
        A = np.asarray(A2x3, np.float64).reshape(2, 3)
        return np.vstack([A, [0, 0, 1]])

    try:
        # 1) load source (full-res): the file, or a virtual normalized frame
        # rebuilt from its recipe (SASPRO_VIRTUAL_NORM_V1) -- same pixels,
        # same header cards.
        with _open_normalized(orig_path) as (img, hdr):
            pass
        if img is None:
            return (orig_path, "", f"⚠️ Failed to read {os.path.basename(orig_path)}", False, None)

        # Channels-first inputs -> (H, W, C) before anything reads .ndim or
        # reduces over axis 2. The aligned frame is written back out through
        # legacy save_image below, which re-emits colour as (C, H, W) and
        # rewrites NAXIS* from the array, so the round-trip stays standard.
        img = _hwc_from_fits_data(img)

        # normalize ints
        if img.dtype == np.uint16:
            img = img.astype(np.float32) / 65535.0
        elif img.dtype == np.uint8:
            img = img.astype(np.float32) / 255.0

        is_mono = (img.ndim == 2)
        model = (align_model or "affine").lower()
        if model in ("no_distortion", "nodistortion"):
            model = "similarity"
        need_detect = (model != "affine")

        # Keep satellite-trail NaN (no-data) in the frame we warp + save; scrub
        # only +/-inf. Pure affine finalize needs neither src_gray_full nor ref2d.
        if need_detect:
            src_gray_full, img = _scrub_detect_and_warp(img)
        else:
            src_gray_full = None
            img = _scrub_for_warp(img)

        # Colour channels (SASPRO_RGB_ALIGN_FRAMES_V1): where red and blue sit
        # against green on THIS frame (atmospheric dispersion changes all
        # night). The warp below moves each channel by its own shift on top of
        # the registration, so each is still resampled once; drizzle reads the
        # shift back from the aligned frame's SASRGB* cards.
        _rgb_s = None
        try:
            from setiastro.saspro import stacking_rgb_align as _sra
            _sra.clear_cards(hdr)
            if rgb_frames and img.ndim == 3 and img.shape[2] == 3:
                _sh, _sh_note = _sra.measure_channel_shifts(img)
                if _sh is not None:
                    _rgb_s = _sra.channel_shift_list(_sh)
                    _sra.write_cards(hdr, _sh)
                    dbg(f"🌈 Colour shift on {os.path.basename(orig_path)}: "
                        f"{_sra.describe_shifts(_sh, img.shape)}")
                else:
                    dbg(f"🌈 Colour shift not measured on {os.path.basename(orig_path)} "
                        f"({_sh_note}); its channels are registered together")
        except Exception as _e_rgb:
            _rgb_s = None
            dbg(f"⚠️ Colour shift failed on {os.path.basename(orig_path)}: {_e_rgb}")
        if rgb_frames >= 2 and img.ndim == 3 and img.shape[2] == 3:
            # CFA drizzle deposits the raw samples, whose shift a
            # colour-difference debayer (RCD) has partly hidden in img
            try:
                from setiastro.saspro import stacking_rgb_align as _sra
                _b, _x = os.path.splitext(orig_path)
                _sib = (_b + "_cfa" + _x) if _b.endswith("_n") else (_b + "_n_cfa" + _x)
                if os.path.exists(_sib):
                    with _open_frame_fits(_sib) as _hd:
                        _sp = _hwc_from_fits_data(np.asarray(_hd[0].data, dtype=np.float32))
                    if _sp.ndim == 3 and _sp.shape[2] == 3:
                        _shc, _shc_note = _sra.measure_channel_shifts(_sra.densify_cfa(_sp))
                        if _shc is not None:
                            _sra.write_cards(hdr, _shc, cfa=True)
                            dbg(f"🌈 Colour shift on the raw CFA samples of "
                                f"{os.path.basename(orig_path)} (CFA drizzle): "
                                f"{_sra.describe_shifts(_shc, _sp.shape)}")
                        else:
                            dbg(f"🌈 Colour shift not measured on the raw CFA samples of "
                                f"{os.path.basename(orig_path)} ({_shc_note})")
            except Exception as _e_cfa:
                dbg(f"⚠️ Colour shift on the raw CFA samples failed for "
                    f"{os.path.basename(orig_path)}: {_e_cfa}")

        # Satellite sidecar masks retired: trail pixels are baked to 0.0 at
        # calibration and treated as no-data through integration, so there is no
        # sidecar to load, warp, or save here.
        satmask_src = None
        Href, Wref = ref_shape

        # 2) load reference (full-res) via memmap only when solving non-affine
        if need_detect:
            ref2d = np.load(ref_npy_path, mmap_mode="r").astype(np.float32, copy=False)
            if ref2d.shape[:2] != (Href, Wref):
                return (orig_path, "", f"⚠️ Ref shape mismatch for {os.path.basename(orig_path)}", False, None)
        else:
            ref2d = None

        base = os.path.basename(orig_path)

        # Base (accumulated) affine from refinement
        A_prev = np.asarray(affine_2x3, np.float64).reshape(2, 3)
        A_prev3 = _A3(A_prev)

        # Default finalize is just the affine refinement result
        kind = "affine"
        X = A_prev.copy()

        # ---- Non-affine finalize: DS solve + lift, but KEEP affine-as-start ----
        if model != "affine":
            dbg(f"[finalize] base={base} model={model} det_sigma={det_sigma} minarea={minarea} limit_stars={limit_stars}")

            # Use the same solve-grid downsample factor as the refinement
            # passes (user-configurable, default 3) so the finalize pass
            # stays consistent with the deltas it builds on.
            ds = max(1, int(solve_downsample))

            if ds > 1:
                # Same reference for every frame: shrunk once per worker
                # process, not once per frame. See SASPRO_FINALIZE_REFDS_V1.
                ref_ds = _finalize_ref_ds(ref_npy_path, ref2d, ds, Wref, Href)
            else:
                ref_ds = np.ascontiguousarray(ref2d)

            ref_ds = np.ascontiguousarray(ref_ds.astype(np.float32, copy=False))
            Hds, Wds = ref_ds.shape[:2]

            if ds > 1:
                src_ds0 = cv2.resize(src_gray_full, (Wds, Hds), interpolation=cv2.INTER_AREA)
            else:
                src_ds0 = cv2.resize(src_gray_full, (Wds, Hds), interpolation=cv2.INTER_AREA) if (src_gray_full.shape[:2] != (Hds, Wds)) else src_gray_full

            src_ds0 = np.ascontiguousarray(src_ds0.astype(np.float32, copy=False))

            if ds > 1:
                S_ref = _S(ds, (Wref, Href), (Wds, Hds))
                S_src = _S(ds, (src_gray_full.shape[1], src_gray_full.shape[0]), (Wds, Hds))
            else:
                S_ref = S_src = np.eye(3)
            A_prev_ds = downscale_affine_2x3_to_ds(A_prev, ds, S_ref, S_src).astype(np.float32)
            src_pre_ds = cv2.warpAffine(
                src_ds0, A_prev_ds, (Wds, Hds),
                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
            )

            #src_pre_ds = _suppress_hotpx_fast(src_pre_ds)
            #ref_ds     = _suppress_hotpx_fast(ref_ds)

            max_cp = None
            try:
                if limit_stars is not None and int(limit_stars) > 0:
                    max_cp = int(limit_stars)
            except Exception:
                max_cp = None

            # A polynomial is only as good as its star coverage. Fitted on the
            # central 80% and run out to the corners, it would be extrapolating
            # exactly where it is asked to help, so those models match against
            # the whole reference. The other models keep the centre crop.
            AA_SCALE = 1.0 if model in ("poly3", "poly4") else 0.80

            # Meridian-flip guard. By the time finalize runs, A_prev
            # usually already carries any 180° composition that pass 0
            # applied (via _solve_with_meridian_check in _solve_delta_job),
            # so src_pre_ds is near-identity vs ref_ds. The guard still
            # matters when refinement is disabled (max_refinement_passes=0)
            # or if pass 0's meridian catch missed, which would leave
            # the full 180° in src_pre_ds. We do one correspondence pass,
            # inspect the implied rotation, and if it falls in the 180°
            # window we pre-rotate src_pre_ds in-place with np.rot90 and
            # retry — bit-exactly, no interpolation. The downstream RANSAC
            # fit will then see a near-identity residual, which the Lanczos
            # pass can resample without the position-dependent PSF drift
            # that makes 180° warps stack poorly.
            src_xy, tgt_xy, best_P, best_xy0 = _aa_find_pairs_multitile(
                src_pre_ds, ref_ds,
                scale=AA_SCALE,
                tiles=1,
                det_sigma=float(det_sigma),
                minarea=int(minarea),
                max_control_points=max_cp,
                _dbg=dbg
            )

            # If the initial correspondence set implies a ~180° rotation
            # OR a translation too big to be anything else, pre-rotate the
            # pre-warped source and solve again. Then rewrite A_prev /
            # A_prev3 so the composition logic below applies the 180°
            # exactly once, as part of the delta. src_pre_ds is in ref DS
            # canvas coords, so its shape is what the translation test
            # ratios against.
            _before_flip = None
            if (src_xy is not None and len(src_xy) >= 8
                    and best_P is not None
                    and _is_near_180(np.asarray(best_P)[:2, :],
                                     src_shape=src_pre_ds.shape[:2])):
                dbg("[finalize] near-180° detected in pre-warped src -> ref; "
                    "applying bit-exact np.rot90 and re-solving")
                _before_flip = (src_pre_ds, A_prev, A_prev3)
                src_pre_ds = np.ascontiguousarray(src_pre_ds[::-1, ::-1])
                # Compose A_prev with the full-res 180° so the finalize path
                # downstream (which composes A_prev with the recovered delta)
                # bakes the point reflection into the stored transform.
                Hsrc_full, Wsrc_full = src_gray_full.shape[:2]
                T_180_full = _rot180_affine_2x3(Hsrc_full, Wsrc_full)
                A_prev = _compose_affine_2x3(A_prev, T_180_full)
                A_prev3 = _A3(A_prev)
                src_xy, tgt_xy, best_P, best_xy0 = _aa_find_pairs_multitile(
                    src_pre_ds, ref_ds,
                    scale=AA_SCALE,
                    tiles=1,
                    det_sigma=float(det_sigma),
                    minarea=int(minarea),
                    max_control_points=max_cp,
                    _dbg=dbg
                )
                dbg("[finalize] re-solve after np.rot90 complete")

            hth = float(h_reproj)

            # SASPRO_COLLAPSE_GUARD_V1: use this match only if it can be right
            keep_passes = False
            _why = _finalize_pairs_problem(src_xy, tgt_xy, model, hth, (Hds, Wds))
            if _why or len(src_xy) < _FINALIZE_FEW_PAIRS:
                if _why and _before_flip is not None:
                    # the half turn came from this same unusable match
                    src_pre_ds, A_prev, A_prev3 = _before_flip
                _near = _finalize_pairs_in_place(
                    src_pre_ds, ref_ds, det_sigma, minarea, float(min_fwhm),
                    float(max_ellipticity), model, hth)
                if _near is not None and (_why or len(_near[0]) > len(src_xy)):
                    _was = _why or f"only {len(src_xy)} matches"
                    src_xy, tgt_xy = _near
                    dbg(f"[finalize] {base}: final star match not used ({_was}); "
                        f"{len(src_xy)} stars matched in place instead")
                elif _why and model in ("poly3", "poly4"):
                    # The fit on the full-size stars needs no pairs: it can
                    # start from the passes' alignment, and it refuses a
                    # wrong one. What to do without it is decided there.
                    src_xy = tgt_xy = np.empty((0, 2), np.float32)
                elif _why:
                    if not passes_settled:
                        raise RuntimeError(f"{_why} (finalize)")
                    keep_passes = True
                    dbg(f"[finalize] {base}: final star match not used ({_why}); "
                        f"the alignment from the refinement passes stands (affine)")

            # ---- polynomial: ONE map, reference pixel -> raw pixel ----
            # The pairs above were measured on the frame already warped by
            # A_prev, so src_xy sits on the reference canvas. Each one is
            # taken back to where it lies in the raw frame, and the
            # polynomial is fitted from the reference to there. Its linear
            # terms then ARE the base transform: nothing is left out, and
            # the raw frame is resampled once. (This branch used to fit
            # pre-warped -> reference, the opposite of what cv2.remap reads,
            # and apply it to the raw frame without A_prev at all, so a
            # poly3/poly4 frame was not registered.)
            poly_fit = None
            if model in ("poly3", "poly4") and not keep_passes:
                order = 3 if model == "poly3" else 4
                # DS -> full-res with the same pixel-centre mapping as the lifts
                Si = np.linalg.inv(S_ref)
                pre_full = np.asarray(src_xy, np.float64).reshape(-1, 2) * np.diag(Si)[:2] + Si[:2, 2]
                tgt_full = np.asarray(tgt_xy, np.float64).reshape(-1, 2) * np.diag(Si)[:2] + Si[:2, 2]
                A_inv3 = np.linalg.inv(A_prev3)
                raw_full = pre_full @ A_inv3[:2, :2].T + A_inv3[:2, 2]
                poly_fit, poly_note = _fit_poly_ref_to_src(
                    tgt_full, raw_full, Wref, Href, order=order, base_inv=A_inv3)
                # Those pairs are the few stars that survive on the solve
                # grid. Now that there is a first answer, measure every
                # star of the reference on the full-size frames and fit
                # again on all of them (SASPRO_POLY_FULLRES_STARS_V1).
                try:
                    full_fit, full_note = _poly_refit_fullres(
                        ref_npy_path, ref2d, src_gray_full, poly_fit,
                        tgt_full, raw_full, A_inv3, Wref, Href, order,
                        float(det_sigma))
                except Exception as _e_full:
                    full_fit, full_note = None, f"{type(_e_full).__name__}: {_e_full}"
                if full_fit is not None:
                    dbg(f"[poly] order={order} fit on {full_note} "
                        f"(solve grid: {poly_note})")
                    if not len(src_xy):
                        dbg(f"[finalize] {base}: final star match not used ({_why}); "
                            f"the polynomial was fitted from the refinement passes' "
                            f"alignment instead")
                    poly_fit, poly_note = full_fit, full_note
                elif not len(src_xy):
                    # no usable match and no full-frame fit
                    if not passes_settled:
                        raise RuntimeError(f"{_why} (finalize)")
                    keep_passes = True
                    dbg(f"⚠️ {model} not used for {base}: {_why}; full frame: {full_note}. "
                        f"The alignment from the refinement passes stands (affine).")
                elif poly_fit is None:
                    # Too little support for a polynomial. A homography is the
                    # next model down, and it takes the solve-grid pairs.
                    dbg(f"⚠️ {model} not used for {base}: {poly_note}; "
                        f"full frame: {full_note}. Using homography.")
                    model = "homography"
                else:
                    dbg(f"[poly] order={order} fit on {poly_note} "
                        f"(full frame not used: {full_note})")

            if keep_passes:
                if model == "similarity":
                    kind, X = "similarity", _project_to_similarity(A_prev)
                else:
                    kind, X = "affine", A_prev.copy()

            elif poly_fit is not None:
                map_x, map_y = _poly_eval_map(poly_fit[0], poly_fit[1], Wref, Href, order=order)
                kind, X = model, (map_x, map_y)

            elif model == "homography":
                H_delta_ds, inl = cv2.findHomography(src_xy, tgt_xy, cv2.RANSAC, ransacReprojThreshold=hth)
                ninl = int(inl.sum()) if inl is not None else 0
                dbg(f"[RANSAC] homography delta(DS) inliers={ninl}/{len(src_xy)} thr={hth}")

                if H_delta_ds is None:
                    kind, X = "affine", A_prev.copy()
                else:
                    H_delta_full = lift_homography_from_ds(H_delta_ds, ds, S_ref)
                    H_final = np.asarray(H_delta_full, np.float64) @ A_prev3
                    kind, X = "homography", H_final

            elif model == "similarity":
                A_delta_ds, inl = cv2.estimateAffinePartial2D(
                    src_xy, tgt_xy, cv2.RANSAC, ransacReprojThreshold=hth
                )
                ninl = int(inl.sum()) if inl is not None else 0
                dbg(f"[RANSAC] similarity delta(DS) inliers={ninl}/{len(src_xy)} thr={hth}")

                if A_delta_ds is None:
                    kind, X = "similarity", _project_to_similarity(A_prev)
                else:
                    A_delta_full = lift_affine_2x3_from_ds(A_delta_ds, ds, S_ref)
                    A_final3 = _A3(A_delta_full) @ A_prev3
                    A_final = A_final3[:2, :]
                    kind, X = "similarity", _project_to_similarity(A_final)

            else:
                kind, X = "affine", A_prev.copy()

        # 4) warp full-res image  (anti-ring: clamp Lanczos to bilinear envelope)
        Hh, Ww = Href, Wref
        _gpu_warp_used = False          # SASPRO_GPU_WARP_V3
        # Hi-sharpness kernel is resolved from SASPRO_WARP_KERNEL at import —
        # defaults to Lanczos4, user can set the env var to "cubic" to swap
        # in bicubic (Mitchell-family, much shorter negative lobes) when
        # faint-residual-ring artifacts persist past the anti-ring guard.
        _LANCZOS = _warp_hi_interp()
        _LINEAR  = cv2.INTER_LINEAR
        _BMODE, _BVAL = cv2.BORDER_CONSTANT, 0

        # ─── OSC anti-ring note ─────────────────────────────────────────
        # The <=4-channel color branch deliberately calls `_warp_antiring`
        # ONCE with the full HWC image rather than looping per channel. The
        # per-channel loop (removed) built the star mask from only that
        # single channel's intensity: a narrowband star bright in Hα (R)
        # but dim in G/B would mask correctly in R and MISS in G/B, letting
        # Lanczos undershoot through in two of three channels — the
        # greenish dark halos seen in the 1.22.6 regression. One batched
        # call lets `_warp_antiring` compute the mask against max-across-
        # channels luminance so a star bright in ANY channel masks all of
        # them. cv2.warpAffine/warpPerspective/remap handle up to 4
        # channels natively. For >4 channels we fall back to
        # `_warp_hwc_antiring`, which still shares one cross-channel mask.
        # A measured colour shift: each channel warped with its own copy of the
        # transform, stacked back. One call of _warp_antiring still sees all
        # three channels, so its star mask is shared as described above.
        _rgb_planes = [None, None]       # the frame last split, and its planes
        def _per_channel(ch, warp_one):
            if _rgb_s is None or ch.ndim != 3 or ch.shape[2] != 3:
                return None
            # Split once and reuse contiguous planes across both Lanczos and bilinear warps.
            if _rgb_planes[0] is not ch:
                _rgb_planes[:] = ch, [np.ascontiguousarray(ch[..., c]) for c in range(3)]
            return np.dstack([warp_one(_rgb_planes[1][c], _rgb_s[c]) for c in range(3)])

        if kind in ("affine", "similarity"):
            A = np.asarray(X, np.float64).reshape(2, 3)
            def _wa(ch, flags):
                out = _per_channel(ch, lambda c1, s: cv2.warpAffine(
                    c1, _sra.compose_affine(A, s), (Ww, Hh), flags=flags,
                    borderMode=_BMODE, borderValue=_BVAL))
                if out is not None:
                    return out
                return cv2.warpAffine(ch, A, (Ww, Hh), flags=flags,
                                      borderMode=_BMODE, borderValue=_BVAL)
            if is_mono:
                aligned = _gpu_antiring(img, A, (Ww, Hh), False, _LANCZOS)
                _gpu_warp_used = aligned is not None
                if aligned is None:
                    aligned = _warp_antiring(lambda: _wa(img, _LANCZOS),
                                             lambda: _wa(img, _LINEAR))
            elif img.shape[2] <= 4:
                _img = img if img.flags['C_CONTIGUOUS'] else np.ascontiguousarray(img)
                aligned = _warp_antiring(lambda: _wa(_img, _LANCZOS),
                                         lambda: _wa(_img, _LINEAR))
            else:
                aligned = _warp_hwc_antiring(
                    img.shape[2],
                    lambda c: _wa(np.ascontiguousarray(img[..., c]), _LANCZOS),
                    lambda c: _wa(np.ascontiguousarray(img[..., c]), _LINEAR),
                )

            drizzle_tuple = ("affine", A.astype(np.float64))
            warp_label = ("similarity" if kind == "similarity" else "affine")

        elif kind == "homography":
            Hm = np.asarray(X, np.float64).reshape(3, 3)
            def _wp(ch, flags):
                out = _per_channel(ch, lambda c1, s: cv2.warpPerspective(
                    c1, _sra.compose_3x3(Hm, s), (Ww, Hh), flags=flags,
                    borderMode=_BMODE, borderValue=_BVAL))
                if out is not None:
                    return out
                return cv2.warpPerspective(ch, Hm, (Ww, Hh), flags=flags,
                                           borderMode=_BMODE, borderValue=_BVAL)
            if is_mono:
                aligned = _gpu_antiring(img, Hm, (Ww, Hh), True, _LANCZOS)
                _gpu_warp_used = aligned is not None
                if aligned is None:
                    aligned = _warp_antiring(lambda: _wp(img, _LANCZOS),
                                             lambda: _wp(img, _LINEAR))
            elif img.shape[2] <= 4:
                _img = img if img.flags['C_CONTIGUOUS'] else np.ascontiguousarray(img)
                aligned = _warp_antiring(lambda: _wp(_img, _LANCZOS),
                                         lambda: _wp(_img, _LINEAR))
            else:
                aligned = _warp_hwc_antiring(
                    img.shape[2],
                    lambda c: _wp(np.ascontiguousarray(img[..., c]), _LANCZOS),
                    lambda c: _wp(np.ascontiguousarray(img[..., c]), _LINEAR),
                )

            drizzle_tuple = ("homography", Hm.astype(np.float64))
            warp_label = "homography"

        elif kind in ("poly3", "poly4"):
            map_x, map_y = X
            def _wr(ch, flags):
                # the maps say where in the frame each reference pixel is read;
                # a channel's content sits s further on
                out = _per_channel(ch, lambda c1, s: cv2.remap(
                    c1, (map_x + np.float32(s[0])) if s[0] else map_x,
                    (map_y + np.float32(s[1])) if s[1] else map_y, flags,
                    borderMode=_BMODE, borderValue=_BVAL))
                if out is not None:
                    return out
                return cv2.remap(ch, map_x, map_y, flags,
                                 borderMode=_BMODE, borderValue=_BVAL)
            if is_mono:
                aligned = _warp_antiring(lambda: _wr(img, _LANCZOS),
                                         lambda: _wr(img, _LINEAR))
            elif img.shape[2] <= 4:
                _img = img if img.flags['C_CONTIGUOUS'] else np.ascontiguousarray(img)
                aligned = _warp_antiring(lambda: _wr(_img, _LANCZOS),
                                         lambda: _wr(_img, _LINEAR))
            else:
                aligned = _warp_hwc_antiring(
                    img.shape[2],
                    lambda c: _wr(np.ascontiguousarray(img[..., c]), _LANCZOS),
                    lambda c: _wr(np.ascontiguousarray(img[..., c]), _LINEAR),
                )

            # Drizzle places the ORIGINAL pixels, so it needs this same
            # polynomial: drizzle_poly inverts it into a base 3x3 plus a
            # leftover grid. A_prev rides along as the base registration,
            # for auto crop and the dither analysis; no pixel is placed
            # with it. Without the polynomial drizzle deposits the
            # registered frame instead, never the affine.
            drizzle_tuple = (align_model, None)
            try:
                from setiastro.saspro import drizzle_poly as _dzp
                _px0, _py0, _phalf = _poly_norm(Wref, Href)
                drizzle_tuple = (align_model, _dzp.xform(
                    A_prev, _dzp.pack(order, _px0, _py0, _phalf,
                                      img.shape[1], img.shape[0],
                                      poly_fit[0], poly_fit[1])))
            except Exception as _e_dzp:
                dbg(f"⚠️ {align_model} not stored for drizzle ({_e_dzp}); "
                    f"drizzle will deposit the registered frame")
            warp_label = align_model

        # Keep satellite-trail NaN as no-data through to integration; scrub
        # only +/-inf (which would poison the reducer sums). Kernels drop NaN
        # lanes via isfinite().
        if np.isinf(aligned).any():
            aligned = np.nan_to_num(aligned, nan=np.nan, posinf=0.0, neginf=0.0)

        # NaN carry-through probe (debug): confirm the trail no-data survived the
        # warp into the aligned frame integration will read. Enable via the
        # module-level NAN_PROBE flag; routed through dbg() so it lands in the log.
        if NAN_PROBE:
            try:
                dbg(f"🔎 NaN-probe [after-align {base}] "
                    f"NaN={int(np.isnan(aligned).sum())} inf={int(np.isinf(aligned).sum())} "
                    f"shape={tuple(aligned.shape)}")
            except Exception:
                pass

        # 5) save aligned image
        name, _ = os.path.splitext(base)
        if name.endswith("_n"):
            name = name[:-2]
        if not name.endswith("_n_r"):
            name += "_n_r"

        out_path = os.path.join(output_directory, f"{name}.fit")

        # ── Drizzle self-description stamp ───────────────────────────────────
        # Persist everything drizzle needs to reconstruct this frame's entry
        # WITHOUT the .sasd: the source original, the reference grid, and the
        # transform kind + matrix. This lets "Skip Registration and Integrate"
        # drizzle from already-aligned frames (any session, even after the .sasd
        # was overwritten by a later run). affine/homography carry their matrix.
        # poly3/poly4 carry the polynomial itself (SASDZP* cards) and the base
        # affine, and drizzle rebuilds the raw -> reference map from them. A
        # kind with nothing stored is deposited from this registered frame
        # (identity canvas).
        try:
            _dz_kind, _dz_mat = (drizzle_tuple if isinstance(drizzle_tuple, tuple)
                                 and len(drizzle_tuple) == 2 else (None, None))
            if _dz_kind:
                hdr["SASDZ"]    = (True, "SASpro drizzle stamp present")
                hdr["SASDZKND"] = (str(_dz_kind), "Drizzle transform kind")
                hdr["SASDZRFH"] = (int(Href), "Drizzle reference height (px)")
                hdr["SASDZRFW"] = (int(Wref), "Drizzle reference width (px)")
                # Original source path (drizzle deposits from these pixels for
                # affine/homography; for poly*/tps the aligned pixels are used).
                try:
                    hdr["SASDZORG"] = (os.path.basename(orig_path), "Drizzle source original (basename)")
                    hdr.add_comment(f"SASDZORGPATH={os.path.normpath(orig_path)}")
                except Exception:
                    pass
                if isinstance(_dz_mat, dict):
                    # polynomial: its coefficients, then the base affine in the
                    # same cards an affine frame uses
                    from setiastro.saspro import drizzle_poly as _dzp
                    for _ck, _cv, _cc in _dzp.header_cards(_dz_mat.get("poly")):
                        hdr[_ck] = (_cv, _cc)
                    _Ab = _dzp.affine_of(_dz_mat)
                    if _Ab is not None:
                        hdr["SASDZNR"] = (2, "Drizzle matrix row count")
                        hdr["SASDZNC"] = (3, "Drizzle matrix col count")
                        for _i, _v in enumerate(_Ab.reshape(-1)):
                            hdr[f"SASDZ{_i:02d}"] = (float(_v), f"Drizzle base affine elem {_i}")
                # Matrix rows, only for the small-matrix kinds.
                elif _dz_mat is not None and str(_dz_kind) in ("affine", "similarity", "homography"):
                    _M = np.asarray(_dz_mat, np.float64)
                    if str(_dz_kind) == "homography":
                        _M = _M.reshape(3, 3)
                        _rows = 3
                    else:
                        _M = _M.reshape(2, 3)
                        _rows = 2
                    hdr["SASDZNR"] = (int(_rows), "Drizzle matrix row count")
                    hdr["SASDZNC"] = (int(_M.shape[1]), "Drizzle matrix col count")
                    # Flatten row-major into SASDZ00.. cards (FITS key <= 8 chars).
                    _flat = _M.reshape(-1)
                    for _i, _v in enumerate(_flat):
                        hdr[f"SASDZ{_i:02d}"] = (float(_v), f"Drizzle matrix elem {_i}")
        except Exception:
            # Stamping is best-effort; never block the aligned write on it.
            pass

        from setiastro.saspro.legacy.image_manager import save_image as _legacy_save
        _legacy_save(
            img_array=aligned,
            filename=out_path,
            original_format="fit",
            bit_depth=None,
            original_header=hdr,
            is_mono=is_mono
        )

        msg = (
            f"🌀 Distortion Correction on {base}: warp={warp_label}\n"
            f"💾 Wrote {os.path.basename(out_path)} [{warp_label}{' +gpu' if _gpu_warp_used else ''}]"
        )
        if debug_lines:
            msg = "\n".join(debug_lines) + "\n" + msg
        return (orig_path, out_path, msg, True, drizzle_tuple)

    except Exception as e:
        why = _NO_MEMORY if _is_memory_error(e) else None      # SASPRO_MEMORY_RETRY_V1
        msg = f"⚠️ Finalize error {os.path.basename(orig_path)}: {str(e) or type(e).__name__}"
        if debug_lines:
            msg = "\n".join(debug_lines) + "\n" + msg
        return (orig_path, "", msg, False, why)

class StarRegistrationWorker(QRunnable):
    def __init__(self, file_path, original_file, current_transform,
                ref_stars, ref_triangles, output_directory,
                use_triangle=False, use_astroalign=False, reference_image=None,
                downsample_factor: int = 2, model_name: str = "affine"):

        super().__init__()
        self.file_path = file_path
        self.original_file = original_file
        self.current_transform = current_transform if current_transform is not None else IDENTITY_2x3
        self.ref_stars = ref_stars
        self.ref_triangles = ref_triangles
        self.output_directory = output_directory
        self.use_triangle = use_triangle
        self.use_astroalign = use_astroalign
        self.reference_image = reference_image  # 2D reference image
        self.downsample_factor = downsample_factor
        self.signals = RegistrationWorkerSignals()
        self.model_name = str(model_name).lower()

    def run(self):
        """
        Refinement worker ALWAYS computes incremental deltas in affine/similarity space,
        even if the FINAL requested model is homography/poly3/poly4.

        The final non-affine model (if any) is applied in _finalize_write_job only.
        """
        try:
            _cap_native_threads_once()
            try:
                curr = sep.get_extract_pixstack()
                if curr < 1_500_000:
                    sep.set_extract_pixstack(1_500_000)
            except Exception:
                pass

            # --- Load ORIGINAL frame → grayscale float32 ---
            with _open_frame_fits(self.original_file) as hdul:
                arr = hdul[0].data
                if arr is None:
                    self.signals.error.emit(f"Could not load {self.original_file}")
                    return
                arr = _hwc_from_fits_data(arr)   # channels-first -> (H, W, C)
                gray = arr if arr.ndim == 2 else np.mean(arr, axis=2)
                gray_small = np.nan_to_num(gray, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)

            ref_small = self.reference_image
            if ref_small is None:
                self.signals.error.emit("Worker missing reference preview.")
                return
            Href, Wref = ref_small.shape[:2]

            # ✅ Refinement solve model: always affine or similarity
            model_req = (self.model_name or "affine").lower()
            if model_req in ("no_distortion", "nodistortion", "similarity"):
                refine_model = "similarity"
            else:
                refine_model = "affine"  # includes when final requested is homography/poly*

            T_prev = np.array(self.current_transform, dtype=np.float32).reshape(2, 3)
            use_warp = not np.allclose(
                T_prev,
                np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32),
                rtol=1e-5, atol=1e-5
            )

            if use_warp and cv2 is not None:
                src_for_match = cv2.warpAffine(
                    gray_small, T_prev, (Wref, Href),
                    flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101,
                )
            else:
                if gray_small.shape != ref_small.shape and cv2 is not None:
                    src_for_match = cv2.resize(gray_small, (Wref, Href), interpolation=cv2.INTER_LINEAR)
                else:
                    src_for_match = gray_small

            try:
                if refine_model == "similarity":
                    transform = compute_similarity_transform_astroalign_cropped(
                        src_for_match, ref_small,
                        limit_stars=getattr(self, "limit_stars", None),
                        det_sigma=getattr(self, "det_sigma", 12.0),
                        minarea=getattr(self, "minarea", 10),
                        h_reproj=getattr(self, "h_reproj", 3.0),
                    )
                else:
                    transform = self.compute_affine_transform_astroalign(
                        src_for_match, ref_small,
                        limit_stars=getattr(self, "limit_stars", None),
                        det_sigma=getattr(self, "det_sigma", 12.0),
                        minarea=getattr(self, "minarea", 10),
                    )
            except Exception as e:
                msg = str(e)
                base = os.path.basename(self.original_file)
                if "of matching triangles exhausted" in msg.lower():
                    self.signals.error.emit(f"Astroalign failed for {base}: List of matching triangles exhausted")
                else:
                    self.signals.error.emit(f"Astroalign failed for {base}: {msg}")
                return

            if transform is None:
                base = os.path.basename(self.original_file)
                self.signals.error.emit(f"Astroalign failed for {base} – skipping (no transform returned)")
                return

            transform = np.array(transform, dtype=np.float64).reshape(2, 3)

            # Similarity projection safety (no shear)
            if refine_model == "similarity":
                transform = _project_to_similarity(transform)

            key = os.path.normpath(self.original_file)
            self.signals.result_transform.emit(key, transform)
            self.signals.progress.emit(
                f"Astroalign delta for {os.path.basename(self.original_file)} "
                f"(refine={refine_model}, final={self.model_name}): dx={transform[0,2]:.2f}, dy={transform[1,2]:.2f}"
            )
            self.signals.result.emit(self.original_file)

        except Exception as e:
            self.signals.error.emit(f"Error processing {self.original_file}: {e}")

    @staticmethod
    def compute_affine_transform_astroalign(source_img, reference_img,
                                            scale=1.20,
                                            limit_stars: int | None = None,
                                            det_sigma: float = 12.0,
                                            minarea: int = 10):
        """
        Solve affine on a ~1.2x center crop of reference and lift into full-ref coords.
        Uses bright, spatially distributed control points first; falls back to
        image-based Astroalign only if needed.
        """
        import numpy as np
        from setiastro.saspro import astroalign

        global _AA_LOCK

        Hs, Ws = source_img.shape[:2]
        Hr, Wr = reference_img.shape[:2]

        h = min(int(round(Hs * scale)), Hr)
        w = min(int(round(Ws * scale)), Wr)
        y0 = max(0, (Hr - h) // 2)
        x0 = max(0, (Wr - w) // 2)
        ref_crop = reference_img[y0:y0+h, x0:x0+w]

        kwargs = {"detection_sigma": float(det_sigma), "min_area": int(minarea)}
        if limit_stars is not None:
            kwargs["max_control_points"] = int(limit_stars)

        with _AA_LOCK:
            try:
                # Use bright + spatially distributed stars first
                src_pts = _detect_stars_uniform(
                    source_img,
                    det_sigma=float(det_sigma),
                    minarea=int(minarea),
                    grid=(4, 4),
                    max_per_cell=25,
                    max_total=(int(limit_stars) if limit_stars is not None else 500)
                )
                ref_pts = _detect_stars_uniform(
                    ref_crop,
                    det_sigma=float(det_sigma),
                    minarea=int(minarea),
                    grid=(4, 4),
                    max_per_cell=25,
                    max_total=(int(limit_stars) if limit_stars is not None else 500)
                )

                cov_src = _coverage_fraction(src_pts, Hs, Ws, grid=(4, 4))
                cov_ref = _coverage_fraction(ref_pts, h,  w,  grid=(4, 4))
                if cov_src < 0.5 or cov_ref < 0.5:
                    print(f"[AA] low coverage src={cov_src:.2f}, ref={cov_ref:.2f} for static affine crop solve")

                if src_pts.shape[0] >= 8 and ref_pts.shape[0] >= 8:
                    pt_kwargs = {}
                    if limit_stars is not None:
                        pt_kwargs["max_control_points"] = int(limit_stars)

                    tform, _ = astroalign.find_transform(src_pts, ref_pts, **pt_kwargs)
                else:
                    raise RuntimeError("Too few uniform points, falling back to image-based AA.")

            except Exception:
                # fallback to original image-based Astroalign
                try:
                    tform, _ = astroalign.find_transform(
                        np.ascontiguousarray(source_img.astype(np.float32)),
                        np.ascontiguousarray(ref_crop.astype(np.float32)),
                        **kwargs
                    )
                except TypeError:
                    legacy_kwargs = {}
                    if "max_control_points" in kwargs:
                        legacy_kwargs["max_control_points"] = kwargs["max_control_points"]
                    tform, _ = astroalign.find_transform(
                        np.ascontiguousarray(source_img.astype(np.float32)),
                        np.ascontiguousarray(ref_crop.astype(np.float32)),
                        **legacy_kwargs
                    )

        P = np.asarray(tform.params, dtype=np.float64)
        if P.shape == (3, 3):
            T = np.array([[1, 0, x0], [0, 1, y0], [0, 0, 1]], dtype=np.float64)
            return (T @ P)[0:2, :]
        elif P.shape == (2, 3):
            A3 = np.vstack([P, [0, 0, 1]])
            T  = np.array([[1, 0, x0], [0, 1, y0], [0, 0, 1]], dtype=np.float64)
            return (T @ A3)[0:2, :]
        return None

def _project_to_similarity(T2x3: np.ndarray) -> np.ndarray:
    T2x3 = np.asarray(T2x3, np.float64).reshape(2,3)
    R = T2x3[:, :2]
    t = T2x3[:, 2]
    U, S, Vt = np.linalg.svd(R)
    rot = U @ Vt
    if np.linalg.det(rot) < 0:
        U[:, -1] *= -1
        rot = U @ Vt
    s = float((S[0] + S[1]) * 0.5)  # uniform scale
    Rsim = rot * s
    out = np.zeros((2,3), np.float64)
    out[:, :2] = Rsim
    out[:, 2] = t
    return out

def _proximity_match_pairs(tgt_gray, ref_gray, *, det_sigma=12.0, minarea=10,
                           tol_px=5.0, max_total=2000,
                           min_fwhm=1.2, max_ellipticity=0.6, beat_chance=0.0):
    """ICP-style match for two already-near-aligned frames (post-WCS-reproject).
    Nearest-neighbour in pixel space, like the Gaia plate solver. Returns
    (src_xy, tgt_xy) in target/reference coords, or None if too few matches.

    beat_chance: also None unless there are this many times more matches than
    the same star lists give when one is moved aside (crowded fields match
    by chance alone)."""
    P_t = _detect_stars_uniform(tgt_gray, det_sigma, minarea, grid=(6, 6),
                                max_per_cell=60, max_total=max_total,
                                min_fwhm=min_fwhm, max_ellipticity=max_ellipticity,
                                mask=_zero_ignore_mask(tgt_gray))
    P_r = _detect_stars_uniform(ref_gray, det_sigma, minarea, grid=(6, 6),
                                max_per_cell=60, max_total=max_total,
                                min_fwhm=min_fwhm, max_ellipticity=max_ellipticity,
                                mask=_zero_ignore_mask(ref_gray))
    if len(P_t) < 8 or len(P_r) < 8:
        return None

    tree = KDTree(P_r)
    dist, idx = tree.query(P_t, k=1, workers=-1)
    keep = dist < float(tol_px)
    if keep.sum() < 8:
        return None
    if beat_chance > 0.0:
        aside = 6.0 * float(tol_px)
        chance = np.mean([(tree.query(P_t + np.array(d), k=1)[0] < float(tol_px)).sum()
                          for d in ((aside, 0.0), (-aside, 0.0), (0.0, aside), (0.0, -aside))])
        if keep.sum() < beat_chance * chance:
            return None

    # collapse many target stars snapping to one reference star → keep the closest
    order = np.argsort(dist[keep])
    t_sel = np.flatnonzero(keep)[order]
    r_sel = idx[t_sel]
    seen, s_t, s_r = set(), [], []
    for ti, ri in zip(t_sel, r_sel):
        ri = int(ri)
        if ri in seen:
            continue
        seen.add(ri); s_t.append(ti); s_r.append(ri)
    if len(s_t) < 8:
        return None
    return P_t[np.array(s_t)].astype(np.float32), P_r[np.array(s_r)].astype(np.float32)

# ── SASPRO_GPU_UNIFORM_DETECT_V1 ─────────────────────────────────────────────
# The refinement pass's star detection, on the card.
#
# The optimizer measures gpu_star_detect at 3.4x every CPU core combined
# (15.80 f/s on 6 workers vs 4.67 f/s on 32) and writes the worker count --
# but the pass called _detect_stars_uniform (SEP) and then passed POINTS to
# find_transform, where astroalign's `backends = [None]` branch detects
# nothing. The GPU detector was wired into astroalign and unreachable from
# the pass. These helpers close that gap.

_GPU_DETECT_MOD: list = []          # import cache: [] untried, [None] no good
_GPU_DETECT_SLOT: list = []         # [] untried, [None] no slot, [fd] holding
_GPU_DETECT_SAID: list = [0]
_GPU_DETECT_SAY_MAX = 2

# A safety ceiling on points handed to the grid balance, NOT a star limit.
# max_total must not be used here: the detector returns flux-sorted points, so
# truncating at 500 would give the grid balance only the frame's brightest 500
# and throw away the spatial spread this whole function exists to produce.
_GPU_DETECT_MAX_CANDIDATES = 20000


def _grid_balance_uniform(xs, ys, H, W, grid, max_per_cell, max_total):
    """Spatially-balanced pick from flux-sorted points. (N,2) float32.

    Lifted verbatim out of `_detect_stars_uniform` so the GPU path selects
    points by exactly the same rule -- the detector should be the only thing
    that differs between the two paths.
    """
    import numpy as np

    gy, gx = int(grid[0]), int(grid[1])
    cell_w = W / gx
    cell_h = H / gy

    keep_counts = np.zeros((gy, gx), dtype=np.int32)
    pts = []

    for x, y in zip(xs, ys):
        cx = int(x / cell_w)
        cy = int(y / cell_h)
        if cx < 0 or cy < 0 or cx >= gx or cy >= gy:
            continue
        if keep_counts[cy, cx] >= max_per_cell:
            continue
        keep_counts[cy, cx] += 1
        pts.append((x, y))
        if len(pts) >= max_total:
            break

    if not pts:
        return np.empty((0, 2), np.float32)
    return np.asarray(pts, np.float32)


def _gpu_detect_enabled() -> bool:
    """The same two switches astroalign._find_sources reads, so one setting
    governs both paths rather than them drifting apart."""
    try:
        from PyQt6.QtCore import QSettings as _QS
        s = _QS()
        for key, dflt in (("stacking/use_hardware_accel", True),
                          ("stacking/align/gpu_detect", True)):
            v = s.value(key, dflt)
            if isinstance(v, bool):
                on = v
            else:
                on = str(v).strip().lower() not in ("0", "false", "no", "off", "")
            if not on:
                return False
        return True
    except Exception:
        # No Qt (headless/CLI): leave it on and let the slot gate and the
        # detector's own availability check decide.
        return True


def _gpu_detect_slots() -> int:
    """How many workers may hold the card for detection at once.

    An explicit `align/gpu_detect_slots` wins; otherwise the optimizer's
    measured worker count IS the answer to this question, since that is
    precisely what it benchmarked. 6 if nothing has been measured.
    """
    try:
        from PyQt6.QtCore import QSettings as _QS
        s = _QS()
        v = s.value("stacking/align/gpu_detect_slots", None)
        if v not in (None, ""):
            return max(0, int(v))
        v = s.value("stacking/align/tuned_workers", None)
        if v not in (None, ""):
            return max(1, int(v))
    except Exception:
        pass
    return 6


def _claim_gpu_detect_slot() -> bool:
    """Claim one of the card's detection slots for this process's lifetime.

    Tried ONCE per process and the answer cached -- a worker does not
    re-contend on every frame. The file descriptor is kept in a module global
    and never closed, so the OS releases the lock only when the process dies;
    that way a crashed worker cannot leak a slot.

    NON-BLOCKING on purpose. A worker that loses the race runs SEP instead of
    waiting, so 32 workers against 6 slots means 6 on the card and 26 on SEP
    with nobody idle -- and since the card is ~3.4x faster, those 6 take more
    frames off the queue and the pool balances itself.
    """
    import os as _os
    import tempfile

    if _GPU_DETECT_SLOT:
        return _GPU_DETECT_SLOT[0] is not None

    n = _gpu_detect_slots()
    if n <= 0:
        _GPU_DETECT_SLOT.append(None)
        return False

    d = _os.path.join(tempfile.gettempdir(), "saspro_gpu_detect_slots")
    try:
        _os.makedirs(d, exist_ok=True)
    except Exception:
        _GPU_DETECT_SLOT.append(None)
        return False

    for i in range(int(n)):
        fd = None
        try:
            fd = _os.open(_os.path.join(d, f"slot{i}.lock"),
                          _os.O_CREAT | _os.O_RDWR)
            if _os.name == "nt":
                import msvcrt
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except Exception:
            if fd is not None:
                try:
                    _os.close(fd)
                except Exception:
                    pass
            continue
        _GPU_DETECT_SLOT.append(fd)      # held until this process exits
        return True

    _GPU_DETECT_SLOT.append(None)
    return False


def _detect_stars_uniform_gpu(img32, det_sigma, minarea, grid, max_per_cell,
                              max_total, min_fwhm, max_ellipticity, mask):
    """`_detect_stars_uniform` on the card, or None to mean "use SEP".

    None is always a valid answer and the caller must treat it as "fall back",
    never as "no stars" -- that is the same contract
    astroalign._find_sources_gpu uses.

    min_fwhm and max_ellipticity go straight through because both detectors
    compute the same two quantities: ellipticity is 1 - b/a on each side
    (the GPU's `ecc` is built from variances, so sqrt(b2e/a2) IS b/a), and
    FWHM is 2.3548 * sigma, identical for the round sources that survive an
    ellipticity cap at all.
    """
    import numpy as np

    if not _gpu_detect_enabled():
        return None
    if not _claim_gpu_detect_slot():
        return None

    if not _GPU_DETECT_MOD:
        try:
            from setiastro.saspro.gpu_star_detect import detect_stars_full
            _GPU_DETECT_MOD.append(detect_stars_full)
        except Exception:
            _GPU_DETECT_MOD.append(None)
    fn = _GPU_DETECT_MOD[0]
    if fn is None:
        return None

    try:
        res = fn(img32,
                 detection_sigma=float(det_sigma),
                 min_area=int(minarea),
                 mask=mask,
                 max_stars=_GPU_DETECT_MAX_CANDIDATES,
                 min_fwhm=float(min_fwhm),
                 max_ellipticity=float(max_ellipticity))
    except Exception:
        return None
    if res is None:
        return None

    x = np.asarray(res.get("x"), np.float32).ravel()
    y = np.asarray(res.get("y"), np.float32).ravel()
    if x.size == 0 or x.size != y.size:
        # The card ran and found nothing. SEP's own "never return empty if
        # there were detections" relaxation might still find usable points,
        # so this defers rather than returning an empty list.
        return None

    H, W = img32.shape[:2]
    pts = _grid_balance_uniform(x, y, H, W, grid, max_per_cell, max_total)
    if len(pts) == 0:
        return None

    _GPU_DETECT_SAID[0] += 1
    if _GPU_DETECT_SAID[0] <= _GPU_DETECT_SAY_MAX:
        print(f"[AA] star detection on GPU: {x.size} sources -> "
              f"{len(pts)} control points "
              f"({_gpu_detect_slots()} slot(s) for the card)")
    return pts


def _detect_stars_uniform(img32: np.ndarray,
                          det_sigma: float = 12.0,
                          minarea: int = 10,
                          grid=(4,4),
                          max_per_cell: int = 25,
                          max_total: int = 500,
                          min_fwhm: float = 1.2,
                          max_ellipticity: float = 0.6, mask=None) -> np.ndarray:
    import numpy as np
    import sep

    img32 = np.asarray(img32, np.float32, order="C")
    H, W = img32.shape[:2]

    # Satellite-trail no-data reaches detection as NaN; SEP cannot background or
    # extract across NaN, so fold non-finite pixels into the ignore mask and
    # fill them for the stats. Detection copy only -- the saved frame keeps NaN.
    if not np.isfinite(img32).all():
        _nf = ~np.isfinite(img32)
        mask = _nf if mask is None else (np.asarray(mask, bool) | _nf)
        img32 = np.nan_to_num(img32, nan=0.0, posinf=0.0, neginf=0.0)

    # SASPRO_GPU_UNIFORM_DETECT_V1 -- the GPU detector the optimizer measured.
    # Placed after the NaN folding above so both paths see the same pixels and
    # the same ignore mask. None means "the card is off, busy, unavailable or
    # came up empty" -- never "no stars" -- so SEP below is always the
    # fallback, not a second opinion.
    _gpu_pts = _detect_stars_uniform_gpu(img32, det_sigma, minarea, grid,
                                         max_per_cell, max_total, min_fwhm,
                                         max_ellipticity, mask)
    if _gpu_pts is not None:
        return _gpu_pts

    # SEP rejects read-only buffers ("buffer source array is read-only"), and
    # the delta pass hands this its reference as a read-only memmap. Without
    # the copy every worker that did not hold a GPU slot raised here, and the
    # solvers' `except` quietly fell back to whole-image astroalign. The
    # reference is detected once per worker (_ref_pts_cached), so this is one
    # small copy per run, not one per frame.
    if not img32.flags.writeable:
        img32 = img32.copy()
    if mask is not None and not np.asarray(mask).flags.writeable:
        mask = np.array(mask)

    bkg = sep.Background(img32, bw=64, bh=64, mask=mask)                    # <- mask
    thresh = float(det_sigma) * float(bkg.globalrms)
    from setiastro.saspro.sep_tiled import fit_pixstack_in_worker
    fit_pixstack_in_worker(sep, img32.size)
    objs = sep.extract(img32 - bkg.back(), thresh, minarea=int(minarea),
                       mask=mask, segmentation_map=False)                   # <- mask
    if objs is None or len(objs) == 0:
        return np.empty((0,2), np.float32)

    # ── Hot pixel rejection ──────────────────────────────────────────
    # 1) FWHM proxy: SEP gives a2 (semi-major axis). Hot pixels have a2 ~ 0.5px
    #    Real stars have a2 >= ~1.0px even when undersampled.
    a2 = objs["a"].astype(np.float32)   # semi-major axis (px)
    b2 = objs["b"].astype(np.float32)   # semi-minor axis (px)

    fwhm_approx = 2.0 * np.sqrt(2.0 * np.log(2.0)) * a2  # Gaussian FWHM estimate

    # ellipticity = 1 - b/a (0=round, 1=infinitely elongated)
    ellipticity = np.where(a2 > 1e-6, 1.0 - (b2 / a2), 1.0)

    # npix = number of pixels above threshold — hot pixels are typically 1-4px
    npix = objs["npix"].astype(np.int32) if "npix" in objs.dtype.names else np.ones(len(objs), np.int32)

    valid = (
        (fwhm_approx >= float(min_fwhm)) &   # reject single-pixel spikes
        (ellipticity <= float(max_ellipticity)) &  # reject cosmic rays / streaks
        (npix >= int(minarea))               # belt-and-suspenders with npix
    )

    if valid.sum() == 0:
        # All rejected — fall back to size filter only (never return empty if detections exist)
        valid = npix >= max(2, int(minarea) // 2)

    objs = objs[valid]
    if len(objs) == 0:
        return np.empty((0,2), np.float32)
    # ────────────────────────────────────────────────────────────────

    # Sort by flux desc (brightest surviving real stars first)
    order = np.argsort(objs["flux"])[::-1]
    xs = objs["x"][order].astype(np.float32)
    ys = objs["y"][order].astype(np.float32)

    # Factored into _grid_balance_uniform so the GPU path above picks points by
    # exactly this rule. Same code, same result -- only the detector differs.
    return _grid_balance_uniform(xs, ys, H, W, grid, max_per_cell, max_total)

class StarRegistrationThread(QThread):
    progress_update = pyqtSignal(str)
    registration_complete = pyqtSignal(bool, str)
    progress_step = pyqtSignal(int, int)  # (done, total)

    def __init__(self, reference_image_path_or_view, files_to_align, output_directory,
                 max_refinement_passes=3, shift_tolerance=0.2, parent_window=None, align_prefs: dict | None = None):
        """
        reference_image_path_or_view: path string OR "__ACTIVE_VIEW__"
        If "__ACTIVE_VIEW__", we'll read the current active view as the reference frame.
        """
        super().__init__()
        self.reference = reference_image_path_or_view
        self.parent_window = parent_window
        self._cancel_check = None
        pw = parent_window
        if pw is not None and hasattr(pw, "_cancel_event"):
            # capture the shared event directly — thread-safe to read from here
            self._cancel_event = pw._cancel_event
        else:
            self._cancel_event = None        
        self.original_files = [os.path.normpath(f) for f in files_to_align]
        self.files_to_align = self.original_files.copy()
        self.output_directory = os.path.normpath(output_directory)
        self.max_refinement_passes = max_refinement_passes
        self.shift_tolerance = shift_tolerance

        self.file_key_to_current_path = {f: f for f in self.original_files}
        self.alignment_matrices = {}
        self.transform_deltas = []
        self._done = 0
        self._total = len(self.original_files) * self.max_refinement_passes
        self.align_prefs = align_prefs or _align_prefs(QSettings())
        self.align_model = str(self.align_prefs.get("model", "affine")).lower()
        self.h_reproj   = float(self.align_prefs.get("h_reproj", 3.0))
        self.det_sigma   = float(self.align_prefs.get("det_sigma", 12.0))
        # Optional per-file override, keyed normcase(normpath(path)). The
        # stacking suite fills this in with a sigma fitted per filter group;
        # anything not listed falls back to self.det_sigma above.
        self.det_sigma_by_file = {}
        self.limit_stars = int(self.align_prefs.get("limit_stars", 500))
        self.minarea     = int(self.align_prefs.get("minarea", 10))
        self.downsample = int(self.align_prefs.get("downsample", 3))
        self.drizzle_xforms = {}  # {orig_norm_path: (kind, matrix)}
        self.min_fwhm        = float(self.align_prefs.get("min_fwhm", 1.2))
        self.max_ellipticity = float(self.align_prefs.get("max_ellipticity", 0.6))

    def _sigma_for(self, path) -> float:
        """Detection sigma for one frame.

        Narrowband frames need a far lower threshold than broadband ones, and a
        single global sigma fitted on whichever frame scored highest leaves the
        faint filters with nothing to match on. Falls back to the global value
        whenever no per-file entry exists, so an empty map changes nothing.
        """
        try:
            m = getattr(self, "det_sigma_by_file", None)
            if m:
                v = m.get(os.path.normcase(os.path.normpath(str(path))))
                if v:
                    return float(v)
        except Exception:
            pass
        return float(self.det_sigma)

    @staticmethod
    def _aa_model_and_residual(src_gray: np.ndarray,
                            ref2d: np.ndarray,
                            model: str,
                            h_reproj: float,
                            det_sigma: float,
                            minarea: int,
                            max_control_points: int | None = None):
        """
        AA on a ~1.2× center crop; lift matches to full coords; re-estimate requested model.
        Returns: (kind, X, residual_rms_px, n_inliers)

        kind in {"affine","homography","similarity"} or base affine/homography if poly fails upstream.
        For poly3/4 we still return the base model here; finalize does the true residual warp.
        """
        import numpy as np
        from setiastro.saspro import astroalign
        import cv2

        src = np.ascontiguousarray(src_gray.astype(np.float32))
        ref = np.ascontiguousarray(ref2d.astype(np.float32))
        Hs, Ws = src.shape[:2]
        Hr, Wr = ref.shape[:2]

        # ---- 1) center crop the reference to ~1.2× source ----
        scale = 1.20
        h = min(int(round(Hs * scale)), Hr)
        w = min(int(round(Ws * scale)), Wr)
        y0 = max(0, (Hr - h) // 2)
        x0 = max(0, (Wr - w) // 2)
        ref_crop = ref[y0:y0+h, x0:x0+w]

        kwargs = {"detection_sigma": float(det_sigma), "min_area": int(minarea)}
        if max_control_points is not None:
            kwargs["max_control_points"] = int(max_control_points)

        # ---- 2) astroalign correspondences (adaptive tiling) ----
        src_xy, tgt_xy, best_P, best_xy0 = _aa_find_pairs_multitile(
            src, ref,
            scale=1.20, tiles=1,
            det_sigma=det_sigma, minarea=minarea,
            max_control_points=max_control_points
        )

        if src_xy is None or len(src_xy) < 8:
            raise RuntimeError("astroalign produced too few matches")

        # ✅ your spread / covariance gate:
        if not _points_spread_ok(tgt_xy, Wr, Hr):
            src_xy2, tgt_xy2, best_P2, best_xy0_2 = _aa_find_pairs_multitile(
                src, ref,
                scale=1.20, tiles=3,           # 3x3 grid
                det_sigma=det_sigma, minarea=minarea,
                max_control_points=max_control_points
            )
            if src_xy2 is not None and len(src_xy2) > len(src_xy):
                src_xy, tgt_xy = src_xy2, tgt_xy2
                best_P, best_xy0 = best_P2, best_xy0_2

        # ---- 3) base full-ref transform from best_P + crop translation ----
        x0, y0 = best_xy0
        P = np.asarray(best_P, dtype=np.float64)
        if P.shape == (3, 3):
            T  = np.array([[1,0,x0],[0,1,y0],[0,0,1]], dtype=np.float64)
            base_kind = "homography"
            base_X    = T @ P
        else:
            A3 = np.vstack([P[0:2,:], [0,0,1]])
            T  = np.array([[1,0,x0],[0,1,y0],[0,0,1]], dtype=np.float64)
            base_kind = "affine"
            base_X    = (T @ A3)[0:2, :]

        # helper: force an affine 2x3 into nearest similarity (no shear)
        def _affine_to_similarity(A2x3: np.ndarray) -> np.ndarray:
            A2x3 = np.asarray(A2x3, np.float64).reshape(2, 3)
            R = A2x3[:, :2]
            t = A2x3[:, 2]
            # SVD to get closest rotation + uniform scale
            U, S, Vt = np.linalg.svd(R)
            rot = U @ Vt
            if np.linalg.det(rot) < 0:
                U[:, -1] *= -1
                rot = U @ Vt
            s = float((S[0] + S[1]) * 0.5)
            Rsim = rot * s
            out = np.zeros((2, 3), dtype=np.float64)
            out[:, :2] = Rsim
            out[:, 2] = t
            return out

        # ---- 4) re-estimate requested model (RANSAC) with lifted pairs ----
        hth = float(h_reproj)
        m = (model or "affine").lower()
        if m in ("no_distortion", "nodistortion"):
            m = "similarity"

        if m == "homography":
            H, inl = cv2.findHomography(src_xy, tgt_xy, cv2.RANSAC, ransacReprojThreshold=hth)
            if H is None:
                kind, X = base_kind, base_X
                inl_mask = None
            else:
                kind, X = "homography", np.asarray(H, np.float64)
                inl_mask = inl.ravel().astype(bool)

        elif m == "affine":
            A, inl = cv2.estimateAffine2D(src_xy, tgt_xy, method=cv2.RANSAC, ransacReprojThreshold=hth)
            if A is None:
                kind, X = base_kind, base_X
                inl_mask = None
            else:
                kind, X = "affine", np.asarray(A, np.float64)
                inl_mask = inl.ravel().astype(bool)

        elif m == "similarity":
            A, inl = cv2.estimateAffinePartial2D(src_xy, tgt_xy, method=cv2.RANSAC, ransacReprojThreshold=hth)
            if A is None:
                # fallback: project base to similarity so we NEVER shear
                if base_kind == "affine":
                    kind, X = "similarity", _affine_to_similarity(base_X)
                else:
                    kind, X = base_kind, base_X
                inl_mask = None
            else:
                kind, X = "similarity", np.asarray(A, np.float64)
                inl_mask = inl.ravel().astype(bool)

        else:
            # poly3/4: report residual versus base model; finalize applies poly residual warp
            kind, X  = base_kind, base_X
            inl_mask = None

        # ---- 5) residual RMS (px) using whichever model we returned ----
        if kind == "homography":
            ones = np.ones((src_xy.shape[0], 1), dtype=np.float32)
            P3   = np.hstack([src_xy.astype(np.float32), ones]).T
            Q    = (np.asarray(X, np.float32) @ P3)
            pred = (Q[:2, :] / Q[2:3, :]).T
        else:  # affine or similarity (2x3)
            A2 = np.asarray(X, np.float32).reshape(2, 3)
            pred = (src_xy @ A2[:, :2].T) + A2[:, 2]

        if inl_mask is not None and inl_mask.sum() >= 10:
            res = np.linalg.norm(pred[inl_mask] - tgt_xy[inl_mask], axis=1)
            nin = int(inl_mask.sum())
        else:
            res = np.linalg.norm(pred - tgt_xy, axis=1)
            nin = int(res.shape[0])

        residual_rms = float(np.sqrt(np.mean(res**2))) if res.size else float("inf")
        return kind, X, residual_rms, nin

    def _is_cancelled(self) -> bool:
        ev = getattr(self, "_cancel_event", None)
        return bool(ev is not None and ev.is_set())

    def _estimate_model_transform(self, src_gray_full: np.ndarray) -> tuple[str, object]:
        """
        Fast, robust final transform: crop reference to ~1.2× source size (centered),
        solve on the crop, lift correspondences to FULL reference coords, then
        re-estimate the requested model (affine/homography or poly3/4). Returns (kind, X).
        """
        from setiastro.saspro import astroalign  # deferred: see tools/apply_import_fixes.py (astroalign)
        ref2d = self.reference_image_2d
        src = np.ascontiguousarray(src_gray_full.astype(np.float32))
        ref = np.ascontiguousarray(ref2d.astype(np.float32))
        Hs, Ws = src.shape[:2]
        Hr, Wr = ref.shape[:2]

        # ---- 1) center crop the reference to ~1.2× source ----
        scale = 1.20
        h = min(int(round(Hs * scale)), Hr)
        w = min(int(round(Ws * scale)), Wr)
        y0 = max(0, (Hr - h) // 2)
        x0 = max(0, (Wr - w) // 2)
        ref_crop = ref[y0:y0+h, x0:x0+w]

        # ---- 2) find_transform on the small pair; lift matches to full coords ----
        with _AA_LOCK:
            tform, (src_pts_s, tgt_pts_s) = astroalign.find_transform(src, ref_crop)

        src_xy = np.asarray(src_pts_s, dtype=np.float32)
        tgt_xy = np.asarray(tgt_pts_s, dtype=np.float32)
        tgt_xy[:, 0] += x0   # lift crop -> full
        tgt_xy[:, 1] += y0

        # Build a base full-ref transform from tform.params + crop translation
        P = np.asarray(tform.params, dtype=np.float64)
        if P.shape == (3,3):
            base_kind0 = "homography"
            T  = np.array([[1,0,x0],[0,1,y0],[0,0,1]], dtype=np.float64)
            base_X0 = T @ P
        else:
            base_kind0 = "affine"
            A3 = np.vstack([P[0:2,:], [0,0,1]])
            T  = np.array([[1,0,x0],[0,1,y0],[0,0,1]], dtype=np.float64)
            base_X0 = (T @ A3)[0:2, :]

        # ---- 3) re-estimate requested model using full-coord pairs ----
        model = (self.align_model or "affine").lower()
        h_reproj = float(self.h_reproj)

        if model == "homography":
            H, _ = cv2.findHomography(src_xy, tgt_xy, method=cv2.RANSAC, ransacReprojThreshold=h_reproj)
            if H is None:
                base_kind, base_X = base_kind0, base_X0
            else:
                base_kind, base_X = "homography", np.array(H, dtype=np.float64)
        elif model == "affine":
            A, _ = cv2.estimateAffine2D(src_xy, tgt_xy, method=cv2.RANSAC, ransacReprojThreshold=h_reproj)
            if A is None:
                base_kind, base_X = base_kind0, base_X0
            else:
                base_kind, base_X = "affine", np.array(A, dtype=np.float64)
        else:
            base_kind, base_X = base_kind0, base_X0  # for poly we refine from base

        # ---- 4) if not poly, we’re done ----
        if model not in ("poly3", "poly4"):
            return base_kind, base_X

        # ---- 5) poly residual refinement (unchanged logic, but with our pairs) ----
        if base_kind == "affine":
            pred_on_ref = _apply_affine_to_pts(base_X, src_xy)
        else:
            ones = np.ones((src_xy.shape[0], 1), dtype=np.float32)
            P3 = np.hstack([src_xy.astype(np.float32), ones]).T
            Q  = (np.asarray(base_X, np.float32) @ P3)
            pred_on_ref = (Q[:2, :] / Q[2:3, :]).T

        resid = np.linalg.norm(pred_on_ref - tgt_xy, axis=1)
        r_thresh = max(2.0, h_reproj * 1.5)
        inliers = resid < r_thresh
        if inliers.sum() < 20:
            return base_kind, base_X

        P_ref   = tgt_xy[inliers].astype(np.float32)
        P_pred  = pred_on_ref[inliers].astype(np.float32)

        Href, Wref = ref2d.shape[:2]
        scale_vec = np.array([Wref, Href], dtype=np.float32)
        P_ref_n  = P_ref  / scale_vec
        P_pred_n = P_pred / scale_vec

        order = 3 if model == "poly3" else 4
        t_poly = PolynomialTransform()
        ok = t_poly.estimate(P_ref_n, P_pred_n, order=order)  # ref_n -> basewarped_n
        if not ok:
            return base_kind, base_X

        def _warp_poly_residual(img: np.ndarray, out_hw: tuple[int,int]) -> np.ndarray:
            Hh, Ww = out_hw
            # Pass A: base warp (anti-ring clamped). Color case batched into
            # ONE HWC warp so the star mask sees max-across-channels (fixes
            # the OSC narrowband dark-ring regression — see _warp_antiring).
            if base_kind == "affine":
                def _wa(ch, flags):
                    return cv2.warpAffine(ch, base_X, (Ww, Hh),
                                          flags=flags, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                if img.ndim == 2:
                    img_base = _warp_antiring(lambda: _wa(img, cv2.INTER_LANCZOS4),
                                              lambda: _wa(img, cv2.INTER_LINEAR))
                elif img.shape[2] <= 4:
                    _img = img if img.flags['C_CONTIGUOUS'] else np.ascontiguousarray(img)
                    img_base = _warp_antiring(lambda: _wa(_img, cv2.INTER_LANCZOS4),
                                              lambda: _wa(_img, cv2.INTER_LINEAR))
                else:
                    img_base = _warp_hwc_antiring(
                        img.shape[2],
                        lambda c: _wa(np.ascontiguousarray(img[..., c]), cv2.INTER_LANCZOS4),
                        lambda c: _wa(np.ascontiguousarray(img[..., c]), cv2.INTER_LINEAR),
                    )
            else:
                def _wp(ch, flags):
                    return cv2.warpPerspective(ch, base_X, (Ww, Hh),
                                               flags=flags, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                if img.ndim == 2:
                    img_base = _warp_antiring(lambda: _wp(img, cv2.INTER_LANCZOS4),
                                              lambda: _wp(img, cv2.INTER_LINEAR))
                elif img.shape[2] <= 4:
                    _img = img if img.flags['C_CONTIGUOUS'] else np.ascontiguousarray(img)
                    img_base = _warp_antiring(lambda: _wp(_img, cv2.INTER_LANCZOS4),
                                              lambda: _wp(_img, cv2.INTER_LINEAR))
                else:
                    img_base = _warp_hwc_antiring(
                        img.shape[2],
                        lambda c: _wp(np.ascontiguousarray(img[..., c]), cv2.INTER_LANCZOS4),
                        lambda c: _wp(np.ascontiguousarray(img[..., c]), cv2.INTER_LINEAR),
                    )

            class _InvMap:
                def __call__(self, coords):
                    coords_n = coords.astype(np.float32) / scale_vec
                    mapped_n = t_poly(coords_n)
                    return mapped_n * scale_vec

            try:
                out = warp(img_base.astype(np.float32, copy=False),
                        inverse_map=_InvMap(),
                        output_shape=(Hh, Ww),
                        preserve_range=True,
                        channel_axis=(-1 if img_base.ndim == 3 else None))
            except TypeError:
                if img_base.ndim == 2:
                    out = warp(img_base.astype(np.float32), inverse_map=_InvMap(),
                            output_shape=(Hh, Ww), preserve_range=True)
                else:
                    chs = [warp(img_base[..., c].astype(np.float32), inverse_map=_InvMap(),
                                output_shape=(Hh, Ww), preserve_range=True)
                        for c in range(img_base.shape[2])]
                    out = np.stack(chs, axis=2)
            return out.astype(np.float32, copy=False)

        return f"poly{order}", _warp_poly_residual



    def _warp_with_kind(self, img: np.ndarray, kind: str, X: object, out_hw: tuple[int,int]) -> np.ndarray:
        # Color case: batched HWC call so _warp_antiring builds its star
        # mask from max-across-channels (fixes OSC narrowband ring).
        Hh, Ww = out_hw
        if kind == "affine":
            A = np.asarray(X, np.float64)
            def _wa(ch, flags):
                return cv2.warpAffine(ch, A, (Ww, Hh), flags=flags,
                                      borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            if img.ndim == 2:
                return _warp_antiring(lambda: _wa(img, cv2.INTER_LANCZOS4),
                                      lambda: _wa(img, cv2.INTER_LINEAR))
            if img.shape[2] <= 4:
                _img = img if img.flags['C_CONTIGUOUS'] else np.ascontiguousarray(img)
                return _warp_antiring(lambda: _wa(_img, cv2.INTER_LANCZOS4),
                                      lambda: _wa(_img, cv2.INTER_LINEAR))
            return _warp_hwc_antiring(
                img.shape[2],
                lambda c: _wa(np.ascontiguousarray(img[..., c]), cv2.INTER_LANCZOS4),
                lambda c: _wa(np.ascontiguousarray(img[..., c]), cv2.INTER_LINEAR),
            )

        if kind.startswith("poly"):
            return X(img, (Hh, Ww))

        if kind == "homography":
            H = np.asarray(X, np.float64)
            def _wp(ch, flags):
                return cv2.warpPerspective(ch, H, (Ww, Hh), flags=flags,
                                           borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            if img.ndim == 2:
                return _warp_antiring(lambda: _wp(img, cv2.INTER_LANCZOS4),
                                      lambda: _wp(img, cv2.INTER_LINEAR))
            if img.shape[2] <= 4:
                _img = img if img.flags['C_CONTIGUOUS'] else np.ascontiguousarray(img)
                return _warp_antiring(lambda: _wp(_img, cv2.INTER_LANCZOS4),
                                      lambda: _wp(_img, cv2.INTER_LINEAR))
            return _warp_hwc_antiring(
                img.shape[2],
                lambda c: _wp(np.ascontiguousarray(img[..., c]), cv2.INTER_LANCZOS4),
                lambda c: _wp(np.ascontiguousarray(img[..., c]), cv2.INTER_LINEAR),
            )

        # TPS: X is a callable(img, out_hw) -> img
        return X(img, (Hh, Ww))


    def run(self):
        self.progress_update.emit(f"Alignment model = {self.align_model}")
        try:
            _cap_native_threads_once()

            # Resolve reference → 2D float32
            if isinstance(self.reference, str) and self.reference == "__ACTIVE_VIEW__":
                ref_img, _, _ = _get_image_from_active_view(self.parent_window)
                if ref_img is None:
                    self.registration_complete.emit(False, "Active view not available for reference.")
                    return
                ref2d = np.mean(ref_img, axis=2) if ref_img.ndim == 3 else ref_img
            else:
                # Stacking always writes its reference in full; a virtual one
                # (SASPRO_VIRTUAL_NORM_V1) is read from a byte-exact temporary
                # copy so load_image sees exactly the file it would have.
                from setiastro.saspro import normalized_recipe as _nr
                if _nr.is_virtual(self.reference):
                    with _nr.materialized(self.reference) as _ref_file:
                        ref_img, _, _, _ = load_image(_ref_file)
                else:
                    ref_img, _, _, _ = load_image(self.reference)
                if ref_img is None:
                    self.registration_complete.emit(False, "Reference image failed to load!")
                    return
                ref2d = np.mean(ref_img, axis=2) if ref_img.ndim == 3 else ref_img

            ref2d = np.nan_to_num(ref2d, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)
            self.reference_image_2d = ref2d

            # ✂️ No DAO/RANSAC: astroalign handles detection internally.

            self.ref_small_full = np.ascontiguousarray(ref2d.astype(np.float32, copy=False))
            print(f"[SRT] run() started, files={len(self.original_files)}, ref={self.reference}")
            # Solve grid downsample factor, user-configurable in Stacking
            # Settings (default 3, stored in self.downsample via align_prefs).
            # Lower values give a finer solve grid but are slower. (The
            # double stars on meridian-flipped frames once blamed on a coarse
            # grid were the DS->full lift error fixed in _S().)
            ds = max(1, int(self.downsample))
            self.solve_downsample = ds

            if ds > 1 and cv2 is not None:
                new_hw = (max(1, ref2d.shape[1] // ds), max(1, ref2d.shape[0] // ds))  # (W, H)
                ref_ds = cv2.resize(self.ref_small_full, new_hw, interpolation=cv2.INTER_AREA)
            else:
                ref_ds = self.ref_small_full

            self.ref_small = self.ref_small_full               # keep existing attribute name (full)
            self.ref_small_ds = np.ascontiguousarray(ref_ds.astype(np.float32, copy=False))

            # Persist the DS reference ONCE so solve workers memmap it instead of
            # receiving a multi-MB pickled copy in every job (N x passes copies over
            # the spawn pipe). Cleaned up in the finally at the end of run().
            self._refds_dir  = tempfile.mkdtemp(prefix="sas_refds_")
            self._ref_ds_npy = os.path.join(self._refds_dir, "ref_ds.npy")
            np.save(self._ref_ds_npy, self.ref_small_ds)

            # Initialize transforms to identity for EVERY original frame
            self.alignment_matrices = {os.path.normpath(f): IDENTITY_2x3.copy() for f in self.original_files}
            self.delta_transforms = {}

            #sasprogress totals (units = number of worker completions across passes)
            #sasprogress totals:
            #   passes = N * passes
            #   finalize = N
            N = len(self.original_files)
            P = max(1, int(self.max_refinement_passes))

            self._done = 0
            self._total = (N * P) + N   # <-- IMPORTANT: include finalize
            self._solve_procs_cap = None        # SASPRO_MEMORY_RETRY_V1
            self._frames_no_memory = set()
            # Point every worker at one directory, the same way this thread
            # already hands them SASPRO_FINALIZE_CV2_THREADS. The refinement
            # workers have no output directory of their own, and asking the
            # user to set an environment variable before every run is how a
            self.progress_step.emit(self._done, self._total)  # optional but helps UI reset immediately

            # Registration passes (compute deltas only)
            for pass_idx in range(self.max_refinement_passes):
                if self._is_cancelled():
                    self.registration_complete.emit(False, "Cancelled by user.")
                    return
                self.progress_update.emit(f"⏳ Refinement Pass {pass_idx + 1}/{self.max_refinement_passes}…")
                print(f"[SRT] starting pass {pass_idx}, work_list={len(self.original_files)}")
                success, msg = self.run_one_registration_pass(None, None, pass_idx)
                print(f"[SRT] pass {pass_idx} completed: {success} ({msg})")
                if self._is_cancelled():
                    self.registration_complete.emit(False, "Cancelled by user.")
                    return
                if not success:
                    any_aligned = any(x is not None for x in self.alignment_matrices.values())
                    if not any_aligned:
                        self.registration_complete.emit(False, "No frames could be aligned. Aborting.")
                        return
                    self.progress_update.emit("Partial success: some frames permanently failed.")
                    break

                # Convergence check on this pass’ deltas
                if self.transform_deltas and max(self.transform_deltas[-1]) < self.shift_tolerance:
                    self.progress_update.emit("✅ Convergence reached! Stopping refinement.")
                    break

            # The passes' pool has done its work; free its cores and RAM before
            # finalize starts its own (SASPRO_SOLVE_POOL_REUSE_V1).
            self._drop_solve_pool()

            # Finalize: single full-res read → warp → write per frame
            self._finalize_writes()


            # Summary based on our known corpus
            total_count = len(self.original_files)
            # A frame counts only once finalize wrote its aligned output; until
            # then its entry still points at its own input.
            aligned_count = 0
            no_memory = 0
            for f in self.original_files:
                k = os.path.normpath(f)
                cur = self.file_key_to_current_path.get(k, k)
                if os.path.normpath(cur) != k and os.path.exists(cur):
                    aligned_count += 1
                elif k in self._frames_no_memory:
                    no_memory += 1
            summary = f"Registration complete. Valid frames: {aligned_count}/{total_count}."
            if no_memory:
                self.progress_update.emit(
                    f"⚠️ {no_memory} frame(s) are missing because the workers ran out of memory or were "
                    f"stopped by the system, on the second try as well. Close other programs, or set "
                    f"fewer alignment workers in the Stacking Settings, and register again."
                )
                summary += f" {no_memory} lost to memory or stopped workers."
            self.registration_complete.emit(True, summary)

        except Exception as e:
            self.registration_complete.emit(False, f"Error: {e}")
        finally:
            # Cancel, abort and error returns leave the passes' pool open.
            self._drop_solve_pool()
            try:
                import shutil
                _d = getattr(self, "_refds_dir", None)
                if _d:
                    shutil.rmtree(_d, ignore_errors=True)
            except Exception:
                pass


    def _increment_progress(self):
        self._done += 1
        self.progress_step.emit(self._done, self._total)

    # ─────────────────────────────────────────────────────────────
    # Drop-in replacement for: StarRegistrationThread.run_one_registration_pass
    # ─────────────────────────────────────────────────────────────
    def run_one_registration_pass(self, _ref_stars_unused, _ref_triangles_unused, pass_index):
        _cap_native_threads_once()
        import os
        import cv2
        import time

        # Requested final model (used ONLY in finalize)
        final_model = (self.align_model or "affine").lower()

        # ✅ Refinement model: affine or similarity only
        if final_model in ("no_distortion", "nodistortion", "similarity"):
            refine_model = "similarity"
        else:
            refine_model = "affine"

        Href_ds, Wref_ds = self.ref_small_ds.shape[:2]
        ds = max(1, int(getattr(self, "solve_downsample", 1)))

        # --- reverse map: current_path -> original_key
        rev_current_to_orig = {}
        for orig_k, curr_p in self.file_key_to_current_path.items():
            rev_current_to_orig[os.path.normpath(curr_p)] = os.path.normpath(orig_k)

        resample_flag = cv2.INTER_AREA if pass_index == 0 else cv2.INTER_LINEAR

        # Work list: pass 0 all; later passes skip within tolerance
        if pass_index == 0:
            work_list = list(self.original_files)
        else:
            work_list = []
            for orig in self.original_files:
                k = os.path.normpath(orig)
                last_delta = self.delta_transforms.get(k, float("inf"))
                if not (last_delta < self.shift_tolerance):
                    work_list.append(orig)

        skipped = len(self.original_files) - len(work_list)
        if skipped > 0:
            self.progress_update.emit(
                f"Skipping {skipped} frame(s) already within {self.shift_tolerance:.2f}px."
            )
            for _ in range(skipped):
                self._increment_progress()

        if not work_list:
            self.transform_deltas.append([
                self.delta_transforms.get(os.path.normpath(f), 0.0)
                for f in self.original_files
            ])
            return True, "Pass complete (nothing to refine)."

        # SASPRO_ALIGN_WORKERS_UI_V1 SASPRO_ALIGN_WORKERS_PROCS
        # Worker count for the solve pass. The second marker above is what
        # tests/cap_logic_test.py locates: the file-level sentinel appears on
        # every edit this patcher makes, so the solve-pass block needs one of
        # its own to be findable. The policy — explicit setting, then
        # a stored measurement whose hardware still matches, then a
        # VRAM-derived default — lives in stacking_worker_tune so it can change
        # without re-patching this file. It can only ever lower the count from
        # the expression below, never raise it, and any failure leaves that
        # expression standing.
        procs = max(2, min((os.cpu_count() or 8), 32))
        try:
            from setiastro.saspro.stacking_worker_tune import (
                resolve_align_workers as _resolve_workers,
            )
            _mp = None
            try:
                _rs = getattr(self, "ref_small_full", None)
                if _rs is not None:
                    _mp = (float(_rs.shape[0]) * float(_rs.shape[1])) / 1e6
            except Exception:
                _mp = None
            _want, _src = _resolve_workers(_mp)
            if _want and _want < procs:
                self.progress_update.emit(
                    f"Worker count {procs} -> {_want} ({_src})."
                )
                procs = max(2, int(_want))
        except Exception:
            pass
        # An earlier pass ran out of memory with this many: half of them.
        _cap = getattr(self, "_solve_procs_cap", None)
        if _cap and _cap < procs:
            procs = _cap
        self.progress_update.emit(f"Using {procs} processes for stellar alignment (refine={refine_model}).")

        timeout_sec = _stall_timeout_sec(self.align_prefs.get("timeout_per_job_sec", 300))

        jobs = []
        for orig_key in work_list:
            ok = os.path.normpath(orig_key)

            # IMPORTANT: refinement reads ORIGINAL frame (no intermediate saves)
            current_path = ok

            current_transform = self.alignment_matrices.get(ok)
            if current_transform is None:
                current_transform = IDENTITY_2x3.copy()

            jobs.append((
                current_path,
                current_transform,
                self._ref_ds_npy, int(Wref_ds), int(Href_ds),
                resample_flag, self._sigma_for(current_path),
                int(self.limit_stars) if self.limit_stars is not None else None,
                int(self.minarea),
                refine_model, float(self.h_reproj),
                int(ds),
                float(self.min_fwhm),          # ← new
                float(self.max_ellipticity),   # ← new
                (int(self.ref_small_full.shape[1]), int(self.ref_small_full.shape[0])),  # full-res ref (W, H)
            ))

        # One pool for all the passes (SASPRO_SOLVE_POOL_REUSE_V1): kept only
        # when this pass ends cleanly; a stall or a crashed worker drops it.
        executor = self._solve_pool(procs)
        _pool_clean = False
        _pool_suspect = False
        _n_from_proxy = 0
        try:
            fut_info, fut_job, pending = {}, {}, set()
            for j in jobs:
                f = executor.submit(_solve_delta_job, j)
                fut_info[f] = j[0]
                fut_job[f] = j
                pending.add(f)

            last_completion = time.monotonic()
            _stall_retried = False
            _set_aside, _mem_retried = [], False      # SASPRO_MEMORY_RETRY_V1
            while pending or _set_aside:
                if self._is_cancelled():
                    self.progress_update.emit("⏹ Cancelling alignment — stopping at next frame boundary…")
                    for f in pending:
                        f.cancel()
                    break
                if not pending:
                    # Every other frame is through. The full pool goes first:
                    # its workers hold the memory these frames could not get.
                    _mem_retried = _pool_suspect = True
                    self._solve_procs_cap = max(2, procs // 2)
                    redo, _set_aside = _set_aside, []
                    few = _retry_workers(procs)
                    self.progress_update.emit(
                        f"⚠️ {len(redo)} frame(s) could not be aligned because the workers ran out of "
                        f"memory or were stopped. Trying them once more with {few} worker(s)…"
                    )
                    self._drop_solve_pool(kill=True)
                    executor = self._solve_pool(few)
                    fut_info, fut_job = {}, {}
                    for j in redo:
                        f = executor.submit(_solve_delta_job, j)
                        fut_info[f] = j[0]
                        fut_job[f] = j
                        pending.add(f)
                    last_completion = time.monotonic()
                done, pending = wait(pending, timeout=0.5, return_when=FIRST_COMPLETED)

                if not done:
                    # timeout_sec was read but never enforced, so a wedged solve
                    # job span forever too. Treat "nothing completed at all" as
                    # the stall it is.
                    if timeout_sec > 0 and (time.monotonic() - last_completion) > timeout_sec:
                        if not _stall_retried:
                            # SASPRO_STALL_RETRY_V1
                            # One more go before any frame is given up (NH
                            # Astro, 2026-12-29: a busy PC held every worker
                            # past the limit and the run ended with nothing to
                            # stack). On fresh workers, with the old ones
                            # stopped: a wedged one must not take a retried
                            # frame, or sit on its memory beside the new pool.
                            _stall_retried = True
                            redo = [fut_job[f] for f in pending if f in fut_job]
                            self.progress_update.emit(
                                f"⏱️ Alignment stalled: nothing completed in {timeout_sec}s. "
                                f"Trying the {len(redo)} unfinished frame(s) once more with fresh workers…"
                            )
                            for f in pending:
                                f.cancel()
                            self._drop_solve_pool(kill=True)
                            executor = self._solve_pool(procs)
                            fut_info, fut_job, pending = {}, {}, set()
                            for j in redo:
                                f = executor.submit(_solve_delta_job, j)
                                fut_info[f] = j[0]
                                fut_job[f] = j
                                pending.add(f)
                            last_completion = time.monotonic()
                            continue
                        stuck = [os.path.basename(str(fut_info.get(f, "?"))) for f in list(pending)[:5]]
                        more = f" (+{len(pending) - 5} more)" if len(pending) > 5 else ""
                        self.progress_update.emit(
                            f"⏱️ Alignment stalled: nothing completed in {timeout_sec}s on the second try either. "
                            f"Abandoning {len(pending)} frame(s): {', '.join(stuck)}{more}"
                        )
                        _pool_suspect = True      # a wedged worker must not serve the next pass
                        for f in pending:
                            f.cancel()
                            k_stuck = rev_current_to_orig.get(
                                os.path.normpath(str(fut_info.get(f, ""))),
                                os.path.normpath(str(fut_info.get(f, "")))
                            )
                            if pass_index == 0:
                                self.alignment_matrices[k_stuck] = None
                            self._increment_progress()
                        pending = set()
                    continue

                last_completion = time.monotonic()
                for fut in done:
                    returned_path = fut_info.pop(fut, "<unknown>")
                    _job = fut_job.pop(fut, None)
                    _no_memory = False
                    try:
                        _res = fut.result()
                        curr_path_r, T_new, err = _res[:3]
                        _no_memory = len(_res) > 4 and bool(_res[4])
                        # SASPRO_DS_PROXY_V1: solved from the proxy, no full read
                        if len(_res) > 3 and _res[3] and not err:
                            _n_from_proxy += 1
                    except Exception as e:
                        # _solve_delta_job returns its own errors, so a raise
                        # here is a dead or broken worker: drop the pool.
                        _pool_suspect = True
                        _no_memory = isinstance(e, BrokenExecutor) or _is_memory_error(e)
                        curr_path_r, T_new, err = (returned_path or "<unknown>", None, f"Worker crashed: {e}")

                    if err and _no_memory:
                        if not _mem_retried and _job is not None:
                            _set_aside.append(_job)
                            continue
                        self._frames_no_memory.add(os.path.normpath(str(returned_path)))

                    curr_norm = os.path.normpath(curr_path_r)
                    k_orig = rev_current_to_orig.get(curr_norm, curr_norm)

                    if err:
                        self.on_worker_error(err)
                        k_orig_for_err = rev_current_to_orig.get(
                            os.path.normpath(returned_path),
                            os.path.normpath(returned_path)
                        )
                        if pass_index == 0:
                            self.alignment_matrices[k_orig_for_err] = None
                        self._increment_progress()
                        continue

                    T_new = np.array(T_new, dtype=np.float64).reshape(2, 3)

                    if refine_model == "similarity":
                        T_new = _project_to_similarity(T_new)

                    self.delta_transforms[k_orig] = float(np.hypot(T_new[0, 2], T_new[1, 2]))

                    T_prev_raw = self.alignment_matrices.get(k_orig, IDENTITY_2x3)
                    if T_prev_raw is None or np.asarray(T_prev_raw).size != 6:
                        T_prev_raw = IDENTITY_2x3
                    T_prev = np.array(T_prev_raw, dtype=np.float64).reshape(2, 3)
                    prev_3 = np.vstack([T_prev, [0, 0, 1]])
                    new_3  = np.vstack([T_new,  [0, 0, 1]])
                    self.alignment_matrices[k_orig] = (new_3 @ prev_3)[0:2, :]

                    self.on_worker_progress(
                        f"Astroalign delta for {os.path.basename(curr_path_r)} "
                        f"(refine={refine_model}, final={final_model}): dx={T_new[0,2]:.2f}, dy={T_new[1,2]:.2f}"
                    )
                    self._increment_progress()
            if self._is_cancelled():
                return False, "Cancelled by user."
            pass_deltas, aligned_count = [], 0
            for orig in self.original_files:
                k = os.path.normpath(orig)
                d = self.delta_transforms.get(k, 0.0)
                pass_deltas.append(d)
                if d <= self.shift_tolerance:
                    aligned_count += 1

            self.transform_deltas.append(pass_deltas)
            preview = ", ".join([f"{d:.2f}" for d in pass_deltas[:10]])
            if len(pass_deltas) > 10:
                preview += f" … ({len(pass_deltas)} total)"
            self.progress_update.emit(f"Pass {pass_index + 1} delta shifts: [{preview}]")
            if aligned_count:
                self.progress_update.emit(f"Within tolerance (≤ {self.shift_tolerance:.2f}px): {aligned_count} frame(s)")
            if _n_from_proxy:
                self.progress_update.emit(
                    f"Solve grid read from normalization's proxy for {_n_from_proxy}/{len(jobs)} "
                    f"frame(s); the rest read the full frame.")
            _pool_clean = not _pool_suspect
            return True, "Pass complete."
        finally:
            if not _pool_clean:
                self._drop_solve_pool()

    # SASPRO_SOLVE_POOL_REUSE_V1 ------------------------------------------------
    # Each refinement pass used to spawn a fresh process pool and shut it down
    # at the end, so every pass paid worker start-up again: ~3-4 s importing
    # this module (scipy.spatial, astropy, cv2, sep) in every worker, plus
    # ~3.5 s of torch import in each GPU-detection worker, plus -- on DirectML
    # machines -- a 4.5 s probe subprocess per GPU worker. The passes run the
    # same job with the same worker count, so one pool now serves them all and
    # run() closes it before finalize (which needs its own pool: a different,
    # RAM-capped worker count and SASPRO_FINALIZE_CV2_THREADS in its env).
    def _solve_pool(self, procs):
        """The refinement passes' pool: the previous pass's if it is still
        usable and the same size, else a new one."""
        ex = getattr(self, "_solve_executor", None)
        if (ex is not None and getattr(self, "_solve_executor_n", None) == int(procs)
                and not getattr(ex, "_broken", False)):
            return ex
        self._drop_solve_pool()
        ex = _make_executor(procs)
        self._solve_executor, self._solve_executor_n = ex, int(procs)
        return ex

    def _drop_solve_pool(self, kill: bool = False):
        """Shut the refinement passes' pool down without waiting (a wedged
        worker must not block the thread). Safe to call any number of times.

        `kill` also stops its worker processes, for the retry after a stall:
        left alone they would run on beside the fresh pool, each holding its
        frame in memory (and the GPU, if one is wedged in a driver call)."""
        ex = getattr(self, "_solve_executor", None)
        self._solve_executor = None
        if ex is not None:
            # read before shutdown(), which forgets them; a thread pool has none
            workers = (list((getattr(ex, "_processes", None) or {}).values())
                       if kill else [])
            try:
                ex.shutdown(wait=False, cancel_futures=True)
            except Exception:
                pass
            for p in workers:
                try:
                    p.terminate()
                except Exception:
                    pass

    def on_worker_result_transform(self, persistent_key, new_transform):
        k = os.path.normpath(persistent_key)
        T_new = np.array(new_transform, dtype=np.float64).reshape(2, 3)

        self.delta_transforms[k] = float(np.hypot(T_new[0, 2], T_new[1, 2]))

        T_prev = np.array(self.alignment_matrices.get(k, IDENTITY_2x3), dtype=np.float64).reshape(2, 3)
        prev_3 = np.vstack([T_prev, [0, 0, 1]])
        new_3  = np.vstack([T_new,  [0, 0, 1]])
        combined = new_3 @ prev_3
        self.alignment_matrices[k] = combined[0:2, :]

    def on_worker_progress(self, msg):
        self.progress_update.emit(msg)

    def on_worker_error(self, msg):
        self.progress_update.emit("Error: " + msg)

    def on_worker_result(self, out):
        print("Saved: " + out)

    # ----- Star detection (reference) -----
    def detect_stars(self, image):
        from photutils.detection import DAOStarFinder
        self.progress_update.emit("✨ Detecting stars in reference frame")
        if image.ndim == 3:
            image = np.mean(image, axis=2)

        mean, median, std = sigma_clipped_stats(image)
        fwhm_list = [2.5, 3, 3.5, 4, 5, 6, 7]

        all_sources = []
        for fwhm in fwhm_list:
            daofind = DAOStarFinder(fwhm=fwhm, threshold=4 * std)
            sources = daofind(image - median)
            if sources is not None and len(sources) > 0:
                all_sources.append(sources)

        if not all_sources:
            return np.empty((0, 2), dtype=np.float32)

        combined_sources = vstack(all_sources)
        x_rounded = np.round(combined_sources['xcentroid'], 1)
        y_rounded = np.round(combined_sources['ycentroid'], 1)
        xy_rounded = np.array([x_rounded, y_rounded]).T

        seen = {}
        unique_rows = []
        for i, (rx, ry) in enumerate(xy_rounded):
            key = (rx, ry)
            if key not in seen:
                seen[key] = True
                unique_rows.append(i)

        final_sources = combined_sources[unique_rows]
        star_coords = np.vstack([final_sources['xcentroid'], final_sources['ycentroid']]).T
        return star_coords.astype(np.float32)

    # ----- Triangle dict helpers -----
    def build_triangle_dict(self, coords):
        tri = Delaunay(coords)
        tri_dict = {}
        for simplex in tri.simplices:
            pts = coords[simplex]
            inv = self.compute_triangle_invariant(pts)
            if inv is None:
                continue
            inv_key = (round(inv[0], 2), round(inv[1], 2))
            tri_dict.setdefault(inv_key, []).append(simplex)
        return tri_dict

    @staticmethod
    def compute_triangle_invariant(tri_points):
        d1 = np.linalg.norm(tri_points[0] - tri_points[1])
        d2 = np.linalg.norm(tri_points[1] - tri_points[2])
        d3 = np.linalg.norm(tri_points[2] - tri_points[0])
        sides = sorted([d1, d2, d3])
        if sides[0] == 0:
            return None
        return (round(sides[1] / sides[0], 4), round(sides[2] / sides[0], 4))

    # ----- Validity + warp -----
    @staticmethod
    def is_valid_transform_static(matrix):
        a, b, tx = matrix[0]
        c, d, ty = matrix[1]
        scale_x = np.sqrt(a ** 2 + c ** 2)
        scale_y = np.sqrt(b ** 2 + d ** 2)
        return (0.9 <= scale_x <= 1.1) and (0.9 <= scale_y <= 1.1)

    @staticmethod
    def apply_affine_transform_static(image, transform_matrix, photometric: bool = False):
        """Warp `image` by a 2x3 affine with the anti-ring guard.

        photometric: for a caller that MEASURES the stars in the aligned frame
        (the Variable Star tool). The guard is then the one released up to
        2.3.6: the star disk from 3 sigma, so every star is drawn by the
        bilinear warp, which keeps a star's light whatever the sub-pixel
        shift (measured 2026-12-28: 0.05-0.14 % lost, the same scatter as
        plain Lanczos), and the full envelope clamp around it."""
        T = np.array(transform_matrix, dtype=np.float32).reshape(2, 3)
        h, w = image.shape[:2]
        _kw = {"sat_frac": 0.0, "ceiling": True} if photometric else {}
        def _wa(ch, flags):
            return cv2.warpAffine(ch, T, (w, h), flags=flags,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        if image.ndim == 2:
            aligned = _warp_antiring(lambda: _wa(image, cv2.INTER_LANCZOS4),
                                     lambda: _wa(image, cv2.INTER_LINEAR), **_kw)
        else:
            aligned = np.stack([
                _warp_antiring(lambda i=i: _wa(np.ascontiguousarray(image[:, :, i]), cv2.INTER_LANCZOS4),
                               lambda i=i: _wa(np.ascontiguousarray(image[:, :, i]), cv2.INTER_LINEAR),
                               **_kw)
                for i in range(image.shape[2])], axis=2)
        return aligned

    # ─────────────────────────────────────────────────────────────
    # NEW METHOD: StarRegistrationThread._finalize_writes
    # ─────────────────────────────────────────────────────────────
    def _finalize_writes(self):
        import shutil
        print(f"[SRT] _finalize_writes called, {len(self.original_files)} files, output={self.output_directory}")

        self.drizzle_xforms = {}

        try:
            Href, Wref = self.reference_image_2d.shape[:2]
        except Exception:
            self.progress_update.emit("⚠️ No reference image available; aborting finalize.")
            return
        self._ref_shape_for_sasd = (Href, Wref)

        tmpdir = tempfile.mkdtemp(prefix="sas_align_")
        ref_npy = os.path.join(tmpdir, "ref2d.npy")
        try:
            np.save(ref_npy, np.asarray(self.reference_image_2d, dtype=np.float32))
        except Exception as e:
            self.progress_update.emit(f"⚠️ Failed to persist reference for workers: {e}")
            try: shutil.rmtree(tmpdir, ignore_errors=True)
            except Exception as e:
                import logging
                logging.debug(f"Exception suppressed: {type(e).__name__}: {e}")
            return

        finalize_workers = int(self.align_prefs.get("finalize_workers", min(os.cpu_count() or 8, 8)))
        finalize_workers = max(2, finalize_workers)

        # SASPRO_VIRTUAL_NORM_V1: a worker rebuilding a virtual normalized
        # frame holds it in private memory (calibrated read, turned copy,
        # big-endian result -- ~3 frames for a moment, 1 while it is scrubbed)
        # where it used to hold a page-cache memmap, on top of ~9 frames of
        # anti-ring warp buffers. Budget 12 mono frames per worker and use at
        # most 60% of the RAM available now. Only when some input is virtual,
        # so every other run keeps its worker count.
        try:
            from setiastro.saspro import normalized_recipe as _nr
            _n_virtual = sum(1 for _f in self.original_files if _nr.is_virtual(_f))
            if _n_virtual:
                import psutil as _ps
                _per_worker = 12 * int(Href) * int(Wref) * 4
                _cap = max(1, int((_ps.virtual_memory().available * 0.6) // max(1, _per_worker)))
                if _cap < finalize_workers:
                    self.progress_update.emit(
                        f"📝 Finalize: {finalize_workers} -> {_cap} worker(s) "
                        f"({_n_virtual} frame(s) rebuilt from recipes; RAM-bound)")
                    finalize_workers = _cap
        except Exception:
            pass

        # Finalize is capped on worker COUNT (each job holds a full-res frame +
        # anti-ring warp buffers). To fill the remaining cores we instead let each
        # worker's OpenCV use cores/workers threads on the compute-heavy warp — no
        # extra frames in RAM. Self-balances if finalize_workers is raised.
        _fin_cv2_threads = max(1, (os.cpu_count() or 8) // finalize_workers)
        os.environ["SASPRO_FINALIZE_CV2_THREADS"] = str(_fin_cv2_threads)
        self.progress_update.emit(
            f"📝 Finalize: {finalize_workers} workers x {_fin_cv2_threads} cv2 threads"
        )

        jobs = []
        for orig_path in self.original_files:
            k = os.path.normpath(orig_path)
            A = self.alignment_matrices.get(k, IDENTITY_2x3)

            # Skip frames that failed alignment entirely
            if A is None:
                self.progress_update.emit(
                    f"⏭️ Skipping {os.path.basename(orig_path)} — alignment failed, not writing output."
                )
                self._increment_progress()
                continue

            jobs.append((
                orig_path,
                self.align_model,
                (Href, Wref),
                ref_npy,
                np.asarray(A, np.float64),
                float(self.h_reproj),
                self.output_directory,
                self._sigma_for(orig_path),
                int(self.minarea),
                int(self.limit_stars) if self.limit_stars is not None else None,
                float(getattr(self, "min_fwhm", 1.2)),
                float(getattr(self, "max_ellipticity", 0.6)),
                int(getattr(self, "solve_downsample", 3)),
                # the Stacking Suite sets this for "Align colour channels:
                # every frame" (stacking_rgb_align)
                int(getattr(self, "rgb_shift_frames", 0) or 0),
                # did the passes settle on A? (SASPRO_COLLAPSE_GUARD_V1)
                bool(int(self.max_refinement_passes) > 1
                     and self.delta_transforms.get(k, float("inf")) <= _FINALIZE_SETTLED_PX),
            ))
        self.progress_update.emit(f"📝 Finalizing aligned outputs with {finalize_workers} processes…")

        ok = 0
        # Watchdog: a single wedged worker used to hang this stage forever at
        # N-1 of N with the Stop button dead, because as_completed() has no
        # timeout and `with ... as ex` then blocked again in shutdown(wait=True).
        # Mirror the solve pass: poll with a timeout, honour cancellation, and
        # give up on frames that stop making progress.
        import time as _time
        stall_timeout = _stall_timeout_sec(self.align_prefs.get("timeout_per_job_sec", 300))
        ex = _make_executor(finalize_workers)
        try:
            fut_info, fut_job, pending = {}, {}, set()
            for j in jobs:
                f = ex.submit(_finalize_write_job, j)
                fut_info[f] = j[0]
                fut_job[f] = j
                pending.add(f)

            last_completion = _time.monotonic()
            _set_aside, _mem_retried = [], False      # SASPRO_MEMORY_RETRY_V1
            while pending or _set_aside:
                if self._is_cancelled():
                    self.progress_update.emit(
                        "⏹ Cancelling finalize — stopping at next frame boundary…"
                    )
                    for f in pending:
                        f.cancel()
                    break
                if not pending:
                    _mem_retried = True
                    redo, _set_aside = _set_aside, []
                    few = _retry_workers(finalize_workers)
                    self.progress_update.emit(
                        f"⚠️ {len(redo)} aligned frame(s) could not be written because the workers ran out "
                        f"of memory or were stopped. Trying them once more with {few} worker(s)…"
                    )
                    ex.shutdown(wait=False, cancel_futures=True)
                    os.environ["SASPRO_FINALIZE_CV2_THREADS"] = str(max(1, (os.cpu_count() or 8) // few))
                    ex = _make_executor(few)
                    for j in redo:
                        f = ex.submit(_finalize_write_job, j)
                        fut_info[f] = j[0]
                        fut_job[f] = j
                        pending.add(f)
                    last_completion = _time.monotonic()

                done, pending = wait(pending, timeout=0.5, return_when=FIRST_COMPLETED)

                if not done:
                    if stall_timeout > 0 and (_time.monotonic() - last_completion) > stall_timeout:
                        self.progress_update.emit(
                            f"⏱️ Finalize stalled: nothing completed in {stall_timeout}s. "
                            f"Treating {len(pending)} unfinished frame(s) as alignment failures."
                        )
                        for f in pending:
                            f.cancel()
                            stuck_path = str(fut_info.get(f, "") or "")
                            # Mark it failed exactly as a frame that never
                            # solved: no output was written, so it must not be
                            # counted as valid, and the .sasd must not hand out
                            # a transform for a frame that has no aligned file.
                            if stuck_path:
                                self.alignment_matrices[os.path.normpath(stuck_path)] = None
                                self.progress_update.emit(
                                    f"⏭️ Skipping {os.path.basename(stuck_path)} — "
                                    f"finalize did not complete, not writing output."
                                )
                            self._increment_progress()   # keep the bar able to reach total
                        pending = set()
                    continue

                last_completion = _time.monotonic()
                for fut in done:
                    _job = fut_job.pop(fut, None)
                    try:
                        orig_path, out_path, msg, success, drizzle = fut.result()
                        _no_memory = (not success) and drizzle == _NO_MEMORY
                    except Exception as e:
                        orig_path, out_path, success, drizzle = str(fut_info.get(fut, "")), "", False, None
                        msg = f"⚠️ Finalize worker crashed on {os.path.basename(orig_path)}: {e}"
                        _no_memory = isinstance(e, BrokenExecutor) or _is_memory_error(e)
                        if _mem_retried or not _no_memory:
                            # As for a stalled frame above: nothing was written.
                            self.alignment_matrices[os.path.normpath(orig_path)] = None

                    if _no_memory:
                        if not _mem_retried and _job is not None:
                            _set_aside.append(_job)
                            continue
                        self._frames_no_memory.add(os.path.normpath(orig_path))

                    if msg:
                        for line in (msg.splitlines() or [msg]):
                            self.progress_update.emit(line)

                    if success:
                        ok += 1
                        k = os.path.normpath(orig_path)
                        self.file_key_to_current_path[k] = out_path

                        if isinstance(drizzle, tuple) and len(drizzle) == 2:
                            kind, M = drizzle
                            try:
                                if kind == "affine" and M is not None:
                                    self.drizzle_xforms[k] = ("affine", np.asarray(M, np.float64).reshape(2, 3))
                                elif kind == "homography" and M is not None:
                                    self.drizzle_xforms[k] = ("homography", np.asarray(M, np.float64).reshape(3, 3))
                                elif isinstance(M, dict):
                                    # poly3 / poly4 with the polynomial itself:
                                    # drizzle places the original pixels with it
                                    self.drizzle_xforms[k] = (str(kind), M)
                                else:
                                    # No matrix and no polynomial. This used to
                                    # store the accumulated affine as KIND
                                    # affine, and drizzle then placed the raw
                                    # pixels of a poly3 / poly4 frame with it:
                                    # the polynomial was dropped without a word
                                    # and corner stars came out doubled. The
                                    # kind is kept, so drizzle deposits the
                                    # registered frame; the affine rides along
                                    # only for auto crop and the dither analysis.
                                    A_fallback = self.alignment_matrices.get(k)
                                    if str(kind) in ("affine", "similarity", "homography"):
                                        if A_fallback is not None:
                                            self.drizzle_xforms[k] = ("affine", np.asarray(A_fallback, np.float64).reshape(2, 3))
                                    elif A_fallback is not None:
                                        self.drizzle_xforms[k] = (str(kind), {"affine": np.asarray(A_fallback, np.float64).reshape(2, 3)})
                                    else:
                                        self.drizzle_xforms[k] = (str(kind), None)
                            except Exception as _dz_err:
                                self.progress_update.emit(f"⚠️ Could not store drizzle transform for {os.path.basename(orig_path)}: {_dz_err}")
                    self._increment_progress()
        finally:
            # Never wait here: a wedged worker would block shutdown just as it
            # blocked as_completed(), re-freezing the UI at the same point.
            try:
                ex.shutdown(wait=False, cancel_futures=True)
            except Exception:
                pass
            try: shutil.rmtree(tmpdir, ignore_errors=True)
            except Exception as e:
                import logging
                logging.debug(f"Exception suppressed: {type(e).__name__}: {e}")
            gc.collect()

        # ── Mark the registration reference in its own aligned copy ─────────
        # SAS_REF answers "which of these aligned frames was the reference?"
        # for anything that is later handed the folder and nothing else —
        # chiefly "Skip Registration and Integrate", which needs the reference
        # to anchor MFDeconv masks, the autocrop base and the displayed frame.
        # It had a reader in stacking_suite and no writer anywhere, so the
        # lookup never once fired; this is that missing half.
        #
        # Without it the only header-level fallback is "the frame whose SASDZ
        # transform is identity", which cannot work for a poly/TPS model (those
        # stamp a kind but no matrix) or when drizzle stamping is off entirely.
        # In those cases the reader is reduced to re-deriving the reference
        # from pixels — a full preview decode of every frame. One boolean card
        # on one file removes that.
        try:
            _ref_src = self.reference if isinstance(self.reference, str) else None
            if _ref_src and _ref_src != "__ACTIVE_VIEW__":
                _ref_out = self.file_key_to_current_path.get(os.path.normpath(_ref_src))
                if _ref_out and os.path.exists(_ref_out):
                    with fits.open(_ref_out, mode="update", memmap=False) as _hdul:
                        _hdul[0].header["SAS_REF"] = (
                            True, "Registration reference frame")
                        _hdul.flush()
                    self.progress_update.emit(
                        f"📌 Marked {os.path.basename(_ref_out)} as the "
                        f"registration reference (SAS_REF)."
                    )
        except Exception as e:
            # Best-effort: a frame we could not stamp just falls back to the
            # pixel-based recovery, exactly as before.
            self.progress_update.emit(f"⚠️ Could not stamp SAS_REF: {e}")

        try:
            sasd_path = os.path.join(self.output_directory, "alignment_transforms.sasd")
            self._save_alignment_transforms_sasd(sasd_path)
            self.progress_update.emit("✅ Transform file saved as alignment_transforms.sasd")
        except Exception as e:
            self.progress_update.emit(f"⚠️ Failed to save alignment_transforms.sasd: {e}")

    def _save_alignment_transforms_sasd(self, out_path: str):
        """
        SASD v2.1 format:

            REF_SHAPE: <H>, <W>
            REF_PATH: <reference path or __ACTIVE_VIEW__>
            MODEL: mixed               # informative; real model is per file

            FILE: <abs path to *_n.fit>
            KIND: affine|homography|tps
            MATRIX:
            a, b, tx
            c, d, ty

            FILE: <next>
            KIND: homography
            MATRIX:
            h00, h01, h02
            h10, h11, h12
            h20, h21, h22

        Blank line between blocks.
        """
        # reference geometry + path
        try:
            Href, Wref = self.reference_image_2d.shape[:2]
        except Exception:
            Href, Wref = 0, 0
        ref_path = self.reference if isinstance(self.reference, str) else "__ACTIVE_VIEW__"

        with open(out_path, "w", encoding="utf-8") as f:
            f.write(f"REF_SHAPE: {int(Href)}, {int(Wref)}\n")
            f.write(f"REF_PATH: {ref_path}\n")
            f.write("MODEL: mixed\n\n")

            # prefer model-aware drizzle_xforms; fall back to affine stack if missing
            for orig_key in self.original_files:
                k = os.path.normpath(orig_key)
                kind = None
                M = None

                if isinstance(getattr(self, "drizzle_xforms", None), dict) and k in self.drizzle_xforms:
                    kind, M = self.drizzle_xforms[k]
                else:
                    # fallback: affine-only (2x3) from accumulated alignment_matrices
                    M_raw = self.alignment_matrices.get(k)
                    if M_raw is None:
                        f.write(f"FILE: {k}\n")
                        f.write("KIND: affine\n")
                        f.write("MATRIX:\nUNSUPPORTED\n\n")
                        continue
                    M_aff = np.asarray(M_raw, dtype=np.float32)
                    kind, M = "affine", M_aff

                f.write(f"FILE: {k}\n")
                f.write(f"KIND: {kind}\n")
                f.write("MATRIX:\n")

                _fmt = lambda x: f"{float(x):.16g}"

                if kind == "homography" and M is not None:
                    try:
                        H = np.asarray(M, np.float64).reshape(3, 3)
                        f.write(f"{_fmt(H[0,0])}, {_fmt(H[0,1])}, {_fmt(H[0,2])}\n")
                        f.write(f"{_fmt(H[1,0])}, {_fmt(H[1,1])}, {_fmt(H[1,2])}\n")
                        f.write(f"{_fmt(H[2,0])}, {_fmt(H[2,1])}, {_fmt(H[2,2])}\n\n")
                    except Exception:
                        f.write("UNSUPPORTED\n\n")
                elif kind in ("affine", "similarity") and M is not None:
                    try:
                        A = np.asarray(M, np.float64).reshape(2, 3)
                        f.write(f"{_fmt(A[0,0])}, {_fmt(A[0,1])}, {_fmt(A[0,2])}\n")
                        f.write(f"{_fmt(A[1,0])}, {_fmt(A[1,1])}, {_fmt(A[1,2])}\n\n")
                    except Exception:
                        f.write("UNSUPPORTED\n\n")
                else:
                    # A polynomial (or an unknown kind) has no matrix. The base
                    # affine is written for the tools that only need a frame's
                    # offset; the polynomial follows in POLY lines, and that is
                    # what drizzle places the original pixels with.
                    from setiastro.saspro import drizzle_poly as _dzp
                    M_raw = _dzp.affine_of(M)
                    if M_raw is None:
                        M_raw = self.alignment_matrices.get(k)
                    _wrote = False
                    if M_raw is not None:
                        try:
                            A = np.asarray(M_raw, np.float64).reshape(2, 3)
                            f.write(f"# base affine from refinement\n")
                            f.write(f"{_fmt(A[0,0])}, {_fmt(A[0,1])}, {_fmt(A[0,2])}\n")
                            f.write(f"{_fmt(A[1,0])}, {_fmt(A[1,1])}, {_fmt(A[1,2])}\n")
                            _wrote = True
                        except Exception:
                            _wrote = False
                    if not _wrote:
                        f.write("UNSUPPORTED\n")
                    for _ln in _dzp.sasd_lines(M):
                        f.write(_ln + "\n")
                    f.write("\n")

def _center_crop_params(Href, Wref, Hsrc, Wsrc, scale=1.10):
    # crop box centered in reference, sized ~ source*scale, but clamped to ref
    h = min(int(round(Hsrc * scale)), Href)
    w = min(int(round(Wsrc * scale)), Wref)
    y0 = max(0, (Href - h) // 2)
    x0 = max(0, (Wref - w) // 2)
    return y0, x0, h, w

def _crop(img, y0, x0, h, w):
    return img[y0:y0+h, x0:x0+w]

def _compose_with_ref_translation_affine(A_2x3, x0, y0):
    # A_full = T @ A  (homog), then take 2x3 back
    A = np.asarray(A_2x3, dtype=np.float64).reshape(2,3)
    A3 = np.vstack([A, [0,0,1]])
    T  = np.array([[1,0,x0],[0,1,y0],[0,0,1]], dtype=np.float64)
    return (T @ A3)[0:2,:]

def _compose_with_ref_translation_homography(H_3x3, x0, y0):
    H = np.asarray(H_3x3, dtype=np.float64).reshape(3,3)
    T = np.array([[1,0,x0],[0,1,y0],[0,0,1]], dtype=np.float64)
    return T @ H


# ---------------------------------------------------------------------
# WCS-based registration thread (plate-solve based, optional stellar refine)
# ---------------------------------------------------------------------
# Lives alongside StarRegistrationThread (which is astroalign-only). The dialog
# dispatches to this thread when the Advanced panel's Method combo is set to
# "WCS" or "WCS → Stellar refine". The literal implementation is what the user
# asked for: iterate targets, call the SAME wcs_reproject_align helper that
# the StellarAlignmentDialog's single-shot WCS button already uses. No new
# alignment code — just a loop over frames with signalling + file I/O to match
# StarRegistrationThread's interface so the dialog can swap one for the other
# transparently (same signals, same file_key_to_current_path mapping, so view
# routing and the completion dialog work unchanged).
#
# "WCS → Stellar" additionally runs a single astroalign.find_transform step on
# the already-reprojected result against the reference, then a cv2.warpAffine
# with the correction. That's the same two-pass pattern Stellar Alignment's
# "wcs_stellar" method uses, done per-frame here.
class WCSRegistrationThread(QThread):
    progress_update = pyqtSignal(str)
    registration_complete = pyqtSignal(bool, str)
    progress_step = pyqtSignal(int, int)

    def __init__(self, reference_image_path_or_view, files_to_align,
                 output_directory, method: str = "wcs",
                 parent_window=None, align_prefs: dict | None = None):
        """
        reference_image_path_or_view: path string OR "__ACTIVE_VIEW__".
        method: "wcs" (reproject only) or "wcs_stellar" (reproject + astroalign refine).
        """
        super().__init__()
        self.reference = reference_image_path_or_view
        self.parent_window = parent_window
        self._cancel_event = (getattr(parent_window, "_cancel_event", None)
                              if parent_window is not None else None)
        self.original_files = [os.path.normpath(f) for f in files_to_align]
        self.files_to_align = self.original_files.copy()
        self.output_directory = os.path.normpath(output_directory)
        self.method = (method or "wcs").strip().lower()
        if self.method not in ("wcs", "wcs_stellar"):
            self.method = "wcs"
        self.align_prefs = align_prefs or _align_prefs(QSettings())
        # Same bookkeeping StarRegistrationThread exposes so the dialog's
        # _route_view_outputs_to_docs() can match aligned outputs back to
        # view-sourced inputs without caring which thread class produced them.
        self.file_key_to_current_path = {f: f for f in self.original_files}
        self.drizzle_xforms = {}
        self._done = 0
        self._total = len(self.original_files)
        # Why a run failed, for the dialog to offer a fix ("ref_no_wcs").
        self.failure_kind = None

    def _is_cancelled(self) -> bool:
        try:
            return bool(self._cancel_event is not None and self._cancel_event.is_set())
        except Exception:
            return False

    def _load_ref(self) -> tuple[np.ndarray | None, "object | None"]:
        """
        Return (ref_image, ref_header) for the chosen reference. For a
        view-sourced reference the header comes from the live doc via
        _doc_header_or_wcs — which tries original_header FIRST but also
        falls back to the 'wcs_header' key SASpro commonly stores for a
        plate-solved view. Views previously surfaced as "no plate solve"
        here when the full FITS header wasn't in the metadata dict but a
        parsed WCS string was.
        """
        if isinstance(self.reference, str) and self.reference == "__ACTIVE_VIEW__":
            doc = _active_doc_from_parent(self.parent_window)
            img = _doc_image(doc)
            hdr = _doc_header_or_wcs(doc)
            return img, hdr
        try:
            img, hdr, _, _ = load_image(self.reference)
            return img, hdr
        except Exception:
            return None, None

    def _out_path_for(self, orig_path: str) -> str:
        """
        Mirror _finalize_write_job's output-naming convention (<base>_n_r.fit)
        so a view spill coming out of this thread lands at the same place the
        stellar-path output would, and the dialog's view-routing lookup keys
        on paths identically.
        """
        base = os.path.basename(orig_path)
        name, _ = os.path.splitext(base)
        if name.endswith("_n"):
            name = name[:-2]
        if not name.endswith("_n_r"):
            name += "_n_r"
        return os.path.join(self.output_directory, f"{name}.fit")

    def _stellar_refine(self, aligned: np.ndarray, ref2d: np.ndarray) -> np.ndarray:
        """
        One-shot astroalign correction on an already-reprojected result.
        Reuses the same library (and tuning knobs) the stellar path uses —
        no new algorithm invented. Returns the refined image, or the input
        unchanged if the correction can't be found (we'd rather keep the
        WCS result than drop the frame).
        """
        try:
            from setiastro.saspro import astroalign as aa
            src_gray = (np.mean(aligned, axis=2) if aligned.ndim == 3
                        else aligned).astype(np.float32)
            src_gray = np.ascontiguousarray(src_gray)
            ref_gray = np.ascontiguousarray(ref2d.astype(np.float32))
            det_sigma = float(self.align_prefs.get("det_sigma", 12.0))
            minarea   = int(self.align_prefs.get("minarea", 10))
            tform, _ = aa.find_transform(
                src_gray, ref_gray,
                detection_sigma=det_sigma, min_area=minarea,
            )
            M = np.asarray(tform.params, dtype=np.float64)[:2, :]
            H, W = ref2d.shape[:2]
            _LANCZOS = _warp_hi_interp()
            _LINEAR  = cv2.INTER_LINEAR
            # Route the WCS→Stellar refine warp through _warp_antiring too
            # — raw Lanczos here was a second, overlooked ring-exposure path
            # that bypassed the anti-ring guard entirely. One batched HWC
            # call so the star mask is max-across-channels.
            def _wa(ch, flags):
                return cv2.warpAffine(
                    ch, M, (W, H), flags=flags,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=0.0,
                )
            if aligned.ndim == 2:
                return _warp_antiring(lambda: _wa(aligned, _LANCZOS),
                                      lambda: _wa(aligned, _LINEAR))
            if aligned.shape[2] <= 4:
                _aligned = (aligned if aligned.flags['C_CONTIGUOUS']
                            else np.ascontiguousarray(aligned))
                return _warp_antiring(lambda: _wa(_aligned, _LANCZOS),
                                      lambda: _wa(_aligned, _LINEAR))
            return _warp_hwc_antiring(
                aligned.shape[2],
                lambda c: _wa(np.ascontiguousarray(aligned[..., c]), _LANCZOS),
                lambda c: _wa(np.ascontiguousarray(aligned[..., c]), _LINEAR),
            )
        except Exception as e:
            self.progress_update.emit(
                f"⚠ Stellar refine skipped (keeping WCS result): {e}"
            )
            return aligned

    def run(self):
        try:
            ref_img, ref_hdr = self._load_ref()
            if ref_img is None:
                self.registration_complete.emit(
                    False, "WCS registration: reference image failed to load.")
                return
            ref_wcs = _wcs_from_header(ref_hdr)
            if ref_wcs is None:
                self.failure_kind = "ref_no_wcs"
                self.registration_complete.emit(
                    False, "WCS registration: reference image has no usable "
                           "plate solve. Plate-solve it first.")
                return

            H, W = ref_img.shape[:2]
            ref2d = (np.mean(ref_img, axis=2) if ref_img.ndim == 3
                     else ref_img).astype(np.float32, copy=False)

            self._total = len(self.original_files)
            self._done = 0
            self.progress_step.emit(self._done, self._total)
            self.progress_update.emit(
                f"WCS registration started — method={self.method}, "
                f"{self._total} frames."
            )

            os.makedirs(self.output_directory, exist_ok=True)

            n_ok = 0
            n_fail = 0
            n_no_wcs = 0

            for orig in self.original_files:
                if self._is_cancelled():
                    self.registration_complete.emit(False, "Cancelled by user.")
                    return
                k = os.path.normpath(orig)
                base = os.path.basename(orig)
                try:
                    img, hdr, _, _ = load_image(orig)
                    if img is None:
                        self.progress_update.emit(f"⚠ {base}: failed to load; skipping.")
                        n_fail += 1
                        self._done += 1
                        self.progress_step.emit(self._done, self._total)
                        continue

                    tgt_wcs = _wcs_from_header(hdr)
                    if tgt_wcs is None:
                        self.progress_update.emit(
                            f"⚠ {base}: no usable WCS; skipping (plate-solve it first)."
                        )
                        n_no_wcs += 1
                        self._done += 1
                        self.progress_step.emit(self._done, self._total)
                        continue

                    self.progress_update.emit(f"WCS reproject: {base}…")
                    aligned = wcs_reproject_align(
                        img, tgt_wcs, ref_wcs, (H, W),
                        tile=512,
                        progress_cb=None,
                        log=lambda s: None,
                    )

                    if self.method == "wcs_stellar":
                        self.progress_update.emit(f"Stellar refine: {base}…")
                        aligned = self._stellar_refine(aligned, ref2d)

                    # Write out matching _finalize_write_job's naming scheme
                    # so downstream (view routing, drizzle sidecars) sees a
                    # path shaped like the stellar path would have produced.
                    out_path = self._out_path_for(orig)
                    out_hdr = hdr.copy() if isinstance(hdr, Header) else Header()
                    # Record which method produced this frame for later audit.
                    try:
                        out_hdr["SASREGMD"] = (self.method.upper(),
                                               "SASpro registration method")
                    except Exception:
                        pass
                    # Colour goes out FITS-standard (C, H, W), the same
                    # layout legacy save_image gives the stellar path.
                    # Writing the in-memory (H, W, C) straight out made a
                    # 3 x W x H cube: SASpro's own agnostic loader coped,
                    # but the file was a 3-pixel-wide image to anything
                    # else (PixInsight, Siril, DS9), and the two
                    # registration methods disagreed on the layout of
                    # their own deliverable. astropy rewrites NAXIS* from
                    # the data, so the header needs no fixup here.
                    _out = np.asarray(aligned, dtype=np.float32)
                    if _out.ndim == 3:
                        _out = (_out[:, :, 0] if _out.shape[2] == 1
                                else np.ascontiguousarray(
                                    np.transpose(_out, (2, 0, 1))))
                    fits.PrimaryHDU(
                        data=_out,
                        header=out_hdr,
                    ).writeto(out_path, overwrite=True)

                    self.file_key_to_current_path[k] = out_path
                    n_ok += 1
                except Exception as e:
                    import traceback
                    self.progress_update.emit(f"⚠ {base}: {e}")
                    try:
                        print(traceback.format_exc())
                    except Exception:
                        pass
                    n_fail += 1

                self._done += 1
                self.progress_step.emit(self._done, self._total)

            parts = [f"WCS registration complete."]
            parts.append(f"{n_ok}/{self._total} frames written")
            if n_no_wcs:
                parts.append(f"{n_no_wcs} skipped (no WCS)")
            if n_fail:
                parts.append(f"{n_fail} failed")
            self.registration_complete.emit(True, " · ".join(parts) + ".")

        except Exception as e:
            self.registration_complete.emit(False, f"Error: {e}")


# ---------------------------------------------------------------------
# Optional simple batch UI (file-based) — no slots
# ---------------------------------------------------------------------
class StarRegistrationWindow(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.reference_image = None
        # One of:
        #   None                              — nothing selected yet
        #   "<path>"                          — a FITS/image file on disk
        #   "__VIEW__"                        — a chosen SASpro view
        #                                       (actual doc in self._reference_doc)
        #   "__ACTIVE_VIEW__" (deprecated)    — the live active view;
        #                                       kept as a sentinel the thread
        #                                       layer still understands for
        #                                       back-compat with callers that
        #                                       set it directly.
        self.reference_image_path = None
        # Set only when reference_image_path == "__VIEW__". The dialog spills
        # this doc's pixels to a temp FITS at start_registration time (so WCS
        # headers survive and the thread sees a plain file path), rather than
        # relying on "active view" at run-time, which would race with the user
        # clicking other views between selection and Start.
        self._reference_doc = None
        # Mixed-target list. Each entry is either a path (str) OR a dict
        # {"kind": "view", "doc": <doc>, "title": <display name>}. The dialog
        # keeps this shape; start_registration spills every view entry to a
        # temp FITS file (feeding the multiprocess workers the same way
        # file-path entries do) and the thread only ever sees paths.
        self.files_to_align: list = []
        # Scratch directory holding view-spill FITS files for one run. Set
        # in start_registration, torn down in registration_finished so a
        # cancelled or crashed run doesn't leak gigabytes of spill images.
        self._view_spill_dir: str | None = None
        # Per-run bookkeeping: {spill_input_path_normcased: {"doc": <doc>,
        # "title": <str>, "spill_path": <str>}}. Lets registration_finished
        # match each aligned output file back to the source doc so the
        # pixels can be pushed into it (or opened as a new doc) and the
        # on-disk output file deleted — no "final files" leak into user
        # folders from view-sourced targets.
        self._view_spill_by_input: dict[str, dict] = {}
        # Same idea for FILE targets that aren't FITS. The workers read with
        # fits.open, so a TIFF/PNG/XISF target can't reach them; it is
        # converted to a temp FITS in the same scratch dir. This records what
        # the aligned result has to be converted BACK to, so the user gets
        # their own format out: {spill_path_normcased: {"src_path", "stem",
        # "fmt", "bit_depth", "is_mono", "image_meta", "spill_path"}}.
        self._file_spill_by_input: dict[str, dict] = {}
        # BOTTOM-UP FITS targets of a Stellar run and their top-down temp
        # copies in the same scratch dir: {source_normcased: copy_path}.
        # Nothing is routed back -- the aligned output is already the file
        # the user wants -- but a reference that is one of them has to be
        # handed over as its copy too (start_registration).
        self._bottom_up_spill_for: dict[str, str] = {}
        # True while the current run's output_directory is the view-spill
        # scratch dir (no file targets at all). Lets registration_finished
        # drop the whole dir without worrying about user files.
        self._output_dir_is_scratch: bool = False
        self.output_directory = None
        self.thread = None
        # registration_finished has run for the current thread; its run() may
        # still be tidying up (see _registration_busy).
        self._run_reported = True
        self.parent_window = parent
        self.setWindowFlag(Qt.WindowType.Window, True)
        import platform
        if platform.system() == "Darwin":
            self.setWindowFlag(Qt.WindowType.Tool, True)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        #self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self.initUI()

        self._prog_timer = QTimer(self)
        self._prog_timer.setInterval(100)      # 10 Hz flush
        self._prog_timer.setSingleShot(True)
        self._prog_timer.timeout.connect(self._flush_progress)
        self._pending_prog = None
        self._in_progress_slot = False

    def initUI(self):
        self.setWindowTitle(self.tr("Star Registration"))
        self.setGeometry(200, 200, 600, 450)
        main_layout = QVBoxLayout(self)

        # Reference selection
        ref_layout = QHBoxLayout()
        self.ref_label = QLabel(self.tr("Reference Image:"))
        self.ref_path_label = QLabel(self.tr("No reference selected"))
        self.ref_path_label.setWordWrap(True)

        self.select_ref_view_button = QPushButton(self.tr("From View…"))
        self.select_ref_view_button.setToolTip(self.tr(
            "Pick an open image as the reference; every target is aligned onto its pixel grid. "
            "The active image is preselected in the list."
        ))
        self.select_ref_view_button.clicked.connect(self.select_reference_from_view)

        self.select_ref_file_button = QPushButton(self.tr("From File"))
        self.select_ref_file_button.setToolTip(self.tr(
            "Load the reference image from disk; every target is aligned onto its pixel grid."))
        self.select_ref_file_button.clicked.connect(self.select_reference_from_file)

        ref_layout.addWidget(self.ref_label)
        ref_layout.addWidget(self.ref_path_label)
        ref_layout.addWidget(self.select_ref_view_button)
        ref_layout.addWidget(self.select_ref_file_button)

        # File selection — plus "From Views" so the user can register images
        # that are open as documents in SASpro but have never been saved to
        # disk (a freshly stacked combination, a work-in-progress). Views
        # are spilled to temp FITS at start-registration time so the
        # downstream multiprocess workers can read them exactly like any
        # file-path target.
        file_selection_layout = QHBoxLayout()
        self.add_files_button = QPushButton(self.tr("Select Files"))
        self.add_files_button.setToolTip(self.tr(
            "Add image files to align (FITS, XISF, TIFF, PNG, JPG). The aligned copies are "
            "saved in the output folder."))
        self.add_files_button.clicked.connect(self.select_files_to_align)
        self.add_directory_button = QPushButton(self.tr("Select Directory"))
        self.add_directory_button.setToolTip(self.tr(
            "Add every image file in one folder. Subfolders are not searched."))
        self.add_directory_button.clicked.connect(self.select_directory_to_align)
        self.add_views_button = QPushButton(self.tr("From Views…"))
        self.add_views_button.setToolTip(self.tr(
            "Add open images as targets. Their current pixels are aligned (not the file on "
            "disk), and the result comes back into SASpro as set under View output. No files "
            "are left on disk."
        ))
        self.add_views_button.clicked.connect(self.select_views_to_align)
        file_selection_layout.addWidget(self.add_files_button)
        file_selection_layout.addWidget(self.add_directory_button)
        file_selection_layout.addWidget(self.add_views_button)

        # Tree of files + views to align. Column 0 is the display label,
        # column 1 is a tiny "Source" badge ("File" / "View") so the user
        # can tell at a glance which entries are open-doc targets.
        self.tree_widget = QTreeWidget()
        self.tree_widget.setColumnCount(2)
        self.tree_widget.setHeaderLabels([self.tr("Targets to Align"), self.tr("Source")])
        self.tree_widget.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.tree_widget.setToolTip(self.tr(
            "Images to align. Click, Ctrl-click or Shift-click rows to select them for Remove "
            "Selected. Hover a file to see its full path."))
        try:
            self.tree_widget.setColumnWidth(1, 60)
        except Exception:
            pass

        # A view's ⧉ tab dropped on the reference row does what From View…
        # does with that pick; dropped on the target list or From Views…, it
        # adds that view as From Views… would (a view already listed is
        # refused, as the chooser greys it out).
        from setiastro.saspro.view_drop import install_view_drop
        for _w in (self.ref_path_label, self.select_ref_view_button):
            install_view_drop(_w, lambda dv: self._use_reference_view(dv.proxy))
        for _w in (self.tree_widget, self.add_views_button):
            install_view_drop(_w, lambda dv: self._add_view_target(dv.proxy),
                              accept=lambda dv: not self._view_target_listed(dv.proxy))

        tree_buttons_layout = QHBoxLayout()
        self.remove_selected_button = QPushButton(self.tr("Remove Selected"))
        self.remove_selected_button.setToolTip(self.tr(
            "Remove the selected rows from the list. Files on disk are not touched."))
        self.remove_selected_button.clicked.connect(self.remove_selected_files)
        self.clear_tree_button = QPushButton(self.tr("Clear All"))
        self.clear_tree_button.setToolTip(self.tr(
            "Empty the target list. Files on disk are not touched."))
        self.clear_tree_button.clicked.connect(self.clear_tree)
        tree_buttons_layout.addWidget(self.remove_selected_button)
        tree_buttons_layout.addWidget(self.clear_tree_button)

        # Output directory. Required when there are FILE targets (the
        # aligned files land here). When every target is a view it becomes
        # optional — a per-run scratch dir takes its place and nothing is
        # written to a user folder.
        output_layout = QHBoxLayout()
        self.output_label = QLabel(self.tr("Output Directory:"))
        self.output_path_label = QLabel(self.tr("No directory selected"))
        self.output_path_label.setWordWrap(True)
        self.select_output_button = QPushButton(self.tr("Select Output Folder"))
        self.select_output_button.setToolTip(self.tr(
            "Folder for the aligned files. Needed only when the list has file targets; open "
            "images come back into SASpro instead."))
        self.select_output_button.clicked.connect(self.select_output_directory)
        output_layout.addWidget(self.output_label)
        output_layout.addWidget(self.output_path_label)
        output_layout.addWidget(self.select_output_button)

        # ---- Advanced alignment settings --------------------------------
        # Mirror the knobs the sibling Stellar Alignment dialog exposes, so
        # a Registration user can tune per-run without opening Stacking
        # Suite's prefs panel. Values are seeded from _align_prefs() (same
        # loader every other tool uses — stacking/align/* with legacy
        # align/* fallback), and get WRITTEN BACK to stacking/align/* on
        # Start so changes propagate to the rest of the suite — matching
        # Stellar Alignment's save-on-run behaviour. A small italic note
        # calls that out so a user editing here doesn't think it's dialog-
        # local.
        _prefs = _align_prefs(QSettings())

        self.advanced_group = QGroupBox(self.tr("Advanced — Alignment Settings"))
        self.advanced_group.setCheckable(True)
        self.advanced_group.setChecked(False)   # collapsed by default
        self.advanced_group.setToolTip(self.tr(
            "Tick to show and edit the alignment settings. The values are used whether or not "
            "this is ticked."))
        _adv = QFormLayout(self.advanced_group)
        _adv.setContentsMargins(10, 6, 10, 6)
        _adv.setVerticalSpacing(4)

        # Method — same three choices as Stellar Alignment, same persistence
        # key (stacking/align/method). Dispatches which thread runs:
        #   stellar       → StarRegistrationThread (astroalign, N-pass)
        #   wcs           → WCSRegistrationThread (reproject only)
        #   wcs_stellar   → WCSRegistrationThread (reproject + astroalign refine)
        # The two WCS methods require every target AND the reference to have
        # a valid plate solve in their FITS header — the thread refuses the
        # frame when WCS isn't there, and reports the skipped count in the
        # completion message.
        self.cmb_adv_method = QComboBox()
        self.cmb_adv_method.addItems([
            self.tr("Stellar (astroalign)"),
            self.tr("WCS (plate-solve reproject)"),
            self.tr("WCS → Stellar refine"),
        ])
        _saved_method = str(QSettings().value("stacking/align/method", "stellar")).lower()
        self.cmb_adv_method.setCurrentIndex(
            {"stellar": 0, "wcs": 1, "wcs_stellar": 2}.get(_saved_method, 0)
        )
        self.cmb_adv_method.setToolTip(self.tr(
            "How frames get aligned to the reference:\n"
            "  • Stellar: fast, uses detected stars (astroalign). No WCS needed.\n"
            "  • WCS: reprojects each frame via its own plate solve (SIP\n"
            "    preserved) onto the reference pixel grid. Requires every\n"
            "    frame + reference to be plate-solved.\n"
            "  • WCS → Stellar: WCS first for the coarse alignment, then one\n"
            "    astroalign correction pass on top. Best accuracy when WCS\n"
            "    is available but imperfect."
        ))
        _adv.addRow(self.tr("Method:"), self.cmb_adv_method)

        # Transform model — same wording and index order as Stellar
        # Alignment so a user who learned the names there isn't surprised.
        self.cmb_adv_model = QComboBox()
        self.cmb_adv_model.addItems([
            self.tr("Affine (fast)"),
            self.tr("Homography (projective)"),
            self.tr("Polynomial (order 3)"),
            self.tr("Polynomial (order 4)"),
        ])
        _MODEL_TO_IDX = {"affine": 0, "homography": 1, "poly3": 2, "poly4": 3}
        self.cmb_adv_model.setCurrentIndex(_MODEL_TO_IDX.get(_prefs["model"], 0))
        self.cmb_adv_model.setToolTip(self.tr(
            "Shape of the fitted transform. Affine (shift, rotation, scale, shear) suits almost "
            "every pair from one setup. Homography adds perspective (tilt). Polynomial 3/4 adds "
            "a curved fit for wide-field edge distortion."
        ))
        _adv.addRow(self.tr("Model:"), self.cmb_adv_model)

        self.sp_adv_downsample = QSpinBox()
        self.sp_adv_downsample.setRange(1, 8)
        self.sp_adv_downsample.setValue(int(_prefs["downsample"]))
        self.sp_adv_downsample.setToolTip(self.tr(
            "Downsample factor used ONLY for the solve step. Lower = finer\n"
            "grid, slower; higher = faster but less precise."
        ))
        _adv.addRow(self.tr("Solve downsample:"), self.sp_adv_downsample)

        self.sp_adv_detsigma = QDoubleSpinBox()
        self.sp_adv_detsigma.setRange(1.0, 200.0)
        self.sp_adv_detsigma.setDecimals(1)
        self.sp_adv_detsigma.setSingleStep(1.0)
        self.sp_adv_detsigma.setValue(float(_prefs["det_sigma"]))
        self.sp_adv_detsigma.setToolTip(self.tr(
            "Star detection threshold (σ above background). Lower = more\n"
            "stars (may include noise). Higher = only bright stars."
        ))
        _adv.addRow(self.tr("Detection threshold (σ):"), self.sp_adv_detsigma)

        self.sp_adv_limitstars = QSpinBox()
        self.sp_adv_limitstars.setRange(50, 5000)
        self.sp_adv_limitstars.setSingleStep(50)
        self.sp_adv_limitstars.setValue(int(_prefs["limit_stars"]))
        self.sp_adv_limitstars.setToolTip(self.tr(
            "Hard cap on stars used for matching per frame. 500 is enough\n"
            "for most fields; crowded fields may benefit from more."
        ))
        _adv.addRow(self.tr("Max stars (limit):"), self.sp_adv_limitstars)

        self.sp_adv_minarea = QSpinBox()
        self.sp_adv_minarea.setRange(1, 100)
        self.sp_adv_minarea.setValue(int(_prefs["minarea"]))
        self.sp_adv_minarea.setToolTip(self.tr(
            "Minimum connected-pixel area for a star detection. Smaller\n"
            "numbers include faint/undersampled stars; larger numbers\n"
            "reject noise and hot pixels."
        ))
        _adv.addRow(self.tr("Min area (px):"), self.sp_adv_minarea)

        self.sp_adv_minfwhm = QDoubleSpinBox()
        self.sp_adv_minfwhm.setRange(0.1, 10.0)
        self.sp_adv_minfwhm.setDecimals(2)
        self.sp_adv_minfwhm.setSingleStep(0.1)
        self.sp_adv_minfwhm.setValue(float(_prefs["min_fwhm"]))
        self.sp_adv_minfwhm.setToolTip(self.tr(
            "Reject detections narrower than this FWHM — filters out\n"
            "hot pixels and cosmic ray hits that imitate point sources."
        ))
        _adv.addRow(self.tr("Min FWHM (px):"), self.sp_adv_minfwhm)

        self.sp_adv_maxellip = QDoubleSpinBox()
        self.sp_adv_maxellip.setRange(0.0, 1.0)
        self.sp_adv_maxellip.setDecimals(2)
        self.sp_adv_maxellip.setSingleStep(0.05)
        self.sp_adv_maxellip.setValue(float(_prefs["max_ellipticity"]))
        self.sp_adv_maxellip.setToolTip(self.tr(
            "Reject detections more elliptical than this (1 - b/a).\n"
            "Lower = strict (rejects slightly trailed stars); 0.6 is a\n"
            "forgiving default that keeps most real stars."
        ))
        _adv.addRow(self.tr("Max ellipticity:"), self.sp_adv_maxellip)

        self.sp_adv_hreproj = QDoubleSpinBox()
        self.sp_adv_hreproj.setRange(0.1, 10.0)
        self.sp_adv_hreproj.setDecimals(2)
        self.sp_adv_hreproj.setSingleStep(0.1)
        self.sp_adv_hreproj.setValue(float(_prefs["h_reproj"]))
        self.sp_adv_hreproj.setToolTip(self.tr(
            "Match tolerance in pixels: a star farther than this from the fitted position is "
            "ignored as a bad match. Used by every model. Default 3; raise for large, soft stars."
        ))
        _adv.addRow(self.tr("RANSAC reproj (px):"), self.sp_adv_hreproj)

        self.sp_adv_timeout = QSpinBox()
        self.sp_adv_timeout.setRange(30, 3600)
        self.sp_adv_timeout.setSingleStep(30)
        self.sp_adv_timeout.setValue(int(_prefs["timeout_per_job_sec"]))
        self.sp_adv_timeout.setSuffix(" s")
        self.sp_adv_timeout.setToolTip(self.tr(
            "Stall watchdog. If no frame finishes within this time, the\n"
            "unfinished frames are abandoned and marked as alignment\n"
            "failures so the run can finish. While frames are being\n"
            "matched they first get one more try with fresh workers.\n"
            "This is not a per-frame limit: a slow frame is fine as long\n"
            "as others keep completing. Raise for very large frames\n"
            "(6000+ px wide) or crowded fields."
        ))
        _adv.addRow(self.tr("Stall timeout:"), self.sp_adv_timeout)

        # Warp interpolation kernel — the final full-res resample pass.
        # Shared QSettings key `stacking/align/kernel` is read/written by
        # BOTH this dropdown and the Stacking Suite settings dropdown, so a
        # user's choice follows them around. See `_warp_hi_interp()` for
        # the resolution order (QSettings → env var → "lanczos").
        self.cmb_adv_kernel = QComboBox()
        self.cmb_adv_kernel.addItems([
            self.tr("Lanczos4 (sharpest; rings on bright stars)"),
            self.tr("Bicubic / Mitchell (less ringy; recommended)"),
            self.tr("Bilinear (softest; no ringing)"),
        ])
        _KERNEL_TO_IDX = {"lanczos": 0, "cubic": 1, "linear": 2}
        self.cmb_adv_kernel.setCurrentIndex(
            _KERNEL_TO_IDX.get(str(_prefs.get("kernel", "lanczos")).lower(), 0)
        )
        self.cmb_adv_kernel.setToolTip(self.tr(
            "Resampling kernel used for the final full-resolution warp.\n"
            " • Lanczos4: sharpest; its negative lobes cause dark halos\n"
            "   around bright narrowband stars (what the anti-ring guard\n"
            "   is there to catch).\n"
            " • Bicubic / Mitchell: shorter negative lobes — noticeably\n"
            "   less ringy, slightly softer on well-aligned frames.\n"
            "   Recommended if dark rings persist despite the anti-ring\n"
            "   guard (OSC narrowband data in particular).\n"
            " • Bilinear: no sharpening and no ringing at all; the softest\n"
            "   result. Keep for ring-sensitive diagnostics only."
        ))
        _adv.addRow(self.tr("Warp interpolation:"), self.cmb_adv_kernel)

        # Alignment workers — shared with the Stacking Suite settings page via
        # `stacking/align/workers`, the same way the kernel dropdown above is
        # shared. 0 shows as "Auto" and the hint beside it says what Auto
        # currently resolves to, so the number on screen is always the number
        # the solve pass will use. The Optimize... button is the same one the
        # settings page carries.
        try:
            from setiastro.saspro.stacking_tune_dialog import (
                make_align_workers_row as _mk_workers_row,
            )

            def _reg_frame_shape():
                """Reference frame size, for the optimizer's default."""
                for _a in ("ref_small_full", "reference_image"):
                    _v = getattr(self, _a, None)
                    if _v is not None and getattr(_v, "shape", None):
                        return int(_v.shape[0]), int(_v.shape[1])
                return 3000, 4000

            _w_row, self.sp_adv_workers = _mk_workers_row(
                self, frame_shape_provider=_reg_frame_shape)
            if _w_row is not None:
                _adv.addRow(self.tr("Alignment workers:"), _w_row)
        except Exception:
            self.sp_adv_workers = None

        # Trial Detect — same spirit as the Stellar Alignment dialog's but
        # adapted to Registration's N-target model: runs sep detection with
        # the CURRENT Detection σ against the REFERENCE and the FIRST target
        # (file or view), so the user can dial σ in before kicking off a
        # long batch run. If either count is way off (0, or tens of
        # thousands), the colour-coded label makes it obvious — same taxonomy
        # of warnings Stellar Alignment uses so the UX is consistent.
        _trial_row = QHBoxLayout()
        self.btn_trial_detect = QPushButton(self.tr("🔍 Trial Detect"))
        self.btn_trial_detect.setFixedHeight(26)
        self.btn_trial_detect.setToolTip(self.tr(
            "Run star detection on both the reference and the FIRST target "
            "with the current Detection σ, and report how many stars were "
            "found in each. A quick way to sanity-check σ before starting "
            "a long batch run."
        ))
        self.btn_trial_detect.clicked.connect(self._run_trial_detect)
        self._lbl_trial_result = QLabel("")
        self._lbl_trial_result.setStyleSheet("color:#888;font-size:10px;")
        self._lbl_trial_result.setWordWrap(True)
        _trial_row.addWidget(self.btn_trial_detect)
        _trial_row.addWidget(self._lbl_trial_result, 1)
        _adv.addRow("", _trial_row)

        # Reset-to-defaults + stacking-suite share note
        _adv_btn_row = QHBoxLayout()
        self.btn_adv_reset = QPushButton(self.tr("Reset to Stacking Suite Defaults"))
        self.btn_adv_reset.setToolTip(self.tr(
            "Re-read the Stacking Suite's current alignment settings and\n"
            "load them into these fields. Does NOT save — Start Registration\n"
            "is what persists any further edits back to Stacking Suite."
        ))
        self.btn_adv_reset.clicked.connect(self._adv_reload_defaults)
        _adv_btn_row.addWidget(self.btn_adv_reset)
        _adv_btn_row.addStretch(1)
        _adv.addRow("", _adv_btn_row)

        _adv_note = QLabel(self.tr(
            "ℹ  These settings are shared with Stacking Suite and the Stellar "
            "Alignment dialog. Starting Registration also saves changes back."
        ))
        _adv_note.setStyleSheet("color:#888;font-size:10px;font-style:italic;")
        _adv_note.setWordWrap(True)
        _adv.addRow("", _adv_note)

        # Each row label carries its control's tooltip too.
        for _w in (self.cmb_adv_method, self.cmb_adv_model, self.sp_adv_downsample,
                   self.sp_adv_detsigma, self.sp_adv_limitstars, self.sp_adv_minarea,
                   self.sp_adv_minfwhm, self.sp_adv_maxellip, self.sp_adv_hreproj,
                   self.sp_adv_timeout, self.cmb_adv_kernel):
            _lab = _adv.labelForField(_w)
            if _lab is not None:
                _lab.setToolTip(_w.toolTip())

        # The RANSAC tolerance is used by every model (the solve's homography
        # and similarity fits and the refine's affine fits alike), so it is
        # enabled with the other Stellar knobs below, as in Stellar Alignment.

        # Enable/disable the stellar-only knobs based on Method. For a pure
        # WCS run none of the astroalign tuning applies, so grey those out
        # instead of letting the user tweak values that will be ignored.
        # For "WCS → Stellar refine", det_sigma + minarea DO apply (the refine
        # step uses them), so those stay enabled.
        _STELLAR_ONLY_WIDGETS = (
            self.cmb_adv_model, self.sp_adv_downsample,
            self.sp_adv_limitstars, self.sp_adv_minfwhm,
            self.sp_adv_maxellip, self.sp_adv_hreproj,
            self.sp_adv_timeout,
        )
        _STELLAR_REFINE_WIDGETS = (self.sp_adv_detsigma, self.sp_adv_minarea)

        def _adv_toggle_method():
            idx = self.cmb_adv_method.currentIndex()
            uses_stellar_tuning = (idx == 0)  # Stellar only
            uses_refine_tuning  = (idx == 2)  # WCS → Stellar
            for w in _STELLAR_ONLY_WIDGETS:
                w.setEnabled(uses_stellar_tuning)
                try:
                    lab = _adv.labelForField(w)
                    if lab is not None:
                        lab.setEnabled(uses_stellar_tuning)
                except Exception:
                    pass
            # det_sigma + minarea stay active for Stellar OR WCS→Stellar.
            for w in _STELLAR_REFINE_WIDGETS:
                enabled = uses_stellar_tuning or uses_refine_tuning
                w.setEnabled(enabled)
                try:
                    lab = _adv.labelForField(w)
                    if lab is not None:
                        lab.setEnabled(enabled)
                except Exception:
                    pass
        _adv_toggle_method()
        self.cmb_adv_method.currentIndexChanged.connect(lambda _ : _adv_toggle_method())

        # Collapse the group when unchecked so it visually gets out of the
        # way. Qt's checkable QGroupBox already disables child widgets on
        # uncheck; we hide them too so the dialog shrinks.
        def _adv_toggle_visible(checked: bool):
            for i in range(_adv.rowCount()):
                lab_item = _adv.itemAt(i, QFormLayout.ItemRole.LabelRole)
                fld_item = _adv.itemAt(i, QFormLayout.ItemRole.FieldRole)
                for it in (lab_item, fld_item):
                    if it is None:
                        continue
                    w = it.widget()
                    lay = it.layout()
                    if w is not None:
                        w.setVisible(checked)
                    elif lay is not None:
                        for j in range(lay.count()):
                            sw = lay.itemAt(j).widget()
                            if sw is not None:
                                sw.setVisible(checked)
        _adv_toggle_visible(False)
        self.advanced_group.toggled.connect(_adv_toggle_visible)

        # View-output mode — only meaningful when at least one view target is
        # on the list. Overwrite replaces the source view's pixels in place
        # (fast, no new document clutter); New view opens the aligned result
        # as a fresh document (keeps the original intact for comparison). The
        # group is shown or hidden by _refresh_view_output_group as the user
        # adds/removes view targets, so it never appears for pure file runs.
        self.view_output_group = QGroupBox(self.tr("View output (how aligned views are returned to SASpro)"))
        _vo_lay = QHBoxLayout(self.view_output_group)
        self.radio_view_overwrite = QRadioButton(self.tr("Overwrite source view"))
        self.radio_view_newdoc    = QRadioButton(self.tr("Open as new view"))
        self.radio_view_overwrite.setChecked(True)
        self.radio_view_overwrite.setToolTip(self.tr(
            "Replace the source view's pixels with the aligned result.\n"
            "Fast and in-place — the original view is modified. Use when\n"
            "you don't need the pre-aligned pixels any more."
        ))
        self.radio_view_newdoc.setToolTip(self.tr(
            "Open the aligned result as a new view, leaving the original\n"
            "untouched. Use when you want to compare before/after or keep\n"
            "the pre-aligned version around."
        ))
        _vo_lay.addWidget(self.radio_view_overwrite)
        _vo_lay.addWidget(self.radio_view_newdoc)
        _vo_lay.addStretch(1)
        # Hidden until a view target is added.
        self.view_output_group.setVisible(False)

        #sasprogress + start
        self.progress_label = QLabel(self.tr("Status: Waiting…"))
        self.progress_label.setStyleSheet("color: blue; font-weight: bold;")

        self.start_button = QPushButton(self.tr("Start Registration"))
        self.start_button.setStyleSheet("font-weight: bold; font-size: 14px;")
        self.start_button.setToolTip(self.tr(
            "Align every target to the reference. Aligned files go to the output folder; "
            "aligned open images come back into SASpro."))
        self.start_button.clicked.connect(self.start_registration)

        # Add to layout
        main_layout.addLayout(ref_layout)
        main_layout.addLayout(file_selection_layout)
        main_layout.addWidget(self.tree_widget)
        main_layout.addLayout(tree_buttons_layout)
        main_layout.addLayout(output_layout)
        main_layout.addWidget(self.advanced_group)
        main_layout.addWidget(self.view_output_group)
        start_row = QHBoxLayout()
        start_row.addWidget(self.start_button, 1)
        self.btn_reset = make_reset_button(self)
        self.btn_reset.clicked.connect(self._reset_to_factory)
        start_row.addWidget(self.btn_reset)
        main_layout.addWidget(self.progress_label)
        main_layout.addLayout(start_row)
        # Grip + help: their own row at the bottom
        from setiastro.saspro.shortcuts import ShortcutGrip
        grip_row = QHBoxLayout()
        grip_row.setContentsMargins(0, 0, 0, 0)
        grip_row.addWidget(ShortcutGrip("star_register", self))
        grip_row.addStretch(1)
        grip_row.addWidget(make_help_button("star_registration", self))
        main_layout.addLayout(grip_row)

    def _enqueue_progress(self, message: str) -> None:
        # Save only the latest message; start the coalescing timer
        self._pending_prog = str(message) if message is not None else ""
        if not self._prog_timer.isActive():
            self._prog_timer.start()

    def _flush_progress(self) -> None:
        if self._pending_prog is None:
            return
        # Hard non-reentrancy guard — don’t let update trigger itself
        if self._in_progress_slot:
            return
        self._in_progress_slot = True
        try:
            self.progress_label.setText(self.tr("Status: {0}").format(self._pending_prog))
        finally:
            self._in_progress_slot = False
            self._pending_prog = None


    # Reference selection (no slots)
    def select_reference_from_view(self):
        """
        Pop a single-select chooser listing every open view and let the
        user pick which one is the reference. Replaces the former "From
        Active View" shortcut: more explicit, and avoids the subtle bug
        where the user clicks the button, switches to a different view to
        inspect a target, then presses Start — "Active View" would resolve
        to whatever happened to be active at Start, not what they intended.

        The chosen doc is remembered on self._reference_doc so a run-time
        active-view switch can't change what gets registered against.
        """
        docs = self._enumerate_open_docs()
        docs = [(t, d) for (t, d) in docs if _doc_image(d) is not None]
        if not docs:
            # Offer File > Open; with an image open, show this picker again.
            opened = _prompt_open_images(self, self.tr("Star Registration"))
            if opened:
                return self.select_reference_from_view()
            if opened is None:
                from setiastro.saspro.widgets.action_prompt import offer_open_image
                offer_open_image(self, self.tr("No Views"))
            return

        dlg = QDialog(self)
        dlg.setWindowTitle(self.tr("Pick Reference View"))
        dlg.setMinimumWidth(360)
        lay = QVBoxLayout(dlg)
        _hint = QLabel(self.tr("Select the reference view (every target is aligned to this one). "
                               "Double-click a view to pick it at once."))
        _hint.setWordWrap(True)
        lay.addWidget(_hint)
        lst = QListWidget(dlg)
        lst.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        # Pre-select the currently-active view when possible so a quick OK
        # with no clicking reproduces the old "From Active View" behaviour.
        active = _active_doc_from_parent(self.parent_window)
        pre_row = 0
        for i, (title, doc) in enumerate(docs):
            item = QListWidgetItem(title + (self.tr("  (active)") if doc is active else ""))
            item.setData(Qt.ItemDataRole.UserRole, doc)
            lst.addItem(item)
            if doc is active:
                pre_row = i
        lst.setCurrentRow(pre_row)
        lay.addWidget(lst)

        btns = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            parent=dlg,
        )
        btns.accepted.connect(dlg.accept)
        btns.rejected.connect(dlg.reject)
        lay.addWidget(btns)
        # Double-click = pick + OK, matches typical QListWidget UX.
        lst.itemDoubleClicked.connect(lambda _: dlg.accept())

        if dlg.exec() != QDialog.DialogCode.Accepted:
            return

        it = lst.currentItem()
        if it is None:
            return
        doc = it.data(Qt.ItemDataRole.UserRole)
        if doc is None:
            return
        self._use_reference_view(doc)

    def _use_reference_view(self, doc):
        """Make an open view the reference: what From View… does with the
        pick, and what a view's ⧉ tab dropped on the reference row does."""
        title = _fmt_doc_title(doc)
        self.reference_image_path = "__VIEW__"
        self._reference_doc = doc
        self.ref_path_label.setText(self.tr("View: {0}").format(title))

    def select_reference_from_file(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, self.tr("Select Reference Image"), "",
            "Images (*.png *.jpg *.jpeg *.tif *.tiff *.fits *.fit *.xisf);;All Files (*)"
        )
        if file_path:
            self.reference_image_path = file_path
            self._reference_doc = None  # file supersedes any prior view pick
            self.ref_path_label.setText(os.path.basename(file_path))

    # File selection
    def _add_file_entry(self, file_path: str) -> bool:
        """Append a file-path target to the tree if not already present.
        Returns True if a new row was added."""
        # Dedup against the string paths currently in the list; view entries
        # are dicts and never match a file-path lookup.
        for existing in self.files_to_align:
            if isinstance(existing, str) and existing == file_path:
                return False
        self.files_to_align.append(file_path)
        item = QTreeWidgetItem([os.path.basename(file_path), self.tr("File")])
        item.setToolTip(0, file_path)
        self.tree_widget.addTopLevelItem(item)
        self._refresh_view_output_group()
        return True

    def _has_view_targets(self) -> bool:
        return any(isinstance(e, dict) and e.get("kind") == "view"
                   for e in self.files_to_align)

    def _has_file_targets(self) -> bool:
        return any(isinstance(e, str) for e in self.files_to_align)

    def _refresh_view_output_group(self):
        """
        Show the View-output radios only when at least one view target is
        on the list — pure file runs don't need the extra UI and seeing it
        with no bearing on the run would be confusing.
        """
        try:
            self.view_output_group.setVisible(self._has_view_targets())
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Advanced alignment settings
    # ------------------------------------------------------------------
    _ADV_IDX_TO_MODEL = ("affine", "homography", "poly3", "poly4")
    _ADV_IDX_TO_KERNEL = ("lanczos", "cubic", "linear")

    def _collect_align_prefs(self) -> dict:
        """
        Snapshot the Advanced panel into the dict shape that
        StarRegistrationThread (and _align_prefs) expects. Values returned
        here are also what gets written back to QSettings on Start, so this
        is the one place that defines "what the UI is currently set to."
        """
        return {
            "model":       self._ADV_IDX_TO_MODEL[self.cmb_adv_model.currentIndex()],
            "max_cp":      250,  # unused by registration; keep key for schema parity
            "downsample":  int(self.sp_adv_downsample.value()),
            "h_reproj":    float(self.sp_adv_hreproj.value()),
            "det_sigma":   float(self.sp_adv_detsigma.value()),
            "limit_stars": int(self.sp_adv_limitstars.value()),
            "minarea":     int(self.sp_adv_minarea.value()),
            "timeout_per_job_sec": int(self.sp_adv_timeout.value()),
            "min_fwhm":        float(self.sp_adv_minfwhm.value()),
            "max_ellipticity": float(self.sp_adv_maxellip.value()),
            # Warp interpolation kernel — written to the shared QSettings key
            # `stacking/align/kernel` so the Stacking Suite settings dropdown
            # sees the same value.
            "kernel": self._ADV_IDX_TO_KERNEL[
                max(0, min(self.cmb_adv_kernel.currentIndex(),
                           len(self._ADV_IDX_TO_KERNEL) - 1))
            ],
        }

    def _adv_reload_defaults(self):
        """
        Repopulate the Advanced fields from whatever _align_prefs() reads
        off QSettings right now. Used by the Reset button and when the
        dialog opens. Also re-reads the Method key (stacking/align/method)
        and refreshes the enabled-fields gating accordingly.
        """
        self._adv_load_prefs(QSettings())

    def _adv_load_prefs(self, settings):
        """Fill the Advanced fields from `settings` (via _align_prefs)."""
        p = _align_prefs(settings)
        _MODEL_TO_IDX = {"affine": 0, "homography": 1, "poly3": 2, "poly4": 3}
        self.cmb_adv_model.setCurrentIndex(_MODEL_TO_IDX.get(p["model"], 0))
        self.sp_adv_downsample.setValue(int(p["downsample"]))
        self.sp_adv_hreproj.setValue(float(p["h_reproj"]))
        self.sp_adv_detsigma.setValue(float(p["det_sigma"]))
        self.sp_adv_limitstars.setValue(int(p["limit_stars"]))
        self.sp_adv_minarea.setValue(int(p["minarea"]))
        self.sp_adv_timeout.setValue(int(p["timeout_per_job_sec"]))
        self.sp_adv_minfwhm.setValue(float(p["min_fwhm"]))
        self.sp_adv_maxellip.setValue(float(p["max_ellipticity"]))
        _saved_method = str(settings.value("stacking/align/method", "stellar")).lower()
        self.cmb_adv_method.setCurrentIndex(
            {"stellar": 0, "wcs": 1, "wcs_stellar": 2}.get(_saved_method, 0)
        )
        _KERNEL_TO_IDX = {"lanczos": 0, "cubic": 1, "linear": 2}
        self.cmb_adv_kernel.setCurrentIndex(
            _KERNEL_TO_IDX.get(str(p.get("kernel", "lanczos")).lower(), 0)
        )

    def _reset_to_factory(self):
        """Every setting back to its built-in default: the Advanced fields to
        what _align_prefs reads with nothing saved, workers to Auto, view
        output to Overwrite. The reference, targets and output folder are left
        alone, and so is whether Advanced is expanded. Like any Advanced edit
        the values reach the shared Stacking Suite keys on Start; the workers
        box saves itself on change, as it always does."""
        t = self.thread
        try:
            if t is not None and t.isRunning():
                return
        except RuntimeError:
            pass
        self._adv_load_prefs(_NoSavedSettings())
        if getattr(self, "sp_adv_workers", None) is not None:
            self.sp_adv_workers.setValue(0)         # 0 = Auto
        self.radio_view_overwrite.setChecked(True)

    _ADV_IDX_TO_METHOD = ("stellar", "wcs", "wcs_stellar")

    def _current_method(self) -> str:
        idx = self.cmb_adv_method.currentIndex()
        return self._ADV_IDX_TO_METHOD[idx] if 0 <= idx < 3 else "stellar"

    def _save_align_prefs(self, prefs: dict) -> None:
        """
        Write the Advanced panel back to QSettings under stacking/align/*
        — same keys the Stellar Alignment dialog and Stacking Suite use.
        Called on Start so Registration edits propagate to the rest of the
        suite (matches Stellar Alignment's save-on-run).

        `stacking/align/kernel` is the one Stacking Suite's settings page
        also writes; `_warp_hi_interp()` reads it live on every warp so a
        change here takes effect without a restart.
        """
        s = QSettings()
        s.setValue("stacking/align/method",      self._current_method())
        s.setValue("stacking/align/model",       str(prefs["model"]))
        s.setValue("stacking/align/downsample",  int(prefs["downsample"]))
        s.setValue("stacking/align/h_reproj",    float(prefs["h_reproj"]))
        s.setValue("stacking/align/det_sigma",   float(prefs["det_sigma"]))
        s.setValue("stacking/align/limit_stars", int(prefs["limit_stars"]))
        s.setValue("stacking/align/minarea",     int(prefs["minarea"]))
        s.setValue("stacking/align/timeout_per_job_sec",
                   int(prefs["timeout_per_job_sec"]))
        s.setValue("stacking/align/min_fwhm",        float(prefs["min_fwhm"]))
        s.setValue("stacking/align/max_ellipticity", float(prefs["max_ellipticity"]))
        s.setValue(_WARP_KERNEL_SETTINGS_KEY,         str(prefs.get("kernel", "lanczos")))
        # Shared with the Stacking Suite settings page; 0 = Auto.
        _sp_w = getattr(self, "sp_adv_workers", None)
        if _sp_w is not None:
            try:
                from setiastro.saspro.stacking_worker_tune import (
                    KEY_WORKERS_MANUAL as _KW,
                )
            except Exception:
                _KW = "stacking/align/workers"
            s.setValue(_KW, int(_sp_w.value()))

    # ------------------------------------------------------------------
    # Trial detect
    # ------------------------------------------------------------------
    def _load_trial_image_from_reference(self) -> tuple[np.ndarray | None, str]:
        """
        Return (ref_image_2D_or_3D, label) for whatever reference the user
        currently has selected. Three branches, matching how
        start_registration resolves the reference:
          - "__VIEW__"        : chosen doc (self._reference_doc, pixels read live)
          - "__ACTIVE_VIEW__" : deprecated — resolves to the currently active doc
          - "<path>"          : a FITS/image file on disk
        """
        rp = self.reference_image_path
        if rp == "__VIEW__" and self._reference_doc is not None:
            img = _doc_image(self._reference_doc)
            title = _fmt_doc_title(self._reference_doc)
            return img, self.tr("Reference view ({0})").format(title)
        if rp == "__ACTIVE_VIEW__":
            img, _, _ = _get_image_from_active_view(self.parent_window)
            return img, self.tr("Reference (active view)")
        if isinstance(rp, str) and rp:
            try:
                img, _, _, _ = load_image(rp)
                return img, self.tr("Reference ({0})").format(os.path.basename(rp))
            except Exception:
                return None, self.tr("Reference")
        return None, self.tr("Reference")

    def _load_trial_image_from_first_target(self) -> tuple[np.ndarray | None, str]:
        """
        Return (target_image, label) for the FIRST target on the list.
        Views don't need spilling here — detection just needs numpy pixels
        and _doc_image gives us that directly. File entries get loaded via
        load_image, same as the thread would.
        """
        if not self.files_to_align:
            return None, self.tr("First target")

        first = self.files_to_align[0]
        if isinstance(first, dict) and first.get("kind") == "view":
            doc = first.get("doc")
            img = _doc_image(doc)
            title = first.get("title") or "view"
            return img, self.tr("First target ({0})").format(title)

        if isinstance(first, str):
            try:
                img, _, _, _ = load_image(first)
                return img, self.tr("First target ({0})").format(os.path.basename(first))
            except Exception:
                return None, self.tr("First target ({0})").format(os.path.basename(first))

        return None, self.tr("First target")

    def _run_trial_detect(self):
        """
        Run sep-based star detection on the reference and the first target
        with the CURRENT Advanced-panel σ, and show counts in the little
        label next to the button. The warning taxonomy (0 stars, very high
        counts, pixstack exhaustion) is copied from Stellar Alignment's
        trial detect so the two tools report problems the same way.

        Pure-WCS runs don't use star detection, so Trial Detect would be
        meaningless for them; return a short info note instead of running.
        """
        if self._current_method() == "wcs":
            self._lbl_trial_result.setStyleSheet("color:#888;font-size:10px;")
            self._lbl_trial_result.setText(self.tr(
                "Trial detect doesn't apply to pure WCS alignment "
                "(no stars are detected — reprojection uses the plate solve)."
            ))
            return

        import sep
        thresh = float(self.sp_adv_detsigma.value())

        self.btn_trial_detect.setEnabled(False)
        self._lbl_trial_result.setText(self.tr("Detecting…"))
        QApplication.processEvents()

        try:
            ref_img, ref_label = self._load_trial_image_from_reference()
            tgt_img, tgt_label = self._load_trial_image_from_first_target()
        except Exception as e:
            self._lbl_trial_result.setText(self.tr("⚠ Could not load images: {0}").format(e))
            self.btn_trial_detect.setEnabled(True)
            return

        if ref_img is None and tgt_img is None:
            self._lbl_trial_result.setText("")
            self.btn_trial_detect.setEnabled(True)
            if not self.reference_image_path:
                self._point_at_reference_buttons()
            else:
                self._point_at_target_buttons()
            return

        def _count_stars(img):
            if img is None:
                return None, None
            gray = (np.mean(img, axis=2).astype(np.float32)
                    if img.ndim == 3 else img.astype(np.float32))
            gray = np.ascontiguousarray(gray)
            try:
                sep.set_extract_pixstack(5000000)
                bkg = sep.Background(gray)
                objs = sep.extract(gray - bkg.back(),
                                   thresh * float(bkg.globalrms))
                return len(objs), None
            except Exception as e:
                err = str(e)
                if "pixel buffer full" in err or "pixstack" in err.lower():
                    return None, self.tr("too many pixels at σ={0:.1f} — raise threshold").format(thresh)
                return None, err

        def _fmt(label, n, err):
            if err:
                return f"⚠ {label}: {err}"
            if n is None:
                return f"{label}: —"
            if n == 0:
                return self.tr("⚠ {0}: 0 stars — lower threshold").format(label)
            if n > 50000:
                return self.tr("⚠ {0}: {1:,} (very high — raise threshold)").format(label, n)
            if n > 10000:
                return self.tr("⚠ {0}: {1:,} (high — consider raising threshold)").format(label, n)
            return self.tr("✓ {0}: {1:,} stars").format(label, n)

        ref_n, ref_err = _count_stars(ref_img)
        tgt_n, tgt_err = _count_stars(tgt_img)

        parts = []
        if ref_img is not None:
            parts.append(_fmt(ref_label, ref_n, ref_err))
        if tgt_img is not None:
            parts.append(_fmt(tgt_label, tgt_n, tgt_err))

        msg = "  |  ".join(parts) if parts else self.tr("(no images to test)")
        has_warning = "⚠" in msg
        self._lbl_trial_result.setStyleSheet(
            f"color:{'#ffc107' if has_warning else '#4caf50'};font-size:10px;"
        )
        self._lbl_trial_result.setText(msg)
        self.btn_trial_detect.setEnabled(True)

    def select_files_to_align(self):
        files, _ = QFileDialog.getOpenFileNames(
            self, self.tr("Select Files to Align"), "",
            "Images (*.png *.jpg *.jpeg *.tif *.tiff *.fits *.fit *.xisf);;All Files (*)"
        )
        if files:
            for file in files:
                self._add_file_entry(file)

    def select_directory_to_align(self):
        directory = QFileDialog.getExistingDirectory(self, self.tr("Select Directory"), "")
        if directory:
            exts = ('.png', '.jpg', '.jpeg', '.tif', '.tiff', '.fits', '.fit', '.xisf')
            new_files = [os.path.join(directory, f) for f in os.listdir(directory)
                         if f.lower().endswith(exts) and not is_appledouble(f)]
            for file in new_files:
                self._add_file_entry(file)

    def select_views_to_align(self):
        """
        Pop a chooser listing every open document and add the user's picks
        as view-targets. The view's CURRENT pixels are what gets aligned —
        this reads the live doc, not whatever file the doc may have been
        loaded from, so a stacked combination that hasn't been saved to
        disk aligns correctly.

        Uses parent._list_open_docs when available, falling back to the
        same MDI-scraping helper the Stellar Alignment dialog already uses
        (_list_open_docs_fallback), so the same set of views appears here
        as in the sibling tools.
        """
        docs = self._enumerate_open_docs()
        # Filter to docs that actually have image data to align — a doc
        # with doc.image is None is useless as a target and showing it in
        # the chooser just invites confusion.
        docs = [(t, d) for (t, d) in docs if _doc_image(d) is not None]
        if not docs:
            # Offer File > Open; with images open, show this picker again.
            opened = _prompt_open_images(self, self.tr("Star Registration"))
            if opened:
                return self.select_views_to_align()
            if opened is None:
                QMessageBox.information(
                    self, self.tr("No Views"),
                    self.tr("No open image has pixel data to align.\n\n"
                            "Open the images first (File > Open, or drag files onto SASpro), "
                            "then click From Views… again.")
                )
            return

        # Dedup against views already on the list — matching by doc identity,
        # not by title (two docs can share a title; the user still means two
        # distinct inputs).
        already = {id(e["doc"]) for e in self.files_to_align
                   if isinstance(e, dict) and e.get("kind") == "view"}

        # Build the chooser dialog. QListWidget with multi-select is enough
        # here; a tree would be overkill for a flat list of docs.
        dlg = QDialog(self)
        dlg.setWindowTitle(self.tr("Add Views as Alignment Targets"))
        dlg.setMinimumWidth(360)
        lay = QVBoxLayout(dlg)
        _hint = QLabel(self.tr("Select the open views to add as targets. "
                               "Ctrl-click or Shift-click to select several."))
        _hint.setWordWrap(True)
        lay.addWidget(_hint)
        lst = QListWidget(dlg)
        lst.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        for title, doc in docs:
            item = QListWidgetItem(title + (self.tr(" (already added)") if id(doc) in already else ""))
            # Stash the doc on the item so we don't have to re-match by title.
            item.setData(Qt.ItemDataRole.UserRole, doc)
            if id(doc) in already:
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsSelectable
                              & ~Qt.ItemFlag.ItemIsEnabled)
            lst.addItem(item)
        lay.addWidget(lst)
        btns = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            parent=dlg,
        )
        btns.accepted.connect(dlg.accept)
        btns.rejected.connect(dlg.reject)
        lay.addWidget(btns)

        if dlg.exec() != QDialog.DialogCode.Accepted:
            return

        for item in lst.selectedItems():
            doc = item.data(Qt.ItemDataRole.UserRole)
            if doc is None or id(doc) in already:
                continue
            self._add_view_target(doc)
        self._refresh_view_output_group()

    def _view_target_listed(self, doc) -> bool:
        """True if this doc is already a view target (matched by identity)."""
        return any(isinstance(e, dict) and e.get("kind") == "view" and e.get("doc") is doc
                   for e in self.files_to_align)

    def _add_view_target(self, doc) -> bool:
        """Append an open view as a target: what From Views… does with each
        pick, and what a view's ⧉ tab dropped on the target list does.
        Returns True if a new row was added."""
        if doc is None or self._view_target_listed(doc):
            return False
        title = _fmt_doc_title(doc)
        self.files_to_align.append({
            "kind": "view",
            "doc": doc,
            "title": title,
        })
        # Row label shows the view name, column 1 is a "View" badge so
        # mixed lists (files + views) stay unambiguous at a glance.
        tree_item = QTreeWidgetItem([title, self.tr("View")])
        tree_item.setToolTip(0, self.tr("Open view: {0} "
                                        "(pixels taken from the live doc at run time)").format(title))
        self.tree_widget.addTopLevelItem(tree_item)
        self._refresh_view_output_group()
        return True

    def _enumerate_open_docs(self) -> list[tuple[str, object]]:
        """
        Return [(title, doc), ...] for every open view the host exposes.
        Prefers parent._list_open_docs (used by other SASpro tools) and
        falls back to walking the MDI area — same two-tier pattern as
        _list_open_docs_fallback.
        """
        pw = self.parent_window
        for attr in ("_list_open_docs", "list_open_docs"):
            fn = getattr(pw, attr, None)
            if callable(fn):
                try:
                    out = fn()
                    if out:
                        return [(str(t), d) for (t, d) in out]
                except Exception:
                    pass
        return _list_open_docs_fallback(pw)

    # Manage tree
    def remove_selected_files(self):
        """
        Remove highlighted rows. Rows are matched to backing entries by the
        tree's visual index (not by text) so files and views with similar
        display names, or two files with the same basename in different
        folders, remove the correct entry.
        """
        selected_items = self.tree_widget.selectedItems()
        # Collect indices first so popping doesn't shift later indices
        indices = sorted(
            {self.tree_widget.indexOfTopLevelItem(it) for it in selected_items},
            reverse=True,
        )
        for idx in indices:
            if 0 <= idx < len(self.files_to_align):
                del self.files_to_align[idx]
            self.tree_widget.takeTopLevelItem(idx)
        self._refresh_view_output_group()

    def clear_tree(self):
        self.tree_widget.clear()
        self.files_to_align.clear()
        self._refresh_view_output_group()

    def select_output_directory(self):
        directory = QFileDialog.getExistingDirectory(self, self.tr("Select Output Directory"), "")
        if directory:
            self.output_directory = directory
            self.output_path_label.setText(directory)

    def _point_at_reference_buttons(self):
        point_at(self.select_ref_view_button, self.tr(
            "Choose the reference image first: click From View… to pick an open image, or "
            "From File to load one from disk."))

    def _point_at_target_buttons(self):
        point_at(self.add_files_button, self.tr(
            "Add the images to align: click Select Files or Select Directory, or From Views… "
            "for images open in SASpro."))

    # Start/finish
    def _registration_busy(self) -> bool:
        """True while this window's registration thread is running.

        Once registration_finished has run, the thread only has its own
        cleanup left (closing its worker pool, removing a temp folder), so
        wait for that rather than turn the user away.
        """
        t = getattr(self, "thread", None)
        try:
            if t is None or not t.isRunning():
                return False
            if self._run_reported:
                t.wait(10000)
                return t.isRunning()
        except RuntimeError:
            return False
        return True

    def closeEvent(self, event):
        # The thread reports back to this window and the window owns the temp
        # files it reads; closing mid-run deleted both under it.
        if self._registration_busy():
            event.ignore()
            QMessageBox.information(
                self, self.tr("Star Registration"),
                self.tr("Registration is still running. You can close this window "
                        "when it finishes."))
            return
        super().closeEvent(event)

    def start_registration(self):
        if self._registration_busy():
            return
        if not self.reference_image_path:
            self._point_at_reference_buttons()
            return
        if not self.files_to_align:
            self._point_at_target_buttons()
            return

        # Output directory is only REQUIRED when there are file targets —
        # those have to land somewhere the user can find them. A view-only
        # run routes everything back into SASpro documents, so the user
        # shouldn't have to pick a folder just to see nothing land in it.
        if self._has_file_targets() and not self.output_directory:
            point_at(self.select_output_button, self.tr(
                "Click Select Output Folder and choose where the aligned files are saved."))
            return

        # Resolve mixed file + view targets into a flat list of file paths
        # for the thread (which only speaks paths — see spill rationale on
        # self._view_spill_dir). Any view that fails to spill is skipped
        # with a user-visible message rather than silently dropped.
        try:
            resolved_paths = self._spill_views_and_resolve_paths()
        except Exception as e:
            QMessageBox.critical(
                self, self.tr("View Spill Failed"),
                self.tr("Could not prepare open views for registration:\n{0}").format(e)
            )
            self._cleanup_view_spill()
            return

        if not resolved_paths:
            QMessageBox.warning(
                self, self.tr("No Targets"),
                self.tr("After resolving views, no targets remained to align.")
            )
            self._cleanup_view_spill()
            return

        # Resolve a "__VIEW__" reference by spilling the chosen doc's pixels
        # to a FITS in the same per-run scratch dir the targets use. The
        # thread then sees a plain file path and loads WCS via load_image /
        # _wcs_from_header exactly as it would for a file reference. The
        # scratch dir is created on-demand if no target views exist yet.
        effective_reference = self.reference_image_path
        if effective_reference == "__VIEW__":
            if self._reference_doc is None:
                self._cleanup_view_spill()
                point_at(self.select_ref_view_button, self.tr(
                    "The reference view is no longer available. Click From View… and pick "
                    "the reference again."))
                return
            try:
                effective_reference = self._spill_reference_view()
            except Exception as e:
                QMessageBox.critical(
                    self, self.tr("Reference Spill Failed"),
                    self.tr("Could not prepare the reference view for registration:\n{0}").format(e)
                )
                self._cleanup_view_spill()
                return
        elif isinstance(effective_reference, str) and self._bottom_up_spill_for:
            # A reference that is also a BOTTOM-UP target goes over as the
            # same top-down copy (load_image reads both alike), so the thread
            # still recognises it among its targets and marks its output
            # SAS_REF.
            effective_reference = self._bottom_up_spill_for.get(
                os.path.normcase(os.path.normpath(effective_reference)),
                effective_reference)

        # Pick the output directory the thread will use. For a view-only
        # run we hand it the scratch dir — the aligned FITS land there,
        # registration_finished routes them into docs, then the whole
        # scratch dir is nuked. No files leak into user folders.
        if self.output_directory:
            effective_output_dir = self.output_directory
            self._output_dir_is_scratch = False
        else:
            # View-only run; scratch dir doubles as output dir.
            effective_output_dir = self._view_spill_dir
            self._output_dir_is_scratch = True

        # Snapshot the Advanced panel into an align_prefs dict and
        # persist it back to QSettings so other tools see the user's
        # choices (matches Stellar Alignment's save-on-run). The thread
        # gets the same dict directly, so a change here affects THIS run
        # even if QSettings somehow races.
        active_prefs = self._collect_align_prefs()
        try:
            self._save_align_prefs(active_prefs)
        except Exception as e:
            # Non-fatal — the run still has active_prefs in hand.
            self._enqueue_progress(self.tr("Note: couldn't persist alignment settings: {0}").format(e))

        self.progress_label.setText(self.tr("Status: Running…"))
        self.progress_label.setStyleSheet("color: green; font-weight: bold;")

        # Dispatch to the right thread for the chosen Method. Both threads
        # expose the same signals (progress_update / registration_complete /
        #sasprogress_step) and populate self.thread.file_key_to_current_path
        # with the same convention, so _route_view_outputs_to_docs,
        # _enqueue_progress and registration_finished are oblivious to
        # which one actually ran.
        method = self._current_method()
        if method in ("wcs", "wcs_stellar"):
            self.thread = WCSRegistrationThread(
                effective_reference,
                resolved_paths,
                effective_output_dir,
                method=method,
                parent_window=self.parent_window,
                align_prefs=active_prefs,
            )
        else:
            self.thread = StarRegistrationThread(
                effective_reference,
                resolved_paths,
                effective_output_dir,
                parent_window=self.parent_window,
                align_prefs=active_prefs,
            )
        self.thread.progress_update.connect(self._enqueue_progress)
        self.thread.registration_complete.connect(self.registration_finished)
        # Backstop: a run that ends without reporting must not leave Start dead.
        self.thread.finished.connect(self._on_thread_finished)
        self._run_reported = False
        self.start_button.setEnabled(False)
        self.thread.start()

    def update_progress(self, message):
        self.progress_label.setText(self.tr("Status: {0}").format(message))

    def _on_thread_finished(self):
        t = self.thread
        try:
            if t is not None and t.isRunning():
                return          # an older run's signal; a newer run is going
        except RuntimeError:
            pass
        self.start_button.setEnabled(True)

    def _aligned_target_count(self) -> tuple[int, int]:
        """(targets with an aligned output, targets) for the run that just
        reported. Same test as the Stellar thread's own summary: a target
        counts once its entry points at a file other than itself that exists.
        Both threads keep file_key_to_current_path that way."""
        t = self.thread
        files = list(getattr(t, "original_files", None) or [])
        mapping = dict(getattr(t, "file_key_to_current_path", None) or {})
        ok = 0
        for f in files:
            k = os.path.normpath(f)
            cur = mapping.get(k, k)
            if os.path.normpath(cur) != k and os.path.exists(cur):
                ok += 1
        return ok, len(files)

    def registration_finished(self, success, message):
        self._run_reported = True
        self.start_button.setEnabled(True)

        # The threads report a run as complete however many frames made it,
        # "Valid frames: 0/12" included. With nothing written that is a
        # failure, and saying so beats a green "complete" over an empty folder.
        if success:
            try:
                n_ok, n_all = self._aligned_target_count()
            except Exception:
                n_ok, n_all = 1, 1
            if n_all and n_ok == 0:
                success = False
                if isinstance(self.thread, WCSRegistrationThread):
                    message = self.tr(
                        "None of the {0} target(s) could be aligned to the reference, so "
                        "nothing was written. The WCS methods place each target by its "
                        "plate solution and skip targets that have none.").format(n_all)
                else:
                    message = self.tr(
                        "None of the {0} target(s) could be aligned to the reference, so "
                        "nothing was written. Check that the reference shows the same part "
                        "of the sky as the targets.").format(n_all)

        # On success, route any view-sourced aligned outputs back into
        # SASpro documents BEFORE cleaning the spill scratch. The user
        # explicitly asked for no "final files" to be left behind for
        # view-sourced targets; this is where that promise is kept.
        view_report = ""
        if success and self._view_spill_by_input:
            try:
                view_report = self._route_view_outputs_to_docs()
            except Exception as e:
                # Don't swallow — tell the user something went wrong,
                # but still clean up spills so disk isn't leaked.
                view_report = self.tr(
                    "\n\nAligned view routing FAILED: {0}\n"
                    "The aligned files remain in the output directory; "
                    "you can import them manually."
                ).format(e)

        # Same for non-FITS file targets: convert each aligned FITS back to
        # the format the user picked before the scratch dir goes away.
        file_report = ""
        if success and self._file_spill_by_input:
            try:
                file_report = self._route_file_outputs_to_source_format()
            except Exception as e:
                file_report = self.tr(
                    "\n\nWriting aligned results back in their source format "
                    "FAILED: {0}\nThe aligned FITS remain in the output "
                    "directory."
                ).format(e)

        # Clean up spill scratch + output-dir-is-scratch. If output_directory
        # was the scratch dir (view-only run) the aligned files live there
        # and we're about to delete them — but _route_view_outputs_to_docs
        # above has already consumed them into docs, so this is correct.
        self._cleanup_view_spill()

        full_msg = message + view_report + file_report
        color = "green" if success else "red"
        self.progress_label.setText(self.tr("Status: {0}").format(message))
        self.progress_label.setStyleSheet(f"color: {color}; font-weight: bold;")
        if success:
            QMessageBox.information(self, self.tr("Registration Complete"), full_msg)
        elif getattr(self.thread, "failure_kind", None) == "ref_no_wcs":
            self._offer_reference_plate_solve()
        else:
            QMessageBox.warning(self, self.tr("Registration Error"), full_msg)

    def _offer_reference_plate_solve(self):
        """A WCS method ran against a reference with no plate solution. Offer
        the fixes; each one that can starts the registration again."""
        is_view = self.reference_image_path == "__VIEW__" and self._reference_doc is not None
        choice = ask_action(
            self, self.tr("Reference Not Plate-Solved"),
            self.tr("The WCS methods place every image by its plate solution, and the "
                    "reference image has none."),
            [Action("solve", self.tr("Plate Solve and Retry"), "recommended",
                    self.tr("Solves the reference view with the Plate Solver, then starts the "
                            "registration again.") if is_view else
                    self.tr("Opens the reference file in SASpro, solves it there with the Plate "
                            "Solver and starts the registration again against it. The file on "
                            "disk is not changed.")),
             Action("stellar", self.tr("Register by Stars Instead"), "neutral",
                    self.tr("Switches Method to Stellar (star matching, no plate solution "
                            "needed) and starts the registration again.")),
             Action("open", self.tr("Open the Plate Solver"), "advanced",
                    self.tr("Opens the Plate Solver window, to pick the solver and its "
                            "settings yourself."))],
            icon="info")
        if choice == "open":
            _trigger_main_action(self, "act_plate_solve")
            return
        if choice not in ("solve", "stellar"):
            return
        # The failed run's thread is about to be replaced: let it finish first
        # (a QThread dropped while still running takes the app down).
        old = getattr(self, "thread", None)
        if isinstance(old, QThread) and old.isRunning():
            old.wait(10000)
        if choice == "stellar":
            self.cmb_adv_method.setCurrentIndex(0)
            self.start_registration()
            return

        from setiastro.saspro.plate_solution_check import _main_window_of
        from setiastro.saspro.plate_solver import plate_solve_doc_inplace
        main = _main_window_of(self)
        doc = self._reference_doc if is_view else None
        if doc is None:
            dm = getattr(main, "docman", None) or getattr(main, "doc_manager", None)
            try:
                if dm is None:
                    raise IOError(self.tr("No document manager is available."))
                doc = dm.open_path(self.reference_image_path)
            except Exception as e:
                QMessageBox.warning(self, self.tr("Plate Solve Failed"),
                                    self.tr("Could not open the reference file:\n\n{0}").format(e))
                return
        self.progress_label.setText(self.tr("Status: Plate solving the reference…"))
        QApplication.processEvents()
        try:
            ok, res = plate_solve_doc_inplace(main or self, doc, QSettings())
        except Exception as e:
            ok, res = False, str(e)
        if not ok:
            self.progress_label.setText(self.tr("Status: Plate solve failed."))
            QMessageBox.warning(self, self.tr("Plate Solve Failed"),
                                self.tr("The Plate Solver could not solve the reference "
                                        "image:\n\n{0}").format(res))
            return
        if not is_view:
            self.reference_image_path = "__VIEW__"
            self._reference_doc = doc
            self.ref_path_label.setText(self.tr("View: {0}").format(_fmt_doc_title(doc)))
        self.start_registration()

    # ------------------------------------------------------------------
    # View-target spill helpers
    # ------------------------------------------------------------------
    def _spill_views_and_resolve_paths(self) -> list[str]:
        """
        Walk self.files_to_align and return a flat list of FITS paths for
        the thread, which only speaks FITS. Two kinds of target need a
        temp file in a per-run scratch directory:

          * view entries  -> the live doc's pixels, so an unsaved stack
                             aligns correctly
          * non-FITS file entries (TIFF/PNG/JPEG/XISF) -> the workers open
                             inputs with fits.open, so these used to reach
                             them as "No SIMPLE card found" and be reported
                             as alignment failures, even though the Add
                             Files dialog offers those extensions

        FITS file entries pass through untouched, except for the Stellar
        method a FITS that load_image would flip (BOTTOM-UP): its workers
        read targets raw, so it gets a top-down temp copy, recorded in
        self._bottom_up_spill_for (source -> copy). See _write_top_down_copy.

        Also populates self._view_spill_by_input (spill path -> source doc)
        and self._file_spill_by_input (spill path -> what to convert the
        aligned result back to), so registration_finished can route view
        results into documents and write file results out in their own
        source format. No "final files" are left on the user's disk for
        view-sourced targets, and no stray FITS for non-FITS ones.
        """
        resolved: list[str] = []
        self._view_spill_by_input = {}
        self._file_spill_by_input = {}
        self._bottom_up_spill_for = {}
        view_entries = [e for e in self.files_to_align
                        if isinstance(e, dict) and e.get("kind") == "view"]
        convert_entries = [e for e in self.files_to_align
                           if isinstance(e, str) and not _is_worker_readable_fits(e)]

        if view_entries or convert_entries:
            # One scratch dir per run so cleanup is a single rmtree.
            self._view_spill_dir = tempfile.mkdtemp(prefix="sas_reg_views_")

        # The WCS methods read targets with load_image, which already turns
        # them top-down; only the Stellar workers read them raw.
        stellar = self._current_method() == "stellar"

        for entry in self.files_to_align:
            if isinstance(entry, str):
                if _is_worker_readable_fits(entry):
                    if stellar and _fits_loads_flipped(entry):
                        spilled = self._spill_bottom_up_fits(entry)
                        if spilled:
                            resolved.append(spilled)
                    else:
                        resolved.append(entry)
                else:
                    spilled = self._spill_file_to_fits(entry)
                    if spilled:
                        resolved.append(spilled)
                continue
            if not (isinstance(entry, dict) and entry.get("kind") == "view"):
                # Unknown shape — skip and warn instead of crashing the run.
                self._enqueue_progress(self.tr("Skipping unknown target entry: {0!r}").format(entry))
                continue

            doc = entry.get("doc")
            img = _doc_image(doc)
            if img is None:
                self._enqueue_progress(
                    self.tr("View '{0}' has no image data; skipping.").format(entry.get('title', '?'))
                )
                continue

            # Sanitise the display name into a filesystem-safe basename.
            # Multiple views sharing a title get a numeric suffix so writes
            # don't trample each other.
            safe = _safe_filename_base(entry.get("title") or "view")
            idx = 0
            while True:
                candidate = os.path.join(
                    self._view_spill_dir,
                    f"{safe}.fits" if idx == 0 else f"{safe}_{idx}.fits",
                )
                if not os.path.exists(candidate):
                    break
                idx += 1

            try:
                _write_view_to_fits(doc, img, candidate)
            except Exception as e:
                self._enqueue_progress(
                    self.tr("Failed to spill view '{0}' to temp FITS: {1}; skipping.").format(entry.get('title', '?'), e)
                )
                continue

            # Record mapping so routing can find the doc for this aligned
            # output after the thread finishes. Key is normcased path (as
            # the thread also normalises its keys).
            key = os.path.normcase(os.path.normpath(candidate))
            self._view_spill_by_input[key] = {
                "doc": doc,
                "title": entry.get("title") or "view",
                "spill_path": candidate,
            }
            resolved.append(candidate)

        return resolved

    def _spill_bottom_up_fits(self, src_path: str) -> str | None:
        """Top-down temp copy of one BOTTOM-UP FITS target, for the Stellar
        workers. Returns its path, or None (with a note) to skip the target:
        registering it raw would match it upside down.

        Each copy gets its own subfolder and keeps the source's file name, so
        the aligned output is named exactly as it would have been.
        """
        base = os.path.basename(src_path)
        if self._view_spill_dir is None:
            self._view_spill_dir = tempfile.mkdtemp(prefix="sas_reg_views_")
        sub = os.path.join(self._view_spill_dir, f"bottom_up_{len(self._bottom_up_spill_for)}")
        candidate = os.path.join(sub, base)
        self.progress_label.setText(
            self.tr("Status: Preparing {0} (BOTTOM-UP FITS)…").format(base))
        self.progress_label.repaint()
        try:
            os.makedirs(sub, exist_ok=True)
            if not _write_top_down_copy(src_path, candidate):
                raise RuntimeError(self.tr("no image in the primary HDU"))
        except Exception as e:
            self._enqueue_progress(
                self.tr("Could not prepare '{0}' (a BOTTOM-UP FITS) for registration: "
                        "{1}; skipping.").format(base, e))
            return None
        self._bottom_up_spill_for[os.path.normcase(os.path.normpath(src_path))] = candidate
        return candidate

    def _spill_file_to_fits(self, src_path: str) -> str | None:
        """
        Convert one non-FITS target to a temp float32 FITS the workers can
        read, and remember what it has to become again afterwards.

        Reuses the scratch dir and the single rmtree the view spill already
        has. The conversion itself is load_image -> save_image, the same
        pair Batch Convert uses, so it inherits the correct FITS geometry
        (channels-first colour, NAXIS from the array) and full float32
        precision -- the registration solve should never see a quantised
        copy of the user's data.

        Returns the spill path, or None (with a user-visible note) if the
        source can't be read. A skipped target drops out of the run rather
        than failing it.
        """
        base = os.path.basename(src_path)
        try:
            loaded = load_image(src_path, return_metadata=True)
        except Exception as e:
            self._enqueue_progress(self.tr("Could not read '{0}': {1}; skipping.").format(base, e))
            return None

        img, hdr, bit_depth, is_mono = loaded[0], loaded[1], loaded[2], loaded[3]
        meta = loaded[4] if len(loaded) > 4 else {}
        if img is None:
            self._enqueue_progress(self.tr("Could not read '{0}'; skipping.").format(base))
            return None

        # Multiple inputs can share a stem across folders — suffix on collision,
        # the same way the view spill disambiguates duplicate titles.
        stem = _safe_filename_base(os.path.splitext(base)[0])
        idx = 0
        while True:
            candidate = os.path.join(
                self._view_spill_dir,
                f"{stem}.fits" if idx == 0 else f"{stem}_{idx}.fits",
            )
            if not os.path.exists(candidate):
                break
            idx += 1

        try:
            save_image(
                img_array=np.asarray(img, dtype=np.float32),
                filename=candidate,
                original_format="fits",
                bit_depth="32-bit floating point",
                # TIFF/XISF load as they are; a ROWORDER card copied in from
                # an earlier FITS must not flip the temp copy on reading.
                original_header=_top_down_header_for_spill(hdr),
                is_mono=bool(is_mono),
            )
        except Exception as e:
            self._enqueue_progress(
                self.tr("Could not prepare '{0}' for registration: {1}; skipping.").format(base, e)
            )
            return None

        self._file_spill_by_input[os.path.normcase(os.path.normpath(candidate))] = {
            "src_path": src_path,
            "stem": os.path.splitext(base)[0],
            # _normalize_format folds jpeg->jpg and tiff->tif, which is also
            # the extension save_image will put on the file, so one value
            # serves as both the format token and the output extension.
            "fmt": _normalize_format(os.path.splitext(src_path)[1]),
            "bit_depth": bit_depth,
            "is_mono": bool(is_mono),
            "image_meta": (meta or {}).get("xisf_meta"),
            "spill_path": candidate,
        }
        self._enqueue_progress(
            self.tr("Prepared '{0}' for registration (converted to temp FITS).").format(base)
        )
        return candidate

    def _route_file_outputs_to_source_format(self) -> str:
        """
        Write each spilled non-FITS target's aligned result back out in the
        format the user actually picked, and drop the intermediate FITS.

        Someone who adds .tif targets expects .tif results next to them, not
        a folder of FITS. Bit depth, mono-ness and (for XISF) the source
        metadata are carried through from the original load, so a 16-bit
        TIFF in gives a 16-bit TIFF out.

        Returns a short summary to append to the completion dialog.
        """
        if not self._file_spill_by_input:
            return ""

        key_to_out = {}
        try:
            key_to_out = dict(self.thread.file_key_to_current_path)
        except Exception:
            pass

        converted = failed = skipped = 0
        for norm_input, info in self._file_spill_by_input.items():
            base = os.path.basename(info["src_path"])

            out_path = key_to_out.get(os.path.normpath(info["spill_path"]))
            if out_path is None:
                for k, v in key_to_out.items():
                    if os.path.normcase(k) == norm_input:
                        out_path = v
                        break

            # Still pointing at its own input means alignment failed for it.
            if (not out_path) or os.path.normcase(os.path.normpath(out_path)) == norm_input:
                self._enqueue_progress(
                    self.tr("'{0}': alignment produced no output; nothing written.").format(base)
                )
                skipped += 1
                continue
            if not os.path.exists(out_path):
                self._enqueue_progress(
                    self.tr("'{0}': aligned output missing at {1}; skipping.").format(base, out_path)
                )
                skipped += 1
                continue

            fmt = info["fmt"] or "tif"
            final_path = os.path.join(
                os.path.dirname(out_path),
                os.path.splitext(os.path.basename(out_path))[0] + "." + fmt,
            )
            try:
                img, hdr, _bd, _mono = load_image(out_path)
                if img is None:
                    raise RuntimeError("aligned output could not be read back")
                save_image(
                    img_array=np.asarray(img, dtype=np.float32),
                    filename=final_path,
                    original_format=fmt,
                    bit_depth=info["bit_depth"],
                    original_header=hdr,
                    is_mono=info["is_mono"],
                    image_meta=info["image_meta"],
                )
            except Exception as e:
                self._enqueue_progress(
                    self.tr("'{0}': aligned, but writing it back as .{1} failed: {2}. "
                            "The aligned FITS was left at {3}.").format(base, fmt, e, out_path)
                )
                failed += 1
                continue

            converted += 1
            # Drop the intermediate FITS — the user asked for their own format.
            # Guarded in case save_image resolved to the same filename.
            if (os.path.normcase(os.path.normpath(final_path))
                    != os.path.normcase(os.path.normpath(out_path))):
                try:
                    os.remove(out_path)
                except Exception:
                    pass

        bits = []
        if converted:
            bits.append(self.tr("{0} target(s) written in their source format").format(converted))
        if failed:
            bits.append(self.tr("{0} left as aligned FITS (conversion failed)").format(failed))
        if skipped:
            bits.append(self.tr("{0} non-FITS target(s) skipped (no aligned output)").format(skipped))
        if not bits:
            return ""
        return "\n\n" + " · ".join(bits) + "."

    def _route_view_outputs_to_docs(self) -> str:
        """
        For every view-sourced target, read the aligned output written by
        the worker, push it back into the source doc (overwrite) or open
        it as a new doc, then delete the on-disk aligned file so nothing
        leaks into the user's output folder. Returns a short summary
        string to append to the completion dialog.
        """
        if not self._view_spill_by_input:
            return ""

        overwrite = bool(self.radio_view_overwrite.isChecked())
        mw = self.parent_window
        dm = (getattr(mw, "docman", None) or getattr(mw, "doc_manager", None)) if mw else None

        if not overwrite and dm is None:
            # Can't open a new doc — fall back to overwrite with a notice.
            self._enqueue_progress(self.tr(
                "Document manager unavailable — overwriting source views instead "
                "of opening new ones."
            ))
            overwrite = True

        # Build reverse lookup from the thread's file_key_to_current_path.
        # file_key_to_current_path maps "normpath(original_input)" ->
        # "aligned_output_path" (or the original if alignment failed).
        key_to_out = {}
        try:
            key_to_out = dict(self.thread.file_key_to_current_path)
        except Exception:
            pass

        pushed = 0
        failed = 0
        skipped = 0

        for norm_input, info in self._view_spill_by_input.items():
            doc = info["doc"]
            title = info["title"]
            spill_path = info["spill_path"]

            # The thread's keys are built with os.path.normpath without
            # normcase; match either form.
            out_path = key_to_out.get(os.path.normpath(spill_path))
            if out_path is None:
                # Case-insensitive fallback
                for k, v in key_to_out.items():
                    if os.path.normcase(k) == norm_input:
                        out_path = v
                        break

            # If the worker never wrote an output (alignment failed), the
            # file_key_to_current_path still points at the SPILL input.
            # Skip those — the source doc stays untouched.
            if (not out_path) or os.path.normcase(os.path.normpath(out_path)) == norm_input:
                self._enqueue_progress(
                    self.tr("View '{0}': alignment produced no output, source view unchanged.").format(title)
                )
                skipped += 1
                continue

            if not os.path.exists(out_path):
                self._enqueue_progress(
                    self.tr("View '{0}': aligned output missing at {1}; skipping.").format(title, out_path)
                )
                skipped += 1
                continue

            try:
                aligned_img, aligned_hdr = _read_aligned_fits(out_path)
            except Exception as e:
                self._enqueue_progress(
                    self.tr("View '{0}': failed to read aligned output: {1}").format(title, e)
                )
                failed += 1
                continue

            try:
                if overwrite:
                    _apply_aligned_to_doc(doc, aligned_img, aligned_hdr)
                else:
                    _open_aligned_as_new_doc(mw, dm, aligned_img, aligned_hdr,
                                             source_title=title)
                pushed += 1
            except Exception as e:
                self._enqueue_progress(
                    self.tr("View '{0}': failed to route aligned result into SASpro: {1}").format(title, e)
                )
                failed += 1
                continue

            # Delete the on-disk aligned file now that it's safely in a doc.
            # No "final files" linger for view-sourced targets. For a scratch
            # output_directory the whole dir gets rmtree'd shortly anyway;
            # the per-file unlink here matters for the mixed case where the
            # output_directory is a real user folder shared with file targets.
            try:
                os.remove(out_path)
            except Exception:
                pass

        bits = []
        if pushed:
            bits.append(self.tr("{0} view(s) overwritten").format(pushed) if overwrite
                        else self.tr("{0} view(s) opened as new doc").format(pushed))
        if failed:
            bits.append(self.tr("{0} view routing failure(s)").format(failed))
        if skipped:
            bits.append(self.tr("{0} view(s) skipped (no aligned output)").format(skipped))
        if not bits:
            return ""
        return "\n\n" + " · ".join(bits) + "."

    def _spill_reference_view(self) -> str:
        """
        Write the chosen reference doc's pixels to a FITS in the per-run
        view-spill scratch dir and return the path. Reuses
        _write_view_to_fits so WCS stored under 'wcs_header' / an
        attribute / etc. is preserved into the FITS header via
        _doc_header_or_wcs — the same resolver the WCS path uses to find
        plate solves on live views.

        If no scratch dir exists yet (view-only runs may spill the
        reference before any target views), create one on demand. The
        shared cleanup in _cleanup_view_spill drops this file along with
        the target spills.
        """
        doc = self._reference_doc
        if doc is None:
            raise RuntimeError("No reference view selected.")
        img = _doc_image(doc)
        if img is None:
            raise RuntimeError("Reference view has no image data.")

        if self._view_spill_dir is None:
            self._view_spill_dir = tempfile.mkdtemp(prefix="sas_reg_views_")

        safe = _safe_filename_base(_fmt_doc_title(doc) or "reference")
        # Prefix "_ref_" so it's trivially distinguishable from target spills
        # in the scratch dir during a crash-dump debug session, and so it
        # never collides with a target view that happens to share the title.
        idx = 0
        while True:
            candidate = os.path.join(
                self._view_spill_dir,
                f"_ref_{safe}.fits" if idx == 0 else f"_ref_{safe}_{idx}.fits",
            )
            if not os.path.exists(candidate):
                break
            idx += 1

        _write_view_to_fits(doc, img, candidate)
        return candidate

    def _cleanup_view_spill(self):
        """
        Remove the per-run spill scratch directory and reset trackers. The
        same directory holds both view spills and non-FITS file conversions,
        so one rmtree covers both. Safe to call multiple times and when no
        spill occurred.
        """
        d = self._view_spill_dir
        self._view_spill_dir = None
        self._view_spill_by_input = {}
        self._file_spill_by_input = {}
        self._bottom_up_spill_for = {}
        self._output_dir_is_scratch = False
        if not d:
            return
        try:
            import shutil
            shutil.rmtree(d, ignore_errors=True)
        except Exception:
            pass


# ---------------------------------------------------------------------
# Backward-compat shim: Mosaic Master moved to mosaic_master.py
# ---------------------------------------------------------------------
# Deferred (module __getattr__) so there's no import cycle — mosaic_master
# imports qs_int/qs_float/qs_bool and ASTROMETRY_API_URL back from here.
# TODO: delete once every caller imports from mosaic_master directly.
_MOVED_TO_MOSAIC = {
    "MosaicMasterDialog",
    "MosaicPreviewWindow",
    "MosaicSettingsDialog",
    "PolyGradientRemoval",
    "coerce_to_header",
    "sanitize_wcs_header",
    "get_wcs_from_header",
    "robust_api_request",
    "scale_image_for_display",
    "generate_minimal_fits_header",
    "save_api_key",
    "load_api_key",
    "estimate_background_level",
    "solve_linear_match",
}


def __getattr__(name):
    if name in _MOVED_TO_MOSAIC:
        import importlib
        mod = importlib.import_module("setiastro.saspro.mosaic_master")
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")