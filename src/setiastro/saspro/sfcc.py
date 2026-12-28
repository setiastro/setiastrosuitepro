# sfcc.py
# SASpro Spectral Flux Color Calibration (SFCC) — "current view" integration
# - Expects a "view adapter" you provide that exposes:
#       get_rgb_image() -> np.ndarray (H,W,3), uint8 or float32 in [0,1]
#       get_metadata() -> dict  (optional; may return {})
#       get_header() -> astropy.io.fits.Header or dict (optional but needed for WCS features)
#       set_rgb_image(img: np.ndarray, metadata: dict | None = None, step_name: str | None = None) -> None
#   If your adapter names differ, tweak _get_img_meta/_get_header/_push_image below (they already try a few fallbacks).
#
# - Call open_sfcc(view_adapter, sasp_data_path) to show the dialog.
# ══════════════════════════════════════════════════════════════════════════════
# DR4 MIGRATION — SFCC ARCHITECTURE ROADMAP
# ══════════════════════════════════════════════════════════════════════════════
#
# BACKGROUND: WHY THE CURRENT APPROACH HAS A CEILING
# ─────────────────────────────────────────────────────
# The current SFCC pipeline (SPCC-style) works as follows:
#
#   S_expected = ∫ flux_star(λ) × T_filter(λ) × QE_sensor(λ) dλ
#
# We then compare S_expected to what the camera actually measured to derive
# a per-channel color correction. The filter transmission curves (Antlia,
# Chroma, Baader etc.) are generally trustworthy — manufacturers measure
# these interferometrically and the curves are physically meaningful.
#
# The sensor QE curves are a different story. Manufacturer QE curves are:
#   - Measured at room temperature; your sensor runs at -10°C to -20°C
#   - Measured with a bare die; your sensor has an AR coating, cover glass,
#     microlenses, and a specific electronics chain
#   - Published as marketing material, not calibration data
#   - Systematically optimistic in the red (Sony IMX sensors especially)
#   - Completely ignorant of your specific telescope's optical throughput,
#     secondary obstruction, mirror coatings, and field flattener transmission
#   - Ignorant of your atmosphere (water vapor, aerosols, airmass)
#
# This is exactly the same problem we hit with PixInsight's DBExtract for
# narrowband work: it presumed it knew the filter/sensor response, and the
# presumption was wrong enough to produce bad results. We abandoned DBExtract
# and built NBExtract, which solves the mixing matrix purely from the data
# using Gaia XP spectra as ground truth. The result was dramatically better.
#
# The 3×3 color matrix attempt in SFCC hit the same wall — with DR3 data,
# per-star photometric scatter dominated over the real cross-channel signal,
# so the matrix faithfully fit the noise instead of the signal. The scalar/
# quadratic model works because it averages noise across hundreds of stars.
# The matrix cannot average in the same way.
#
# ─────────────────────────────────────────────────────────────────────────────
# THE DR4 ARCHITECTURE: LET THE STARS SOLVE THE SENSOR
# ─────────────────────────────────────────────────────
# Gaia DR4 changes the situation in two ways:
#   1. ~10× more XP sources per field (G ≲ 17.5 vs current G ≲ 15.5)
#   2. Improved XP spectral calibration, especially in crowded fields
#      and for faint/cool stars where DR3 had systematic biases
#
# With that density, we can do what Gaia does internally to calibrate its
# own photometric system: recover the effective system throughput empirically
# from the data itself, with no presumption about QE.
#
# The formulation is a blind sensor characterization:
#
#   For each star i and channel c:
#
#     measured_c(i) = k_c × ∫ flux_star_i(λ) × T_filter_c(λ) × R(λ) dλ
#
#   where:
#     - flux_star_i(λ)  is the Gaia XP calibrated spectrum (known)
#     - T_filter_c(λ)   is the filter transmission curve (known, reliable)
#     - R(λ)            is the unknown effective system response:
#                         QE(λ) × atmosphere(λ) × optics(λ) × everything_else
#     - k_c             is an unknown per-channel scalar gain
#
# We want to solve for R(λ) — the true system response — using the stars
# as calibrators. This is identical to what Gaia's internal photometric
# calibration pipeline does (see Carrasco et al. 2021, Riello et al. 2021).
#
# In practice R(λ) is parameterized as a smooth function (e.g. a low-order
# polynomial or a set of basis splines on the 350–1000 nm range). The system
# of equations across all stars and all channels becomes:
#
#   measured_c(i) / ∫ flux_star_i(λ) × T_filter_c(λ) dλ  =  k_c × <R>_c(i)
#
# where <R>_c(i) is the flux-weighted mean of R(λ) through channel c for
# star i. With enough stars of diverse spectral types spanning the full
# color range (O through M), the system is well-determined.
#
# The color correction then becomes:
#
#   corrected_c(i) = measured_c(i) / (k_c × <R>_c(i) / <R>_c(ref))
#
# where ref is the white reference star (e.g. G2V). No QE curve anywhere.
#
# ─────────────────────────────────────────────────────────────────────────────
# WHAT NEEDS TO CHANGE IN THE CODE
# ─────────────────────────────────────────────────────────────────────────────
#
# 1. QUERY: update gaiadr3 → gaiadr4 in _query_gaia_sources_in_field()
#    - mag_limit: 15.5 → 16.5 (verify column names haven't changed)
#    - has_xp_continuous column: verify still exists / same semantics
#
# 2. UI: remove the Sensor (QE) combobox from the dialog entirely.
#    The sensor is no longer an input — it is a *solved output*.
#    Filter curves remain as inputs (R/G/B + LP/cut filters).
#
# 3. NEW: _solve_system_response() method
#    Inputs:  enriched star list (measured flux per channel per star)
#             filter transmission curves T_R, T_G, T_B on wl_grid
#             Gaia XP spectra (already cached in gaia_xp_cache.sqlite)
#    Output:  R(λ) — effective system response on wl_grid
#             per-channel scalar gains k_R, k_G, k_B
#
#    Implementation sketch:
#      - Parameterize R(λ) as a degree-6 polynomial (or 8-knot B-spline)
#        constrained to be non-negative and bounded to [0.05, 1.0]
#      - Build the linear system: for each star i and channel c,
#          measured_c(i) = k_c × ∫ flux_i(λ) × T_c(λ) × R(λ) dλ
#      - Solve via non-negative least squares (scipy.optimize.nnls)
#        or bounded L-BFGS-B with the polynomial coefficients as free params
#      - Sigma clip on per-star residuals (3σ) and re-solve
#      - Require ≥ 50 stars spanning B-V range [-0.3, 1.8] for stable solution
#
# 4. REPLACE run_spcc() Step A/B/F with the new pipeline:
#      Step A: integrate Gaia XP spectra × T_filter (no QE)  [unchanged]
#      Step B: solve R(λ) from star residuals               [new]
#      Step C: photometry                                    [unchanged]
#      Step F: apply correction using solved R(λ)            [updated]
#
# 5. DIAGNOSTICS: add a "Solved System Response" plot showing R(λ) alongside
#    the manufacturer QE curve (for comparison / validation). Users will
#    immediately see how wrong the manufacturer curve was for their setup.
#    This is a compelling visual that justifies dropping QE curves entirely.
#
# 6. PERSISTENCE: cache the solved R(λ) per (telescope, camera, filter_set,
#    date) in QSettings or a sidecar file. Night-to-night variation is mostly
#    atmosphere — the optics/sensor component is stable. This lets the user
#    build up a calibrated system response over time, improving with each run.
#
# ─────────────────────────────────────────────────────────────────────────────
# REFERENCES
# ─────────────────────────────────────────────────────────────────────────────
# Gaia photometric calibration methodology (the approach we are replicating):
#   Carrasco et al. 2021 — "The Gaia photometric science alerts programme"
#   Riello et al. 2021   — "Gaia Early Data Release 3: Photometric content
#                           and validation" (A&A 649, A3)
#   Fabricius et al. 2021 — "Gaia Early Data Release 3: Catalogue validation"
#
# The key insight from Riello et al.: the internal calibration solves for
# both the mean instrument response AND per-observation corrections
# simultaneously using an overconstrained system of calibrator stars.
# With DR4 XP density (~500-2000 stars per typical astrophotography field)
# we have sufficient overconstrained data to do the same thing.
#
# ══════════════════════════════════════════════════════════════════════════════

from __future__ import annotations

from setiastro.saspro.main_helpers import non_blocking_sleep

import os
import re
import cv2
import math
import time
from datetime import datetime
from typing import List, Tuple, Optional, Dict

import numpy as np

try:
    _trapz = np.trapezoid
except AttributeError:
    _trapz = np.trapz

# Patch np.trapz for any third-party or internal code that calls it directly on NumPy 2.x
if not hasattr(np, 'trapz'):
    np.trapz = np.trapezoid

import numpy.ma as ma
import pandas as pd

# ── SciPy bits
from scipy.interpolate import RBFInterpolator, interp1d
from scipy.signal import medfilt

# ── Astropy / Astroquery
from astropy.io import fits
from astropy.wcs import WCS
import astropy.units as u
from astropy.coordinates import SkyCoord
from astroquery.simbad import Simbad
from astropy.wcs.wcs import NoConvergence

# ── SEP (Source Extractor)
import sep
sep.set_extract_pixstack(20000000)

# ── Matplotlib backend for Qt
from matplotlib.figure import Figure
from matplotlib import pyplot as plt
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas

from PyQt6.QtCore import (Qt, QPoint, QRect, QMimeData, QSettings, QByteArray,
                          QDataStream, QIODevice, QEvent, QStandardPaths,QThread, pyqtSignal as _Signal,
                          QObject, QCoreApplication)
from PyQt6.QtGui import (QAction, QDrag, QIcon, QMouseEvent, QPixmap, QKeyEvent)
from PyQt6.QtWidgets import (QToolBar, QWidget, QToolButton, QMenu, QApplication, QVBoxLayout, QHBoxLayout, QComboBox, QGroupBox, QGridLayout, QDoubleSpinBox, QSpinBox,
                             QInputDialog, QMessageBox, QDialog, QFileDialog,
    QFormLayout, QDialogButtonBox, QDoubleSpinBox, QCheckBox, QLabel, QRubberBand, QRadioButton, QMainWindow, QPushButton,
    QProgressBar)

from setiastro.saspro.backgroundneutral import run_background_neutral_via_preset
from setiastro.saspro.backgroundneutral import background_neutralize_rgb, auto_rect_50x50
# --- Gaia XP fallback (optional) ---
from setiastro.saspro.gaia_downloader import GaiaDownloader, HAS_GAIAXPY
from setiastro.saspro.help_support import make_help_button
from setiastro.saspro.widgets.factory_reset import (
    make_reset_button, snapshot_controls, restore_controls)
from setiastro.saspro import cds_health

import warnings
from typing import Callable, Dict, Any, Iterable
warnings.filterwarnings(
    "ignore",
    category=ResourceWarning,
    message=r"unclosed <ssl\.SSLSocket.*"
)
ProgressMsgCB = Callable[[str], None]  # status_cb("text...")

try:
    import pandas as pd  # you already have
except Exception:
    pd = None


# gaiaxpy is imported lazily — see _get_gaiaxpy_generate() below.
# gaiaxpy fetches passband configuration from the Gaia archive on first
# import; doing this at module level causes the splash screen to hang.

import io
import re
import contextlib

from setiastro.saspro.gaia_downloader import GaiaSpectraDB, CalibratedSpectrum
from setiastro.saspro.gaia_downloader import download_xp_spectra_only, ensure_saspro_spcc_dirs
from setiastro.saspro.async_task import run_async_blocking

def _get_sfcc_gaia_tap():
    """
    Lazily import and return the astroquery Gaia TAP object.
    Deferred so the archive connection is not attempted at module load time.
    During DR4 migration periods the Gaia archive can be slow or unresponsive;
    importing astroquery.gaia at module level would cause the splash screen
    to hang indefinitely.
    """
    try:
        from astroquery.gaia import Gaia
        return Gaia
    except ImportError:
        return None


def _get_gaiaxpy_generate():
    """
    Lazily import gaiaxpy.generate and PhotometricSystem.
    gaiaxpy fetches passband configuration from the Gaia archive on first
    import; deferring until first use prevents splash screen hangs.
    Returns (generate, PhotometricSystem) or (None, None) if unavailable.
    """
    try:
        from gaiaxpy import generate
        from gaiaxpy.generator.photometric_system import PhotometricSystem
        return generate, PhotometricSystem
    except ImportError:
        return None, None

def _force_mpl_no_tex():
    try:
        import matplotlib
        matplotlib.rcParams["text.usetex"] = False
        matplotlib.rcParams["axes.unicode_minus"] = False
    except Exception:
        pass

def _johnson_bvr_passbands_on_gaia_grid(wl_nm: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns (T_B, T_V, T_R) on the Gaia wavelength grid.
    IMPORTANT:
      - Replace these approximations with your preferred real Johnson/Bessell curves.
      - These are smooth approximations meant to unblock caching integration now.
    """
    wl = np.asarray(wl_nm, dtype=np.float64)

    # Simple smooth band approximations (Gaussian-ish)
    # Johnson-ish effective centers (nm): B~440, V~550, R~700
    # Widths are rough; adjust once you plug real curves.
    def gauss(center, fwhm):
        sigma = fwhm / (2.0 * np.sqrt(2.0 * np.log(2.0)))
        return np.exp(-0.5 * ((wl - center) / sigma) ** 2)

    T_B = gauss(440.0, 95.0)
    T_V = gauss(550.0, 85.0)
    T_R = gauss(700.0, 140.0)

    # Clip outside reasonable ranges (keeps tails from polluting)
    T_B *= (wl >= 360) & (wl <= 560)
    T_V *= (wl >= 470) & (wl <= 700)
    T_R *= (wl >= 560) & (wl <= 900)

    # normalize peaks to 1
    for T in (T_B, T_V, T_R):
        m = float(np.max(T)) if T.size else 0.0
        if m > 0:
            T /= m

    return T_B.astype(np.float64), T_V.astype(np.float64), T_R.astype(np.float64)


def _integrate_flux_times_T(flux_w_per_nm: np.ndarray, wl_nm: np.ndarray, T: np.ndarray) -> float:
    """
    Integral of flux * throughput over wavelength.
    Units don't matter for colors/ratios; we just need consistency.
    """
    f = np.asarray(flux_w_per_nm, dtype=np.float64).reshape(-1)
    w = np.asarray(wl_nm, dtype=np.float64).reshape(-1)
    t = np.asarray(T, dtype=np.float64).reshape(-1)
    if f.size != w.size or t.size != w.size:
        raise ValueError("Integration arrays must be same length")
    return float(_trapz(f * t, w))


def _gaiaxp_synth_bvr_cached(
    self,
    source_ids: List[int],
    *,
    db_path: str,
    status_cb=None,
    username=None,
    password=None,
    cache_dir: Optional[str] = None,
    tag: str = "johnson_bvr_v1",
    batch_size: int = 100,
) -> Dict[int, Dict[str, float]]:
    """
    Cached Gaia XP synthetic Johnson B/V/R using the SAME synth_phot table.

    Returns:
      {source_id: {"B": bmag, "V": vmag, "R": rmag}}
    """
    from pathlib import Path

    if status_cb is None:
        status_cb = lambda m: None

    ids = [int(x) for x in source_ids if x is not None]
    ids = sorted(set(ids))
    if not ids:
        return {}

    db = GaiaSpectraDB(db_path)
    try:
        wl_nm = db.wavelengths.astype(np.float64)
        wl_ang = wl_nm * 10.0

        # 1) Define Johnson system key (stable across runs)
        T_B, T_V, T_R = _johnson_bvr_passbands_on_gaia_grid(wl_nm)
        # map into your R,G,B ordering for synth_phot
        #   Sr <- R, Sg <- V, Sb <- B
        system_key = GaiaSpectraDB.make_system_key(
            wl_ang,
            T_R,  # R
            T_V,  # "G" slot used for V
            T_B,  # B
            tag=tag,
        )

        # 2) Pull cached integrals
        cached = db.get_synth_phot(ids, system_key)
        missing = [sid for sid in ids if sid not in cached]

        if missing:
            status_cb(f"[SPCC] Gaia XP: {len(cached)}/{len(ids)} cached, computing {len(missing)} missing…")

            # 3) Ensure spectra exist in DB; download only those not present
            missing_spectra_ids = []
            for sid in missing:
                if db.get_spectrum(sid) is None:
                    missing_spectra_ids.append(sid)

            if missing_spectra_ids:
                status_cb(f"[SPCC] Gaia XP: downloading {len(missing_spectra_ids)} missing XP spectra…")

                # Use the threaded progress dialog so the user can cancel
                # and sees per-batch progress. We need a GaiaDownloader
                # instance that wraps the existing db connection.
                try:
                    dl_worker = GaiaDownloader(db_path)
                    self._download_gaia_spectra_with_progress(
                        missing_spectra_ids, dl_worker, batch_size=25
                    )
                    dl_worker.close()
                except Exception as e:
                    status_cb(f"[SPCC] Gaia XP BVR download failed: {e}")
            # 4) Compute integrals for missing ids, then upsert into synth_phot
            rows_to_upsert: List[Tuple[int, float, float, float]] = []

            for sid in missing:
                spec = db.get_spectrum(sid)
                if spec is None or spec.flux is None:
                    continue

                # integrate on the DB's standard grid (spec.flux is already resampled in add_spectrum)
                Sr = _integrate_flux_times_T(spec.flux, wl_nm, T_R)  # R
                Sg = _integrate_flux_times_T(spec.flux, wl_nm, T_V)  # V
                Sb = _integrate_flux_times_T(spec.flux, wl_nm, T_B)  # B

                # guard against zeros (would blow logs)
                if Sr <= 0 or Sg <= 0 or Sb <= 0:
                    continue

                rows_to_upsert.append((sid, Sr, Sg, Sb))

            if rows_to_upsert:
                db.upsert_synth_phot(rows_to_upsert, system_key)
                # update local cached dict too
                for sid, Sr, Sg, Sb in rows_to_upsert:
                    cached[int(sid)] = (float(Sr), float(Sg), float(Sb))

        # 5) Convert integrals → Vega-system magnitudes
        # A colour needs a zero point PER BAND: B-V = 0 for Vega (A0V). One
        # shared constant does not cancel in a colour; it left B-V 0.71 mag
        # too blue against SIMBAD (ngc1333, 21 stars, IQR ±0.03; 2026-11-28).
        # The zero points come from the Pickles A0V template integrated with
        # the same passbands on the same grid, so A0V has B-V = V-R = 0.
        # The cache stores the integrals, so old cache rows stay valid.
        zp = {"B": 0.0, "V": 0.0, "R": 0.0}
        try:
            paths = [p for p in (getattr(self, "user_custom_path", None),
                                 getattr(self, "sasp_data_path", None)) if p]
            a0v = _read_sasp_tables(paths, ("A0V",), "FLUX").get("A0V")
            if a0v is not None:
                f_a0v = np.interp(wl_ang, a0v[0], a0v[1], left=0.0, right=0.0)
                for band, T in (("B", T_B), ("V", T_V), ("R", T_R)):
                    s = _integrate_flux_times_T(f_a0v, wl_nm, T)
                    if s > 0:
                        zp[band] = 2.5 * np.log10(s)
            else:
                print("[SPCC] No A0V template: synthetic B/V/R left without Vega zero points.")
        except Exception as e:
            print(f"[SPCC] Vega zero points unavailable ({e}); synthetic B/V/R uncorrected.")

        out: Dict[int, Dict[str, float]] = {}
        for sid, (Sr, Sv, Sb) in cached.items():  # note: Sv stored in Sg slot
            # m = -2.5 log10(S / S_Vega)
            Rm = -2.5 * np.log10(max(Sr, 1e-300)) + zp["R"]
            Vm = -2.5 * np.log10(max(Sv, 1e-300)) + zp["V"]
            Bm = -2.5 * np.log10(max(Sb, 1e-300)) + zp["B"]
            out[int(sid)] = {"B": float(Bm), "V": float(Vm), "R": float(Rm)}

        return out

    finally:
        db.close()

_GAIA_PW_BANNER_RE = re.compile(
    r"passwords of all user accounts have been inactivated", re.IGNORECASE
)

@contextlib.contextmanager
def suppress_gaia_archive_banner():
    buf_out = io.StringIO()
    buf_err = io.StringIO()
    with contextlib.redirect_stdout(buf_out), contextlib.redirect_stderr(buf_err):
        yield
    # If you ever want to keep *other* messages, you can inspect buf_out/buf_err here.
    # For now, we intentionally drop everything printed during generate().

def _pick_mag_column(df, band: str) -> str | None:
    """
    GaiaXPy returns a DataFrame with columns per band.
    Column names vary by system/version; pick something that looks like "<band>...mag".
    """
    b = band.strip().lower()
    cols = list(df.columns)
    # prefer exact-ish matches first
    preferred = [
        f"{b}_mag", f"{b}mag", f"mag_{b}", f"{b}_magnitude", f"{b}magnitude",
    ]
    lower_map = {c.lower(): c for c in cols}
    for key in preferred:
        if key in lower_map:
            return lower_map[key]

    # fallback: anything containing band and "mag" but not "err"
    for c in cols:
        cl = c.lower()
        if ("mag" in cl) and (b in cl) and ("err" not in cl) and ("error" not in cl):
            return c

    return None


def gaiaxp_synth_bvr_from_source_ids(
    source_ids: Iterable[int],
    *,
    status_cb: ProgressMsgCB | None = None,
    cosmos_username: str | None = None,
    cosmos_password: str | None = None,
    cache_dir: str | None = None,
) -> Dict[int, Dict[str, float]]:
    """
    Returns:
      { source_id: {"B": Bmag, "V": Vmag, "R": Rmag} }

    Uses GaiaXPy `generate()` on the JKC system. `generate()` accepts a list of source ids. :contentReference[oaicite:1]{index=1}
    """
    out: Dict[int, Dict[str, float]] = {}
    ids = [int(x) for x in source_ids if x is not None]
    ids = list(dict.fromkeys(ids))  # de-dupe preserving order

    generate, PhotometricSystem = _get_gaiaxpy_generate()
    if not ids or generate is None or PhotometricSystem is None:
        return out

    # Reduce "it froze" anxiety + stop scary ResourceWarning spam
    warnings.filterwarnings("ignore", category=ResourceWarning)

    # Keep GaiaXPy cache somewhere sane (optional)
    if cache_dir:
        os.environ.setdefault("GAIAXPY_CACHE_DIR", cache_dir)

    # Also avoid any TeX weirdness if any plotting gets triggered somewhere
    os.environ.setdefault("MPLBACKEND", "Agg")
    try:
        import matplotlib
        matplotlib.rcParams["text.usetex"] = False
    except Exception:
        pass

    if status_cb:
        status_cb(f"[SPCC] Gaia XP fallback: fetching synthetic photometry for {len(ids)} Gaia sources… (can take a bit)")

    # GaiaXPy: list-of-source-ids -> DataFrame synthetic photometry :contentReference[oaicite:2]{index=2}
    df = generate(
        ids,
        photometric_system=PhotometricSystem.JKC,
        save_file=False,
        username=cosmos_username,
        password=cosmos_password,
    )

    if df is None or getattr(df, "empty", False):
        return out

    # Identify the source id column
    sid_col = None
    for c in df.columns:
        if c.lower() in ("source_id", "sourceid", "gaia_source_id"):
            sid_col = c
            break
    if sid_col is None:
        # last-ditch: first column that contains "source" and "id"
        for c in df.columns:
            cl = c.lower()
            if "source" in cl and "id" in cl:
                sid_col = c
                break
    if sid_col is None:
        return out

    b_col = _pick_mag_column(df, "B")
    v_col = _pick_mag_column(df, "V")
    r_col = _pick_mag_column(df, "R")
    if not (b_col and v_col and r_col):
        return out

    for _, row in df.iterrows():
        try:
            sid = int(row[sid_col])
            B = float(row[b_col])
            V = float(row[v_col])
            R = float(row[r_col])
        except Exception:
            continue
        out[sid] = {"B": B, "V": V, "R": R}

    if status_cb:
        status_cb(f"[SPCC] Gaia XP fallback: synthetic B/V/R available for {len(out)} sources")

    return out



# ──────────────────────────────────────────────────────────────────────────────
# Utilities
# ──────────────────────────────────────────────────────────────────────────────

# --- Debug/guards -----------------------------------------------------
def _debug_probe_channels(img: np.ndarray, label="input"):
    assert img.ndim == 3 and img.shape[2] == 3, f"[SPCC] {label}: not RGB"
    f = img.astype(np.float32) / (255.0 if img.dtype == np.uint8 else 1.0)
    means = [float(f[...,i].mean()) for i in range(3)]
    stds  = [float(f[...,i].std())  for i in range(3)]
    rg = float(np.corrcoef(f[...,0].ravel(), f[...,1].ravel())[0,1])
    rb = float(np.corrcoef(f[...,0].ravel(), f[...,2].ravel())[0,1])
    gb = float(np.corrcoef(f[...,1].ravel(), f[...,2].ravel())[0,1])
    print(f"[SPCC] {label}: mean={means}, std={stds}, corr(R,G)={rg:.5f}, corr(R,B)={rb:.5f}, corr(G,B)={gb:.5f}")
    return rg, rb, gb

def _maybe_bgr_to_rgb(img: np.ndarray) -> np.ndarray:
    # Heuristic: if channel-2 is consistently brightest in highlights and ch-0 the dimmest → likely BGR.
    f = img.astype(np.float32) / (255.0 if img.dtype == np.uint8 else 1.0)
    lum = np.mean(f, axis=2)
    thr = np.quantile(lum, 0.95)
    m0 = f[...,0][lum >= thr].mean() if np.any(lum >= thr) else f[...,0].mean()
    m1 = f[...,1][lum >= thr].mean() if np.any(lum >= thr) else f[...,1].mean()
    m2 = f[...,2][lum >= thr].mean() if np.any(lum >= thr) else f[...,2].mean()
    if (m2 > m1 >= m0) and (m2 - m0 > 0.02):
        print("[SPCC] Heuristic suggests BGR input → converting to RGB")
        return img[..., ::-1]
    return img

def _ensure_angstrom(wl: np.ndarray) -> np.ndarray:
    """If wavelengths look like nm (≈300–1100), convert to Å."""
    med = float(np.median(wl))
    return wl * 10.0 if 250.0 <= med <= 2000.0 else wl


def pickles_match_for_simbad(simbad_sp: Optional[str], available_extnames: List[str]) -> List[str]:
    """Pickles templates for a SIMBAD spectral type, best match first (callers
    take [0]).

    An exact letter+subclass+class match wins. Otherwise: the nearest
    subclass, and when SIMBAD gives no luminosity class, dwarfs first
    (V, then IV, III, II, I); when it gives no subclass, the middle of the
    subclasses the library has for that letter. Until 2026-11-28 ties were
    returned alphabetically, so a bare "G", "K", "B" or "A" became the
    supergiant G0I, K01II, B0I or A0I.
    """
    if not simbad_sp:   # handles None, "", etc.
        return []
    sp = str(simbad_sp).strip().upper()
    if not sp:
        return []
    m = re.match(r"^([OBAFGKMLT])(\d?)", sp)
    if not m:
        return []
    letter_class = m.group(1)
    digit_part   = m.group(2)
    # The luminosity class can follow a range or a decimal: "B8/9V", "M6/8III", "K0.5III".
    m_lum = re.search(r"(III|II|IV|V|I)", sp[m.end():])
    lum_part     = m_lum.group(1) if m_lum else None
    subclass = int(digit_part) if digit_part != "" else None

    # Exact
    if subclass is not None and lum_part is not None:
        target = f"{letter_class}{subclass}{lum_part}"
        if target in available_extnames:
            return [target]

    def _sub(digits: str) -> float:
        # Pickles names a subclass range with two digits: B57V is B5-7 V,
        # K01II is K0-1 II. Two ascending digits are a range (midpoint);
        # anything else is the number itself (M10III is M10).
        if len(digits) == 2 and digits[1] > digits[0]:
            return (int(digits[0]) + int(digits[1])) / 2.0
        return float(int(digits))

    same_letter = []
    for ext in available_extnames:
        m2 = re.match(r"^([OBAFGKMLT])(\d+)(I{1,3}|IV|V)$", ext.strip().upper())
        if m2 and m2.group(1) == letter_class:
            same_letter.append((ext, _sub(m2.group(2)), m2.group(3)))
    if not same_letter:
        return []

    pool = same_letter
    if lum_part is not None:
        same_lum = [c for c in same_letter if c[2] == lum_part]
        pool = same_lum or same_letter
    if subclass is None:
        subs = sorted(c[1] for c in pool)
        subclass = subs[len(subs) // 2]

    lum_rank = {"V": 0, "IV": 1, "III": 2, "II": 3, "I": 4}

    def key(c):
        ext, d2, L2 = c
        lum_key = 0 if (lum_part is not None and L2 == lum_part) else 1 + lum_rank.get(L2, 9)
        return (abs(d2 - subclass), lum_key, ext)

    return [c[0] for c in sorted(pool, key=key)]


def compute_gradient_map(sources, delta_flux, shape, method="poly2"):
    H, W = shape
    xs, ys = sources[:, 0], sources[:, 1]

    if method == "poly2":
        A = np.vstack([np.ones_like(xs), xs, ys, xs**2, xs*ys, ys**2]).T
        coeffs, *_ = np.linalg.lstsq(A, delta_flux, rcond=None)
        YY, XX = np.mgrid[0:H, 0:W]
        return (coeffs[0] + coeffs[1]*XX + coeffs[2]*YY
                + coeffs[3]*XX**2 + coeffs[4]*XX*YY + coeffs[5]*YY**2)

    elif method == "poly3":
        A = np.vstack([
            np.ones_like(xs), xs, ys,
            xs**2, xs*ys, ys**2,
            xs**3, xs**2*ys, xs*ys**2, ys**3
        ]).T
        coeffs, *_ = np.linalg.lstsq(A, delta_flux, rcond=None)
        YY, XX = np.mgrid[0:H, 0:W]
        return (coeffs[0] + coeffs[1]*XX + coeffs[2]*YY
                + coeffs[3]*XX**2 + coeffs[4]*XX*YY + coeffs[5]*YY**2
                + coeffs[6]*XX**3 + coeffs[7]*XX**2*YY + coeffs[8]*XX*YY**2 + coeffs[9]*YY**3)

    elif method == "rbf":
        pts = np.vstack([xs, ys]).T
        rbfi = RBFInterpolator(pts, delta_flux, kernel="thin_plate_spline", smoothing=1.0)
        YY, XX = np.mgrid[0:H, 0:W]
        grid_pts = np.vstack([XX.ravel(), YY.ravel()]).T
        return rbfi(grid_pts).reshape(H, W)

    else:
        raise ValueError("method must be one of 'poly2','poly3','rbf'")

def compute_smooth_rbf_map(
    pts: np.ndarray,
    values: np.ndarray,
    shape: tuple[int, int],
    *,
    smoothing: float = 2.0,
    neighbors: int | None = None,
    kernel: str = "thin_plate_spline",
):
    H, W = shape
    pts = np.asarray(pts, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)

    rbfi = RBFInterpolator(
        pts,
        values,
        kernel=kernel,
        smoothing=float(smoothing),
        neighbors=neighbors,
    )

    YY, XX = np.mgrid[0:H, 0:W]
    grid_pts = np.column_stack([XX.ravel(), YY.ravel()])
    surf = rbfi(grid_pts).reshape(H, W)
    return surf.astype(np.float32)

def measure_star_rgb_photometry(
    img_rgb_f32: np.ndarray,
    x: float,
    y: float,
    r: float,
    rin: float,
    rout: float,
) -> dict | None:
    R = np.ascontiguousarray(img_rgb_f32[..., 0], dtype=np.float32)
    G = np.ascontiguousarray(img_rgb_f32[..., 1], dtype=np.float32)
    B = np.ascontiguousarray(img_rgb_f32[..., 2], dtype=np.float32)

    xarr = np.array([x], dtype=np.float64)
    yarr = np.array([y], dtype=np.float64)

    ap_area = np.pi * r * r
    ann_area = np.pi * (rout * rout - rin * rin)

    def _measure(ch):
        raw = sep.sum_circle(ch, xarr, yarr, r, subpix=5)
        ann = sep.sum_circann(ch, xarr, yarr, rin, rout, subpix=5)

        if len(raw) == 3:
            raw_sum, _raw_err, raw_flag = raw
        else:
            raw_sum, raw_flag = raw

        if len(ann) == 3:
            ann_sum, _ann_err, ann_flag = ann
        else:
            ann_sum, ann_flag = ann

        raw_sum = float(raw_sum[0])
        ann_sum = float(ann_sum[0])
        flag = int(raw_flag[0]) | int(ann_flag[0])

        if flag != 0:
            return None

        mu_bg = ann_sum / max(ann_area, 1e-12)   # background per pixel
        star_sum = raw_sum - mu_bg * ap_area     # star-only flux

        return {
            "raw_sum": raw_sum,
            "ann_sum": ann_sum,
            "mu_bg": mu_bg,
            "star_sum": star_sum,
        }

    mr = _measure(R)
    mg = _measure(G)
    mb = _measure(B)

    if mr is None or mg is None or mb is None:
        return None

    return {
        "area_ap": float(ap_area),
        "area_ann": float(ann_area),
        "R": mr,
        "G": mg,
        "B": mb,
    }

def measure_star_rgb_raw_aperture(
    img_rgb_f32: np.ndarray,
    x: float,
    y: float,
    r: float,
) -> dict | None:
    R = np.ascontiguousarray(img_rgb_f32[..., 0], dtype=np.float32)
    G = np.ascontiguousarray(img_rgb_f32[..., 1], dtype=np.float32)
    B = np.ascontiguousarray(img_rgb_f32[..., 2], dtype=np.float32)

    xarr = np.array([x], dtype=np.float64)
    yarr = np.array([y], dtype=np.float64)

    ap_area = np.pi * r * r

    def _measure(ch):
        out = sep.sum_circle(ch, xarr, yarr, r, subpix=5)
        if len(out) == 3:
            raw_sum, _raw_err, raw_flag = out
        else:
            raw_sum, raw_flag = out

        raw_sum = float(raw_sum[0])
        flag = int(raw_flag[0])

        if flag != 0:
            return None

        return raw_sum

    rsum = _measure(R)
    gsum = _measure(G)
    bsum = _measure(B)

    if rsum is None or gsum is None or bsum is None:
        return None

    return {
        "area_ap": float(ap_area),
        "R_raw": float(rsum),
        "G_raw": float(gsum),
        "B_raw": float(bsum),
    }

def _pivot_scale_channel(ch: np.ndarray, gain: np.ndarray | float, pivot: float) -> np.ndarray:
    """
    Apply gain around a pivot: pivot + (x - pivot)*gain.
    gain can be scalar or per-pixel array.
    """
    return pivot + (ch - pivot) * gain


# Noise-floor pedestal for the per-pixel band/G ratio the colour-dependent
# gains are read from (SPCC, SSSC Stage 2 and 3), since 2026-12-22. With the
# sky near 0 after pedestal removal and background neutralization, a sky
# pixel's R/G is noise over noise and the gain turned sky noise into colour
# (B sky noise x0.57 against x1.02 on the stars, faint nebula B/G x0.33, on
# NGC1333). Luminance Recombination meets the same problem by lifting by
# 0.05, working, and taking the lift off again; the same round trip is used
# here. The median-pivot scale commutes with any per-channel lift: the
# lifted pivot is the lifted median, and unlifting
# pivot_p + (x_p - pivot_p) * g gives median + (x - median) * g. So the
# round trip changes only the ratio the gain is read from.
#
# The smidge goes back in the calibrators' typical colour c (their median
# ratio), not gray: (X + p*c) / (G + p). A pixel lost in the noise then reads
# as a typical star and gets that star's gain; a bright one reads its own
# colour. Gray sat outside every calibrator on NGC1333 (B/G 0.49-0.89 after
# BN), so a gray lift gave the whole faint image the gain of the bluest star:
# stars 1-4 % off the fit's own answer. Lifted in c, SSSC's stars came out
# within 0.3 % of it, and stars, nebula and sky noise all got the same change.
#
# The ratio is then held inside the range of colours the gain was fitted on:
# a polynomial says nothing outside its data. SPCC's quadratic, bent by one
# odd calibrator at B/G 1.085, took the B gain from ~1.05 on the stars to
# 0.88 at gray and 0.52 at B/G 1.3, where the blue reflection nebula sits.
# The range is the middle 90 % of the calibrators' ratios, so one odd star
# can't stretch it; a pixel bluer (redder) than that takes the edge's gain.
# Star photometry subtracts a local sky annulus and is untouched by all this.
_RATIO_PEDESTAL = 0.05


def _pedestal_band_ratio(X: np.ndarray, G: np.ndarray, pedestal: float | None = None,
                         support: tuple | None = None) -> np.ndarray:
    """Per-pixel X/G read through the noise-floor pedestal (see _RATIO_PEDESTAL).

    `support` is (low, typical, high) from _ratio_support: the lift is in the
    typical colour and the ratio is held to [low, high]. Without it the lift
    is gray and nothing is held.
    """
    p = _RATIO_PEDESTAL if pedestal is None else float(pedestal)
    lo = mid = hi = None
    if support is not None and len(support) >= 2:
        lo, hi = float(support[0]), float(support[-1])
        mid = float(support[1]) if len(support) >= 3 else float(np.sqrt(abs(lo * hi)))
        if not (np.isfinite(lo) and np.isfinite(hi) and np.isfinite(mid) and 0.0 < lo < hi):
            lo = mid = hi = None
    r = (X + p * (1.0 if mid is None else mid)) / np.maximum(G + p, 1e-8)
    if lo is not None:
        np.clip(r, lo, hi, out=r)
    return r


def _ratio_support(ratios, pct: tuple[float, float] = (5.0, 95.0)) -> tuple[float, float, float] | None:
    """(low, typical, high) of the finite, positive star ratios a gain was
    fitted on: their 5th percentile, median and 95th percentile."""
    a = np.asarray(ratios, dtype=np.float64).ravel()
    a = a[np.isfinite(a) & (a > 0)]
    if a.size < 2:
        return None
    lo, mid, hi = np.percentile(a, (pct[0], 50.0, pct[1]))
    return (float(lo), float(mid), float(hi)) if hi > lo else None


# ──────────────────────────────────────────────────────────────────────────────
# Shared fast paths (SFCC, SSSC, NBExtract)
#
# Measured on a 4129x3000 RGB frame (ngc1333, 2026-11-28) the two-step flow
# spent 37 s: the σ waterfall twice (10 s each; Step 2 re-detected the very
# stars Step 1 had found), photometry that copied every channel once per star
# (33 ms a star), every curve read by reopening the FITS file, and SIMBAD
# waiting behind detection. These keep every number the same and drop the time.
# ──────────────────────────────────────────────────────────────────────────────

def _gray_for_sep(base: np.ndarray) -> np.ndarray:
    """Channel mean of an (H, W, 3) float32 image for SEP.

    Bit-identical to np.mean(base, axis=2) on float32 input (same adds, same
    order, one divide) and about 3x faster: a reduction over the last axis of
    an HWC array is slow.
    """
    b = np.asarray(base, dtype=np.float32)
    return ((b[..., 0] + b[..., 1] + b[..., 2]) / np.float32(3.0)).astype(np.float32, copy=False)


_MAX_STAR_HFR_PX = 10.0   # the half-flux radius filter SFCC and SSSC measure stars with


def _too_large_stars_text(tr, r_fluxrad, pixscale=None) -> str:
    """The radius-filter error, worded so the user can act on it.

    Every detection over the half-flux limit means bloated stars: out of
    focus, trailed, or an image drizzled or upscaled far past its sampling.
    The old text named only the filter, and users went looking for a bad
    plate solve instead. ``tr`` is the dialog's own, so the string lands
    in the right translation context.
    """
    r = np.asarray(r_fluxrad, dtype=np.float64)
    r = r[np.isfinite(r) & (r > 0.2)]
    if r.size == 0:
        return tr("SEP found sources, but none of them has a measurable star size.")
    med = float(np.median(r))
    try:
        scale = float(pixscale) if pixscale is not None else 0.0
    except (TypeError, ValueError):
        scale = 0.0
    if np.isfinite(scale) and scale > 0.0:
        size = tr("{0:.1f} px ({1:.1f}″)").format(med, med * scale)
    else:
        size = tr("{0:.1f} px").format(med)
    return tr(
        "Every star found is too large to measure: the limit is a half-flux "
        "radius of 10 px, and the median here is {0}.\n\n"
        "Stars this large are out of focus or trailed, or the image has been "
        "drizzled or upscaled far past its sampling. Calibrate the undrizzled "
        "master, or fix focus and tracking at the telescope: no calibration "
        "can measure reliable flux on bloated stars."
    ).format(size)


def _log_large_stars(tag: str, r_fluxrad) -> None:
    """Log line when a large share of the stars fail the size filter."""
    r = np.asarray(r_fluxrad, dtype=np.float64)
    r = r[np.isfinite(r) & (r > 0.2)]
    if r.size == 0:
        return
    big = int(np.count_nonzero(r > _MAX_STAR_HFR_PX))
    if big >= 0.25 * r.size:
        print(f"[{tag}] {big:,} of {r.size:,} stars are too large to measure "
              f"(half-flux radius over {_MAX_STAR_HFR_PX:.0f} px, median {np.median(r):.1f} px): "
              f"out of focus, trailed, or the image is heavily drizzled.")


def _clipped_gray_for_sep(img_float: np.ndarray) -> np.ndarray:
    """_gray_for_sep(SFCCDialog._make_working_base_for_sep(img_float)), the
    same pixels, without the full clipped copy and on threads (row blocks):
    1.3 s -> 0.4 s and 1.2 GB less on a 99 Mpx master."""
    from setiastro.saspro.widgets.image_utils import run_row_blocks
    if img_float.ndim != 3 or img_float.shape[2] != 3:
        raise ValueError("Expected RGB image (H,W,3)")
    out = np.empty(img_float.shape[:2], dtype=np.float32)

    def _rows(r0, r1):
        b = np.clip(np.asarray(img_float[r0:r1], dtype=np.float32), 0.0, 1.0)
        out[r0:r1] = (b[..., 0] + b[..., 1] + b[..., 2]) / np.float32(3.0)
    run_row_blocks(img_float.shape[0], _rows)
    return out


_SEP_SRAND: list = []        # [] untried, [None] unavailable, [fn] srand

# With at least this many Gaia XP calibrators, SFCC fits on them alone and
# leaves Pickles templates out (see run_spcc). SSSC uses its Stage 2 minimum.
SFCC_MIN_XP_ONLY = 50


def _seed_sep_rng() -> None:
    """srand(1) in the C runtime SEP links against, right before a detection.

    SEP's deblender draws from rand(), so two sep.extract calls on the same
    image gave star sizes up to 0.7 px apart on ngc1333, and with them the
    aperture radii: the old two-step flow calibrated the same image 2-3e-4
    differently run to run. Reseeded, a frame always gives the same stars.
    Same as star_alignment._seed_sep_rng / Quick Stack. The CRT's rand()
    state is per thread on Windows, so call it on the detecting thread."""
    if not _SEP_SRAND:
        fn = None
        try:
            import ctypes
            lib = ctypes.cdll.ucrtbase if os.name == "nt" else ctypes.CDLL(None)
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


def _sep_count_proxy(data_sub: np.ndarray, err: float, sigmas) -> dict:
    """Rough detection count per σ: peaks of the 3x3-smoothed image above σ·err.

    Only picks where the σ search starts. Every σ that is used goes through
    sep.extract itself. On ngc1333 it read 10-70 % above SEP's counts.
    """
    k = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], np.float32) / np.float32(16.0)
    f = cv2.filter2D(np.ascontiguousarray(data_sub, dtype=np.float32), -1, k,
                     borderType=cv2.BORDER_REFLECT)
    mx = cv2.dilate(f, np.ones((3, 3), np.uint8))
    peaks = f[(f >= mx) & (f > float(min(sigmas)) * err)]
    return {s: int(np.count_nonzero(peaks > float(s) * err)) for s in sigmas}


def sep_detect_auto_sigma(data_sub: np.ndarray, err: float, ladder, min_stars: int,
                          *, status_cb: Optional[Callable[[str], None]] = None):
    """The auto-σ waterfall: the strictest σ in `ladder` (strict to loose) that
    detects at least `min_stars` sources, or the loosest σ when none does.
    Returns (sources, sigma).

    Picks the same σ as trying the ladder from the top, in two or three
    sep.extract passes instead of up to seven. Detection counts only grow as σ
    drops, so the answer is the σ that passes while the next stricter one
    fails. _sep_count_proxy chooses where to start looking.
    """
    ladder = [float(s) for s in ladder]
    last = len(ladder) - 1
    found: dict = {}

    def count_at(k: int) -> int:
        if k not in found:
            if status_cb is not None:
                status_cb(f"trying σ={ladder[k]:.1f}")
            try:
                _seed_sep_rng()
                found[k] = sep.extract(data_sub, ladder[k], err=err)
            except Exception:
                found[k] = None      # no detections at this σ; keep looking
        srcs = found[k]
        return 0 if srcs is None else int(srcs.size)

    try:
        proxy = _sep_count_proxy(data_sub, err, ladder)
        k = next((i for i, s in enumerate(ladder) if proxy[s] >= min_stars), last)
    except Exception:
        k = 0

    if count_at(k) >= min_stars:
        while k > 0 and count_at(k - 1) >= min_stars:
            k -= 1
        return found[k], ladder[k]
    while k < last:
        k += 1
        if count_at(k) >= min_stars:
            return found[k], ladder[k]
    srcs = found.get(last)
    if srcs is None:
        _seed_sep_rng()
        srcs = sep.extract(data_sub, ladder[last], err=err)
    return srcs, ladder[last]


def measure_stars_rgb_photometry(img_rgb_f32: np.ndarray, xs, ys, r, rin, rout) -> list:
    """measure_star_rgb_photometry for many stars in one pass.

    Each star's result is identical (the same SEP sums, the same float64
    arithmetic); the channels are split once instead of once per star, which
    was 33 ms a star on a 12 Mpx frame. Returns a list aligned with xs: that
    star's dict, or None where SEP flagged any channel.
    """
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    n = int(xs.size)
    if n == 0:
        return []
    r = np.broadcast_to(np.asarray(r, dtype=np.float64), (n,)).copy()
    rin = np.broadcast_to(np.asarray(rin, dtype=np.float64), (n,)).copy()
    rout = np.broadcast_to(np.asarray(rout, dtype=np.float64), (n,)).copy()
    ap_area = np.pi * r * r
    ann_area = np.pi * (rout * rout - rin * rin)

    per_ch = []
    bad = np.zeros(n, dtype=bool)
    for c in range(3):
        ch = np.ascontiguousarray(img_rgb_f32[..., c], dtype=np.float32)
        raw = sep.sum_circle(ch, xs, ys, r, subpix=5)
        ann = sep.sum_circann(ch, xs, ys, rin, rout, subpix=5)
        raw_sum = np.asarray(raw[0], dtype=np.float64)
        ann_sum = np.asarray(ann[0], dtype=np.float64)
        bad |= (np.asarray(raw[-1]).astype(np.int64) | np.asarray(ann[-1]).astype(np.int64)) != 0
        mu_bg = ann_sum / np.maximum(ann_area, 1e-12)
        per_ch.append((raw_sum, ann_sum, mu_bg, raw_sum - mu_bg * ap_area))

    out = []
    for i in range(n):
        if bad[i]:
            out.append(None)
            continue
        d = {"area_ap": float(ap_area[i]), "area_ann": float(ann_area[i])}
        for name, (raw_sum, ann_sum, mu_bg, star_sum) in zip("RGB", per_ch):
            d[name] = {"raw_sum": float(raw_sum[i]), "ann_sum": float(ann_sum[i]),
                       "mu_bg": float(mu_bg[i]), "star_sum": float(star_sum[i])}
        out.append(d)
    return out


# SASPRO_APERTURE_COLOUR_GROWTH_V1 -----------------------------------------
# One aperture, r = 2.5 a, measures a star in all three channels. It holds
# about 85 % of the star's light, and not the same share in each channel when
# the stars are not the same size in each (focus per filter, seeing, lens
# colour): on an NGC 1333 RGB master, 85.4 / 87.4 / 83.9 % in R / G / B.
# The calibration then gives the whole image 2.4 % too much red and 4.2 % too
# much blue (NH Astro, 2026-12-28: +3.9 % / +2.8 % on NGC 7822). So the
# colour of bright stars is measured twice, inside the working aperture and
# inside a wide one, and every star's R and B sums are scaled by the ratio.
# Green is left alone: both tools use R/G and B/G only.
_GROWTH_RADII = (2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 7.0, 8.0, 10.0, 12.0)
_GROWTH_TOP_FRAC = 0.30     # the brightest unsaturated stars measure the curve; fainter ones only add noise
_GROWTH_MAX_STARS = 250
_GROWTH_POOL = 2000         # only the brightest detections are looked at (a dense field has 20,000)
_GROWTH_MIN_STARS = 20
_GROWTH_BIG_K = 2.5         # "all of the star" = this many working radii of a bright star
_GROWTH_NEIGHBOUR = 0.02    # a growth star's neighbours hold less than this share of its light
_GROWTH_MAX_SE = 0.005      # a curve known worse than 0.5 % is not applied


def star_aperture_radii(a):
    """(r, rin, rout): the aperture and the sky annulus SPCC / SSSC measure a
    star of SEP semi-major axis `a` with. Scalars or arrays."""
    r = np.clip(2.5 * np.asarray(a, dtype=np.float64), 2.0, 12.0)
    rin, rout = _annulus_for_radius(r)
    return r, rin, rout


def _annulus_for_radius(r):
    r = np.asarray(r, dtype=np.float64)
    rin = np.clip(3.0 * r, 6.0, 40.0)
    rout = np.clip(5.0 * r, rin + 2.0, 60.0)
    return rin, rout


def star_colour_growth(img_rgb_f32: np.ndarray, xs, ys, a, flux, *, sat_img=None):
    """How a star's measured colour depends on the aperture it is summed in.

    For the brightest unsaturated, isolated stars: the colour (R/G, B/G)
    inside each radius of _GROWTH_RADII, summed exactly as
    measure_stars_rgb_photometry sums it (same sky annulus rule), over the
    colour of the whole star (a wide aperture with its own sky ring). The
    curve is the mean of those per-star ratios, clipped at 3 MAD-sigma and
    weighted by the star's light (capped at the 80th percentile, so no single
    star rules). A ratio of two colours of one star: a centring error, a
    neighbour or the nebula under the star mostly cancel.

    Saturated stars are left out by saturated_star_mask, judged on `sat_img`
    (the image as it came in; default: the image measured).

    Returns (growth, note). growth is None when it cannot be measured (too few
    stars); note says why, or what was measured, for the log. growth holds
    "r" (radii, ending with the wide radius where the ratio is 1), "rg", "bg"
    (colour inside r / colour of the whole star) and "se_rg", "se_bg".
    """
    img = np.asarray(img_rgb_f32)
    if img.ndim != 3 or img.shape[2] < 3:
        return None, "not a colour image"
    H, W = img.shape[:2]
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    a = np.asarray(a, dtype=np.float64)
    flux = np.asarray(flux, dtype=np.float64)
    n_all = int(xs.size)
    if n_all == 0:
        return None, "no stars"
    r_std = np.clip(2.5 * a, 2.0, 12.0)
    ok = np.isfinite(xs) & np.isfinite(ys) & np.isfinite(a) & np.isfinite(flux) & (flux > 0)
    if int(np.count_nonzero(ok)) > _GROWTH_POOL:
        cut = np.sort(flux[ok])[-_GROWTH_POOL]
        ok &= flux >= cut
    pool = np.flatnonzero(ok)
    if pool.size:
        sat = saturated_star_mask(img if sat_img is None else sat_img, xs[pool], ys[pool], r_std[pool])
        ok[pool[sat]] = False
    n_ok = int(np.count_nonzero(ok))
    if n_ok < _GROWTH_MIN_STARS:
        return None, f"only {n_ok} unsaturated stars (need {_GROWTH_MIN_STARS})"
    order = np.argsort(-np.where(ok, flux, -np.inf))[:n_ok]
    n_top = max(_GROWTH_MIN_STARS, int(round(_GROWTH_TOP_FRAC * n_ok)))
    top = order[:n_top]
    r_ref = float(np.median(r_std[top]))
    r_big = float(np.clip(_GROWTH_BIG_K * r_ref, 8.0, 30.0))
    rin_b = r_big + 2.0
    rout_b = rin_b + max(6.0, 0.5 * r_big)

    keep = []
    for i in top:                                  # brightest first
        x, y = xs[i], ys[i]
        if not (rout_b + 1.0 <= x < W - rout_b - 1.0 and rout_b + 1.0 <= y < H - rout_b - 1.0):
            continue
        d = np.hypot(xs - x, ys - y)
        near = (d > 0) & (d < rout_b + 3.0) & np.isfinite(flux)
        if np.any(near) and float(np.sum(flux[near])) > _GROWTH_NEIGHBOUR * flux[i]:
            continue
        keep.append(int(i))
        if len(keep) >= _GROWTH_MAX_STARS:
            break
    if len(keep) < _GROWTH_MIN_STARS:
        return None, (f"only {len(keep)} bright isolated stars to measure it on "
                      f"(need {_GROWTH_MIN_STARS})")
    gx = xs[keep]
    gy = ys[keep]

    radii = np.array([r for r in _GROWTH_RADII if r < r_big - 0.5], dtype=np.float64)
    nr = int(radii.size)
    area_big = np.pi * r_big * r_big
    area_sky = np.pi * (rout_b * rout_b - rin_b * rin_b)
    T = np.zeros((3, gx.size), dtype=np.float64)
    S = np.zeros((3, nr, gx.size), dtype=np.float64)
    bad = np.zeros(gx.size, dtype=bool)
    for c in range(3):
        ch = np.ascontiguousarray(img[..., c], dtype=np.float32)
        tot = sep.sum_circle(ch, gx, gy, r_big, subpix=5)
        sky = sep.sum_circann(ch, gx, gy, rin_b, rout_b, subpix=5)
        bad |= (np.asarray(tot[-1]).astype(np.int64) | np.asarray(sky[-1]).astype(np.int64)) != 0
        T[c] = np.asarray(tot[0], dtype=np.float64) - np.asarray(sky[0], dtype=np.float64) / area_sky * area_big
        for k in range(nr):
            rk = float(radii[k])
            rin, rout = _annulus_for_radius(rk)
            rin = float(rin)
            rout = float(rout)
            raw = sep.sum_circle(ch, gx, gy, rk, subpix=5)
            ann = sep.sum_circann(ch, gx, gy, rin, rout, subpix=5)
            bad |= (np.asarray(raw[-1]).astype(np.int64) | np.asarray(ann[-1]).astype(np.int64)) != 0
            S[c, k] = (np.asarray(raw[0], dtype=np.float64)
                       - np.asarray(ann[0], dtype=np.float64) / (np.pi * (rout * rout - rin * rin)) * (np.pi * rk * rk))
    good = (~bad & np.all(np.isfinite(T), axis=0) & np.all(T > 0, axis=0)
            & np.all(np.isfinite(S), axis=(0, 1)) & np.all(S > 0, axis=(0, 1)))
    n = int(np.count_nonzero(good))
    if n < _GROWTH_MIN_STARS:
        return None, f"only {n} bright isolated stars to measure it on (need {_GROWTH_MIN_STARS})"
    T = T[:, good]
    S = S[:, :, good]
    w = np.minimum(T[1], np.percentile(T[1], 80.0))

    def _curve(c):
        q_out = np.ones(nr, dtype=np.float64)
        se_out = np.zeros(nr, dtype=np.float64)
        for k in range(nr):
            q = (S[c, k] / S[1, k]) / (T[c] / T[1])
            med = float(np.median(q))
            sig = 1.4826 * float(np.median(np.abs(q - med)))
            g = np.abs(q - med) <= 3.0 * sig if sig > 0 else np.ones(q.size, dtype=bool)
            ww = w[g]
            m = float(np.sum(ww * q[g]) / np.sum(ww))
            q_out[k] = m
            se_out[k] = float(np.sqrt(np.sum((ww * (q[g] - m)) ** 2)) / np.sum(ww))
        return q_out, se_out

    rg, se_rg = _curve(0)
    bg, se_bg = _curve(2)
    if not (np.all(np.isfinite(rg)) and np.all(np.isfinite(bg))
            and np.all((rg > 0.5) & (rg < 2.0)) and np.all((bg > 0.5) & (bg < 2.0))):
        return None, "the measured curve is not usable"
    growth = {
        "r": np.append(radii, r_big),
        "rg": np.append(rg, 1.0), "bg": np.append(bg, 1.0),
        "se_rg": np.append(se_rg, 0.0), "se_bg": np.append(se_bg, 0.0),
        "n": n, "r_big": r_big,
    }
    return growth, f"{n} bright stars, whole star = {r_big:.1f} px"


def apply_star_colour_growth(phots: list, radii, growth) -> Optional[dict]:
    """Scale each star's R and B sums (in place, in the dicts
    measure_stars_rgb_photometry returned) to the colour of the whole star:
    star_sum_R /= rg(r), star_sum_B /= bg(r), r the star's own aperture.

    Nothing is changed, and None returned, when the curve is known worse than
    _GROWTH_MAX_SE at the stars' median aperture. Otherwise returns
    {"r": median aperture, "R": factor on R there, "B": factor on B there,
    "se_R", "se_B", "n": growth stars}.
    """
    if growth is None or not phots:
        return None
    rs = np.broadcast_to(np.asarray(radii, dtype=np.float64), (len(phots),))
    has = np.array([p is not None for p in phots], dtype=bool)
    if not np.any(has):
        return None
    r_med = float(np.median(rs[has]))
    se_r = float(np.interp(r_med, growth["r"], growth["se_rg"]))
    se_b = float(np.interp(r_med, growth["r"], growth["se_bg"]))
    if max(se_r, se_b) > _GROWTH_MAX_SE:
        return None
    f_r = 1.0 / np.interp(rs, growth["r"], growth["rg"])
    f_b = 1.0 / np.interp(rs, growth["r"], growth["bg"])
    for i, p in enumerate(phots):
        if p is None:
            continue
        p["R"]["star_sum"] = float(p["R"]["star_sum"]) * float(f_r[i])
        p["B"]["star_sum"] = float(p["B"]["star_sum"]) * float(f_b[i])
    return {"r": r_med,
            "R": float(1.0 / np.interp(r_med, growth["r"], growth["rg"])),
            "B": float(1.0 / np.interp(r_med, growth["r"], growth["bg"])),
            "se_R": se_r, "se_B": se_b, "n": int(growth["n"])}


def correct_star_colours_for_aperture(img_rgb_f32, sources, phots: list, radii, *,
                                      sat_img=None, tag: str = "") -> str:
    """The whole step for SPCC / SSSC: measure the colour growth curve on the
    detected `sources` (SEP records: x, y, a, flux), scale `phots` in place,
    and return the line for the log. Never raises: a failure leaves the sums
    as measured."""
    try:
        growth, note = star_colour_growth(
            img_rgb_f32,
            np.asarray(sources["x"], dtype=np.float64), np.asarray(sources["y"], dtype=np.float64),
            np.asarray(sources["a"], dtype=np.float64), np.asarray(sources["flux"], dtype=np.float64),
            sat_img=sat_img)
        if growth is None:
            return f"{tag}Aperture correction not applied: {note}."
        done = apply_star_colour_growth(phots, radii, growth)
        if done is None:
            return (f"{tag}Aperture correction not applied: the star sizes per channel "
                    f"could not be measured to 0.5 % ({note}).")
        return (f"{tag}Aperture correction for star size per channel: inside the {done['r']:.1f} px "
                f"aperture a star shows {100.0 / done['R']:.1f} % of its R/G and {100.0 / done['B']:.1f} % "
                f"of its B/G, so star R x{done['R']:.3f} (±{100.0 * done['se_R']:.2f} %), "
                f"B x{done['B']:.3f} (±{100.0 * done['se_B']:.2f} %), G unchanged ({note}).")
    except Exception as e:
        return f"{tag}Aperture correction not applied ({type(e).__name__}: {e})."


def saturated_star_mask(img_rgb: np.ndarray, xs, ys, rs, *, frac: float = 0.95) -> np.ndarray:
    """True for each star too bright to measure a colour from.

    A star is flagged when its core (the pixels within r of its centre) is
    flat-topped in some channel, 4 or more pixels within 0.3 % of that
    channel's peak, or reaches `frac` of the brightest cores' level in any
    channel. The brightest cores stand for the level the frame clips at: a
    calibrated master does not clip at 1.0 once darks and flats are applied.
    The same test as NBExtract's (nbextract.star_aperture_photometry).

    A clipped core loses a different share of its flux in each channel, so
    the star's measured colour is wrong, and a few such stars tilt the colour
    fit (46 of 500 calibrators on an NGC 6819 master, 2026-12-21). When no
    star is saturated this costs the one or two brightest.

    Stars whose core has no finite pixel are not flagged here; the
    photometry drops them itself.
    """
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    n = int(xs.size)
    flagged = np.zeros(n, dtype=bool)
    if n == 0:
        return flagged
    rs = np.broadcast_to(np.asarray(rs, dtype=np.float64), (n,))
    img = np.asarray(img_rgb)
    if img.ndim == 2:
        img = img[..., None]
    H, W = img.shape[:2]
    nch = min(3, img.shape[2])
    scale = 255.0 if img.dtype == np.uint8 else 1.0
    peaks = np.full((n, nch), np.nan, dtype=np.float64)
    for i in range(n):
        x, y, r = float(xs[i]), float(ys[i]), float(rs[i])
        if not (np.isfinite(x) and np.isfinite(y) and np.isfinite(r)):
            continue
        rr = int(np.ceil(r))
        x0 = max(0, int(x) - rr); x1 = min(W, int(x) + rr + 2)
        y0 = max(0, int(y) - rr); y1 = min(H, int(y) + rr + 2)
        if x1 <= x0 or y1 <= y0:
            continue
        gy, gx = np.mgrid[y0:y1, x0:x1]
        inside = np.hypot(gx - x, gy - y) <= r
        if not inside.any():
            continue
        core = img[y0:y1, x0:x1, :nch][inside].astype(np.float64) / scale
        for c in range(nch):
            v = core[:, c]
            v = v[np.isfinite(v)]
            if v.size == 0:
                continue
            top = float(v.max())
            peaks[i, c] = top
            if top > 0 and int(np.count_nonzero(v >= top * (1.0 - 0.003))) >= 4:
                flagged[i] = True
    ok = np.all(np.isfinite(peaks), axis=1)
    if np.any(ok):
        ref = peaks[ok].max(axis=0)
        near = ok & np.any(peaks >= frac * ref[None, :], axis=1) & np.all(ref > 0)
        flagged |= near
    return flagged


def drop_saturated_matches(img_rgb: np.ndarray, matches: list) -> int:
    """Remove (in place) the matched stars saturated_star_mask flags, each
    measured over the photometry aperture r = clip(2.5 a, 2, 12). Returns how
    many were removed."""
    if not matches:
        return 0
    rs = [float(np.clip(2.5 * float(m.get("a", 1.5)), 2.0, 12.0)) for m in matches]
    sat = saturated_star_mask(img_rgb, [float(m["x"]) for m in matches],
                              [float(m["y"]) for m in matches], rs)
    n = int(np.count_nonzero(sat))
    if n:
        matches[:] = [m for m, s in zip(matches, sat) if not s]
    return n


_SASP_TABLE_CACHE: dict = {}      # path -> ((mtime_ns, size), {EXTNAME: {...}})


def _sasp_tables(path: str) -> dict:
    """Every curve / SED table in a SASP-format FITS file, read once per
    session: {EXTNAME (upper case): {"ctype": ..., "WAVELENGTH": ...,
    "THROUGHPUT"/"FLUX": ...}}. Re-read when the file changes (the Curve
    Manager writes the user file). The shipped file has 351 tables; opening it
    and finding one cost about 0.3 s every time."""
    st = os.stat(path)
    stamp = (st.st_mtime_ns, st.st_size)
    hit = _SASP_TABLE_CACHE.get(path)
    if hit is not None and hit[0] == stamp:
        return hit[1]
    tables: dict = {}
    with fits.open(path, memmap=False) as hd:
        for hdu in hd:
            if not isinstance(hdu, fits.BinTableHDU):
                continue
            key = str(hdu.name).strip().upper()
            if not key or key in tables:          # first one wins, as hd[name] did
                continue
            entry = {"ctype": str(hdu.header.get("CTYPE", "")).upper(),
                     "extname": hdu.header.get("EXTNAME", "")}
            try:
                names = set(hdu.columns.names)
                for col in ("WAVELENGTH", "THROUGHPUT", "FLUX"):
                    if col in names:
                        entry[col] = np.array(hdu.data[col])
            except Exception:
                pass
            tables[key] = entry
    _SASP_TABLE_CACHE[path] = (stamp, tables)
    return tables


def _read_sasp_tables(paths, names, value_col: str) -> dict:
    """{name: (wavelength in Å, values)} for each curve or SED name, from the
    first file in `paths` that has it (user curves before the shipped ones,
    as before). Names that no file has are left out."""
    out: dict = {}
    want = [n for n in dict.fromkeys(names) if n and n != "(None)"]
    for p in paths:
        missing = [n for n in want if n not in out]
        if not missing:
            break
        try:
            tables = _sasp_tables(p)
        except FileNotFoundError:
            continue
        for n in missing:
            t = tables.get(str(n).strip().upper())
            if t is not None and "WAVELENGTH" in t and value_col in t:
                out[n] = (_ensure_angstrom(np.asarray(t["WAVELENGTH"]).astype(float)),
                          np.asarray(t[value_col]).astype(float))
    if value_col == "THROUGHPUT":
        # An NB_ narrowband name no file holds (a preset from another computer,
        # the command line) is built from the line and bandwidth it names.
        from setiastro.saspro.spectral_nb import curve as _nb_curve
        for n in want:
            if n not in out:
                c = _nb_curve(n)
                if c is not None:
                    out[n] = c
    return out


SIMBAD_FIELDS = ("sp", "B", "V", "R", "ra", "dec", "main_id")
SIMBAD_LEGACY_FIELDS = ("sp", "flux(B)", "flux(V)", "flux(R)", "ra(d)", "dec(d)", "main_id")


class _SimbadPrefetch:
    """The SIMBAD region query on a plain Python thread, so the window keeps
    painting while it runs and no modal progress box is needed.

    Start it after star detection, not before: sep.extract holds the GIL for
    seconds at a time, so an overlapping query stalls until its mirror probe
    times out and fails over (measured 2026-11-28).

    Nothing here touches Qt. Status lines are kept for the GUI thread to show,
    and retries sleep with time.sleep (cds_health's default sleep pumps Qt
    events). with_ids adds SIMBAD's identifier list to each row, so the
    "Gaia DR3 <id>" lookup needs no second query.
    """

    def __init__(self, center_sky, radius, *, with_ids: bool = False, timeout: float = 30.0):
        import threading
        self.result = None
        self.messages: list = []
        self._done = threading.Event()
        extra = ("ids",) if with_ids else ()
        self._fields = SIMBAD_FIELDS + extra
        self._legacy = SIMBAD_LEGACY_FIELDS + extra
        self._args = (center_sky, radius, float(timeout))
        threading.Thread(target=self._run, name="sfcc-simbad", daemon=True).start()

    def _run(self):
        center_sky, radius, timeout = self._args
        try:
            budget = cds_health.Budget()
            simbad = cds_health.prepare_simbad(
                status_cb=self.messages.append, timeout=timeout,
                fields=self._fields, legacy_fields=self._legacy)
            if simbad is not None:
                self.result = cds_health.call_simbad(
                    simbad.query_region, center_sky, radius=radius,
                    status_cb=self.messages.append, budget=budget, attempts=2,
                    sleep=time.sleep, label="SIMBAD region query")
        except Exception as e:                       # noqa: BLE001
            self.messages.append(f"SIMBAD query failed: {e} — continuing without SIMBAD.")
        finally:
            self._done.set()

    def done(self) -> bool:
        return self._done.is_set()

    def wait(self):
        """Block the caller (the GUI thread) until the query ends, keeping the
        window painting. Returns the result table or None."""
        while not self._done.wait(0.05):
            QApplication.processEvents()
        return self.result


def _simbad_gaia_dr3_id(ids_value) -> Optional[int]:
    """The Gaia DR3 source id in a SIMBAD "ids" string ("HD 1|Gaia DR3 123|..."),
    or None."""
    try:
        for part in str(ids_value).split("|"):
            part = part.strip()
            if part.startswith("Gaia DR3 "):
                return int(part[len("Gaia DR3 "):].strip())
    except (TypeError, ValueError):
        pass
    return None


def _image_root(img):
    """The array that owns `img`'s memory (a Preview-tab document returns a
    fresh slice of its parent on every access), or None."""
    root = img
    while isinstance(getattr(root, "base", None), np.ndarray):
        root = root.base
    return root


class _RunButtonState(QObject):
    """The run button after a successful calibration: a quiet "Calibrated ✓"
    instead of the bright Calibrate, which read as "press me again". It goes
    back to Calibrate as soon as another run would mean something: a setting
    changes, another view becomes active, or the calibrated image changes
    (Undo, any edit). It stays clickable in the done state.

    Texts come in already translated by the dialog (tr() context = the dialog).
    Call shutdown() when the dialog closes: it is connected to the main
    window and to the calibrated document.
    """

    def __init__(self, dlg, button, idle_text: str, done_text: str,
                 idle_tip: str, done_tip: str):
        super().__init__(dlg)
        self._btn = button
        self._idle = (idle_text, idle_tip)
        self._done_ui = (done_text, done_tip)
        self.done = False
        self._doc = None
        self._root = None
        self._shape = None
        self._main = getattr(dlg, "main_win", None)
        self._follow_conn = None
        if self._main is not None and hasattr(self._main, "currentDocumentChanged"):
            try:
                self._main.currentDocumentChanged.connect(self._on_active_changed)
                self._follow_conn = True
            except Exception:
                self._follow_conn = None

    def watch(self, *widgets):
        """Any change to these controls re-arms the button."""
        for w in widgets:
            if w is None:
                continue
            for sig in ("currentIndexChanged", "toggled", "valueChanged", "textChanged"):
                s = getattr(w, sig, None)
                if s is not None:
                    try:
                        s.connect(self.rearm)
                        break
                    except Exception:
                        pass

    def _same_image(self, doc) -> bool:
        img = getattr(doc, "image", None)
        return (img is not None and self._root is not None
                and _image_root(img) is self._root and img.shape == self._shape)

    def mark_done(self, doc):
        self._release_doc()
        img = getattr(doc, "image", None) if doc is not None else None
        if img is None:
            return
        self._doc = doc
        self._root = _image_root(img)
        self._shape = img.shape
        try:
            doc.changed.connect(self._on_doc_changed)
        except Exception:
            pass
        self.done = True
        self._btn.setText(self._done_ui[0])
        self._btn.setToolTip(self._done_ui[1])
        self._btn.setStyleSheet("")
        self._btn.setDefault(False)

    def rearm(self, *_):
        if not self.done:
            return
        self.done = False
        self._release_doc()
        self._btn.setText(self._idle[0])
        self._btn.setToolTip(self._idle[1])
        self._btn.setStyleSheet(_primary_button_sheet())
        self._btn.setDefault(True)

    def _on_doc_changed(self):
        if self.done and not self._same_image(self._doc):
            self.rearm()

    def _on_active_changed(self, doc):
        if self.done and not self._same_image(doc):
            self.rearm()

    def _release_doc(self):
        if self._doc is not None:
            try:
                self._doc.changed.disconnect(self._on_doc_changed)
            except Exception:
                pass
        self._doc = None
        self._root = None
        self._shape = None

    def shutdown(self, *_):
        self._release_doc()
        if self._follow_conn and self._main is not None:
            try:
                self._main.currentDocumentChanged.disconnect(self._on_active_changed)
            except Exception:
                pass
        self._follow_conn = None


def _primary_button_sheet() -> str:
    """The run button: the theme's selection colour, the one thing to press."""
    from setiastro.saspro.widgets.theme_colors import CONTROL_RADIUS, theme_colors
    c = theme_colors()
    return (
        f"QPushButton {{ background: {c.accent.name()}; color: {c.on_accent.name()};"
        f" border: 1px solid {c.accent.name()}; border-radius: {CONTROL_RADIUS}px;"
        f" padding: 5px 18px; font-weight: bold; }}"
        f" QPushButton:hover {{ background: {c.accent_hover.name()}; }}"
        f" QPushButton:disabled {{ background: {c.raised.name()}; color: {c.muted.name()};"
        f" border-color: {c.line.name()}; }}")


def _relayout_on_draw(fig, rect=None) -> None:
    """Lay the axes out again on every draw: the results panel may still be
    hidden, or about to grow, when the charts are made. Also sets the
    smaller type a grid of four to six charts needs. `rect` keeps room for
    a suptitle."""
    for ax in fig.axes:
        ax.title.set_fontsize(10)
        ax.xaxis.label.set_fontsize(8)
        ax.yaxis.label.set_fontsize(8)
        ax.tick_params(labelsize=7)
        leg = ax.get_legend()
        if leg is not None:
            for t in leg.get_texts():
                t.set_fontsize(7)
    if getattr(fig, "_suptitle", None) is not None:
        fig._suptitle.set_fontsize(10)
    try:
        if rect is not None:
            fig.set_layout_engine("tight", rect=rect)
        else:
            fig.set_layout_engine("tight")
    except Exception:
        try:
            fig.set_tight_layout(True)
        except Exception:
            pass


def _star_source_counts(star_list: list):
    """Where each star's spectrum comes from, in exclusive buckets:
    (Gaia XP, Pickles via SIMBAD type, Pickles via B-V, none)."""
    n_gaia_xp = sum(1 for s in star_list if s.get("gaia_source_id") is not None)
    n_simbad_pickles = sum(1 for s in star_list
                           if s.get("gaia_source_id") is None
                           and s.get("sp_source") == "simbad"
                           and s.get("pickles_match") is not None)
    n_bv_pickles = sum(1 for s in star_list
                       if s.get("gaia_source_id") is None
                       and s.get("sp_source") == "bv_inferred")
    n_none = len(star_list) - n_gaia_xp - n_simbad_pickles - n_bv_pickles
    return n_gaia_xp, n_simbad_pickles, n_bv_pickles, n_none


def _draw_star_summary(ax_types, ax_sources, star_list: list, templates_for_hist: list):
    """The two star charts: spectral-type distribution (Pickles + B-V inferred)
    and where each star's spectrum came from."""
    if templates_for_hist:
        uniq, cnt = np.unique(templates_for_hist, return_counts=True)
        ax_types.bar(uniq, cnt, edgecolor="black", color="#5588cc", label="Pickles")
    bv_types = [s["sp_clean"] for s in star_list
                if s.get("sp_source") == "bv_inferred" and s.get("sp_clean")]
    if bv_types:
        bv_uniq, bv_cnt = np.unique(bv_types, return_counts=True)
        ax_types.bar(bv_uniq, bv_cnt, edgecolor="black", color="#cc8844",
                     alpha=0.7, label="B-V inferred")
    ax_types.set_xlabel("Spectral Type")
    ax_types.set_ylabel("Count")
    ax_types.set_title("Spectral Type Distribution")
    ax_types.tick_params(axis="x", rotation=90)
    ax_types.grid(axis="y", linestyle="--", alpha=0.3)
    if templates_for_hist or bv_types:
        ax_types.legend(fontsize=8)
    # Dozens of Pickles types: label every n-th bar so the names can be read.
    ticks = ax_types.get_xticklabels()
    if len(ticks) > 24:
        step = int(np.ceil(len(ticks) / 24.0))
        for i, t in enumerate(ticks):
            t.set_visible(i % step == 0)

    n_gaia_xp, n_simbad_pickles, n_bv_pickles, n_none = _star_source_counts(star_list)
    labels, sizes, colors = [], [], []
    for label, size, color in [
        (f"Gaia XP ({n_gaia_xp})",               n_gaia_xp,        "#44cc88"),
        (f"Pickles/SIMBAD ({n_simbad_pickles})",  n_simbad_pickles, "#5588cc"),
        (f"Pickles/B-V ({n_bv_pickles})",         n_bv_pickles,     "#cc8844"),
        (f"No spectrum ({n_none})",                n_none,           "#555555"),
    ]:
        if size > 0:
            labels.append(label)
            sizes.append(size)
            colors.append(color)
    if sizes:
        # Names in a legend, not on the wedges: thin wedges piled their
        # labels on top of each other.
        wedges, _t, _a = ax_sources.pie(
            sizes, colors=colors, startangle=90, counterclock=False,
            autopct=lambda p: f"{p:.0f}%" if p >= 4 else "",
            pctdistance=0.72, textprops={"fontsize": 8})
        ax_sources.legend(wedges, labels, loc="center left", bbox_to_anchor=(0.92, 0.5),
                          fontsize=8, frameon=False)
    ax_sources.set_title("Calibration Source Breakdown")
    return n_gaia_xp, n_simbad_pickles, n_bv_pickles, n_none

# The SASP Viewer lives in sasp_viewer.py (a star through the optical chain).


def _sfcc_status(self, msg: str):
    # Prefer label if present, else print
    try:
        if getattr(self, "count_label", None) is not None:
            self.count_label.setText(msg)
    except Exception:
        pass
    print(msg)
    try:
        from PyQt6.QtWidgets import QApplication
        QApplication.processEvents()
    except Exception:
        pass


class HeadlessCalibrationError(RuntimeError):
    """A headless SPCC / SSSC run stopped where the window would have shown a
    message (spectral_calibration_preset: a bundle step or a dropped preset)."""


class _HeadlessMessageBox:
    """QMessageBox for a calibration window driven with nobody watching. A
    warning or error ends the run with its text instead of waiting on a box no
    one can see; information is dropped; a question is answered No."""
    StandardButton = QMessageBox.StandardButton
    Icon = QMessageBox.Icon

    @staticmethod
    def warning(_parent, title, text="", *a, **k):
        raise HeadlessCalibrationError(f"{title}: {text}" if text else str(title))

    critical = warning

    @staticmethod
    def information(*a, **k):
        return QMessageBox.StandardButton.Ok

    @staticmethod
    def question(*a, **k):
        return QMessageBox.StandardButton.No


def _message_box_for(dlg):
    """QMessageBox, or the headless stand-in when `dlg` runs headless."""
    return _HeadlessMessageBox if getattr(dlg, "_headless", False) else QMessageBox


# ── Fixes offered as buttons (widgets/action_prompt.py), shared with SSSC and
#    NBExtract. Headless runs never prompt: they report through the caller's
#    QMessageBox (or headless stand-in) exactly as before.

def _tr_cal(text: str) -> str:
    return QCoreApplication.translate("SpectralCalibration", text)


# The σ the "change σ" buttons step to: the Auto ladder, plus 2 (the spin
# boxes' minimum).
_SIGMA_STEPS = (2, 3, 5, 8, 12, 25, 50, 100)
_AUTO_SIGMA_FLOOR = 3.0          # the loosest σ on SFCC's and SSSC's Auto ladder


def _sigma_fix_actions(dlg, sigma: float, *, too_many: bool = False,
                       auto_applies: bool = True, best_role: str = "recommended") -> list:
    """Buttons that change a calibration window's star-detection σ, for a
    detection at `sigma` that found no stars (or, with `too_many`, far more
    detections than stars): Auto σ when it is off, and the next σ step down
    (up). Each sets the window's own controls, which save their settings.
    `auto_applies=False`: the detection always uses the spin value
    (NBExtract's re-detection). Empty when no σ would do better, e.g. Auto
    already went down its whole ladder."""
    from setiastro.saspro.widgets.action_prompt import Action
    spin = getattr(dlg, "sep_thr_spin", None)
    if spin is None:
        return []
    chk = getattr(dlg, "auto_sigma_chk", None) if auto_applies else None
    if chk is not None and chk.isChecked():
        return []
    s = float(sigma)
    out = []
    if chk is not None and (too_many or s > _AUTO_SIGMA_FLOOR):
        out.append(Action(
            "sigma_auto", _tr_cal("Use Auto σ and Retry"), best_role,
            _tr_cal("Tries σ = 100 down to 3 and keeps the strictest σ that finds "
                    "enough stars, then runs this step again."),
            run=lambda: chk.setChecked(True)))
    if too_many:
        new = next((v for v in _SIGMA_STEPS if v > s), None)
        label = _tr_cal("Raise σ to {0} and Retry")
        detail = _tr_cal("Finds only stars brighter than {0}× the background noise, "
                         "then runs this step again.")
    else:
        new = next((v for v in reversed(_SIGMA_STEPS) if v < s), None)
        label = _tr_cal("Lower σ to {0} and Retry")
        detail = _tr_cal("Also finds fainter stars, down to {0}× the background noise, "
                         "then runs this step again.")
    if new is not None and spin.minimum() <= new <= spin.maximum():
        out.append(Action("sigma_set", label.format(new), "advanced", detail.format(new),
                          run=lambda v=int(new): spin.setValue(v)))
    return out


def _ask_sigma_retry(dlg, msgbox, title: str, text: str, sigma: float, *,
                     too_many: bool = False, level: str = "critical") -> bool:
    """Star detection found no stars (or far too many). When another σ would
    do better, offer it as buttons and apply the one picked: True = run the
    step again. Otherwise, and in headless runs, `msgbox` reports `text`."""
    actions = ([] if getattr(dlg, "_headless", False)
               else _sigma_fix_actions(dlg, sigma, too_many=too_many))
    if not actions:
        getattr(msgbox, level)(dlg, title, text)
        return False
    from setiastro.saspro.widgets.action_prompt import ask_action
    return ask_action(dlg, title, text, actions) is not None


def _ask_solve_retry(dlg, msgbox, title: str, text: str, tool: str) -> bool:
    """The image's plate solution is missing or can't be used. Offer to solve
    it now (plate_solution_check.offer_plate_solve): True = solved, run the
    step again. Headless runs never prompt: `msgbox` reports `text`."""
    if getattr(dlg, "_headless", False):
        msgbox.critical(dlg, title, text)
        return False
    from setiastro.saspro.plate_solution_check import offer_plate_solve
    dm = getattr(dlg, "doc_manager", None)
    doc = getattr(dlg, "_run_doc", None)          # the image this run is pinned to
    if doc is None:
        doc = dm.get_active_document() if dm is not None else None
    return offer_plate_solve(dlg, doc, tool=tool, text=text)


def _gaia_library_action(dlg, role: str = "recommended"):
    """A button that opens the Gaia Local Library (the main window's action),
    or None when there is no main window to open it from."""
    from setiastro.saspro.plate_solution_check import _main_window_of
    from setiastro.saspro.widgets.action_prompt import Action
    main = getattr(dlg, "main_win", None)
    if getattr(main, "act_gaia_database", None) is None:
        main = _main_window_of(dlg)
    act = getattr(main, "act_gaia_database", None)
    if act is None:
        return None
    return Action("gaia_library", _tr_cal("Open the Gaia Library"), role,
                  _tr_cal("Opens the Gaia Local Library, where more Gaia XP spectra can be "
                          "installed. Calibrate again once they are in."),
                  run=act.trigger)


# ── Linear or stretched? (SASPRO_SPCC_LINEAR_CHECK_V1) ──────────────────────
def looks_stretched(img) -> bool:
    """True when `img` is clearly stretched (first_steps_tour.stretch_state);
    the run asks first. Its "unsure" band, fairly bright highlights over a dark
    background, held only linear files when measured (a bright object, a raw
    mosaic), so a run is not held up for it."""
    from setiastro.saspro.first_steps_tour import stretch_state
    return stretch_state(img) == "stretched"


def _stretched_text(tool: str) -> str:
    return _tr_cal(
        "This image appears to be non-linear (stretched). {0} measures the brightness of the "
        "stars, which only works on linear data. Run it on the linear image, before any "
        "stretch.").format(tool)


def _confirm_linear(dlg, tool: str, img) -> bool:
    """Before a run: ask when the image looks stretched. True = calibrate.
    The test is a judgement on the background, so the user may overrule it."""
    try:
        if img is None or not looks_stretched(img):
            return True
    except Exception:
        return True
    _sfcc_status(dlg, "This image looks stretched (non-linear): asking before calibrating.")
    from setiastro.saspro.widgets.action_prompt import Action, ask_action
    key = ask_action(
        dlg, _tr_cal("This Image Looks Stretched"), _stretched_text(tool),
        [Action("go", _tr_cal("Calibrate Anyway"), "advanced",
                _tr_cal("Use this only if the image is linear. On stretched data the "
                        "colours come out wrong."))])
    if key != "go":
        _sfcc_status(dlg, "Not calibrating: the image looks stretched.")
    return key == "go"


def _count_spectrum_stars(matches: list, star_list: list) -> int:
    """How many matched stars have something to predict their colour from: a
    Gaia XP spectrum in the library, or a spectral type for a template."""
    n = 0
    for m in matches:
        si = int(m.get("sim_index", -1))
        star = star_list[si] if 0 <= si < len(star_list) else {}
        if (star.get("gaia_source_id") is not None or m.get("template")
                or star.get("pickles_match") or star.get("sp_clean")):
            n += 1
    return n


def _spectrum_stars_saturated(dlg, msgbox, tool: str, n_spec: int, n_left: int,
                              n_sat: int, n_all: int, img) -> bool:
    """The saturated-star rule took the calibration stars: `n_left` of the
    `n_spec` stars that have a spectrum are left. True = a message has been
    shown and the run stops here.

    Stops when none is left, and when nine in ten are gone from an image that
    does not look linear. The first case used to run on to "no star has a
    spectrum" with an offer to install more spectra (a user's NGC 1365 RGB,
    2026-12-26: 406 Gaia XP stars matched, 1,146 of 3,196 stars saturated, and
    the message sent him to the Gaia library he already had). The second
    calibrated a stretched image on the handful of stars left: NGC 6819
    stretched to a median of 0.25 lost all 719 XP stars and "calibrated" on 5
    template stars, k_B = 1.47.

    The share of saturated stars cannot tell a stretched image from a deep
    linear one whose bright stars are all clipped: linear masters lose 1-2 %
    of their stars to the rule and the same master after an ordinary stretch
    9-70 %, but a deep linear frame with every star of the installed groups
    clipped is in that range as well. The background noise can: see
    looks_stretched. So a linear-looking image with a few stars left
    calibrates on those, as before, and says so in the log."""
    if n_spec <= 0 or n_left * 10 > n_spec:
        return False
    try:
        linear = not looks_stretched(img)
    except Exception:
        linear = True
    if n_left and linear:
        _sfcc_status(dlg, f"{n_spec - n_left:,} of the {n_spec:,} stars with a spectrum are "
                          f"saturated: calibrating on the {n_left:,} left.")
        return False
    _sfcc_status(dlg, f"{n_spec - n_left:,} of the {n_spec:,} stars with a spectrum are saturated "
                      f"({n_sat:,} of {n_all:,} stars found): not calibrating.")
    title = _tr_cal("Calibration Stars Are Saturated")
    counts = (f"{n_spec:,}", f"{n_sat:,}", f"{n_all:,}", f"{n_left:,}")
    if n_left:
        text = _tr_cal(
            "Only {3} of the {0} stars that have a spectrum are not saturated in this image. "
            "({1} of the {2} stars found are saturated.)").format(*counts)
    else:
        text = _tr_cal(
            "All {0} stars that have a spectrum are saturated in this image, so none is left to "
            "measure a colour from. ({1} of the {2} stars found are saturated.)").format(*counts)
    if not linear:
        text += "\n\n" + _stretched_text(tool)
        msgbox.warning(dlg, title, text)
        return True
    text += "\n\n" + _tr_cal(
        "If this image has been stretched, run {0} on the linear image instead, before any "
        "stretch. If it is linear, the stars that are not saturated are fainter than the "
        "spectra installed: the Gaia Library's fainter groups cover them.").format(tool)
    act = None if getattr(dlg, "_headless", False) else _gaia_library_action(dlg, role="secondary")
    if act is None:
        msgbox.warning(dlg, title, text)
    else:
        from setiastro.saspro.widgets.action_prompt import ask_action
        ask_action(dlg, title, text, [act])
    return True


def _sfcc_busy(self, on: bool, msg: str | None = None):
    """Indeterminate progress if you have a QProgressBar named progress_bar (or similar)."""
    if msg:
        _sfcc_status(self, msg)

    pb = getattr(self, "progress_bar", None) or getattr(self, "progress", None)
    if pb is None:
        return

    try:
        pb.setVisible(on)
        if on:
            pb.setRange(0, 0)   # indeterminate
        else:
            pb.setRange(0, 100)
            pb.setValue(0)
    except Exception:
        pass


def _gaiaxp_synth_bvr(self, source_ids, *, status_cb=None, username=None, password=None, cache_dir=None):
    """
    Returns {source_id: {"B":..., "V":..., "R":...}} using GaiaXPy generate() with JKC system.
    """
    if status_cb is None:
        status_cb = lambda s: None

    # Local-only suppression: kill socket/file ResourceWarnings spam in this worker path
    warnings.filterwarnings("ignore", category=ResourceWarning)

    # Prevent TeX related noise if any plot code runs somewhere
    os.environ.setdefault("MPLBACKEND", "Agg")
    try:
        import matplotlib
        matplotlib.rcParams["text.usetex"] = False
    except Exception:
        pass

    generate, PhotometricSystem = _get_gaiaxpy_generate()
    if generate is None or PhotometricSystem is None:
        return {}
    
    ids = [int(x) for x in source_ids if x is not None]
    ids = list(dict.fromkeys(ids))
    if not ids:
        return {}

    if cache_dir:
        os.environ.setdefault("GAIAXPY_CACHE_DIR", str(cache_dir))

    status_cb(f"[SPCC] Gaia XP: generating synthetic JKC photometry for {len(ids)} Gaia sources…")

    df_parts = []
    total = len(ids)
    chunk = 10  # or 50

    for i in range(0, total, chunk):
        sub = ids[i:i+chunk]
        status_cb(f"[SPCC] Gaia XP: synthetic photometry {i+1}-{min(i+len(sub), total)} of {total}…")
        try:
            from PyQt6.QtWidgets import QApplication
            QApplication.processEvents()
        except Exception:
            pass

        with suppress_gaia_archive_banner():
            df_i = generate(
                sub,
                photometric_system=PhotometricSystem.JKC,
                save_file=False,
                username=username,
                password=password,
            )
        if df_i is not None and not getattr(df_i, "empty", False):
            df_parts.append(df_i)

    df = pd.concat(df_parts, ignore_index=True) if df_parts else None

    if df is None or getattr(df, "empty", False):
        return {}

    # Figure out source-id column
    sid_col = None
    for c in df.columns:
        if c.lower() in ("source_id", "sourceid", "gaia_source_id"):
            sid_col = c
            break
    if sid_col is None:
        for c in df.columns:
            cl = c.lower()
            if "source" in cl and "id" in cl:
                sid_col = c
                break
    if sid_col is None:
        return {}

    def pick_col(band: str):
        b = band.lower()
        # prefer common patterns
        for key in (f"{b}_mag", f"mag_{b}", f"{b}mag"):
            for c in df.columns:
                if c.lower() == key:
                    return c
        # fallback: anything containing band and 'mag' but not err
        for c in df.columns:
            cl = c.lower()
            if b in cl and "mag" in cl and "err" not in cl and "error" not in cl:
                return c
        return None

    b_col = pick_col("B")
    v_col = pick_col("V")
    r_col = pick_col("R")
    if not (b_col and v_col and r_col):
        return {}

    out = {}
    for _, row in df.iterrows():
        try:
            sid = int(row[sid_col])
            out[sid] = {"B": float(row[b_col]), "V": float(row[v_col]), "R": float(row[r_col])}
        except Exception:
            continue

    status_cb(f"[SPCC] Gaia XP: synthetic B/V/R available for {len(out)} sources")
    return out



def _infer_letter_from_bv(bv):
    if bv is None:
        return None
    try:
        bv = float(bv)
    except Exception:
        return None
    if not np.isfinite(bv):
        return None
    if bv < 0.00:
        return "B"
    elif bv < 0.30:
        return "A"
    elif bv < 0.58:
        return "F"
    elif bv < 0.81:
        return "G"
    elif bv < 1.40:
        return "K"
    else:
        return "M"


# ──────────────────────────────────────────────────────────────────────────────
# SFCC Dialog (rewired for "current view")
# ──────────────────────────────────────────────────────────────────────────────
class SFCCDialog(QDialog):
    """
    Spectral Flux Color Calibration dialog, adapted for SASpro's current view.
    Pass a 'view' adapter providing:
       - get_rgb_image(), set_rgb_image(...)
       - get_metadata()  [optional]
       - get_header()    [preferred for WCS; else we look in metadata]
    """
    # Named in the "plate solution looks wrong" prompt and its log lines.
    _PLATE_CHECK_TOOL = "SPCC"   # shown to users (the menu calls this tool SPCC)
    # fetch_stars types every star for SPCC: SIMBAD spectral types, Pickles
    # templates, synthetic B/V/R from Gaia XP. NBExtract calibrates on the
    # Gaia XP stars alone and turns this off; on a 99 Mpx IC 1805 master the
    # typing was about 20 s of Step 1 (profiled), and a SIMBAD round trip.
    _FETCH_SPECTRAL_TYPES = True
    def __init__(self, doc_manager, sasp_data_path, parent=None):
        super().__init__(parent)
        _force_mpl_no_tex()
        self.setWindowTitle(self.tr("Spectral Photometric Flux Color Calibration"))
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
        self.setMinimumSize(800, 600)

        self.doc_manager = doc_manager
        self.sasp_data_path = sasp_data_path
        self.user_custom_path = self._ensure_user_custom_fits()
        self.current_image = None
        self.current_header = None
        self.sasp_viewer_window = None
        self.main_win = parent

        # user custom file init … (unchanged)
        # ...
        self._reload_hdu_lists()
        self.star_list = []
        self._build_ui()
        # Factory state, before saved settings load. The curve library itself
        # (custom filters / sensors) is user data and is never touched.
        self._factory = snapshot_controls(self)
        self.load_settings()
        if getattr(self, "osc_chooser", None) is not None:     # NBExtract has no camera rows
            self.osc_chooser.load_saved()
        if getattr(self, "nb_balance_combo", None) is not None:  # NBExtract has none
            from setiastro.saspro.spectral_nb import load_balance
            load_balance(self)

        # persist combobox choices
        self.r_filter_combo.currentIndexChanged.connect(self.save_r_filter_setting)
        self.g_filter_combo.currentIndexChanged.connect(self.save_g_filter_setting)
        self.b_filter_combo.currentIndexChanged.connect(self.save_b_filter_setting)
        self.lp_filter_combo.currentIndexChanged.connect(self.save_lp_setting)
        self.lp_filter_combo2.currentIndexChanged.connect(self.save_lp2_setting)
        self.sens_combo.currentIndexChanged.connect(self.save_sensor_setting)
        self.star_combo.currentIndexChanged.connect(self.save_star_setting)
        self.finished.connect(lambda *_: self._cleanup())

        # Curve Manager writes -> refresh the filter / sensor combos live.
        # (Not in _cleanup: closing the SASP Viewer calls _cleanup too.)
        self._curve_lib_conn = None
        try:
            from setiastro.saspro.spectral_curves import curve_library_signals
            curve_library_signals().changed.connect(self.refresh_filter_sensor_lists)
            self._curve_lib_conn = True
        except Exception as e:
            print(f"[SPCC] curve library hook unavailable: {e}")
        self.finished.connect(lambda *_: self._disconnect_curve_library())

        self.grad_method = "poly3"
        if getattr(self, "grad_method_combo", None) is not None:      # no current layout builds it
            self.grad_method_combo.currentTextChanged.connect(lambda m: setattr(self, "grad_method", m))

    # ── View plumbing ───────────────────────────────────────────────────
    def _target_document(self):
        """The image this run works on: the one that was active when Calibrate
        was pressed, for the whole run (calibrate() pins it); the active image
        otherwise. Each step used to ask for the active image again, so a
        click on another view while the stars were being looked up moved the
        rest of the run onto that view."""
        doc = getattr(self, "_run_doc", None)
        return doc if doc is not None else self.doc_manager.get_active_document()

    def _get_active_image_and_header(self):
        doc = self._target_document()
        if doc is None:
            return None, None, None

        img = doc.image
        meta = doc.metadata or {}

        # Prefer the normalized WCS header if present, then fall back
        hdr = (
            meta.get("wcs_header") or
            meta.get("original_header") or
            meta.get("header")
        )

        return img, hdr, meta

    
    def _get_img_meta(self) -> Tuple[Optional[np.ndarray], dict]:
        """Try a few common shapes to obtain image + metadata from the view."""
        meta = {}
        img = None
        if hasattr(self.view, "get_image_and_metadata"):
            try:
                img, meta = self.view.get_image_and_metadata()
            except Exception:
                pass
        if img is None and hasattr(self.view, "get_rgb_image"):
            img = self.view.get_rgb_image()
        if not meta and hasattr(self.view, "get_metadata"):
            try:
                meta = self.view.get_metadata() or {}
            except Exception:
                meta = {}
        return img, (meta or {})

    def _get_header(self):
        header = None
        if hasattr(self.view, "get_header"):
            try:
                header = self.view.get_header()
            except Exception:
                header = None
        if header is None:
            # fall back to metadata
            _, meta = self._get_img_meta()
            header = meta.get("original_header") or meta.get("header")
        return header

    def _push_image(self, img: np.ndarray, meta: Optional[dict], step_name: str):
        """Send image back to the same current view."""
        if hasattr(self.view, "set_rgb_image"):
            self.view.set_rgb_image(img, meta or {}, step_name)
        elif hasattr(self.view, "set_image"):
            self.view.set_image(img, meta or {}, step_name=step_name)
        elif hasattr(self.view, "update_image"):
            self.view.update_image(img, meta or {}, step_name=step_name)
        else:
            # As a last resort, try attribute assignment (for custom apps)
            if hasattr(self.view, "image"):
                self.view.image = img
            if hasattr(self.view, "metadata"):
                self.view.metadata = meta or {}

    # ── File prep ───────────────────────────────────────────────────────

    def _ensure_user_custom_fits(self) -> str:
        app_data = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppDataLocation)
        os.makedirs(app_data, exist_ok=True)
        path = os.path.join(app_data, "usercustomcurves.fits")
        if not os.path.exists(path):
            fits.HDUList([fits.PrimaryHDU()]).writeto(path)
        return path

    # ── UI ──────────────────────────────────────────────────────────────

    def _superseded_banner(self) -> QWidget:
        """A note at the top of SFCC: it is the older tool, SSSC replaces it,
        and a button that opens SSSC and closes this window."""
        from PyQt6.QtWidgets import QFrame
        from setiastro.saspro.widgets.theme_colors import CARD_RADIUS, keep_themed, theme_colors

        box = QFrame(self)
        box.setObjectName("SfccSupersededBanner")
        keep_themed(box, lambda: (
            "#SfccSupersededBanner { background: %s; border: 1px solid %s; border-radius: %dpx; }"
            "#SfccSupersededBanner QLabel { background: transparent; }"
            % (theme_colors().selected.name(), theme_colors().border.name(), CARD_RADIUS)))
        row = QHBoxLayout(box)
        row.setContentsMargins(10, 8, 10, 8)
        msg = QLabel(self.tr(
            "SPCC is older technology and has been superseded by SSSC (Spectrophotometric "
            "Standard Star Calibration), which gives more accurate color. SPCC stays for "
            "existing workflows; for new images, use SSSC."), box)
        msg.setWordWrap(True)
        row.addWidget(msg, 1)
        btn = QPushButton(self.tr("Open SSSC"), box)
        btn.setToolTip(self.tr("Open SSSC on the active image and close this window."))
        btn.clicked.connect(self._switch_to_sssc)
        row.addWidget(btn, 0, Qt.AlignmentFlag.AlignVCenter)
        return box

    def _switch_to_sssc(self):
        main = self.main_win
        act = getattr(main, "act_sssc", None)
        if act is not None:
            act.trigger()
        elif callable(getattr(main, "SSSC_show", None)):
            main.SSSC_show()
        else:
            return
        self.close()

    def _build_ui(self):
        """One click: the settings on the left, Calibrate under them, and the
        results (hidden until the first run) on the right.

        NBExtract overrides this with its own one-click window (and keeps
        hidden stand-ins for the optical-chain combos this __init__ wires).
        """
        outer = QHBoxLayout(self)

        # ── Settings column ────────────────────────────────────────────
        self.settings_panel = QWidget()
        col = QVBoxLayout(self.settings_panel)
        col.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(self.settings_panel, 0)

        # SSSC supersedes SFCC: say so first, with one click to switch
        col.addWidget(self._superseded_banner())

        chain = QGroupBox(self.tr("Optical Chain"))
        form = QFormLayout(chain)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)

        self.star_combo = QComboBox()
        self.star_combo.addItem(self.tr("Vega (A0V)"), userData="A0V")
        for sed in getattr(self, "sed_list", []):
            if sed.upper() == "A0V": continue
            self.star_combo.addItem(sed, userData=sed)
        idx_g2v = self.star_combo.findData("G2V")
        if idx_g2v >= 0: self.star_combo.setCurrentIndex(idx_g2v)
        self.star_combo.setToolTip(self.tr(
            "The star that should come out white. G2V (the Sun) is the usual choice;\n"
            "an average spiral galaxy is close to it."))

        def _combo(items):
            cb = QComboBox(); cb.addItem("(None)"); cb.addItems(items)
            cb.setMinimumContentsLength(18)
            cb.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            return cb

        self.sens_combo       = _combo(self.sensor_list)
        self.r_filter_combo   = _combo(self.filter_list)
        self.g_filter_combo   = _combo(self.filter_list)
        self.b_filter_combo   = _combo(self.filter_list)
        self.lp_filter_combo  = _combo(self.filter_list)
        self.lp_filter_combo2 = _combo(self.filter_list)
        self.sens_combo.setToolTip(self.tr(
            "The mono camera's sensor (its chip, e.g. IMX571), applied to every channel. With a "
            "one-shot colour camera this shows 100%_QE_CURVE: the camera's curves already hold "
            "the sensor."))
        rgb_tip = self.tr(
            "This channel's filter (e.g. ANTLIA_V_PRO_SERIES_R) on a mono camera. With a one-shot "
            "colour camera, DSLR or smart telescope, choose it under Camera above: these rows then "
            "show its own colour curves.")
        for cb in (self.r_filter_combo, self.g_filter_combo, self.b_filter_combo):
            cb.setToolTip(rgb_tip)
        for cb in (self.lp_filter_combo, self.lp_filter_combo2):
            cb.setToolTip(self.tr(
                "Light-pollution or UV/IR-cut filters you added in the light path, or (None). An OSC "
                "camera's curves already include the cover glass or IR-cut filter built into the camera."))

        form.addRow(self.tr("Select White Reference:"), self.star_combo)
        form.addRow(self.tr("Sensor (QE):"), self.sens_combo)
        form.addRow(self.tr("R Filter:"), self.r_filter_combo)
        form.addRow(self.tr("G Filter:"), self.g_filter_combo)
        form.addRow(self.tr("B Filter:"), self.b_filter_combo)
        form.addRow(self.tr("LP/Cut Filter1:"), self.lp_filter_combo)
        form.addRow(self.tr("LP/Cut Filter2:"), self.lp_filter_combo2)
        for cb in (self.star_combo, self.sens_combo, self.r_filter_combo, self.g_filter_combo,
                   self.b_filter_combo, self.lp_filter_combo, self.lp_filter_combo2):
            lbl = form.labelForField(cb)
            if lbl is not None:
                lbl.setToolTip(cb.toolTip())
        from setiastro.saspro.spectral_osc import OscCameraChooser
        self.osc_chooser = OscCameraChooser(
            chain, getattr(self, "osc_cameras", {}),
            (self.r_filter_combo, self.g_filter_combo, self.b_filter_combo),
            sens_combo=self.sens_combo, filter_items=lambda: self.filter_list,
            sensor_items=lambda: self.sensor_list, settings_prefix="SFCC")
        self.osc_chooser.add_rows(form, self.sens_combo)
        from setiastro.saspro.spectral_channels import install as _channel_lists
        _channel_lists(self.r_filter_combo, self.g_filter_combo, self.b_filter_combo,
                       lambda: (self.user_custom_path, self.sasp_data_path),
                       lp_combos=(self.lp_filter_combo, self.lp_filter_combo2))
        from setiastro.saspro import spectral_nb
        self.nb_balance_combo = spectral_nb.add_balance_row(
            self, form, "SFCC", (self.r_filter_combo, self.g_filter_combo, self.b_filter_combo,
                                 self.lp_filter_combo, self.lp_filter_combo2))

        tools = QHBoxLayout()
        self.curve_mgr_btn = QPushButton(self.tr("Filter / Sensor Curves…"))
        self.curve_mgr_btn.setToolTip(self.tr(
            "Open the Curve Manager: add, label, edit, share or delete filter and sensor curves\n"
            "(paste data, import a CSV, digitize a chart image, or generate a bandpass)."))
        self.curve_mgr_btn.clicked.connect(self.open_curve_manager)
        self.open_sasp_btn = QPushButton(self.tr("Open SASP Viewer"))
        self.open_sasp_btn.setToolTip(self.tr(
            "Plot the filter, sensor and star curves against each other."))
        self.open_sasp_btn.clicked.connect(self.open_sasp_viewer)
        self.nb_btn = QPushButton(self.tr("Narrowband…"))
        self.nb_btn.setToolTip(self.tr(
            "Narrowband filters from their line and bandwidth: one per channel on a mono camera\n"
            "(SHO, HOO), or a dual-, tri- or quad-band filter in the LP/Cut row."))
        self.nb_btn.clicked.connect(lambda: spectral_nb.open_narrowband(self))
        tools.addWidget(self.curve_mgr_btn)
        tools.addWidget(self.nb_btn)
        tools.addWidget(self.open_sasp_btn)
        form.addRow(tools)
        col.addWidget(chain)

        opts = QGroupBox(self.tr("Options"))
        ol = QVBoxLayout(opts)
        self.neutralize_chk = QCheckBox(self.tr("Background Neutralization"))
        self.neutralize_chk.setChecked(True)
        self.neutralize_chk.setToolTip(self.tr(
            "Before calibrating, remove each channel's pedestal and make the sky background "
            "neutral gray. Calibration keeps the sky's colour as it is, so a sky that isn't "
            "gray going in stays tinted. Untick it if you have already neutralized the "
            "background with a sky sample you picked."))
        ol.addWidget(self.neutralize_chk)
        sig_row = QHBoxLayout()
        sig_lbl = QLabel(self.tr("Star detect σ:"))
        sig_row.addWidget(sig_lbl)
        self.sep_thr_spin = QSpinBox()
        self.sep_thr_spin.setRange(2, 100)
        self.sep_thr_spin.setValue(5)             # = load_settings' default, what users get
        sig_tip = self.tr(
            "Star detection threshold, in multiples of the background noise, used when Auto is "
            "off. Higher finds fewer, brighter stars; lower finds fainter ones. Default 5.")
        self.sep_thr_spin.setToolTip(sig_tip)
        sig_lbl.setToolTip(sig_tip)
        self.sep_thr_spin.valueChanged.connect(self.save_sep_threshold_setting)
        sig_row.addWidget(self.sep_thr_spin)
        self.auto_sigma_chk = QCheckBox(self.tr("Auto"))
        self.auto_sigma_chk.setToolTip(self.tr(
            "Auto σ waterfall:\n"
            "  Tries σ = 100, 50, 25, 12, 8, 5, 3 in order and stops at the\n"
            "  first value that yields ≥ 1200 detections. Removes the need to\n"
            "  guess a threshold for different fields.\n\n"
            "  Uncheck to use the manual σ value in the spin box."
        ))
        self.auto_sigma_chk.setChecked(True)
        self.auto_sigma_chk.toggled.connect(self._on_auto_sigma_toggled)
        sig_row.addWidget(self.auto_sigma_chk)
        sig_row.addStretch(1)
        self.sep_thr_spin.setEnabled(not self.auto_sigma_chk.isChecked())
        ol.addLayout(sig_row)
        col.addWidget(opts)
        col.addStretch(1)

        self.count_label = QLabel(self.tr("Calibrates the color of the active image (the image "
                                          "window you clicked last) from the spectra of its stars. "
                                          "It needs a plate solution and offers to make one."))
        self.count_label.setWordWrap(True)
        self.count_label.setMinimumWidth(300)
        col.addWidget(self.count_label)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 0)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setMaximumHeight(6)
        self.progress_bar.setVisible(False)
        col.addWidget(self.progress_bar)

        actions = QHBoxLayout()
        self.factory_reset_btn = make_reset_button(self)
        self.factory_reset_btn.clicked.connect(self._reset_to_factory)
        actions.addWidget(self.factory_reset_btn)
        actions.addStretch(1)
        self.close_btn = QPushButton(self.tr("Close")); self.close_btn.clicked.connect(self.reject)
        actions.addWidget(self.close_btn)
        self.run_btn = QPushButton(self.tr("Calibrate"))
        self.run_btn.setDefault(True)
        self.run_btn.setAutoDefault(True)
        run_tip = self.tr(
            "Find the stars, look up their spectra, measure them and correct the colour\n"
            "of the active view, all in one go.")
        self.run_btn.setToolTip(run_tip)
        self.run_btn.setStyleSheet(_primary_button_sheet())
        self.run_btn.clicked.connect(self.calibrate)
        actions.addWidget(self.run_btn)
        col.addLayout(actions)
        # After a run: a quiet "Calibrated ✓" until something changes.
        self._run_state = _RunButtonState(
            self, self.run_btn, self.tr("Calibrate"), self.tr("Calibrated ✓"), run_tip,
            self.tr("Applied to this image. It turns back into Calibrate when you change a setting,\n"
            "switch to another image or undo."))
        self._run_state.watch(self.star_combo, self.sens_combo, self.r_filter_combo,
                              self.g_filter_combo, self.b_filter_combo, self.lp_filter_combo,
                              self.lp_filter_combo2, self.neutralize_chk, self.sep_thr_spin,
                              self.auto_sigma_chk, self.osc_chooser.type_combo,
                              self.osc_chooser.cam_combo)
        self.finished.connect(self._run_state.shutdown)

        # Grip + help: their own row, last in the controls column. The grip
        # carries these settings (spectral_calibration_preset).
        from setiastro.saspro.spectral_calibration_preset import make_preset_grip
        self.shortcut_grip = make_preset_grip(self, "sfcc")
        self.btn_help = make_help_button("sfcc", self)
        grip_row = QHBoxLayout()
        grip_row.setContentsMargins(0, 0, 0, 0)
        grip_row.addWidget(self.shortcut_grip)
        grip_row.addWidget(self.btn_help, 0, Qt.AlignmentFlag.AlignRight)
        col.addLayout(grip_row)

        # ── Results: summary + every chart, after a run ────────────────
        self.results_panel = QWidget()
        rl = QVBoxLayout(self.results_panel)
        rl.setContentsMargins(0, 0, 0, 0)
        self.summary_label = QLabel("")
        self.summary_label.setWordWrap(True)
        self.summary_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        rl.addWidget(self.summary_label)
        self.figure = Figure(figsize=(8, 6))
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setMinimumSize(600, 480)
        rl.addWidget(self.canvas, 1)
        self.results_panel.setVisible(False)
        outer.addWidget(self.results_panel, 1)

        # No 3×3 matrix or gradient controls: both were hidden in the two-step
        # layout too, and run_spcc treats a missing color_matrix_chk as off.
        self.setMinimumSize(0, 0)

    def changeEvent(self, ev):
        from setiastro.saspro.widgets.theme_colors import PALETTE_EVENTS, restyle
        if (ev.type() in PALETTE_EVENTS and getattr(self, "run_btn", None) is not None
                and not getattr(getattr(self, "_run_state", None), "done", False)):
            restyle(self.run_btn, _primary_button_sheet())
        super().changeEvent(ev)

    def reject(self):
        if getattr(self, "_running", False):
            return            # a run is pumping events; closing now would pull the dialog out from under it
        super().reject()

    def _set_running(self, on: bool):
        self._running = bool(on)
        for w in (getattr(self, "run_btn", None), getattr(self, "close_btn", None),
                  getattr(self, "factory_reset_btn", None), getattr(self, "settings_panel", None)):
            if w is not None:
                w.setEnabled(not on)
        pb = getattr(self, "progress_bar", None)
        if pb is not None:
            pb.setVisible(bool(on))

    def _ensure_plate_solution(self) -> bool:
        """The active view has a celestial WCS, or the user had it solved now."""
        doc = self._target_document()
        if doc is None or getattr(doc, "image", None) is None:
            from setiastro.saspro.widgets.action_prompt import offer_open_image
            offer_open_image(self, self.tr("No Image"))
            return False
        _img, hdr, _meta = self._get_active_image_and_header()
        try:
            if hdr is not None:
                self.initialize_wcs_from_header(hdr)
                # An unsolved header still makes a WCS, just not a celestial one.
                if getattr(getattr(self, "wcs", None), "has_celestial", False):
                    return True
        except Exception:
            pass
        # Plate Solve and Retry / Open the Plate Solver, as buttons; True =
        # solved, and Calibrate carries on.
        from setiastro.saspro.plate_solution_check import offer_plate_solve
        return offer_plate_solve(self, doc, tool=self._PLATE_CHECK_TOOL)

    def _check_chain(self) -> bool:
        """The choices run_spcc needs, checked before the slow part starts."""
        from setiastro.saspro.widgets.guide_hint import point_at
        if not self.star_combo.currentData():
            point_at(self.star_combo, self.tr(
                "Pick the star that should come out white from this list. G2V (the Sun) is the "
                "usual choice."))
            return False
        if all(cb.currentText() == "(None)"
               for cb in (self.r_filter_combo, self.g_filter_combo, self.b_filter_combo)):
            point_at(self.r_filter_combo, self.tr(
                "Pick your R, G and B filters here. For a one-shot colour camera, DSLR or smart "
                "telescope, choose One-shot colour (OSC) camera under Camera instead."))
            return False
        if self.sens_combo.currentText() == "(None)":
            point_at(self.sens_combo, self.tr(
                "Pick your mono camera's sensor (its chip) here. For a one-shot colour camera, "
                "choose One-shot colour (OSC) camera under Camera instead."))
            return False
        doc = self.doc_manager.get_active_document()
        img = getattr(doc, "image", None) if doc is not None else None
        if img is not None and (img.ndim != 3 or img.shape[2] != 3):
            QMessageBox.critical(self, self.tr("Error"), self.tr(
                "SPCC calibrates color images, and the active image is mono. Click the window of a "
                "color (RGB) image so it is the active image, then Calibrate again."))
            return False
        return True

    def calibrate(self):
        """Calibrate: find and look up the stars, measure them, correct the
        colour and show every chart. Was Step 1 + Step 2."""
        if getattr(self, "_running", False) or not self._check_chain():
            return
        doc = self.doc_manager.get_active_document()
        if not _confirm_linear(self, "SPCC", getattr(doc, "image", None)):
            return
        self._run_doc = doc                  # the whole run works on this image
        try:
            solved = self._ensure_plate_solution()
        except Exception:
            self._run_doc = None
            raise
        if not solved:
            self._run_doc = None
            return
        t0 = time.perf_counter()
        self._one_click = True
        self._last_result = None
        self._set_running(True)
        ok = False
        try:
            self.star_list = []
            self.fetch_stars()
            if self.star_list:
                ok = bool(self.run_spcc())
        finally:
            self._run_doc = None
            self._one_click = False
            self._set_running(False)
        if ok:
            self._show_results(time.perf_counter() - t0)
            self._run_state.mark_done(doc)

    def _show_results(self, seconds: float):
        r = self._last_result or {}
        self.summary_label.setText(self.tr(
            "<b>Calibrated</b> with {0} stars ({1} Gaia XP spectra, {2} Pickles templates) "
            "in {3:.1f} s.<br>Model: {4} · R ratio @ x=1: {5:.4f} · B ratio @ x=1: {6:.4f}"
        ).format(r.get("n_stars", 0), r.get("n_xp", 0), r.get("n_pickles", 0), seconds,
                 r.get("model", "?"), r.get("r_ratio", float("nan")), r.get("b_ratio", float("nan"))))
        first = not self.results_panel.isVisible()
        self.results_panel.setVisible(True)
        if first:
            _grow_to_fit(self, results_w=860, min_h=780)
        _force_mpl_no_tex()
        self.canvas.draw_idle()

    # ── Settings helpers ────────────────────────────────────────────────

    def _reload_hdu_lists(self):
        self.sed_list = []
        self.filter_list = []; self.sensor_list = []
        # One pass per file: the library has ~600 tables, and each header read costs.
        for path in (self.sasp_data_path, self.user_custom_path):
            with fits.open(path, mode="readonly", memmap=False) as hdul:
                for hdu in hdul:
                    if not isinstance(hdu, fits.BinTableHDU): continue
                    c = hdu.header.get("CTYPE","").upper(); e = hdu.header.get("EXTNAME","")
                    if c=="FILTER": self.filter_list.append(e)
                    elif c=="SENSOR": self.sensor_list.append(e)
                    elif c=="SED" and path == self.sasp_data_path: self.sed_list.append(e)
        # OSC cameras: their curves are chosen by camera, not listed as filters.
        from setiastro.saspro.spectral_osc import osc_cameras, osc_curve_names
        self.osc_cameras = osc_cameras((self.user_custom_path, self.sasp_data_path))
        _cam_curves = osc_curve_names(self.osc_cameras)
        # Every filter curve, the cameras' too: a chain without the camera rows
        # (NBExtract's hidden one) must still hold SPCC's saved R/G/B.
        self.filter_list_all = sorted(self.filter_list)
        self.filter_list = [f for f in self.filter_list if f not in _cam_curves]
        self.sed_list.sort(); self.filter_list.sort(); self.sensor_list.sort()

    def load_settings(self):
        s = QSettings()
        def apply(cb, key):
            val = s.value(key, "")
            if val:
                idx = cb.findText(val)
                if idx == -1 and cb is not self.sens_combo:
                    from setiastro.saspro.spectral_nb import ensure_item
                    canon = ensure_item(cb, val)     # NB_ name no longer in the library
                    idx = cb.findText(canon) if canon else -1
                if idx != -1:
                    cb.setCurrentIndex(idx)

        # existing stuff...
        saved_star = QSettings().value("SFCC/WhiteReference", "")
        if saved_star:
            # Stored as the SED key (item data). Settings written before that
            # hold the displayed text, which for Vega is translated.
            idx = self.star_combo.findData(saved_star)
            if idx == -1:
                idx = self.star_combo.findText(saved_star)
            if idx == -1 and "A0V" in str(saved_star):
                idx = self.star_combo.findData("A0V")
            if idx != -1:
                self.star_combo.setCurrentIndex(idx)
        use_gaia = s.value("SFCC/UseGaiaFallback", True, type=bool)
        if hasattr(self, "gaia_fallback_chk"):
            self.gaia_fallback_chk.setChecked(bool(use_gaia))
        apply(self.r_filter_combo, "SFCC/RFilter")
        apply(self.g_filter_combo, "SFCC/GFilter")
        apply(self.b_filter_combo, "SFCC/BFilter")
        apply(self.sens_combo,     "SFCC/Sensor")
        apply(self.lp_filter_combo,  "SFCC/LPFilter")
        apply(self.lp_filter_combo2, "SFCC/LPFilter2")

        # 👇 NEW: load SEP/star-detect threshold
        sep_thr = int(s.value("SFCC/SEPThreshold", 5))
        if hasattr(self, "sep_thr_spin"):
            self.sep_thr_spin.setValue(sep_thr)

        # Auto-σ waterfall preference (default: ON — removes guess-and-check)
        auto_sig = s.value("SFCC/AutoSigma", True, type=bool)
        if hasattr(self, "auto_sigma_chk"):
            self.auto_sigma_chk.setChecked(bool(auto_sig))
            # Keep spin box enabled state in sync with the restored value
            self.sep_thr_spin.setEnabled(not bool(auto_sig))
        use_cm = s.value("SFCC/UseColorMatrix", False, type=bool)
        if hasattr(self, "color_matrix_chk"):
            self.color_matrix_chk.setChecked(bool(use_cm))

    def save_sep_threshold_setting(self, v: int):
        QSettings().setValue("SFCC/SEPThreshold", int(v))

    def _reset_to_factory(self):
        # Every control saves itself on change, so the restore is also saved.
        restore_controls(self._factory)

    # ── Auto-σ waterfall config / helpers ─────────────────────────────
    # Ladder of σ values tried from highest (strictest) to lowest.
    # Highest σ that still yields ≥ SFCC_AUTO_SIGMA_MIN_STARS wins.
    SFCC_AUTO_SIGMA_LADDER = (100.0, 50.0, 25.0, 12.0, 8.0, 5.0, 3.0)
    SFCC_AUTO_SIGMA_MIN_STARS = 1200

    def _on_auto_sigma_toggled(self, on: bool):
        try:
            self.sep_thr_spin.setEnabled(not bool(on))
        except Exception:
            pass
        QSettings().setValue("SFCC/AutoSigma", bool(on))

    def _auto_sigma_enabled(self) -> bool:
        try:
            return bool(self.auto_sigma_chk.isChecked())
        except Exception:
            return False

    def _sep_detect_waterfall(self, data_sub, err, *, status_prefix: str = ""):
        """
        Run sep.extract with the σ waterfall when Auto is enabled, or with
        the manual spin value when Auto is off.

        Returns (sources, used_sigma). `sources` may be empty if nothing was
        detected at any σ in the ladder — callers should handle that case
        exactly as they handled an empty result before.
        """
        if self._auto_sigma_enabled():
            # Same σ as stepping down the whole ladder, in 2-3 passes.
            sources, sig = sep_detect_auto_sigma(
                data_sub, err, self.SFCC_AUTO_SIGMA_LADDER, self.SFCC_AUTO_SIGMA_MIN_STARS,
                status_cb=(lambda m: _sfcc_status(self, f"{status_prefix} ({m})…"))
                if status_prefix else None)
            n = 0 if sources is None else int(sources.size)
            if status_prefix:
                if n >= self.SFCC_AUTO_SIGMA_MIN_STARS:
                    _sfcc_status(self, f"{status_prefix} — auto σ={sig:.1f} → {n:,} sources.")
                else:
                    _sfcc_status(self, f"{status_prefix} — auto σ ladder exhausted, "
                                       f"using σ={sig:.1f} ({n:,} sources).")
            return sources, float(sig)

        # Manual mode — single shot at the spin value
        sep_sigma = float(self.sep_thr_spin.value()) if hasattr(self, "sep_thr_spin") else 5.0
        if status_prefix:
            _sfcc_status(self, f"{status_prefix} (manual σ={sep_sigma:.1f})…")
            QApplication.processEvents()
        _seed_sep_rng()          # same stars every run (see sfcc._seed_sep_rng)
        return sep.extract(data_sub, sep_sigma, err=err), sep_sigma

    def save_lp_setting(self, _):  QSettings().setValue("SFCC/LPFilter", self.lp_filter_combo.currentText())
    def save_lp2_setting(self, _): QSettings().setValue("SFCC/LPFilter2", self.lp_filter_combo2.currentText())
    def save_star_setting(self, _): QSettings().setValue("SFCC/WhiteReference", self.star_combo.currentData() or self.star_combo.currentText())
    def save_r_filter_setting(self, _): QSettings().setValue("SFCC/RFilter", self.r_filter_combo.currentText())
    def save_g_filter_setting(self, _): QSettings().setValue("SFCC/GFilter", self.g_filter_combo.currentText())
    def save_b_filter_setting(self, _): QSettings().setValue("SFCC/BFilter", self.b_filter_combo.currentText())
    def save_sensor_setting(self, _):   QSettings().setValue("SFCC/Sensor", self.sens_combo.currentText())
    def save_gaia_fallback_setting(self, v: bool):
        QSettings().setValue("SFCC/UseGaiaFallback", bool(v))

    # ── Curve utilities ─────────────────────────────────────────────────
    def _use_gaia_fallback(self) -> bool:
        return bool(self._gaia_enabled())


    def open_curve_manager(self):
        """Filter / Sensor Curve Manager (spectral_curves.py) — replaces the old
        CSV import, ginput digitizer and remove-curve prompts. Opens with the
        current optical chain selected so it is plotted straight away."""
        from setiastro.saspro.spectral_curves import open_curve_manager
        chain = [cb.currentText() for cb in (
            self.r_filter_combo, self.g_filter_combo, self.b_filter_combo,
            self.sens_combo, self.lp_filter_combo, self.lp_filter_combo2)]
        open_curve_manager(parent=self.main_win or self,
                           sasp_data_path=self.sasp_data_path, select=chain)

    def _disconnect_curve_library(self):
        if getattr(self, "_curve_lib_conn", None):
            try:
                from setiastro.saspro.spectral_curves import curve_library_signals
                curve_library_signals().changed.disconnect(self.refresh_filter_sensor_lists)
            except Exception:
                pass
            self._curve_lib_conn = None

    def refresh_filter_sensor_lists(self):
        self._reload_hdu_lists()
        osc = getattr(self, "osc_chooser", None)
        if osc is not None and osc.is_osc():
            # R/G/B and the sensor show the camera's curves: only the LP rows
            # and the camera list change.
            for cb in (self.lp_filter_combo, self.lp_filter_combo2):
                prev = cb.currentText()
                cb.clear(); cb.addItem("(None)"); cb.addItems(self.filter_list)
                idx = cb.findText(prev);  cb.setCurrentIndex(idx if idx != -1 else 0)
            osc.set_cameras(self.osc_cameras)
            return
        current_r = self.r_filter_combo.currentText()
        current_g = self.g_filter_combo.currentText()
        current_b = self.b_filter_combo.currentText()
        current_s = self.sens_combo.currentText()
        current_lp  = self.lp_filter_combo.currentText()
        current_lp2 = self.lp_filter_combo2.currentText()

        rgb_list = self.filter_list if osc is not None else getattr(self, "filter_list_all", self.filter_list)
        for cb, lst, prev in [
            (self.r_filter_combo, rgb_list, current_r),
            (self.g_filter_combo, rgb_list, current_g),
            (self.b_filter_combo, rgb_list, current_b),
        ]:
            cb.clear(); cb.addItem("(None)"); cb.addItems(lst)
            idx = cb.findText(prev);  cb.setCurrentIndex(idx if idx != -1 else 0)

        for cb, prev in [(self.lp_filter_combo, current_lp), (self.lp_filter_combo2, current_lp2)]:
            cb.clear(); cb.addItem("(None)"); cb.addItems(self.filter_list)
            idx = cb.findText(prev);  cb.setCurrentIndex(idx if idx != -1 else 0)

        self.sens_combo.clear(); self.sens_combo.addItem("(None)"); self.sens_combo.addItems(self.sensor_list)
        idx = self.sens_combo.findText(current_s); self.sens_combo.setCurrentIndex(idx if idx != -1 else 0)
        if osc is not None:
            osc.set_cameras(self.osc_cameras)

    # ── WCS utilities ──────────────────────────────────────────────────
    def calculate_orientation(self, header):
        try:
            cd1_1 = float(header.get("CD1_1", 0.0))
            cd1_2 = float(header.get("CD1_2", 0.0))
            return math.degrees(math.atan2(cd1_2, cd1_1))
        except Exception:
            return None

    def calculate_ra_dec_from_pixel(self, x, y):
        if not hasattr(self, "wcs"): return None, None
        return self.wcs.all_pix2world(x, y, 0)

    # ── Background neutralization ───────────────────────────────────────
    def _neutralize_background(self, rgb_f: np.ndarray, *, remove_pedestal: bool = False) -> np.ndarray:
        img = np.asarray(rgb_f, dtype=np.float32)

        if img.ndim != 3 or img.shape[2] != 3:
            raise ValueError("Expected RGB image (H,W,3)")

        img = np.clip(img, 0.0, 1.0)

        try:
            rect = auto_rect_50x50(img)  # same SASv2-ish auto finder
            out = background_neutralize_rgb(
                img,
                rect,
                mode="pivot1",                # or "offset" if you prefer
                remove_pedestal=remove_pedestal,
            )
            return np.clip(out, 0.0, 1.0).astype(np.float32, copy=False)

        except Exception as e:
            print(f"[SPCC] BN preset failed, falling back to simple neutralization: {e}")
            return self._neutralize_background_simple(img, patch_size=10)

    def _neutralize_background_simple(self, rgb_f: np.ndarray, patch_size: int = 50) -> np.ndarray:
        """
        Simple neutralization: find darkest patch by summed medians,
        then equalize channel medians around the mean.
        Assumes rgb_f is float in [0,1] with no negatives.
        """
        img = np.asarray(rgb_f, dtype=np.float32).copy()
        h, w = img.shape[:2]
        ph, pw = max(1, h // patch_size), max(1, w // patch_size)

        min_sum, best_med = np.inf, None
        for i in range(patch_size):
            for j in range(patch_size):
                y0, x0 = i * ph, j * pw
                patch = img[y0:min(y0 + ph, h), x0:min(x0 + pw, w), :]
                if patch.size == 0:
                    continue
                med = np.median(patch, axis=(0, 1))
                s = float(med.sum())
                if s < min_sum:
                    min_sum, best_med = s, med

        if best_med is None:
            return np.clip(img, 0.0, 1.0)

        target = float(best_med.mean())
        eps = 1e-8
        for c in range(3):
            diff = float(best_med[c] - target)
            if abs(diff) < eps:
                continue
            # Preserve [0,1] scale; keep the same form you were using.
            img[..., c] = np.clip((img[..., c] - diff) / (1.0 - diff), 0.0, 1.0)

        return np.clip(img, 0.0, 1.0)

    def _make_working_base_for_sep(self, img_float: np.ndarray) -> np.ndarray:
        """
        Build a working copy for SEP.

        IMPORTANT:
        - Do NOT do per-channel pedestal removal if you use annulus background subtraction.
        - Keep values stable for SEP by clamping to [0,1] (optional).
        """
        base = np.asarray(img_float, dtype=np.float32, order="C").copy()

        if base.ndim != 3 or base.shape[2] != 3:
            raise ValueError("Expected RGB image (H,W,3)")

        # Optional: clamp only (no shifting)
        base = np.clip(base, 0.0, 1.0)

        return base



    # ── SIMBAD/Star fetch ──────────────────────────────────────────────
    def initialize_wcs_from_header(self, header):
        """
        Build a robust 2D celestial WCS from the provided header.

        - Normalizes deprecated RADECSYS/EPOCH keywords.
        - Uses relax=True.
        - Stores:
            self.wcs (WCS)
            self.wcs_header (fits.Header)
            self.pixscale (arcsec/pixel approx)
            self.center_ra, self.center_dec (deg)
            self.orientation (deg, if derivable)
        """
        if header is None:
            print("[SPCC] No FITS header available; cannot build WCS.")
            self.wcs = None
            return

        try:
            hdr = header.copy()

            # --- normalize deprecated keywords ---
            if "RADECSYS" in hdr and "RADESYS" not in hdr:
                radesys_val = str(hdr["RADECSYS"]).strip()
                hdr["RADESYS"] = radesys_val
                try:
                    del hdr["RADECSYS"]
                except Exception:
                    pass

                # Carry to alternate WCS letters if present (CTYPE1A, CTYPE2A, etc.)
                alt_letters = {
                    k[-1]
                    for k in hdr.keys()
                    if re.match(r"^CTYPE[12][A-Z]$", k)
                }
                for a in alt_letters:
                    key = f"RADESYS{a}"
                    if key not in hdr:
                        hdr[key] = radesys_val

            if "EPOCH" in hdr and "EQUINOX" not in hdr:
                hdr["EQUINOX"] = hdr["EPOCH"]
                try:
                    del hdr["EPOCH"]
                except Exception:
                    pass

            # Build WCS
            self.wcs = WCS(hdr, naxis=2, relax=True)

            # Pixel scale estimate (arcsec/px) from pixel_scale_matrix if available
            try:
                psm = self.wcs.pixel_scale_matrix
                self.pixscale = float(np.hypot(psm[0, 0], psm[1, 0]) * 3600.0)
            except Exception:
                self.pixscale = None

            # CRVAL center
            try:
                self.center_ra, self.center_dec = [float(x) for x in self.wcs.wcs.crval]
            except Exception:
                self.center_ra, self.center_dec = None, None

            # Save normalized header form
            try:
                self.wcs_header = self.wcs.to_header(relax=True)
            except Exception:
                self.wcs_header = None

            # Orientation (optional)
            if "CROTA2" in hdr:
                try:
                    self.orientation = float(hdr["CROTA2"])
                except Exception:
                    self.orientation = None
            else:
                self.orientation = self.calculate_orientation(hdr)


        except Exception as e:
            print("[SPCC] WCS initialization error:\n", e)
            self.wcs = None

    # ── Gaia XP fallback helpers ─────────────────────────────────────────
    def _gaia_enabled(self) -> bool:
        return (GaiaDownloader is not None) and bool(HAS_GAIAXPY)
    
    def _get_gaia_downloader(self):
        """
        Lazy init: downloader holds sqlite DB connection.
        """
        if not hasattr(self, "_gaia_dl") or self._gaia_dl is None:
            self._gaia_dl = GaiaDownloader(self._gaia_db_path())
        return self._gaia_dl

    def _query_gaia_sources_in_field(
        self,
        center_ra_deg: float,
        center_dec_deg: float,
        radius_deg: float,
        mag_limit: float = 15.5,
        max_rows: int = 200000,
        retries: int = 5,
        base_delay: float = 1.5,
    ) -> list[dict]:
        """
        Query Gaia DR3 sources in field that have XP continuous spectra.
        Returns dicts with: source_id, ra, dec, gmag, bp_rp

        Also stores query status on self:
            self._last_gaia_query_ok
            self._last_gaia_query_error
            self._last_gaia_query_attempts
        """
        self._last_gaia_query_ok = False
        self._last_gaia_query_error = None
        self._last_gaia_query_attempts = 0

        Gaia = _get_sfcc_gaia_tap()
        if Gaia is None:
            self._last_gaia_query_error = "Gaia astroquery module unavailable"
            return []

        Gaia.ROW_LIMIT = max_rows
        # ── DR4 migration note ────────────────────────────────────────────
        # When Gaia DR4 releases, update:
        #   gaiadr3.gaia_source  →  gaiadr4.gaia_source  (or gaiaedr4 if early)
        #   has_xp_continuous    →  verify column still exists / same name
        #   mag limit 15.5       →  DR4 XP coverage extends fainter, consider 16.5+
        # ─────────────────────────────────────────────────────────────────
        adql = f"""
        SELECT
            source_id, ra, dec, phot_g_mean_mag, bp_rp
        FROM gaiadr3.gaia_source
        WHERE 1=CONTAINS(
            POINT('ICRS', ra, dec),
            CIRCLE('ICRS', {center_ra_deg}, {center_dec_deg}, {radius_deg})
        )
        AND has_xp_continuous = 'True'
        AND phot_g_mean_mag <= {float(mag_limit)}
        """

        tab = None
        last_err = None

        for attempt in range(1, int(retries) + 1):
            self._last_gaia_query_attempts = attempt
            try:
                msg = f"[SPCC] Gaia query attempt {attempt}/{retries}..."
                print(msg)
                if getattr(self, "count_label", None) is not None:
                    self.count_label.setText(msg)
                QApplication.processEvents()

                def _gaia_tap_query():
                    _job = Gaia.launch_job_async(adql, dump_to_file=False)
                    return _job.get_results()
                tab = run_async_blocking(
                    _gaia_tap_query, parent=self, title="SFCC",
                    label=self.tr("Querying Gaia archive…"), cancellable=False,
                )

                self._last_gaia_query_ok = True
                self._last_gaia_query_error = None
                print(f"[SPCC] Gaia query succeeded on attempt {attempt}/{retries}")
                break

            except Exception as e:
                last_err = e
                self._last_gaia_query_error = str(e)
                print(f"[SPCC] Gaia query failed on attempt {attempt}/{retries}: {e}")

                if attempt >= retries:
                    break

                delay = float(base_delay) * attempt
                retry_msg = f"[SPCC] Gaia query retrying in {delay:.1f}s..."
                print(retry_msg)
                if getattr(self, "count_label", None) is not None:
                    self.count_label.setText(retry_msg)
                QApplication.processEvents()
                non_blocking_sleep(delay)

        if tab is None:
            self._last_gaia_query_ok = False
            print(f"[SPCC] Gaia query failed after {retries} attempts: {last_err}")
            return []

        out = []
        for row in tab:
            try:
                out.append({
                    "source_id": int(row["source_id"]),
                    "ra": float(row["ra"]),
                    "dec": float(row["dec"]),
                    "gmag": float(row["phot_g_mean_mag"]) if row["phot_g_mean_mag"] is not None else None,
                    "bp_rp": float(row["bp_rp"]) if row["bp_rp"] is not None else None,
                })
            except Exception:
                continue

        print(f"[SPCC] Gaia query returned {len(out)} sources")
        return out

    @staticmethod
    def _angsep2_arcsec(ra1, dec1, ra2, dec2) -> float:
        """
        Small-angle approx angular separation in arcsec (good enough for <= few arcsec matching).
        """
        dra = (ra1 - ra2) * math.cos(math.radians((dec1 + dec2) * 0.5))
        ddec = (dec1 - dec2)
        return 3600.0 * math.hypot(dra, ddec)

    def _attach_gaia_ids_to_star_list(
        self,
        *,
        radius_deg: float,
        mag_limit: float = 15.5,
        max_match_arcsec: float = 10.0
    ):
        if not self._gaia_enabled():
            return {
                "query_ok": False,
                "query_error": "Gaia fallback unavailable",
                "gaia_source_count": 0,
                "matched_star_count": 0,
                "needed_star_count": 0,
            }

        if not getattr(self, "center_ra", None) or not getattr(self, "center_dec", None):
            return {
                "query_ok": False,
                "query_error": "Missing field center RA/Dec",
                "gaia_source_count": 0,
                "matched_star_count": 0,
                "needed_star_count": 0,
            }

        needed_star_count = sum(
            1 for st in self.star_list
            if (not st.get("sp_clean")) or (st.get("pickles_match") is None)
        )

        gaia_sources = []

        try:
            from setiastro.saspro.gaia_database import get_library
            lib = get_library()
            if lib.installed_bands():
                _sfcc_status(self, "[SPCC] Matching SIMBAD stars to Gaia source_ids via SIMBAD ids…")
                QApplication.processEvents()

                # ── Step 1: SIMBAD ids batch query for exact Gaia DR3 source_ids ──
                needed_stars = [
                    st for st in self.star_list
                    if ((not st.get("sp_clean")) or (st.get("pickles_match") is None))
                ]
                main_ids_needed = [
                    st["main_id"] for st in needed_stars if st.get("main_id")
                ]

                simbad_to_gaia: Dict[str, int] = {}
                if main_ids_needed and cds_health.simbad_available(
                        status_cb=lambda m: _sfcc_status(self, m)):
                    try:
                        # Not Simbad(): a new instance starts on Strasbourg
                        # whichever mirror the probe just picked.
                        s = cds_health.simbad_client()
                        s.add_votable_fields("ids")
                    except Exception as e:
                        cds_health.note_failure(e, context="add_votable_fields/ids")
                        main_ids_needed = []
                    _ids_budget = cds_health.Budget(30.0)
                    BATCH = 200
                    for i in range(0, len(main_ids_needed), BATCH):
                        # Once the breaker is open or the budget is spent,
                        # abandon the whole loop rather than paying a full
                        # timeout per remaining batch.
                        if _ids_budget.expired() or not cds_health.simbad_available():
                            _sfcc_status(self,
                                "SIMBAD unavailable — skipping remaining id batches.")
                            break
                        batch = main_ids_needed[i:i + BATCH]
                        try:
                            res = s.query_objects(batch)
                            if res is None:
                                continue
                            ids_col = next(
                                (c for c in res.colnames if c.upper() == "IDS"), None)
                            main_id_col = next(
                                (c for c in res.colnames if c.upper() == "MAIN_ID"), None)
                            if ids_col is None:
                                continue
                            for row in res:
                                obj_name = str(row[main_id_col]).strip() if main_id_col else ""
                                ids_str  = str(row[ids_col])
                                for part in ids_str.split("|"):
                                    part = part.strip()
                                    if part.startswith("Gaia DR3 "):
                                        try:
                                            sid = int(part.replace("Gaia DR3 ", "").strip())
                                            simbad_to_gaia[obj_name] = sid
                                        except ValueError:
                                            pass
                                        break
                        except Exception as e:
                            print(f"[SPCC] SIMBAD ids batch failed: {e}")
                            if cds_health.note_failure(e, context="query_objects/ids"):
                                _sfcc_status(self,
                                    "SIMBAD unreachable — skipping remaining id batches.")
                                break
                            continue

                _sfcc_status(self,
                    f"[SPCC] SIMBAD ids resolved {len(simbad_to_gaia)} Gaia DR3 source_ids — "
                    f"running batch spatial match for remainder…")
                QApplication.processEvents()

                # ── Step 2: assign source_ids from SIMBAD ids where available ──
                unmatched_indices = []   # indices into needed_stars that still need positional match
                for idx, st in enumerate(needed_stars):
                    main_id = st.get("main_id")
                    if main_id and main_id in simbad_to_gaia:
                        candidate = simbad_to_gaia[main_id]
                        if lib.has_spectrum(candidate):
                            info = lib.get_source_info(candidate)
                            st["gaia_source_id"]  = int(candidate)
                            st["gaia_bp_rp"]      = None
                            st["gaia_gmag"]       = info["gmag"] if info else None
                            st["gaia_sep_arcsec"] = 0.0
                            st["sp_source"]       = "gaia_xp"
                            gaia_sources.append({"source_id": int(candidate)})
                            continue
                    unmatched_indices.append(idx)

                # ── Step 3: batch spatial match for stars not resolved via SIMBAD ids ──
                if unmatched_indices:
                    _sfcc_status(self,
                        f"[SPCC] Batch spatial match for {len(unmatched_indices)} "
                        f"unresolved stars…")
                    QApplication.processEvents()

                    batch_coords = [
                        (float(needed_stars[i]["ra"]), float(needed_stars[i]["dec"]))
                        for i in unmatched_indices
                    ]
                    batch_results = lib.find_nearest_batch(
                        batch_coords, radius_arcsec=max_match_arcsec)

                    for local_idx, (sid, sep_arcsec) in batch_results.items():
                        st = needed_stars[unmatched_indices[local_idx]]
                        info = lib.get_source_info(sid)
                        st["gaia_source_id"]  = int(sid)
                        st["gaia_bp_rp"]      = None
                        st["gaia_gmag"]       = info["gmag"] if info else None
                        st["gaia_sep_arcsec"] = float(sep_arcsec)
                        st["sp_source"]       = "gaia_xp"
                        gaia_sources.append({"source_id": int(sid)})

                matched_star_count = sum(
                    1 for st in self.star_list
                    if st.get("gaia_source_id") is not None
                    and st.get("sp_source") == "gaia_xp"
                )
                simbad_matched = len(simbad_to_gaia)
                positional_matched = matched_star_count - simbad_matched
                _sfcc_status(self,
                    f"[SPCC] Bulk library match: {matched_star_count} of {needed_star_count} "
                    f"fallback stars matched ({simbad_matched} via SIMBAD ids, "
                    f"{positional_matched} via position) — no Gaia archive query needed.")
                return {
                    "query_ok": True,
                    "query_error": None,
                    "gaia_source_count": len(gaia_sources),
                    "matched_star_count": matched_star_count,
                    "needed_star_count": needed_star_count,
                }
        except Exception as e:
            print(f"[SPCC] Bulk library match failed, falling back to archive: {e}")

        # ── Fall back to Gaia archive query ───────────────────────────────
        _sfcc_status(self, "[SPCC] Matching SIMBAD stars to Gaia source_ids via archive…")
        QApplication.processEvents()

        gaia_sources = self._query_gaia_sources_in_field(
            self.center_ra,
            self.center_dec,
            radius_deg,
            mag_limit=mag_limit
        )

        query_ok = bool(getattr(self, "_last_gaia_query_ok", False))
        query_error = getattr(self, "_last_gaia_query_error", None)

        if not gaia_sources:
            return {
                "query_ok": query_ok,
                "query_error": query_error,
                "gaia_source_count": 0,
                "matched_star_count": 0,
                "needed_star_count": needed_star_count,
            }

        try:
            dl = self._get_gaia_downloader()
            for s in gaia_sources:
                try:
                    dl.db._conn.execute(
                        "INSERT OR IGNORE INTO sources "
                        "(source_id, ra, dec, phot_g_mean_mag, bp_rp) VALUES (?,?,?,?,?)",
                        (s["source_id"], s["ra"], s["dec"], s.get("gmag"), s.get("bp_rp"))
                    )
                except Exception:
                    pass
            dl.db._conn.commit()
        except Exception:
            pass

        matched_star_count = 0
        for st in self.star_list:
            needs_gaia = (not st.get("sp_clean")) or (st.get("pickles_match") is None)
            if not needs_gaia:
                continue

            ra  = float(st["ra"])
            dec = float(st["dec"])
            best     = None
            best_sep = 1e9

            for gs in gaia_sources:
                sep_as = self._angsep2_arcsec(ra, dec, gs["ra"], gs["dec"])
                if sep_as < best_sep:
                    best_sep = sep_as
                    best = gs

            if best is not None and best_sep <= float(max_match_arcsec):
                st["gaia_source_id"]  = int(best["source_id"])
                st["gaia_bp_rp"]      = best.get("bp_rp")
                st["gaia_gmag"]       = best.get("gmag")
                st["gaia_sep_arcsec"] = float(best_sep)
                st["sp_source"]       = "gaia_xp"
                matched_star_count   += 1

        return {
            "query_ok": query_ok,
            "query_error": query_error,
            "gaia_source_count": len(gaia_sources),
            "matched_star_count": matched_star_count,
            "needed_star_count": needed_star_count,
        }

    def _download_gaia_spectra_with_progress(
        self,
        missing_spectra: list,
        dl,
        batch_size: int = 25,
    ) -> int:
        from PyQt6.QtWidgets import QProgressDialog
        from PyQt6.QtCore import Qt, QEventLoop

        total = len(missing_spectra)

        dlg = QProgressDialog(
            self.tr("Downloading Gaia XP spectra (0/{0})…\n"
                    "Gaia archive may be slow — please wait.").format(total),
            self.tr("Cancel"),
            0, total,
            self,
        )
        dlg.setWindowTitle(self.tr("Gaia XP Spectra Download"))
        dlg.setWindowModality(Qt.WindowModality.WindowModal)
        dlg.setMinimumDuration(0)
        dlg.setMinimumWidth(460)
        dlg.setValue(0)
        dlg.setAutoClose(False)
        dlg.setAutoReset(False)
        dlg.setWindowFlag(Qt.WindowType.WindowCloseButtonHint, False)
        dlg.show()

        loop = QEventLoop()
        stored = 0
        _cancelled = False

        # This flag gates closeEvent — set True only after thread is done.
        _allow_close = False

        # Patch closeEvent on the instance to block closing until we allow it.
        def _blocked_close(event):
            if _allow_close:
                event.accept()
            else:
                event.ignore()
        dlg.closeEvent = _blocked_close

        worker = _GaiaSpectraWorker(dl, missing_spectra, batch_size=batch_size, parent=None)

        def _on_progress(done, total_, msg):
            if _cancelled:
                dlg.setLabelText(
                    self.tr("Cancelling… waiting for current batch to finish.\n"
                            "({0}/{1} downloaded so far — please wait)\n"
                            "\n"
                            "Please do not close this window.").format(done, total_)
                )
            else:
                dlg.setValue(done)
                dlg.setLabelText(msg)

        def _on_finished(n):
            nonlocal stored
            stored = n
            loop.quit()

        def _on_failed(err):
            loop.quit()

        def _on_cancel():
            nonlocal _cancelled
            _cancelled = True
            worker.cancel()
            # Qt has already hidden the dialog by the time this slot runs.
            # Show it again and lock it down.
            dlg.setCancelButton(None)
            dlg.setLabelText(
                self.tr("Cancelling… waiting for current batch to finish.\n"
                "Please wait — this may take 1–3 minutes.\n\n"
                "Please do not close this window.")
            )
            dlg.show()
            dlg.raise_()
            # Do NOT call loop.quit() — wait for _on_finished/_on_failed.

        worker.progress.connect(_on_progress)
        worker.finished.connect(_on_finished)
        worker.failed.connect(_on_failed)
        dlg.canceled.connect(_on_cancel)

        worker.start()
        loop.exec()  # only exits via _on_finished or _on_failed

        if worker.isRunning():
            worker.wait()

        _allow_close = True
        dlg.close()
        return stored

    def _gaia_integrals_for_source_ids(
        self,
        source_ids: list[int],
        wl_grid_ang: np.ndarray,
        T_sys_R: np.ndarray,
        T_sys_G: np.ndarray,
        T_sys_B: np.ndarray,
        *,
        batch_size: int = 25,
    ) -> dict[int, tuple[float, float, float]]:
        """
        Ensure Gaia XP spectra exist in the local cache (download missing ones),
        then integrate Gaia flux * throughput over wl_grid_ang (Å).

        Also caches the synthetic photometry integrals (Sr,Sg,Sb) per (source_id, system_key)
        so subsequent runs are fast.

        Returns dict: source_id -> (S_R, S_G, S_B)
        """
        if not self._gaia_enabled():
            return {}

        dl = self._get_gaia_downloader()

        # ---- sanity on arrays (avoid subtle shape bugs) ----
        wl_grid_ang = np.asarray(wl_grid_ang, dtype=np.float64).reshape(-1)
        T_sys_R = np.asarray(T_sys_R, dtype=np.float64).reshape(-1)
        T_sys_G = np.asarray(T_sys_G, dtype=np.float64).reshape(-1)
        T_sys_B = np.asarray(T_sys_B, dtype=np.float64).reshape(-1)

        n = wl_grid_ang.size
        if not (T_sys_R.size == T_sys_G.size == T_sys_B.size == n):
            raise ValueError(
                f"Throughput arrays must match wl_grid_ang length. "
                f"len(wl)={n}, len(R)={T_sys_R.size}, len(G)={T_sys_G.size}, len(B)={T_sys_B.size}"
            )

        # Normalize + uniquify IDs
        source_ids_i = [int(s) for s in source_ids if s is not None]
        if not source_ids_i:
            return {}

        # Keep order stable but avoid redoing work for duplicates
        seen = set()
        ordered_unique: list[int] = []
        for sid in source_ids_i:
            if sid not in seen:
                seen.add(sid)
                ordered_unique.append(sid)

        # ---- synthetic photometry cache key (depends on wl grid + throughputs) ----
        system_key = dl.db.make_system_key(
            wl_grid_ang, T_sys_R, T_sys_G, T_sys_B, tag="spcc_v1"
        )

        # ---- pull cached integrals first ----
        out: dict[int, tuple[float, float, float]] = {}
        try:
            cached = dl.db.get_synth_phot(ordered_unique, system_key)
            out.update(cached)
        except Exception as e:
            print(f"[SPCC] Gaia synth cache read failed (continuing): {e}")
            cached = {}

        missing_integrals = [sid for sid in ordered_unique if sid not in out]
        if not missing_integrals:
            if getattr(self, "count_label", None) is not None:
                self.count_label.setText(self.tr("Gaia XP: synthetic photometry cache hit ({0} sources).").format(len(out)))
            return out
        else:
            if getattr(self, "count_label", None) is not None:
                self.count_label.setText(
                    self.tr("Gaia XP: cache miss for {0} sources — preparing spectra…").format(len(missing_integrals))
                )


        # ---- ensure spectra exist for those missing integrals ----
        missing_spectra: list[int] = []
        for sid in missing_integrals:
            try:
                if dl.db.get_spectrum(int(sid)) is None:
                    missing_spectra.append(int(sid))
            except Exception:
                missing_spectra.append(int(sid))

        # Download missing spectra in batches (GaiaXPy calibrate)
        if missing_spectra:
            try:
                dl_worker = GaiaDownloader(dl.db.db_path)
                self._download_gaia_spectra_with_progress(
                    missing_spectra, dl_worker, batch_size=batch_size
                )
                dl_worker.close()
            except Exception as e:
                print(f"[SPCC] Gaia XP download failed: {e}")

        # ---- integrate anything we can (and cache the results) ----
        eps = 1e-30
        new_rows: list[tuple[int, float, float, float]] = []

        for sid in missing_integrals:
            try:
                spec = dl.db.get_spectrum(int(sid))
                if spec is None or spec.flux is None or spec.wavelengths is None:
                    continue

                # spec.wavelengths are nm in gaia_downloader; convert to Å
                wl_spec_ang = np.asarray(spec.wavelengths, dtype=np.float64).reshape(-1) * 10.0
                fl_spec = np.asarray(spec.flux, dtype=np.float64).reshape(-1)

                if wl_spec_ang.size < 2 or fl_spec.size != wl_spec_ang.size:
                    continue

                # Ensure increasing wavelength for interp
                if wl_spec_ang[0] > wl_spec_ang[-1]:
                    wl_spec_ang = wl_spec_ang[::-1]
                    fl_spec = fl_spec[::-1]

                # Interpolate Gaia flux onto wl_grid_ang (your 3000–11000Å grid)
                fl_i = np.interp(wl_grid_ang, wl_spec_ang, fl_spec, left=0.0, right=0.0)

                Sr = float(_trapz(fl_i * T_sys_R, x=wl_grid_ang))
                Sg = float(_trapz(fl_i * T_sys_G, x=wl_grid_ang))
                Sb = float(_trapz(fl_i * T_sys_B, x=wl_grid_ang))

                if abs(Sg) > eps and np.isfinite(Sr) and np.isfinite(Sg) and np.isfinite(Sb):
                    out[int(sid)] = (Sr, Sg, Sb)
                    new_rows.append((int(sid), Sr, Sg, Sb))

            except Exception:
                continue

        # ---- write synthetic photometry cache for next time ----
        if new_rows:
            try:
                dl.db.upsert_synth_phot(new_rows, system_key)
            except Exception as e:
                print(f"[SPCC] Gaia synth cache write failed (continuing): {e}")

        return out

    def _gaia_db_path(self) -> str:
        """
        Persistent Gaia XP cache DB location (survives between runs).
        """
        base = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppDataLocation)
        d = os.path.join(base, "gaia")
        os.makedirs(d, exist_ok=True)
        return os.path.join(d, "gaia_xp_cache.sqlite")


    def fetch_stars(self):
        from astropy.coordinates import SkyCoord
        import astropy.units as u
        from astropy.wcs.wcs import NoConvergence
        from astroquery.simbad import Simbad
        from astropy.io import fits
        from PyQt6.QtWidgets import QMessageBox, QApplication
        if getattr(self, "_headless", False):
            # Headless calibration (e.g. NBExtract batch): never pop a modal — it
            # would block the whole run. Failure paths below just return empty and
            # the caller falls back. Interactive use keeps the real dialogs. The
            # message is kept, so a headless SPCC run can say why it stopped.
            class QMessageBox:  # local no-op shim; shadows the import above
                StandardButton = None
                @staticmethod
                def warning(parent, title="", text="", *a, **k):
                    parent._headless_msg = f"{title}: {text}" if text else str(title)
                @staticmethod
                def critical(parent, title="", text="", *a, **k):
                    parent._headless_msg = f"{title}: {text}" if text else str(title)
                @staticmethod
                def information(*a, **k):  return None
                @staticmethod
                def question(*a, **k):     return None

        # 0) Grab current image + header
        img, hdr, _meta = self._get_active_image_and_header()
        self.current_image = img
        self.current_header = hdr

        if self.current_header is None or self.current_image is None:
            if self.current_image is None:
                QMessageBox.warning(self, self.tr("No Plate Solution"),
                                    self.tr("Please plate-solve the active document first."))
            elif _ask_solve_retry(self, QMessageBox, self.tr("No Plate Solution"),
                                  self.tr("This image isn't plate-solved yet: its header doesn't "
                                          "record where in the sky it points."),
                                  self._PLATE_CHECK_TOOL):
                return SFCCDialog.fetch_stars(self)          # solved: start over
            return

        typing_on = bool(self._FETCH_SPECTRAL_TYPES)

        # Pickles templates list (once)
        if typing_on and not hasattr(self, "pickles_templates"):
            self.pickles_templates = []
            for p in (self.user_custom_path, self.sasp_data_path):
                try:
                    with fits.open(p, memmap=False) as hd:
                        for hdu in hd:
                            if (isinstance(hdu, fits.BinTableHDU)
                                    and hdu.header.get("CTYPE", "").upper() == "SED"):
                                extname = hdu.header.get("EXTNAME", None)
                                if extname and extname not in self.pickles_templates:
                                    self.pickles_templates.append(extname)
                except Exception as e:
                    print(f"[SPCC] Could not load Pickles templates from {p}: {e}")
            self.pickles_templates.sort()

        # Build WCS
        try:
            self.initialize_wcs_from_header(self.current_header)
            wcs_ok = bool(getattr(self, "wcs", None))
        except Exception:
            wcs_ok = False
        if not wcs_ok:
            if _ask_solve_retry(self, QMessageBox, self.tr("WCS Error"),
                                self.tr("This image's plate solution could not be read from "
                                        "its header."), self._PLATE_CHECK_TOOL):
                return SFCCDialog.fetch_stars(self)          # solved: start over
            return

        wcs2 = self.wcs.celestial if hasattr(self.wcs, "celestial") else self.wcs
        H, W = self.current_image.shape[:2]
        self._det_sources = None           # set below once this image's stars are found
        self._det_image = None

        # ── The field on the sky, for the SIMBAD region query ─────────────
        pix_corners = np.array([[W/2, H/2], [0,0], [W,0], [0,H], [W,H]], dtype=float)
        try:
            sky_corners = wcs2.all_pix2world(pix_corners, 0)
        except Exception as e:
            if _ask_solve_retry(self, QMessageBox, self.tr("WCS Error"),
                                self.tr("This image's plate solution could not turn pixel "
                                        "positions into sky positions:\n\n{0}").format(e),
                                self._PLATE_CHECK_TOOL):
                return SFCCDialog.fetch_stars(self)          # solved: start over
            return
        center_sky  = SkyCoord(ra=float(sky_corners[0,0])*u.deg,
                               dec=float(sky_corners[0,1])*u.deg, frame="icrs")
        corners_sky = SkyCoord(ra=sky_corners[1:,0]*u.deg,
                               dec=sky_corners[1:,1]*u.deg, frame="icrs")
        radius = center_sky.separation(corners_sky).max() * 1.05

        # ── Step 1: SEP detection ──────────────────────────────────────────
        _sfcc_status(self, "Detecting stars with SEP…")
        QApplication.processEvents()

        if self.current_image.dtype == np.uint8:
            img_float = self.current_image.astype(np.float32) / 255.0
        else:
            img_float = self.current_image.astype(np.float32, copy=False)

        if type(self)._make_working_base_for_sep is SFCCDialog._make_working_base_for_sep:
            gray = _clipped_gray_for_sep(img_float)       # same pixels, no full copy
        else:                                             # a subclass's own working base
            gray = _gray_for_sep(self._make_working_base_for_sep(img_float))
        bkg   = sep.Background(gray)
        data_sub = gray - bkg.back()
        err   = float(bkg.globalrms)

        sources, sep_sigma = self._sep_detect_waterfall(
            data_sub, err, status_prefix="Detecting stars with SEP"
        )
        del data_sub

        if sources is None or sources.size == 0:
            del gray
            if _ask_sigma_retry(self, QMessageBox, self.tr("No Stars Found"),
                                self.tr("No stars were detected in this image at σ = {0:g}.")
                                .format(sep_sigma), sep_sigma):
                return SFCCDialog.fetch_stars(self)          # σ changed: detect again
            return

        r_fluxrad, _ = sep.flux_radius(
            gray, sources["x"], sources["y"],
            2.0 * sources["a"], 0.5,
            normflux=sources["flux"], subpix=5
        )
        del gray
        mask = (r_fluxrad > 0.2) & (r_fluxrad <= _MAX_STAR_HFR_PX)
        sources = sources[mask]
        _log_large_stars("SPCC", r_fluxrad)
        if sources.size == 0:
            QMessageBox.critical(self, self.tr("Stars Too Large"),
                _too_large_stars_text(self.tr, r_fluxrad, getattr(self, "pixscale", None)))
            return

        # SIMBAD starts now, after detection, not during it: sep.extract holds
        # the GIL for seconds, which stalled an earlier overlapping query until
        # its mirror probe timed out (2026-11-28). The wait for it below keeps
        # the window painting, and the Gaia matching meanwhile overlaps it.
        simbad_job = _SimbadPrefetch(center_sky, radius, with_ids=True) if typing_on else None

        _sfcc_status(self, f"SEP detected {sources.size:,} stars (σ={sep_sigma:.1f}) — converting to sky coords…")
        QApplication.processEvents()

        # ── Step 2: WCS → RA/Dec for every SEP source ─────────────────────
        xs = sources["x"].astype(np.float64)
        ys = sources["y"].astype(np.float64)

        try:
            sky_coords = wcs2.all_pix2world(np.column_stack([xs, ys]), 0)
        except Exception as e:
            if _ask_solve_retry(self, QMessageBox, self.tr("WCS Error"),
                                self.tr("This image's plate solution could not turn pixel "
                                        "positions into sky positions:\n\n{0}").format(e),
                                self._PLATE_CHECK_TOOL):
                return SFCCDialog.fetch_stars(self)          # solved: start over
            return

        valid_mask = (
            np.isfinite(sky_coords[:, 0]) & np.isfinite(sky_coords[:, 1]) &
            (sky_coords[:, 1] >= -90) & (sky_coords[:, 1] <= 90)
        )
        sources     = sources[valid_mask]
        sky_coords  = sky_coords[valid_mask]

        if sources.size == 0:
            if _ask_solve_retry(self, QMessageBox, self.tr("WCS Error"),
                                self.tr("The plate solution put none of the detected stars at "
                                        "a valid sky position."), self._PLATE_CHECK_TOOL):
                return SFCCDialog.fetch_stars(self)          # solved: start over
            return

        # ── Step 3: Gaia bulk library positional match ─────────────────────
        self.star_list = []
        gaia_source_map: dict[int, int] = {}   # sep_index → gaia source_id
        # 3" unless the image was solved on a binned copy (plate_solution_check).
        from setiastro.saspro.plate_solution_check import dialog_match_radius
        match_r = dialog_match_radius(self)
        if match_r != 3.0:
            print(f"[SPCC] Binned plate solution: matching catalog stars within {match_r:.1f}\" instead of 3\"")

        if self._use_gaia_fallback():
            try:
                from setiastro.saspro.gaia_database import get_library
                lib = get_library()
                if lib.installed_bands():
                    _sfcc_status(self,
                        f"Matching {sources.size:,} SEP stars against local Gaia library…")
                    QApplication.processEvents()

                    coords_list = [(float(sky_coords[i, 0]), float(sky_coords[i, 1]))
                                   for i in range(len(sources))]
                    batch_results = lib.find_nearest_batch(coords_list, radius_arcsec=match_r)

                    for sep_idx, (sid, sep_arcsec) in batch_results.items():
                        gaia_source_map[sep_idx] = sid

                    _sfcc_status(self,
                        f"Gaia library matched {len(gaia_source_map):,} of "
                        f"{sources.size:,} SEP stars")
                    QApplication.processEvents()
            except Exception as e:
                print(f"[SPCC] Gaia bulk match failed: {e}")

        # ── Step 3b: does the plate solution fit? A wrong one matches at chance
        _sfcc_status(self, "Checking the plate solution against Gaia…")
        QApplication.processEvents()
        from setiastro.saspro.plate_solution_check import check_dialog_plate_solution
        _ps = check_dialog_plate_solution(self, sky_coords, tool=self._PLATE_CHECK_TOOL,
                                          log_tag=self._PLATE_CHECK_TOOL)
        if _ps == "resolved":                  # re-solved: Step 1 again on the new WCS
            return SFCCDialog.fetch_stars(self)
        if _ps == "stop":
            _sfcc_status(self, "Stopped: the plate solution looks wrong.")
            return

        # ── Step 4: Build star_list from SEP + Gaia matches ───────────────
        # G magnitudes in one batch (get_source_info per star was 9,431
        # queries, 3.6 s, on IC 1805).
        gmags: dict = {}
        if gaia_source_map:
            try:
                from setiastro.saspro.gaia_database import get_library
                gmags = get_library().get_gmags(gaia_source_map.values())
            except Exception:
                gmags = {}
        for i in range(len(sources)):
            ra_deg  = float(sky_coords[i, 0])
            dec_deg = float(sky_coords[i, 1])
            xpix    = float(sources["x"][i])
            ypix    = float(sources["y"][i])

            sid = gaia_source_map.get(i)
            info = {"gmag": gmags[sid]} if sid is not None and sid in gmags else None

            self.star_list.append({
                "ra":             ra_deg,
                "dec":            dec_deg,
                "x":              xpix,
                "y":              ypix,
                "a":              float(sources["a"][i]),
                "main_id":        None,
                "sp_clean":       None,
                "pickles_match":  None,
                "sp_source":      None,
                "Bmag":           None,
                "Vmag":           None,
                "Rmag":           None,
                "gaia_source_id": sid,
                "gaia_gmag":      info["gmag"] if info else None,
                "gaia_sep_arcsec": batch_results.get(i, (None, None))[1] if i in gaia_source_map else None,
                "sp_source":      "gaia_xp" if sid is not None else None,
            })
        # The detections, aligned with star_list, so the calibration measures
        # these same stars instead of detecting them all over again.
        self._det_sources = sources
        self._det_image = self.current_image
        self._det_sigma = float(sep_sigma)

        # ── Step 5: SIMBAD region query (started after detection) ──────────
        # Probe, mirror failover and bounded timeouts: see cds_health.
        simbad_result = None
        if simbad_job is not None:
            if not simbad_job.done():
                _sfcc_status(self, "Waiting for SIMBAD spectral types…")
            simbad_result = simbad_job.wait()
            for m in simbad_job.messages:
                _sfcc_status(self, m)

        # ── Step 6: Cross-match SIMBAD results onto star_list by position ──
        templates_for_hist = []
        simbad_ids_in_region = False           # the query carried SIMBAD's "ids"
        simbad_gaia_ids: dict[int, Optional[int]] = {}   # star index -> Gaia DR3 id

        if simbad_result is not None and len(simbad_result) > 0:
            cols_lower = {c.lower(): c for c in simbad_result.colnames}
            ra_col  = (cols_lower.get("ra")  or cols_lower.get("ra(d)")  or
                       cols_lower.get("ra_d"))
            dec_col = (cols_lower.get("dec") or cols_lower.get("dec(d)") or
                       cols_lower.get("dec_d"))
            b_col   = cols_lower.get("b") or cols_lower.get("flux_b")
            v_col   = cols_lower.get("v") or cols_lower.get("flux_v")
            r_col   = cols_lower.get("r") or cols_lower.get("flux_r")
            main_id_col = cols_lower.get("main_id")
            ids_col = cols_lower.get("ids")
            if ids_col is not None:
                simbad_ids_in_region = True

            def _unmask_num(x):
                try:
                    if x is None: return None
                    if ma.isMaskedArray(x) and ma.is_masked(x): return None
                    return float(x)
                except Exception:
                    return None

            def infer_letter(bv):
                if bv is None or (isinstance(bv, float) and np.isnan(bv)):
                    return None
                if bv < 0.00: return "B"
                elif bv < 0.30: return "A"
                elif bv < 0.58: return "F"
                elif bv < 0.81: return "G"
                elif bv < 1.40: return "K"
                else: return "M"

            # Build numpy arrays of star_list coords for fast matching
            sl_ras  = np.array([s["ra"]  for s in self.star_list], dtype=np.float64)
            sl_decs = np.array([s["dec"] for s in self.star_list], dtype=np.float64)

            matched_simbad = 0
            for row in simbad_result:
                if ra_col is None or dec_col is None:
                    continue
                sra  = _unmask_num(row[ra_col])
                sdec = _unmask_num(row[dec_col])
                if sra is None or sdec is None:
                    continue

                # Find closest star_list entry within 3"
                cosd = max(1e-6, abs(math.cos(math.radians(sdec))))
                dras  = (sl_ras - sra) * cosd
                ddecs = sl_decs - sdec
                seps  = np.hypot(dras, ddecs) * 3600.0
                j = int(np.argmin(seps))
                if seps[j] > match_r:
                    continue

                st = self.star_list[j]

                # Attach SIMBAD data
                raw_sp = None
                if "SP_TYPE" in simbad_result.colnames:
                    raw_sp = row["SP_TYPE"]
                elif "sp_type" in simbad_result.colnames:
                    raw_sp = row["sp_type"]

                bmag = _unmask_num(row[b_col]) if b_col else None
                vmag = _unmask_num(row[v_col]) if v_col else None
                rmag = _unmask_num(row[r_col]) if r_col else None

                sp_clean  = None
                sp_source = None
                if raw_sp and str(raw_sp).strip():
                    sp = str(raw_sp).strip().upper()
                    if not (sp.startswith("SN") or sp.startswith("KA")):
                        sp_clean  = sp
                        sp_source = "simbad"
                elif bmag is not None and vmag is not None:
                    sp_clean  = infer_letter(bmag - vmag)
                    sp_source = "bv_inferred"

                match_list   = pickles_match_for_simbad(sp_clean, self.pickles_templates) if sp_clean else []
                best_template = match_list[0] if match_list else None

                st["main_id"]       = str(row[main_id_col]).strip() if main_id_col and row[main_id_col] else None
                if ids_col is not None:
                    simbad_gaia_ids[j] = _simbad_gaia_dr3_id(row[ids_col])
                st["sp_clean"]      = sp_clean
                st["sp_source"]     = sp_source if st["sp_source"] != "gaia_xp" else "gaia_xp"
                st["pickles_match"] = best_template
                st["Bmag"]          = float(bmag) if bmag is not None else None
                st["Vmag"]          = float(vmag) if vmag is not None else None
                st["Rmag"]          = float(rmag) if rmag is not None else None

                if best_template:
                    templates_for_hist.append(best_template)
                matched_simbad += 1

            _sfcc_status(self,
                f"SIMBAD matched {matched_simbad} stars — "
                f"{len(gaia_source_map):,} have Gaia XP spectra")
            QApplication.processEvents()

        # ── Step 7: For Gaia-matched stars without Pickles, get SIMBAD ids
        #           then compute synthetic B/V/R from XP spectra ───────────
        if typing_on and self._use_gaia_fallback():
            # SIMBAD ids lookup for stars that have main_id but no Gaia source_id yet
            # (handles stars SIMBAD matched but Gaia positional missed)
            needs_simbad_ids = [
                st for st in self.star_list
                if st.get("main_id") and st.get("gaia_source_id") is None
                and ((not st.get("sp_clean")) or st.get("pickles_match") is None)
            ]
            if needs_simbad_ids:
                try:
                    from setiastro.saspro.gaia_database import get_library
                    lib = get_library()
                    if lib.installed_bands() and simbad_ids_in_region:
                        # The region query already carried every object's ids:
                        # no second round trip.
                        simbad_to_gaia: dict[str, int] = {}
                        for j, gid in simbad_gaia_ids.items():
                            mid = self.star_list[j].get("main_id")
                            if gid is not None and mid:
                                simbad_to_gaia[mid] = int(gid)
                        main_ids = []
                    elif lib.installed_bands():
                        _sfcc_status(self,
                            f"SIMBAD ids lookup for {len(needs_simbad_ids)} unmatched stars…")
                        QApplication.processEvents()

                        try:
                            s_obj = cds_health.simbad_client()
                            s_obj.add_votable_fields("ids")
                        except Exception as e:
                            cds_health.note_failure(e, context="add_votable_fields/ids")
                            s_obj = None        # without "ids" no batch can match
                        main_ids = ([st["main_id"] for st in needs_simbad_ids]
                                    if s_obj is not None and cds_health.simbad_available()
                                    else [])
                        simbad_to_gaia = {}
                    if lib.installed_bands():
                        BATCH = 200
                        _ids_budget = cds_health.Budget(30.0)
                        for i in range(0, len(main_ids), BATCH):
                            if _ids_budget.expired() or not cds_health.simbad_available():
                                _sfcc_status(self,
                                    "SIMBAD unavailable — skipping remaining id batches.")
                                break
                            batch = main_ids[i:i+BATCH]
                            try:
                                res = s_obj.query_objects(batch)
                                if res is None:
                                    continue
                                ids_col     = next((c for c in res.colnames if c.upper() == "IDS"), None)
                                mid_col     = next((c for c in res.colnames if c.upper() == "MAIN_ID"), None)
                                if ids_col is None:
                                    continue
                                for row in res:
                                    obj_name = str(row[mid_col]).strip() if mid_col else ""
                                    for part in str(row[ids_col]).split("|"):
                                        part = part.strip()
                                        if part.startswith("Gaia DR3 "):
                                            try:
                                                sid = int(part.replace("Gaia DR3 ", "").strip())
                                                simbad_to_gaia[obj_name] = sid
                                            except ValueError:
                                                pass
                                            break
                            except Exception as e:
                                print(f"[SPCC] SIMBAD ids batch failed: {e}")

                        for st in needs_simbad_ids:
                            mid = st.get("main_id")
                            if mid and mid in simbad_to_gaia:
                                candidate = simbad_to_gaia[mid]
                                # A "Gaia DR3 <id>" from SIMBAD: look in DR3
                                # files only. In a DR4 library the same number
                                # can be another star. All-DR3: no change.
                                if lib.has_spectrum(candidate, release="DR3"):
                                    info = lib.get_source_info(candidate, release="DR3")
                                    st["gaia_source_id"]  = int(candidate)
                                    st["gaia_gmag"]       = info["gmag"] if info else None
                                    st["gaia_sep_arcsec"] = 0.0
                                    st["sp_source"]       = "gaia_xp"
                                    gaia_source_map[self.star_list.index(st)] = candidate
                except Exception as e:
                    print(f"[SPCC] SIMBAD ids fallback failed: {e}")

            # Compute synthetic B/V/R for all Gaia-matched stars
            gaia_ids_all = [
                st["gaia_source_id"] for st in self.star_list
                if st.get("gaia_source_id") is not None
            ]
            if gaia_ids_all:
                try:
                    _sfcc_busy(self, True,
                        f"Inferring spectral types from Gaia XP for {len(gaia_ids_all):,} unclassified stars…")
                    needs_bvr = sorted(set(
                        int(st["gaia_source_id"]) for st in self.star_list
                        if st.get("gaia_source_id") is not None
                        and (st.get("gaia_B") is None or st.get("gaia_V") is None)
                    ))
                    if needs_bvr:
                        user = getattr(self, "cosmos_username", None)
                        pw   = getattr(self, "cosmos_password", None)
                        cache_dir = os.path.join(
                            QStandardPaths.writableLocation(
                                QStandardPaths.StandardLocation.AppDataLocation),
                            "gaiaxpy_cache")
                        os.makedirs(cache_dir, exist_ok=True)
                        bvr_map = _gaiaxp_synth_bvr_cached(
                            self, needs_bvr,
                            db_path=self._gaia_db_path(),
                            status_cb=lambda m: _sfcc_status(self, m),
                            username=user, password=pw, cache_dir=cache_dir,
                        )
                        got = 0
                        for st in self.star_list:
                            sid_i = st.get("gaia_source_id")
                            if sid_i is None or int(sid_i) not in bvr_map:
                                continue
                            bvr = bvr_map[int(sid_i)]
                            st["gaia_B"] = bvr["B"]
                            st["gaia_V"] = bvr["V"]
                            st["gaia_R"] = bvr["R"]
                            got += 1
                            if st.get("Bmag") is None: st["Bmag"] = bvr["B"]
                            if st.get("Vmag") is None: st["Vmag"] = bvr["V"]
                            if st.get("Rmag") is None: st["Rmag"] = bvr["R"]
                            if not st.get("sp_clean"):
                                bv = bvr["B"] - bvr["V"]
                                letter = _infer_letter_from_bv(bv)
                                if letter:
                                    st["sp_clean"]  = letter
                                    st["sp_source"] = "bv_inferred"
                            if st.get("sp_clean") and not st.get("pickles_match"):
                                ml = pickles_match_for_simbad(st["sp_clean"], self.pickles_templates)
                                st["pickles_match"] = ml[0] if ml else None
                                if st["pickles_match"]:
                                    templates_for_hist.append(st["pickles_match"])
                        _sfcc_status(self,
                            f"Inferred Spectral Types computed for {got:,} stars")
                except Exception as e:
                    _sfcc_status(self, f"[SPCC] Gaia XP BVR failed: {e}")
                finally:
                    _sfcc_busy(self, False)

        # ── Summary ───────────────────────────────────────────────────────
        n_gaia    = sum(1 for s in self.star_list if s.get("gaia_source_id") is not None)
        n_pickles = sum(1 for s in self.star_list if s.get("pickles_match") is not None)
        n_bv      = sum(1 for s in self.star_list if s.get("sp_source") == "bv_inferred")

        # ── DO NOT cache star_list into document metadata ─────────────────
        # update_active_document fires activeDocumentChanged which causes
        # sluggish active-view switching after Step 1 completes.
        # self.star_list lives on the dialog instance and is all we need.

        # ── Summary plot ──────────────────────────────────────────────────
        # One-click runs draw these two charts with the calibration's plots at
        # the end of the run; the two-step layout draws them now. Without the
        # typing there is nothing to chart (NBExtract draws its own).
        self._templates_for_hist = list(templates_for_hist)
        n_gaia_xp, n_simbad_pickles, n_bv_pickles, n_none = _star_source_counts(self.star_list)
        if (typing_on and not getattr(self, "_one_click", False)
                and getattr(self, "figure", None) is not None
                and getattr(self, "canvas", None) is not None):
            fig = self.figure
            fig.clf()
            _draw_star_summary(fig.add_subplot(1, 2, 1), fig.add_subplot(1, 2, 2),
                               self.star_list, templates_for_hist)
            fig.tight_layout()
            self.canvas.setVisible(True)
            _force_mpl_no_tex()
            self.canvas.draw()

        _sfcc_status(self,
            f"Stars found — {len(self.star_list):,} stars detected  ·  "
            f"{n_gaia_xp:,} Gaia XP  ·  {n_simbad_pickles:,} Pickles/SIMBAD  ·  "
            f"{n_bv_pickles:,} Pickles/B-V  ·  {n_none:,} unclassified")

    def _fit_and_apply_color_matrix(
        self,
        img: np.ndarray,
        enriched: list,
        gaia_integrals: dict,
        simbad_to_pickles: dict,
        template_integrals: dict,
    ) -> np.ndarray:
        """
        Fit a 3×3 color rotation matrix from the stellar locus.

        Each star gives us two points in (R/G, B/G) ratio space:
          - measured:  where the star actually lands in the image
          - expected:  where it should land given its XP/Pickles spectrum

        We fit M such that M @ [Rm/Gm, 1, Bm/Gm] ≈ [Sr/Sg, 1, Sb/Sg]

        This is a pure color rotation — M should look like a near-identity
        matrix with small off-diagonal terms. If it doesn't, the data is
        too noisy or degenerate (checked via condition number).

        Applied in ratio space: correct R/G and B/G ratios per pixel,
        G channel unchanged.
        """
        eps = 1e-12

        src_rows = []  # measured ratio vectors
        dst_rows = []  # expected ratio vectors

        for e in enriched:
            Rm = float(e["R_meas"])
            Gm = float(e["G_meas"])
            Bm = float(e["B_meas"])
            Sr = float(e["S_star_R"])
            Sg = float(e["S_star_G"])
            Sb = float(e["S_star_B"])

            if not all(np.isfinite(v) for v in (Rm, Gm, Bm, Sr, Sg, Sb)):
                continue
            if Rm <= 0 or Gm <= 0 or Bm <= 0 or Sr <= 0 or Sg <= 0 or Sb <= 0:
                continue

            # Both vectors in ratio space — G is always 1.0
            # This is the key: we're comparing ratios to ratios,
            # not ADU counts to spectral integrals
            src_rows.append([Rm / Gm, 1.0, Bm / Gm])
            dst_rows.append([Sr / Sg, 1.0, Sb / Sg])

        if len(src_rows) < 6:
            print(f"[SPCC-CM] Too few stars for matrix fit ({len(src_rows)}), skipping.")
            return img

        src = np.array(src_rows, dtype=np.float64)  # (N, 3)
        dst = np.array(dst_rows, dtype=np.float64)  # (N, 3)

        # Sigma clip on residuals from an initial fit
        init_M = np.linalg.lstsq(src, dst, rcond=None)[0].T  # (3, 3)
        pred   = (init_M @ src.T).T
        resid  = np.sqrt(np.mean((pred - dst) ** 2, axis=1))
        med    = np.median(resid)
        mad    = np.median(np.abs(resid - med)) * 1.4826
        keep   = resid < med + 3.0 * mad if mad > 0 else np.ones(len(resid), dtype=bool)

        src_k = src[keep]
        dst_k = dst[keep]
        n_clipped = int(np.sum(~keep))

        if len(src_k) < 6:
            print(f"[SPCC-CM] Too few stars after clipping ({len(src_k)}), skipping.")
            return img

        # Solve row by row
        M = np.zeros((3, 3), dtype=np.float64)
        for ch in range(3):
            coeffs, _, _, _ = np.linalg.lstsq(src_k, dst_k[:, ch], rcond=None)
            M[ch] = coeffs

        # Force the G row to [0, 1, 0] — G channel is our reference,
        # it must map to itself exactly. This is what keeps the matrix
        # near-identity and well-conditioned.
        M[1] = [0.0, 1.0, 0.0]

        cond = float(np.linalg.cond(M))
        diag = np.diag(M)
        offdiag = M - np.diag(diag)

        print(f"[SPCC-CM] Color matrix ({len(src_k)} stars, {n_clipped} clipped, cond={cond:.2f}):")
        print(np.round(M, 4))

        if cond > 50.0:
            print(f"[SPCC-CM] Matrix poorly conditioned (cond={cond:.1f}), skipping.")
            return img

        if np.any(np.abs(diag) > 3.0) or np.any(np.abs(offdiag) > 1.5):
            print(f"[SPCC-CM] Matrix out of bounds, skipping.")
            return img

        # Apply in ratio space: for each pixel compute R/G and B/G,
        # transform via M, reconstruct RGB with G unchanged
        H, W = img.shape[:2]
        out = img.astype(np.float64)
        G_ch = out[..., 1].copy()
        G_safe = np.where(G_ch > 1e-8, G_ch, 1e-8)

        ratio_img = np.stack([
            out[..., 0] / G_safe,
            np.ones((H, W), dtype=np.float64),
            out[..., 2] / G_safe,
        ], axis=-1)  # (H, W, 3)

        flat     = ratio_img.reshape(-1, 3)
        out_flat = (M @ flat.T).T
        out_ratio = out_flat.reshape(H, W, 3)

        corrected = np.stack([
            out_ratio[..., 0] * G_safe,
            G_ch,
            out_ratio[..., 2] * G_safe,
        ], axis=-1)

        # Fix per-pixel negatives
        pixel_mins = np.min(corrected, axis=-1, keepdims=True)
        if np.any(pixel_mins < 0.0):
            corrected = np.where(pixel_mins < 0.0, corrected - pixel_mins, corrected)

        # Compress highlights
        mx = float(np.nanmax(corrected))
        if mx > 1.0:
            lum = (0.2126 * corrected[..., 0] +
                   0.7152 * corrected[..., 1] +
                   0.0722 * corrected[..., 2])
            lum_pivot = float(np.median(lum))
            a = (1.0 - lum_pivot) / max(mx - lum_pivot, 1e-8)
            corrected = lum_pivot + (corrected - lum_pivot) * a

        print(f"[SPCC-CM] Applied. Off-diagonal max: {np.abs(offdiag).max():.4f}")
        return np.clip(corrected, 0.0, 1.0).astype(np.float32)

    # -- Step 2: Core color calibration using matched stars + synthetic photometry ---------
    def run_spcc(self):
        QMessageBox = _message_box_for(self)     # headless: a message ends the run instead
        ref_sed_name = self.star_combo.currentData()
        r_filt  = self.r_filter_combo.currentText()
        g_filt  = self.g_filter_combo.currentText()
        b_filt  = self.b_filter_combo.currentText()
        sens_name = self.sens_combo.currentText()
        lp_filt   = self.lp_filter_combo.currentText()
        lp_filt2  = self.lp_filter_combo2.currentText()

        if not ref_sed_name:
            QMessageBox.warning(self, self.tr("Error"), self.tr("Select a reference spectral type (e.g. A0V)."))
            return
        if r_filt == "(None)" and g_filt == "(None)" and b_filt == "(None)":
            QMessageBox.warning(self, self.tr("Error"), self.tr("Pick at least one of R, G or B filters."))
            return
        if sens_name == "(None)":
            QMessageBox.warning(self, self.tr("Error"), self.tr("Select a sensor QE curve."))
            return

        doc = self._target_document()
        if doc is None or doc.image is None:
            from setiastro.saspro.widgets.action_prompt import offer_open_image
            offer_open_image(self, self.tr("No Image"))
            return

        img = doc.image
        H, W = img.shape[:2]
        if img.ndim != 3 or img.shape[2] != 3:
            QMessageBox.critical(self, self.tr("Error"), self.tr(
                "SPCC calibrates color images, and the active image is mono. Click the window of a "
                "color (RGB) image so it is the active image, then Calibrate again."))
            return

        if not getattr(self, "star_list", None):
            QMessageBox.warning(self, self.tr("Error"), self.tr(
                "No stars have been found in this image yet. Press Calibrate, which finds them first."))
            return

        # ── Float working space ───────────────────────────────────────────
        if img.dtype == np.uint8:
            img_float = img.astype(np.float32) / 255.0
        else:
            img_float = img.astype(np.float32, copy=False)

        # Pedestal removal and background neutralization run first, on the
        # image itself: the stars are measured on it and the gains go onto it,
        # so the fit sees and corrects whatever BN does to the channels. The
        # gains hold each channel's median fixed, so the neutral sky stays
        # neutral. (Until 2026-12-21 BN ran on the measuring copy only, the
        # gains went onto the un-neutralized image and BN ran again after:
        # star colours off by up to ~4 % on real masters.)
        sat_src = img_float      # saturation is judged on the image as it came in
        if self.neutralize_chk.isChecked():
            img_float = self._neutralize_background(img_float, remove_pedestal=True)
        base = self._make_working_base_for_sep(img_float)

        # ── Stars: the ones Step 1 found in this very image ───────────────
        # Re-detecting them (the old Step 2) found the same sources again and
        # cost a second σ waterfall. Only an image that changed since Step 1
        # is detected again.
        det = getattr(self, "_det_sources", None)
        if (det is not None and getattr(self, "_det_image", None) is img
                and len(det) == len(self.star_list)):
            sources = det
            _sfcc_status(self, f"Measuring the {sources.size:,} stars found in this image…")
            pairs = range(len(self.star_list))       # star i is source i
        else:
            gray     = _gray_for_sep(base)
            bkg      = sep.Background(gray)
            data_sub = gray - bkg.back()
            err      = float(bkg.globalrms)

            sources, sep_sigma = self._sep_detect_waterfall(
                data_sub, err, status_prefix="Re-detecting stars for photometry"
            )

            if sources is not None and sources.size > 300_000:
                if _ask_sigma_retry(self, QMessageBox, self.tr("Too many detections"),
                                    self.tr("Found {0:,} detections at σ = {1:g}, far more than "
                                            "real stars: the threshold is down in the noise.")
                                    .format(sources.size, sep_sigma),
                                    sep_sigma, too_many=True, level="warning"):
                    return self.run_spcc()                   # σ changed: measure again
                return
            if sources is None or sources.size == 0:
                if _ask_sigma_retry(self, QMessageBox, self.tr("No Stars Found"),
                                    self.tr("No stars were detected in this image at σ = {0:g}.")
                                    .format(sep_sigma), sep_sigma):
                    return self.run_spcc()                   # σ changed: measure again
                return

            _sfcc_status(self, f"SEP found {sources.size:,} sources (σ={sep_sigma:.1f}) — applying radius filter…")
            QApplication.processEvents()

            r_fluxrad, _ = sep.flux_radius(
                gray, sources["x"], sources["y"],
                2.0 * sources["a"], 0.5,
                normflux=sources["flux"], subpix=5)
            mask = (r_fluxrad > 0.2) & (r_fluxrad <= _MAX_STAR_HFR_PX)
            sources = sources[mask]
            _log_large_stars("SPCC", r_fluxrad)
            del gray, data_sub
            if sources.size == 0:
                QMessageBox.critical(self, self.tr("Stars Too Large"),
                    _too_large_stars_text(self.tr, r_fluxrad, getattr(self, "pixscale", None)))
                return

            # ── Match star_list → current SEP sources ─────────────────────
            _sfcc_status(self, f"Matching {sources.size:,} SEP sources to star catalog…")
            QApplication.processEvents()
            pairs = None

        raw_matches = []
        for i, star in enumerate(self.star_list):
            if pairs is not None:
                j = i
            else:
                dx = sources["x"] - star["x"]
                dy = sources["y"] - star["y"]
                j  = int(np.argmin(dx * dx + dy * dy))
                if (dx[j]**2 + dy[j]**2) >= (3.0**2):
                    continue
            raw_matches.append({
                "sim_index": i,
                "template":  star.get("pickles_match") or star.get("sp_clean") or "",
                "src_index": j,
                "x":         float(sources["x"][j]),
                "y":         float(sources["y"][j]),
                "x_pix":     float(sources["x"][j]),
                "y_pix":     float(sources["y"][j]),
                "a":         float(sources["a"][j]),
                "sep_flux":  float(sources["flux"][j]),
            })

        if not raw_matches:
            QMessageBox.warning(self, self.tr("No Matches"),
                self.tr("None of the stars detected in this image matched a catalog star."))
            return

        # ── Saturated stars out, before the cap so it still fills ─────────
        n_all = len(raw_matches)
        n_spec = _count_spectrum_stars(raw_matches, self.star_list)
        n_sat = drop_saturated_matches(sat_src, raw_matches)
        if n_sat:
            _sfcc_status(self, f"Left out {n_sat} saturated or nearly saturated stars "
                               f"(their colours are clipped)")
        if not raw_matches:
            QMessageBox.warning(self, self.tr("No Matches"),
                self.tr("Every matched star is saturated: there is none to measure a colour from."))
            return
        if _spectrum_stars_saturated(self, QMessageBox, "SPCC", n_spec,
                                     _count_spectrum_stars(raw_matches, self.star_list),
                                     n_sat, n_all, sat_src):
            return

        # ── Cap to brightest 500 by SEP flux ──────────────────────────────
        MAX_PHOT_STARS = 500
        if len(raw_matches) > MAX_PHOT_STARS:
            raw_matches.sort(key=lambda m: m["sep_flux"], reverse=True)
            n_before = len(raw_matches)
            raw_matches = raw_matches[:MAX_PHOT_STARS]
            _sfcc_status(self,
                f"Capped to {MAX_PHOT_STARS} brightest of {n_before:,} matched stars…")
            QApplication.processEvents()

        _sfcc_status(self, f"Matched {len(raw_matches):,} stars — loading filter/sensor curves…")
        QApplication.processEvents()

        # ── Load curves + build throughput arrays ─────────────────────────
        wl_min, wl_max = 3000, 11000
        wl_grid = np.arange(wl_min, wl_max + 1)

        # Every curve in one read of each file (user curves first, as before).
        curve_paths = (self.user_custom_path, self.sasp_data_path)
        curves = _read_sasp_tables(
            curve_paths, (r_filt, g_filt, b_filt, sens_name, lp_filt, lp_filt2), "THROUGHPUT")
        seds = _read_sasp_tables(curve_paths, (ref_sed_name,), "FLUX")

        def load_curve(ext):
            if ext not in curves:
                raise KeyError(f"Curve '{ext}' not found")
            return curves[ext]

        def load_sed(ext):
            if ext not in seds:
                seds.update(_read_sasp_tables(curve_paths, (ext,), "FLUX"))
            if ext not in seds:
                raise KeyError(f"SED '{ext}' not found")
            return seds[ext]

        interp_tp = lambda wl_o, tp_o: np.interp(wl_grid, wl_o, tp_o, left=0.0, right=0.0)

        T_R = interp_tp(*load_curve(r_filt)) if r_filt != "(None)" else np.ones_like(wl_grid)
        T_G = interp_tp(*load_curve(g_filt)) if g_filt != "(None)" else np.ones_like(wl_grid)
        T_B = interp_tp(*load_curve(b_filt)) if b_filt != "(None)" else np.ones_like(wl_grid)
        QE  = interp_tp(*load_curve(sens_name)) if sens_name != "(None)" else np.ones_like(wl_grid)
        LP1 = interp_tp(*load_curve(lp_filt))   if lp_filt  != "(None)" else np.ones_like(wl_grid)
        LP2 = interp_tp(*load_curve(lp_filt2))  if lp_filt2 != "(None)" else np.ones_like(wl_grid)
        LP  = LP1 * LP2

        from setiastro.saspro import spectral_nb as _nb
        nb_chain = _nb.ChainBands(wl_grid, (T_R * LP, T_G * LP, T_B * LP))
        if nb_chain.narrow:
            print(f"[SPCC] Narrowband chain: {nb_chain.summary()}")

        # Photon-counting: a sensor counts photons, and a photon's energy is
        # hc/λ, so the counts a spectrum F_λ gives through T are ∫F_λ·λ·T dλ.
        # λ/5500 Å keeps the numbers near 1; constants cancel in every ratio.
        PW = wl_grid.astype(np.float64) / 5500.0
        T_sys_R = T_R * QE * LP * PW
        T_sys_G = T_G * QE * LP * PW
        T_sys_B = T_B * QE * LP * PW

        wl_ref, fl_ref = load_sed(ref_sed_name)
        fr_i    = np.interp(wl_grid, wl_ref, fl_ref, left=0.0, right=0.0)
        S_ref_R = _trapz(fr_i * T_sys_R, x=wl_grid)
        S_ref_G = _trapz(fr_i * T_sys_G, x=wl_grid)
        S_ref_B = _trapz(fr_i * T_sys_B, x=wl_grid)

        # ── Step A: Gaia XP integrals for all matched stars that have one ──
        _sfcc_status(self, "Computing Gaia XP synthetic photometry integrals…")
        QApplication.processEvents()

        gaia_integrals: dict[int, tuple[float, float, float]] = {}
        if self._use_gaia_fallback():
            try:
                gaia_ids_needed = sorted(set(
                    int(self.star_list[int(m["sim_index"])]["gaia_source_id"])
                    for m in raw_matches
                    if 0 <= int(m["sim_index"]) < len(self.star_list)
                    and self.star_list[int(m["sim_index"])].get("gaia_source_id") is not None
                ))
                if gaia_ids_needed:
                    gaia_integrals = self._gaia_integrals_for_source_ids(
                        gaia_ids_needed,
                        wl_grid_ang=wl_grid.astype(np.float64),
                        T_sys_R=T_sys_R.astype(np.float64),
                        T_sys_G=T_sys_G.astype(np.float64),
                        T_sys_B=T_sys_B.astype(np.float64),
                        batch_size=25,
                    )
                    _sfcc_status(self,
                        f"Gaia XP: {len(gaia_integrals):,} integrals computed — "
                        f"computing Pickles integrals for remaining stars…")
                    QApplication.processEvents()
            except Exception as e:
                print(f"[SPCC] Gaia XP integrals failed: {e}")
        else:
            _sfcc_status(self, "Gaia XP fallback disabled — computing Pickles integrals…")
            QApplication.processEvents()

        # ── Step B: Pickles integrals for stars without a Gaia XP integral ─
        types_needing_pickles: set[str] = set()
        simbad_to_pickles:     dict[str, str] = {}

        for m in raw_matches:
            si  = int(m["sim_index"])
            sid = self.star_list[si].get("gaia_source_id") if 0 <= si < len(self.star_list) else None
            if sid is not None and int(sid) in gaia_integrals:
                continue
            sp = m["template"]
            if not sp:
                continue
            cands = pickles_match_for_simbad(sp, getattr(self, "pickles_templates", []))
            if cands:
                pname = cands[0]
                simbad_to_pickles[sp] = pname
                types_needing_pickles.add(pname)

        template_integrals: dict[str, tuple[float, float, float]] = {}
        seds.update(_read_sasp_tables(curve_paths, sorted(types_needing_pickles), "FLUX"))
        for pname in types_needing_pickles:
            try:
                wl_s, fl_s = load_sed(pname)
                fs_i = np.interp(wl_grid, wl_s, fl_s, left=0.0, right=0.0)
                template_integrals[pname] = (
                    _trapz(fs_i * T_sys_R, x=wl_grid),
                    _trapz(fs_i * T_sys_G, x=wl_grid),
                    _trapz(fs_i * T_sys_B, x=wl_grid),
                )
            except Exception as e:
                print(f"[SPCC] Warning: failed to integrate Pickles template {pname}: {e}")

        # ── Filter to only stars with a spectrum before photometry ────────
        # No point measuring aperture photometry on stars we can't calibrate.
        def _has_xp(m):
            st = self.star_list[int(m["sim_index"])]
            return (st.get("gaia_source_id") is not None
                    and int(st["gaia_source_id"]) in gaia_integrals)

        raw_matches_with_spectrum = [
            m for m in raw_matches
            if _has_xp(m) or simbad_to_pickles.get(m["template"]) is not None
        ]
        # Gaia XP spectra are observed spectra, dust included; a Pickles
        # template picked from a SIMBAD type is dust-free and predicts a
        # reddened star too blue (ngc1333: measured / expected R/G IQR
        # 1.21-1.79 against 1.02-1.05 for XP). Templates only fill in when
        # there are too few XP stars to fit on.
        n_xp_only = sum(1 for m in raw_matches_with_spectrum if _has_xp(m))
        if n_xp_only >= SFCC_MIN_XP_ONLY:
            n_dropped = len(raw_matches_with_spectrum) - n_xp_only
            raw_matches_with_spectrum = [m for m in raw_matches_with_spectrum if _has_xp(m)]
            if n_dropped:
                _sfcc_status(self, f"{n_xp_only} Gaia XP stars: calibrating on XP spectra only "
                                   f"({n_dropped} Pickles-template stars left out).")
        if nb_chain.balmer:
            # Hot stars' Balmer absorption is deeper than their XP spectra show
            # at XP's resolution: through a narrow H-alpha / H-beta filter they
            # read fainter than their spectra predict.
            raw_matches_with_spectrum, n_hot = _nb.drop_hot_stars(
                raw_matches_with_spectrum,
                lambda m: (self.star_list[int(m["sim_index"])]
                           if 0 <= int(m["sim_index"]) < len(self.star_list) else {}))
            if n_hot:
                _sfcc_status(self, f"Narrow H-alpha / H-beta filter: {n_hot} hot stars "
                                   f"(B-V < 0.4) left out.")

        n_total_matches = len(raw_matches_with_spectrum)

        _sfcc_status(self,
            f"Measuring stellar flux — "
            f"{len(gaia_integrals):,} Gaia XP + {len(template_integrals):,} Pickles  ·  "
            f"{n_total_matches:,} of {len(raw_matches):,} matched stars have a spectrum…")
        QApplication.processEvents()

        if n_total_matches == 0:
            text = self.tr("None of the matched stars has a Gaia XP spectrum in the Gaia library, "
                           "or a spectral type from SIMBAD to pick a Pickles template by.")
            act = None if getattr(self, "_headless", False) else _gaia_library_action(self)
            if act is None:
                QMessageBox.warning(self, self.tr("No Stars with Spectra"), text)
            else:
                from setiastro.saspro.widgets.action_prompt import ask_action
                ask_action(self, self.tr("No Stars with Spectra"), text, [act])
            return

        # ── Step C: Aperture photometry (all stars in one pass) ───────────
        _sfcc_status(self, f"Measuring stellar flux for {n_total_matches} stars…")
        QApplication.processEvents()

        diag_meas_RG, diag_exp_RG = [], []
        diag_meas_BG, diag_exp_BG = [], []
        enriched = []

        base_ro = np.ascontiguousarray(base, dtype=np.float32)

        def _apertures(m):
            r, rin, rout = star_aperture_radii(float(m.get("a", 1.5)))
            return float(r), float(rin), float(rout)

        apertures = [_apertures(m) for m in raw_matches_with_spectrum]
        phots = measure_stars_rgb_photometry(
            base_ro,
            [float(m["x"]) for m in raw_matches_with_spectrum],
            [float(m["y"]) for m in raw_matches_with_spectrum],
            [ap[0] for ap in apertures], [ap[1] for ap in apertures],
            [ap[2] for ap in apertures])
        # Star sizes differ between channels: one aperture holds a different
        # share of each channel's light (SASPRO_APERTURE_COLOUR_GROWTH_V1).
        _sfcc_status(self, correct_star_colours_for_aperture(
            base_ro, sources, phots, [ap[0] for ap in apertures], sat_img=sat_src))

        def _measure_one(m, ap, phot):
            si  = int(m["sim_index"])
            r, rin, rout = ap
            if phot is None:
                return None

            Rm = float(phot["R"]["star_sum"])
            Gm = float(phot["G"]["star_sum"])
            Bm = float(phot["B"]["star_sum"])

            if not (np.isfinite(Rm) and np.isfinite(Gm) and np.isfinite(Bm)):
                return None
            if Gm <= 0 or Rm <= 0 or Bm <= 0:
                return None

            sid = None
            if 0 <= si < len(self.star_list):
                sid = self.star_list[si].get("gaia_source_id")

            integrals = gaia_integrals.get(int(sid)) if sid is not None else None

            if integrals is None:
                sp    = m["template"]
                pname = simbad_to_pickles.get(sp)
                integrals = template_integrals.get(pname) if pname else None

            if integrals is None:
                return None

            S_sr, S_sg, S_sb = integrals
            if not (np.isfinite(S_sr) and np.isfinite(S_sg) and np.isfinite(S_sb)):
                return None
            if S_sg <= 0 or S_sr <= 0 or S_sb <= 0:
                return None

            exp_RG  = S_sr / S_sg
            exp_BG  = S_sb / S_sg
            meas_RG = Rm   / Gm
            meas_BG = Bm   / Gm

            if not (np.isfinite(exp_RG) and np.isfinite(exp_BG) and
                    np.isfinite(meas_RG) and np.isfinite(meas_BG)):
                return None

            return {
                **m,
                "r_ap":      float(r),
                "r_in":      float(rin),
                "r_out":     float(rout),
                "ap_area":   float(phot["area_ap"]),
                "ann_area":  float(phot["area_ann"]),
                "R_raw":     float(phot["R"]["raw_sum"]),
                "G_raw":     float(phot["G"]["raw_sum"]),
                "B_raw":     float(phot["B"]["raw_sum"]),
                "R_ann_sum": float(phot["R"]["ann_sum"]),
                "G_ann_sum": float(phot["G"]["ann_sum"]),
                "B_ann_sum": float(phot["B"]["ann_sum"]),
                "R_bg_pp":   float(phot["R"]["mu_bg"]),
                "G_bg_pp":   float(phot["G"]["mu_bg"]),
                "B_bg_pp":   float(phot["B"]["mu_bg"]),
                "R_meas":    float(Rm),
                "G_meas":    float(Gm),
                "B_meas":    float(Bm),
                "S_star_R":  float(S_sr),
                "S_star_G":  float(S_sg),
                "S_star_B":  float(S_sb),
                "exp_RG":    float(exp_RG),
                "exp_BG":    float(exp_BG),
                "meas_RG":   float(meas_RG),
                "meas_BG":   float(meas_BG),
                "used_gaia": sid is not None and int(sid) in gaia_integrals,
            }

        for m, ap, phot in zip(raw_matches_with_spectrum, apertures, phots):
            try:
                result = _measure_one(m, ap, phot)
            except Exception as e:
                print(f"[SPCC] Photometry failed for a star: {e}")
                continue
            if result is None:
                continue
            enriched.append(result)
            diag_meas_RG.append(result["meas_RG"])
            diag_exp_RG.append(result["exp_RG"])
            diag_meas_BG.append(result["meas_BG"])
            diag_exp_BG.append(result["exp_BG"])

        _sfcc_status(self,
            f"Photometry complete — {len(enriched)} valid of {n_total_matches} stars measured")
        QApplication.processEvents()

        self._last_matched = enriched

        diag_meas_RG = np.asarray(diag_meas_RG, dtype=np.float64)
        diag_exp_RG  = np.asarray(diag_exp_RG,  dtype=np.float64)
        diag_meas_BG = np.asarray(diag_meas_BG, dtype=np.float64)
        diag_exp_BG  = np.asarray(diag_exp_BG,  dtype=np.float64)

        if diag_meas_RG.size == 0 or diag_meas_BG.size == 0:
            QMessageBox.information(self, self.tr("No Valid Stars"),
                self.tr("No stars with valid measured vs expected ratios."))
            return

        n_stars    = int(diag_meas_RG.size)
        n_used_xp  = sum(1 for e in enriched if e.get("used_gaia"))
        n_used_pkl = n_stars - n_used_xp

        # ── Step D: Fit color correction model ────────────────────────────
        _sfcc_status(self,
            f"Fitting color correction model — {n_stars} stars "
            f"({n_used_xp} Gaia XP, {n_used_pkl} Pickles)…")
        QApplication.processEvents()

        def rms_frac(pred, exp):
            return float(np.sqrt(np.mean(((pred / exp) - 1.0) ** 2)))

        slope_only = lambda x, m:    m * x
        affine     = lambda x, m, b: m * x + b
        quad       = lambda x, a, b, c: a * x**2 + b * x + c

        # Outlier calibrators out, as SSSC does (2026-12-22): each star's colour
        # error against one gain per channel (the median measured/expected),
        # R/G and B/G added; stars past median + 3 MAD of those errors are left
        # out of the fit. Until then SPCC fitted every star, and on NGC1333 one
        # calibrator 87 % off (B/G 1.085 among stars at 0.49-0.89; the rest
        # within 8 %) bent the B/G quadratic from +0.18 to -1.88 curvature.
        _e = 1e-12
        k_R0 = float(np.median(diag_meas_RG / np.maximum(diag_exp_RG, _e)))
        k_B0 = float(np.median(diag_meas_BG / np.maximum(diag_exp_BG, _e)))
        star_err = (np.abs(diag_meas_RG / np.maximum(k_R0 * diag_exp_RG, _e) - 1.0) +
                    np.abs(diag_meas_BG / np.maximum(k_B0 * diag_exp_BG, _e) - 1.0))
        med_err = float(np.median(star_err))
        mad_err = 1.4826 * float(np.median(np.abs(star_err - med_err)))
        fit_keep = (star_err < med_err + 3.0 * mad_err) if mad_err > 0 \
            else np.ones(n_stars, dtype=bool)
        if int(fit_keep.sum()) < min(n_stars, 6):     # never fit on a handful
            fit_keep = np.ones(n_stars, dtype=bool)
        n_left_out = int(n_stars - fit_keep.sum())
        if n_left_out:
            print(f"[SPCC] Fit on {int(fit_keep.sum())} of {n_stars} stars: {n_left_out} left out "
                  f"(colour error over {med_err + 3.0 * mad_err:.3f}, median {med_err:.3f})")
        fit_RG, fexp_RG = diag_meas_RG[fit_keep], diag_exp_RG[fit_keep]
        fit_BG, fexp_BG = diag_meas_BG[fit_keep], diag_exp_BG[fit_keep]

        denR  = float(np.sum(fit_RG**2))
        denB  = float(np.sum(fit_BG**2))
        mR_s  = float(np.sum(fit_RG * fexp_RG)) / denR if denR > 0 else 1.0
        mB_s  = float(np.sum(fit_BG * fexp_BG)) / denB if denB > 0 else 1.0
        rms_s = (rms_frac(slope_only(fit_RG, mR_s), fexp_RG) +
                 rms_frac(slope_only(fit_BG, mB_s), fexp_BG))

        mR_a, bR_a = np.linalg.lstsq(
            np.vstack([fit_RG, np.ones_like(fit_RG)]).T,
            fexp_RG, rcond=None)[0]
        mB_a, bB_a = np.linalg.lstsq(
            np.vstack([fit_BG, np.ones_like(fit_BG)]).T,
            fexp_BG, rcond=None)[0]
        rms_a = (rms_frac(affine(fit_RG, mR_a, bR_a), fexp_RG) +
                 rms_frac(affine(fit_BG, mB_a, bB_a), fexp_BG))

        quad_ok = fit_RG.size >= 6 and fit_BG.size >= 6
        if quad_ok:
            try:
                aR_q, bR_q, cR_q = np.polyfit(fit_RG, fexp_RG, 2)
                aB_q, bB_q, cB_q = np.polyfit(fit_BG, fexp_BG, 2)
                # as SSSC: a quadratic that predicts a non-positive ratio for
                # any star it was fitted on is not a colour model
                if not (np.all(quad(fit_RG, aR_q, bR_q, cR_q) > 0) and
                        np.all(quad(fit_BG, aB_q, bB_q, cB_q) > 0)):
                    raise ValueError("quadratic not positive over the stars")
                rms_q = (rms_frac(quad(fit_RG, aR_q, bR_q, cR_q), fexp_RG) +
                         rms_frac(quad(fit_BG, aB_q, bB_q, cB_q), fexp_BG))
            except Exception:
                aR_q, bR_q, cR_q = 0.0, 1.0, 0.0
                aB_q, bB_q, cB_q = 0.0, 1.0, 0.0
                rms_q = np.inf
        else:
            aR_q, bR_q, cR_q = 0.0, 1.0, 0.0
            aB_q, bB_q, cB_q = 0.0, 1.0, 0.0
            rms_q = np.inf

        idx = int(np.argmin([rms_s, rms_a, rms_q]))
        if idx == 0:
            coeff_R, coeff_B, model_choice = (
                (0.0, float(mR_s), 0.0), (0.0, float(mB_s), 0.0), "slope-only")
        elif idx == 1:
            coeff_R, coeff_B, model_choice = (
                (0.0, float(mR_a), float(bR_a)),
                (0.0, float(mB_a), float(bB_a)), "affine")
        else:
            coeff_R, coeff_B, model_choice = (
                (float(aR_q), float(bR_q), float(cR_q)),
                (float(aB_q), float(bB_q), float(cB_q)), "quadratic")

        poly = lambda c, x: c[0] * x**2 + c[1] * x + c[2]

        # ── Step E: Diagnostics plot ──────────────────────────────────────
        self.figure.clf()
        res0_RG = (diag_meas_RG / diag_exp_RG) - 1.0
        res0_BG = (diag_meas_BG / diag_exp_BG) - 1.0
        res1_RG = (poly(coeff_R, diag_meas_RG) / diag_exp_RG) - 1.0
        res1_BG = (poly(coeff_B, diag_meas_BG) / diag_exp_BG) - 1.0

        # The axes follow the stars the fit used; a left-out star far off the
        # rest is drawn as a grey x at the edge instead of squashing them.
        ymin = float(np.min(np.concatenate([res0_RG[fit_keep], res0_BG[fit_keep]])))
        ymax = float(np.max(np.concatenate([res0_RG[fit_keep], res0_BG[fit_keep]])))
        pad  = 0.05 * (ymax - ymin) if ymax > ymin else 0.02
        y_lim = (ymin - pad, ymax + pad)
        k_ = fit_keep
        out_ = ~fit_keep

        def left_out(ax, xr, yr, xb, yb, label=None):
            if out_.any():
                ax.scatter(np.r_[xr[out_], xb[out_]],
                           np.clip(np.r_[yr[out_], yb[out_]], *y_lim),
                           c="0.45", marker="x", alpha=0.9, label=label)

        def shade(ax, yvals, color):
            q1, q3 = np.percentile(yvals, [25, 75])
            ax.axhspan(q1, q3, color=color, alpha=0.10, zorder=0)

        # One-click runs show every chart at the end: residuals on top, the
        # star charts (drawn after Step 1 in the two-step layout) below.
        one_click = bool(getattr(self, "_one_click", False))
        rows = 2 if one_click else 1
        ax2 = self.figure.add_subplot(rows, 2, 1)
        ax2.axhline(0, color="0.65", ls="--", lw=1)
        shade(ax2, res0_RG[k_], "firebrick"); shade(ax2, res0_BG[k_], "royalblue")
        ax2.scatter(diag_exp_RG[k_], res0_RG[k_], c="firebrick", marker="o", alpha=0.7, label="R/G residual")
        ax2.scatter(diag_exp_BG[k_], res0_BG[k_], c="royalblue", marker="s", alpha=0.7, label="B/G residual")
        left_out(ax2, diag_exp_RG, res0_RG, diag_exp_BG, res0_BG, label="left out of the fit")
        ax2.set_ylim(*y_lim)
        ax2.set_xlabel("Expected (band/G)")
        ax2.set_ylabel("Frac residual (meas/exp − 1)")
        ax2.set_title("Residuals • BEFORE")
        ax2.legend(frameon=False, fontsize=7, loc="lower right")

        ax3 = self.figure.add_subplot(rows, 2, 2)
        ax3.axhline(0, color="0.65", ls="--", lw=1)
        shade(ax3, res1_RG[k_], "firebrick"); shade(ax3, res1_BG[k_], "royalblue")
        ax3.scatter(diag_exp_RG[k_], res1_RG[k_], c="firebrick", marker="o", alpha=0.7)
        ax3.scatter(diag_exp_BG[k_], res1_BG[k_], c="royalblue", marker="s", alpha=0.7)
        left_out(ax3, diag_exp_RG, res1_RG, diag_exp_BG, res1_BG)
        ax3.set_ylim(*y_lim)
        ax3.set_xlabel("Expected (band/G)")
        ax3.set_ylabel("Frac residual (corrected/exp − 1)")
        ax3.set_title("Residuals • AFTER")

        if one_click:
            _draw_star_summary(self.figure.add_subplot(2, 2, 3), self.figure.add_subplot(2, 2, 4),
                               self.star_list, getattr(self, "_templates_for_hist", []))
            # The results panel may still be hidden or about to grow: lay the
            # charts out again on every draw instead of once now.
            _relayout_on_draw(self.figure)
        else:
            self.canvas.setVisible(True)
            self.figure.tight_layout(w_pad=2.0)
            self.canvas.draw()

        # ── Step F: Apply per-channel correction ──────────────────────────
        _sfcc_status(self, "Applying SFCC color scales to image…")
        QApplication.processEvents()

        # The fit p maps a measured band/G ratio to the star's EXPECTED ratio
        # through the system. Expected ratios are not colours (a G2V star
        # through Antlia R/G/B x IMX492 expects R/G 0.76, B/G 1.04), so the
        # corrected ratio is p(ratio) relative to the white reference's
        # expected ratio, and the pixel gain is p(ratio) / (ratio * ref).
        # Before 2026-11-28 the gain was p(ratio) itself and the reference
        # was never used: the output was 13-17% off on ngc1333, with a
        # colour-dependent stretch, and the White Reference choice did nothing.
        ref_RG = float(S_ref_R / S_ref_G) if S_ref_G > 0 else 1.0
        ref_BG = float(S_ref_B / S_ref_G) if S_ref_G > 0 else 1.0
        if not (np.isfinite(ref_RG) and ref_RG > 0 and np.isfinite(ref_BG) and ref_BG > 0):
            ref_RG = ref_BG = 1.0
        print(f"[SPCC] White reference {ref_sed_name}: expected R/G {ref_RG:.4f}, B/G {ref_BG:.4f}")
        if _nb.balance_choice(self) == _nb.LINE:
            # Equal line flux: equal emission-line energy in each channel's line
            # comes out equal (T_sys already holds the photon weighting).
            _osc = getattr(self, "osc_chooser", None)
            lr = None
            if nb_chain.lines is not None and not (_osc is not None and _osc.is_osc()):
                lr = _nb.line_reference(wl_grid, (T_sys_R, T_sys_G, T_sys_B), nb_chain.lines,
                                        photon_weight=False)
            if lr:
                ref_RG, ref_BG = lr
                print(f"[SPCC] Equal line flux at {', '.join(f'{x:.1f}' for x in nb_chain.lines)} nm: "
                      f"R/G {ref_RG:.4f}, B/G {ref_BG:.4f}")
            else:
                print("[SPCC] Equal line flux needs one narrowband filter per channel on a mono "
                      "camera; balancing on the white reference.")

        calibrated = img_float.copy()
        G = calibrated[..., 1]
        eps = 1e-8

        # The star colours the fit saw: no pixel's ratio leaves them.
        sup_R = _ratio_support(fit_RG)
        sup_B = _ratio_support(fit_BG)
        if sup_R and sup_B:
            print(f"[SPCC] Gains read at the calibrators' colours: "
                  f"R/G {sup_R[0]:.3f}-{sup_R[2]:.3f} (typical {sup_R[1]:.3f}), "
                  f"B/G {sup_B[0]:.3f}-{sup_B[2]:.3f} (typical {sup_B[1]:.3f})")

        def _scaled(c, coeff, ref, support):
            # gain(band/G) around the channel median; R and B are independent,
            # and numpy releases the GIL, so they run side by side. The
            # ratio is read through the noise-floor pedestal so sky noise
            # near 0 doesn't pick the gain, and held to the calibrators'
            # colours (see _RATIO_PEDESTAL).
            X = calibrated[..., c]
            ratio = _pedestal_band_ratio(X, G, support=support)
            a, b, cc = coeff
            m = np.clip(a * ratio**2 + b * ratio + cc, 0.25, 4.0)
            return _pivot_scale_channel(X, m / np.maximum(ratio, eps) / ref, float(np.median(X)))

        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=2) as pool:
            fut_R = pool.submit(_scaled, 0, coeff_R, ref_RG, sup_R)
            fut_B = pool.submit(_scaled, 2, coeff_B, ref_BG, sup_B)
            new_R, new_B = fut_R.result(), fut_B.result()
        calibrated[..., 0] = new_R
        calibrated[..., 2] = new_B
        del new_R, new_B
        calibrated = np.clip(calibrated, 0.0, 1.0)

        # ── Step G: Optional 3×3 color matrix correction ─────────────────
        if getattr(self, "color_matrix_chk", None) is not None \
                and self.color_matrix_chk.isChecked() and enriched:
            _sfcc_status(self, "Fitting 3×3 color matrix from stellar residuals…")
            QApplication.processEvents()
            try:
                calibrated = self._fit_and_apply_color_matrix(
                    calibrated,
                    enriched,
                    gaia_integrals,
                    simbad_to_pickles,
                    template_integrals,
                )
                _sfcc_status(self, "3×3 color matrix applied ✓")
                QApplication.processEvents()
            except Exception as e:
                print(f"[SPCC] Color matrix failed (continuing): {e}")

        out_img = ((np.clip(calibrated, 0.0, 1.0) * 255.0).astype(np.uint8)
                   if img.dtype == np.uint8
                   else np.clip(calibrated, 0.0, 1.0).astype(np.float32))

        new_meta = dict(doc.metadata or {})
        new_meta.update({
            "SFCC_applied":            True,
            "SFCC_timestamp":          datetime.now().isoformat(),
            "SFCC_model":              model_choice,
            "SFCC_coeff_R":            [float(v) for v in coeff_R],
            "SFCC_coeff_B":            [float(v) for v in coeff_B],
            "SFCC_num_stars":          int(n_stars),
            "SFCC_num_fit_stars":      int(fit_keep.sum()),
            "SFCC_num_gaia_xp":        int(n_used_xp),
            "SFCC_num_pickles":        int(n_used_pkl),
            "SFCC_num_enriched_stars": int(len(enriched)),
            "SFCC_white_reference":    str(ref_sed_name),
            "SFCC_white_ref_ratios":   [float(ref_RG), float(ref_BG)],
        })

        self.doc_manager.update_active_document(
            out_img, metadata=new_meta,
            step_name="SFCC Calibrated", doc=doc)

        use_cm = getattr(self, "color_matrix_chk", None) is not None \
                 and self.color_matrix_chk.isChecked()

        _sfcc_status(self,
            f"SFCC complete — {n_stars} stars"
            + (f" ({n_left_out} left out of the fit)" if n_left_out else "") + "  ·  "
            f"{n_used_xp} Gaia XP  ·  {n_used_pkl} Pickles  ·  model: {model_choice}"
            + ("  ·  3×3 matrix ✓" if use_cm else ""))
        QApplication.processEvents()

        def pretty(coeff, ref, sup=None):
            # the gain a pixel with band/G = 1 gets: its ratio is held to the
            # calibrators' range first (_pedestal_band_ratio)
            x = float(np.clip(1.0, sup[0], sup[-1])) if sup else 1.0
            m = float(np.clip(coeff[0] * x * x + coeff[1] * x + coeff[2], 0.25, 4.0))
            return m / x / ref

        self._last_result = {
            "n_stars": int(n_stars), "n_xp": int(n_used_xp), "n_pickles": int(n_used_pkl),
            "model": model_choice, "r_ratio": pretty(coeff_R, ref_RG, sup_R),
            "b_ratio": pretty(coeff_B, ref_BG, sup_B), "n_fit": int(fit_keep.sum()),
        }
        self.current_image = out_img
        if one_click:
            return True      # calibrate() shows the summary beside the charts

        QMessageBox.information(self, self.tr("SFCC Complete"),
            self.tr("Applied SFCC using {0} stars\n"
            "  Gaia XP spectra:   {1}\n"
            "  Pickles templates: {2}\n"
            "  Model: {3}\n"
            #f"  3×3 color matrix:  {'ON' if use_cm else 'OFF'}\n"
            "  R ratio @ x=1: {4:.4f}\n"
            "  B ratio @ x=1: {5:.4f}\n"
            "  Background neutralisation: "
            "{6}").format(n_stars, n_used_xp, n_used_pkl, model_choice,
                          pretty(coeff_R, ref_RG, sup_R), pretty(coeff_B, ref_BG, sup_B),
                          'ON' if self.neutralize_chk.isChecked() else 'OFF'))

        self.current_image = out_img

    # ── Chromatic gradient (optional) ──────────────────────────────────
    def run_gradient_extraction(self):
        print("[SPCC-GRAD] start")

        if not getattr(self, "star_list", None):
            QMessageBox.warning(self, self.tr("No Stars"), self.tr("Fetch Stars first, then run SPCC."))
            return

        doc = self.doc_manager.get_active_document()
        if doc is None or doc.image is None:
            QMessageBox.critical(self, self.tr("Error"), self.tr("No active document."))
            return

        img = doc.image
        if img.ndim != 3 or img.shape[2] != 3:
            QMessageBox.critical(self, self.tr("Error"), self.tr("Active document must be RGB."))
            return

        is_u8 = (img.dtype == np.uint8)
        img_float = img.astype(np.float32) / (255.0 if is_u8 else 1.0)
        H, W = img_float.shape[:2]

        mode = getattr(self, "grad_method", "poly3")
        _sfcc_status(self, f"Gradient: preparing image (mode={mode})…")
        QApplication.processEvents()

        base = self._make_working_base_for_sep(img_float)

        # ── SEP detection ─────────────────────────────────────────────────
        gray     = np.mean(base, axis=2).astype(np.float32)
        bkg      = sep.Background(gray)
        data_sub = gray - bkg.back()
        err      = float(bkg.globalrms)

        sources, sep_sigma = self._sep_detect_waterfall(
            data_sub, err, status_prefix="Gradient: detecting stars"
        )
        if sources is None or sources.size == 0:
            QMessageBox.critical(self, self.tr("No Stars Found"), self.tr("No stars were detected in this image. If Auto is off, try a lower Star detect σ."))
            return

        r_fluxrad, _ = sep.flux_radius(
            gray, sources["x"], sources["y"],
            2.0 * sources["a"], 0.5,
            normflux=sources["flux"], subpix=5,
        )
        mask    = (r_fluxrad > 0.2) & (r_fluxrad <= _MAX_STAR_HFR_PX)
        sources = sources[mask]
        _log_large_stars("SPCC", r_fluxrad)
        if sources.size == 0:
            QMessageBox.critical(self, self.tr("Stars Too Large"),
                _too_large_stars_text(self.tr, r_fluxrad, getattr(self, "pixscale", None)))
            return

        _sfcc_status(self, f"Gradient: {sources.size:,} sources detected — matching to catalog…")
        QApplication.processEvents()

        # ── Load filter/sensor curves ─────────────────────────────────────
        r_filt    = self.r_filter_combo.currentText()
        g_filt    = self.g_filter_combo.currentText()
        b_filt    = self.b_filter_combo.currentText()
        sens_name = self.sens_combo.currentText()
        lp_filt   = self.lp_filter_combo.currentText()
        lp_filt2  = self.lp_filter_combo2.currentText()

        if sens_name == "(None)":
            QMessageBox.warning(self, self.tr("Error"),
                self.tr("Select a sensor QE curve before running gradient extraction."))
            return

        wl_min, wl_max = 3000, 11000
        wl_grid = np.arange(wl_min, wl_max + 1)

        def load_curve(ext):
            for p in (self.user_custom_path, self.sasp_data_path):
                with fits.open(p, memmap=False) as hd:
                    if ext in hd:
                        d  = hd[ext].data
                        wl = _ensure_angstrom(d["WAVELENGTH"].astype(float))
                        tp = d["THROUGHPUT"].astype(float)
                        return wl, tp
            from setiastro.saspro.spectral_nb import curve as _nb_curve
            c = _nb_curve(ext)
            if c is not None:
                return c
            raise KeyError(f"Curve '{ext}' not found")

        def load_sed(ext):
            for p in (self.user_custom_path, self.sasp_data_path):
                with fits.open(p, memmap=False) as hd:
                    if ext in hd:
                        d  = hd[ext].data
                        wl = _ensure_angstrom(d["WAVELENGTH"].astype(float))
                        fl = d["FLUX"].astype(float)
                        return wl, fl
            raise KeyError(f"SED '{ext}' not found")

        interp_tp = lambda wl_o, tp_o: np.interp(wl_grid, wl_o, tp_o, left=0.0, right=0.0)

        T_R = interp_tp(*load_curve(r_filt)) if r_filt != "(None)" else np.ones_like(wl_grid)
        T_G = interp_tp(*load_curve(g_filt)) if g_filt != "(None)" else np.ones_like(wl_grid)
        T_B = interp_tp(*load_curve(b_filt)) if b_filt != "(None)" else np.ones_like(wl_grid)
        QE  = interp_tp(*load_curve(sens_name))
        LP1 = interp_tp(*load_curve(lp_filt))  if lp_filt  != "(None)" else np.ones_like(wl_grid)
        LP2 = interp_tp(*load_curve(lp_filt2)) if lp_filt2 != "(None)" else np.ones_like(wl_grid)
        LP  = LP1 * LP2

        T_sys_R = T_R * QE * LP
        T_sys_G = T_G * QE * LP
        T_sys_B = T_B * QE * LP

        # ── Match star_list to SEP detections ─────────────────────────────
        raw_matches = []
        for i, star in enumerate(self.star_list):
            dx = sources["x"] - star["x"]
            dy = sources["y"] - star["y"]
            if dx.size == 0:
                continue
            j  = int(np.argmin(dx * dx + dy * dy))
            d2 = float(dx[j] ** 2 + dy[j] ** 2)
            if d2 < (3.0 ** 2):
                raw_matches.append({
                    "sim_index": i,
                    "x":  float(sources["x"][j]),
                    "y":  float(sources["y"][j]),
                    "a":  float(sources["a"][j]),
                    "flux": float(sources["flux"][j]),
                })

        _sfcc_status(self,
            f"Gradient: {len(raw_matches):,} catalog stars re-detected — "
            f"computing spectral integrals…")
        QApplication.processEvents()

        if not raw_matches:
            QMessageBox.warning(self, self.tr("No Matches"),
                self.tr("No catalog stars matched current SEP detections."))
            return

        # ── Gaia XP integrals (primary) ───────────────────────────────────
        gaia_integrals: dict[int, tuple[float, float, float]] = {}
        if self._use_gaia_fallback():
            gaia_ids_needed = sorted(set(
                int(self.star_list[m["sim_index"]]["gaia_source_id"])
                for m in raw_matches
                if self.star_list[m["sim_index"]].get("gaia_source_id") is not None
            ))
            if gaia_ids_needed:
                _sfcc_status(self,
                    f"Gradient: integrating {len(gaia_ids_needed):,} Gaia XP spectra…")
                QApplication.processEvents()
                try:
                    gaia_integrals = self._gaia_integrals_for_source_ids(
                        gaia_ids_needed,
                        wl_grid_ang=wl_grid.astype(np.float64),
                        T_sys_R=T_sys_R.astype(np.float64),
                        T_sys_G=T_sys_G.astype(np.float64),
                        T_sys_B=T_sys_B.astype(np.float64),
                        batch_size=128,
                    )
                    _sfcc_status(self,
                        f"Gradient: {len(gaia_integrals):,} Gaia XP integrals ready — "
                        f"computing Pickles fallback for remainder…")
                    QApplication.processEvents()
                except Exception as e:
                    print(f"[SPCC-GRAD] Gaia XP integrals failed: {e}")

        # ── Pickles integrals (fallback for stars without XP) ─────────────
        pickles_templates_needed: set[str] = set()
        simbad_to_pickles:        dict[str, str] = {}

        for m in raw_matches:
            st  = self.star_list[m["sim_index"]]
            sid = st.get("gaia_source_id")
            if sid is not None and int(sid) in gaia_integrals:
                continue   # already covered by XP
            sp = st.get("pickles_match") or st.get("sp_clean") or ""
            if not sp:
                # B-V inferred: use the letter as a Pickles lookup
                sp = st.get("sp_clean") or ""
            if sp:
                cands = pickles_match_for_simbad(sp, getattr(self, "pickles_templates", []))
                if cands:
                    simbad_to_pickles[sp] = cands[0]
                    pickles_templates_needed.add(cands[0])

        template_integrals: dict[str, tuple[float, float, float]] = {}
        for pname in pickles_templates_needed:
            try:
                wl_s, fl_s = load_sed(pname)
                fs_i = np.interp(wl_grid, wl_s, fl_s, left=0.0, right=0.0)
                template_integrals[pname] = (
                    float(_trapz(fs_i * T_sys_R, x=wl_grid)),
                    float(_trapz(fs_i * T_sys_G, x=wl_grid)),
                    float(_trapz(fs_i * T_sys_B, x=wl_grid)),
                )
            except Exception as e:
                print(f"[SPCC-GRAD] Pickles template {pname} failed: {e}")

        _sfcc_status(self,
            f"Gradient: {len(gaia_integrals):,} Gaia XP + "
            f"{len(template_integrals):,} Pickles templates — "
            f"measuring aperture photometry…")
        QApplication.processEvents()

        # ── Aperture photometry + differential magnitude residuals ─────────
        # For each star: dm_channel = -2.5 * log10(measured / expected)
        # A spatial trend in dm means a gradient in that channel.
        # We subtract the field median so only the *spatial variation* remains.
        meas_rows = []
        n_xp = n_pkl = n_bv = n_none = 0

        for m in raw_matches:
            st  = self.star_list[m["sim_index"]]
            sid = st.get("gaia_source_id")
            x   = m["x"]
            y   = m["y"]
            a   = m["a"]
            r   = float(np.clip(2.5 * a, 2.0, 12.0))

            # Resolve integrals: XP → Pickles → B-V Pickles
            integrals = None
            source_tag = "none"

            if sid is not None:
                integrals = gaia_integrals.get(int(sid))
                if integrals is not None:
                    source_tag = "xp"

            if integrals is None:
                sp    = st.get("pickles_match") or st.get("sp_clean") or ""
                pname = simbad_to_pickles.get(sp)
                if pname:
                    integrals  = template_integrals.get(pname)
                    source_tag = "pickles" if integrals is not None else "none"

            if integrals is None:
                n_none += 1
                continue

            S_sr, S_sg, S_sb = integrals
            if not (np.isfinite(S_sr) and np.isfinite(S_sg) and np.isfinite(S_sb)):
                n_none += 1
                continue
            if S_sr <= 0 or S_sg <= 0 or S_sb <= 0:
                n_none += 1
                continue

            phot = measure_star_rgb_raw_aperture(base, x, y, r)
            if phot is None:
                n_none += 1
                continue

            R_raw = float(phot["R_raw"])
            G_raw = float(phot["G_raw"])
            B_raw = float(phot["B_raw"])

            if not (np.isfinite(R_raw) and np.isfinite(G_raw) and np.isfinite(B_raw)):
                n_none += 1
                continue
            if R_raw <= 0 or G_raw <= 0 or B_raw <= 0:
                n_none += 1
                continue

            if source_tag == "xp":
                n_xp += 1
            elif source_tag == "pickles":
                n_pkl += 1
            else:
                n_bv += 1

            meas_rows.append({
                "x":       x,
                "y":       y,
                "R_raw":   R_raw,
                "G_raw":   G_raw,
                "B_raw":   B_raw,
                "S_R":     S_sr,
                "S_G":     S_sg,
                "S_B":     S_sb,
                "source":  source_tag,
            })

        _sfcc_status(self,
            f"Gradient: {len(meas_rows):,} valid stars  ·  "
            f"{n_xp} Gaia XP  ·  {n_pkl} Pickles  ·  {n_bv} B-V  ·  "
            f"{n_none} no spectrum")
        QApplication.processEvents()

        print(f"[SPCC-GRAD] valid stars: {len(meas_rows)} "
              f"(XP={n_xp}, Pickles={n_pkl}, B-V={n_bv}, none={n_none})")

        if len(meas_rows) < 10:
            QMessageBox.warning(self, self.tr("Too Few Stars"),
                self.tr("Only {0} valid stars for gradient fitting (need ≥ 10).\n"
                        "\n"
                        "  {1} Gaia XP spectra\n"
                        "  {2} Pickles templates\n"
                        "  {3} no spectrum available\n"
                        "\n"
                        "Try lowering Star detect σ, or install more Gaia XP library groups.").format(len(meas_rows), n_xp, n_pkl, n_none))
            return

        # ── Build differential magnitude arrays ───────────────────────────
        eps = 1e-12
        pts = np.array([[r["x"], r["y"]] for r in meas_rows], dtype=np.float64)
        dmR = np.array([-2.5 * np.log10(r["R_raw"] / max(r["S_R"], eps)) for r in meas_rows])
        dmG = np.array([-2.5 * np.log10(r["G_raw"] / max(r["S_G"], eps)) for r in meas_rows])
        dmB = np.array([-2.5 * np.log10(r["B_raw"] / max(r["S_B"], eps)) for r in meas_rows])

        # Remove global zero-point offset — only spatial variation matters
        dmR -= np.median(dmR)
        dmG -= np.median(dmG)
        dmB -= np.median(dmB)

        print(f"[SPCC-GRAD] dm ranges after median removal: "
              f"R=[{dmR.min():.3f},{dmR.max():.3f}]  "
              f"G=[{dmG.min():.3f},{dmG.max():.3f}]  "
              f"B=[{dmB.min():.3f},{dmB.max():.3f}]")

        # ── Sigma clip ────────────────────────────────────────────────────
        def sigma_clip(pts_in, vals, sigma=2.5):
            med = np.median(vals)
            mad = np.median(np.abs(vals - med)) * 1.4826
            if mad <= 0:
                return pts_in, vals
            keep = np.abs(vals - med) < sigma * mad
            return pts_in[keep], vals[keep]

        ptsR, dmR = sigma_clip(pts, dmR)
        ptsG, dmG = sigma_clip(pts, dmG)
        ptsB, dmB = sigma_clip(pts, dmB)

        print(f"[SPCC-GRAD] after sigma clip: R={len(dmR)}, G={len(dmG)}, B={len(dmB)}")

        if len(dmR) < 5 or len(dmG) < 5 or len(dmB) < 5:
            QMessageBox.warning(self, self.tr("Too Few Stars"),
                self.tr("Too few stars survived sigma clipping for gradient fitting."))
            return

        # ── Fit surface ───────────────────────────────────────────────────
        _sfcc_status(self, f"Gradient: fitting {mode} surfaces from {len(dmR)} stars…")
        QApplication.processEvents()

        def fit_surface(pts_in, vals, shape, method):
            if method == "rbf":
                return compute_smooth_rbf_map(
                    pts_in, vals, shape,
                    smoothing=2.0, kernel="thin_plate_spline",
                ).astype(np.float32)
            else:
                return compute_gradient_map(
                    pts_in, vals, shape, method=method
                ).astype(np.float32)

        surfR = fit_surface(ptsR, dmR, (H, W), mode)
        surfG = fit_surface(ptsG, dmG, (H, W), mode)
        surfB = fit_surface(ptsB, dmB, (H, W), mode)

        # Re-center after fitting (polynomial extrapolation can shift the mean)
        surfR -= np.median(surfR)
        surfG -= np.median(surfG)
        surfB -= np.median(surfB)

        peak_R = float(np.max(np.abs(surfR)))
        peak_G = float(np.max(np.abs(surfG)))
        peak_B = float(np.max(np.abs(surfB)))
        print(f"[SPCC-GRAD] surface peaks: R={peak_R:.4f} G={peak_G:.4f} B={peak_B:.4f} mag")

        # Clamp to ±0.3 mag — beyond that something went wrong
        MAX_MAG = 0.3
        for surf, name in ((surfR, "R"), (surfG, "G"), (surfB, "B")):
            peak = float(np.max(np.abs(surf)))
            if peak > MAX_MAG:
                surf *= MAX_MAG / peak
                print(f"[SPCC-GRAD] {name} surface clamped from {peak:.3f} to {MAX_MAG:.3f} mag")

        # ── Apply correction ──────────────────────────────────────────────
        # dm = log10(measured/expected), so correction factor = 10^(-0.4 * dm)
        # divide the image by this to remove the gradient
        _sfcc_status(self, "Gradient: applying differential magnitude correction…")
        QApplication.processEvents()

        scaleR = np.power(10.0, -0.4 * surfR).astype(np.float32)
        scaleG = np.power(10.0, -0.4 * surfG).astype(np.float32)
        scaleB = np.power(10.0, -0.4 * surfB).astype(np.float32)

        corrected = img_float.copy()
        corrected[..., 0] = np.clip(corrected[..., 0] / np.maximum(scaleR, 1e-8), 0.0, 1.0)
        corrected[..., 1] = np.clip(corrected[..., 1] / np.maximum(scaleG, 1e-8), 0.0, 1.0)
        corrected[..., 2] = np.clip(corrected[..., 2] / np.maximum(scaleB, 1e-8), 0.0, 1.0)

        # ── Diagnostics plot ──────────────────────────────────────────────
        _force_mpl_no_tex()
        self.figure.clf()

        vmax = max(float(np.max(np.abs(surfR))),
                   float(np.max(np.abs(surfG))),
                   float(np.max(np.abs(surfB))),
                   0.01)

        for i, (surf, lbl, col) in enumerate([
            (surfR, f"R gradient ({peak_R:.3f} mag pk)", "Reds_r"),
            (surfG, f"G gradient ({peak_G:.3f} mag pk)", "Greens_r"),
            (surfB, f"B gradient ({peak_B:.3f} mag pk)", "Blues_r"),
        ], start=1):
            ax = self.figure.add_subplot(1, 3, i)
            im = ax.imshow(surf, origin="lower", cmap="RdBu",
                           vmin=-vmax, vmax=vmax)
            ax.set_title(lbl, fontsize=9)
            self.figure.colorbar(im, ax=ax, label="Δmag")

            # Overlay star positions used for this channel
            pts_used = ptsR if i == 1 else (ptsG if i == 2 else ptsB)
            ax.scatter(pts_used[:, 0], pts_used[:, 1],
                       s=6, c="yellow", alpha=0.5, linewidths=0)

        self.figure.suptitle(
            f"Spectrophotometric gradient  —  {mode}  ·  "
            f"{len(meas_rows)} stars  ({n_xp} XP · {n_pkl} Pickles)",
            fontsize=9,
        )
        self.figure.tight_layout()
        self.canvas.setVisible(True)
        self.canvas.draw()

        # ── Save result ───────────────────────────────────────────────────
        out = (corrected * 255.0).astype(np.uint8) if is_u8 else corrected.astype(np.float32)

        meta = dict(doc.metadata or {})
        meta.update({
            "SPCC_GradientRemoved":    True,
            "SPCC_GradientMethod":     mode,
            "SPCC_GradientNumStars":   len(meas_rows),
            "SPCC_GradientNumXP":      n_xp,
            "SPCC_GradientNumPickles": n_pkl,
            "SPCC_GradientPeakR_mag":  round(peak_R, 4),
            "SPCC_GradientPeakG_mag":  round(peak_G, 4),
            "SPCC_GradientPeakB_mag":  round(peak_B, 4),
        })

        self.doc_manager.update_active_document(
            out, metadata=meta,
            step_name=f"SPCC Gradient Removed ({mode})",
            doc=doc,
        )

        _sfcc_status(self,
            f"Gradient correction complete ✓  —  {mode}  ·  {len(meas_rows)} stars  ·  "
            f"peaks: R={peak_R:.3f} G={peak_G:.3f} B={peak_B:.3f} mag")

        QMessageBox.information(self, self.tr("Gradient Correction Complete"),
            self.tr("Spectrophotometric gradient removed.\n"
                    "\n"
                    "  Method:       {0}\n"
                    "  Stars used:   {1}  ({2} Gaia XP · {3} Pickles)\n"
                    "\n"
                    "  Peak gradient magnitude:\n"
                    "    R: {4:.3f} mag\n"
                    "    G: {5:.3f} mag\n"
                    "    B: {6:.3f} mag\n"
                    "\n"
                    "If the result looks overcorrected, try 'poly2' instead of '{7}'.").format(mode, len(meas_rows), n_xp, n_pkl, peak_R, peak_G, peak_B, mode))
        
    # ── Viewer, close ──────────────────────────────────────────────────

    def open_sasp_viewer(self):
        """The SASP Viewer, on this window's optical chain. Open already: it
        takes the current chain and comes to the front."""
        from setiastro.saspro.sasp_viewer import SaspViewer, chain_of
        chain = chain_of(self)
        w = self.sasp_viewer_window
        if w is not None:
            try:
                from PyQt6 import sip
                alive = not sip.isdeleted(w)
            except Exception:
                alive = False
            if alive:
                w.set_chain(chain, "spcc")
                w.show()
                w.raise_()
                w.activateWindow()
                return
            self.sasp_viewer_window = None
        try:
            w = SaspViewer(self.sasp_data_path, self.user_custom_path, chain, tool="spcc")
        except Exception as e:
            QMessageBox.critical(self, self.tr("SASP Viewer"),
                                 self.tr("Could not open SASP viewer:\n{0}").format(e))
            return
        w.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        w.destroyed.connect(self._on_sasp_closed)
        self.sasp_viewer_window = w
        w.show()
        w.raise_()

    def _cleanup(self):
        # 1) Close/cleanup child window (SaspViewer)
        try:
            if getattr(self, "sasp_viewer_window", None) is not None:
                try:
                    self.sasp_viewer_window.destroyed.disconnect(self._on_sasp_closed)
                except Exception:
                    pass
                try:
                    self.sasp_viewer_window.close()
                except Exception:
                    pass
                self.sasp_viewer_window = None
        except Exception:
            pass

        # 2) Disconnect any long-lived external signals (add these if/when used)
        # Example patterns:
        try:
            self.doc_manager.activeDocumentChanged.disconnect(self._on_active_doc_changed)
        except Exception:
            pass
        try:
            self.main_win.currentDocumentChanged.disconnect(self._on_active_doc_changed)
        except Exception:
            pass

        # 3) Release large caches/refs (important since dialog may not be deleted)
        try:
            self.current_image = None
            self.current_header = None
            self.star_list = []
            self._last_matched = []
            if hasattr(self, "wcs"):
                self.wcs = None
            if hasattr(self, "wcs_header"):
                self.wcs_header = None
        except Exception:
            pass

        # 4) Matplotlib cleanup
        try:
            if getattr(self, "figure", None) is not None:
                self.figure.clf()
            if getattr(self, "canvas", None) is not None:
                self.canvas.setVisible(False)
                self.canvas.draw_idle()
        except Exception:
            pass
        try:
            if getattr(self, "_gaia_dl", None) is not None:
                try:
                    self._gaia_dl.close()   # if you added it
                except Exception:
                    try:
                        self._gaia_dl.db.close()
                    except Exception:
                        pass
                self._gaia_dl = None
        except Exception:
            pass

    def _on_sasp_closed(self, _=None):
        # The SASP Viewer was closed (and deleted). Only the reference goes:
        # SPCC itself stays open with its image and stars.
        self.sasp_viewer_window = None

    def closeEvent(self, event):
        if getattr(self, "_running", False):
            event.ignore()        # see reject(): a run is still using the dialog
            return
        self._cleanup()
        self._disconnect_curve_library()
        if getattr(self, "_run_state", None) is not None:
            self._run_state.shutdown()
        event.accept()
        super().closeEvent(event)


def _grow_to_fit(dlg, *, results_w: int, min_h: int) -> None:
    """Size a dialog for the results panel that just appeared beside its
    settings column (showing the panel already widened it to the minimum),
    keeping it on its screen."""
    try:
        scr = dlg.screen().availableGeometry() if dlg.screen() is not None else None
        side = dlg.settings_panel.width() if getattr(dlg, "settings_panel", None) else 360
        w = max(dlg.width(), side + int(results_w) + 40)
        h = max(dlg.height(), int(min_h))
        if scr is not None:
            w = min(w, scr.width() - 40)
            h = min(h, scr.height() - 60)
        dlg.resize(w, h)
        if scr is not None:
            g = dlg.frameGeometry()
            dx = min(0, scr.right() - g.right())
            dy = min(0, scr.bottom() - g.bottom())
            if dx or dy:
                dlg.move(max(scr.left(), g.left() + dx), max(scr.top(), g.top() + dy))
    except Exception:
        pass


# ──────────────────────────────────────────────────────────────────────────────
# Helper to open the dialog from your app
# ──────────────────────────────────────────────────────────────────────────────

def open_sfcc(doc_manager, sasp_data_path: str, parent=None) -> SFCCDialog:
    dlg = SFCCDialog(doc_manager=doc_manager, sasp_data_path=sasp_data_path, parent=parent)
    dlg.show()
    return dlg



class _GaiaSpectraWorker(QThread):
    """
    Downloads and caches Gaia XP spectra in batches on a background thread.
    Emits progress after each batch; checks cancel flag between batches.
    """
    progress   = _Signal(int, int, str)   # (done, total, message)
    finished   = _Signal(int)             # spectra_stored count
    failed     = _Signal(str)             # error message

    def __init__(
        self,
        dl,                               # GaiaDownloader instance
        missing_spectra: list,
        batch_size: int = 100,
        parent=None,
    ):
        super().__init__(parent)
        self._dl           = dl
        self._missing      = list(missing_spectra)
        self._batch_size   = int(batch_size)
        self._cancel_flag  = False

    def cancel(self):
        self._cancel_flag = True

    def run(self):
        total   = len(self._missing)
        stored  = 0
        try:
            for i in range(0, total, self._batch_size):
                if self._cancel_flag:
                    self.progress.emit(stored, total, self.tr("Cancelled."))
                    self.finished.emit(stored)
                    return

                batch = self._missing[i:i + self._batch_size]
                done_so_far = min(i + len(batch), total)

                self.progress.emit(
                    i, total,
                    self.tr("Downloading Gaia XP spectra {0}–{1} of {2}…\n"
                            "(Gaia archive may be slow — each batch can take 1–3 min)").format(i+1, done_so_far, total)
                )

                try:
                    spectra = self._dl.download_xp_spectra(batch, batch_size=len(batch))
                    if spectra:
                        self._dl.db.add_spectra(spectra)
                        stored += len(spectra)
                except Exception as e:
                    print(f"[SPCC] Gaia batch {i//self._batch_size+1} failed: {e}")
                    # continue to next batch — partial results are fine

                self.progress.emit(done_so_far, total,
                    self.tr("Batch complete ({0}/{1})…").format(done_so_far, total))

            self.finished.emit(stored)

        except Exception as e:
            self.failed.emit(str(e))