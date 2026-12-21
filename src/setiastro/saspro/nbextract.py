# src/setiastro/saspro/nbextract.py
# SetiAstro Suite Pro — Narrowband Channel Extractor
#
#   ███╗   ██╗██████╗ ███████╗██╗  ██╗████████╗██████╗  █████╗  ██████╗████████╗
#   ████╗  ██║██╔══██╗██╔════╝╚██╗██╔╝╚══██╔══╝██╔══██╗██╔══██╗██╔════╝╚══██╔══╝
#   ██╔██╗ ██║██████╔╝█████╗   ╚███╔╝    ██║   ██████╔╝███████║██║        ██║
#   ██║╚██╗██║██╔══██╗██╔══╝   ██╔██╗    ██║   ██╔══██╗██╔══██║██║        ██║
#   ██║ ╚████║██████╔╝███████╗██╔╝ ██╗   ██║   ██║  ██║██║  ██║╚██████╗   ██║
#   ╚═╝  ╚═══╝╚═════╝ ╚══════╝╚═╝  ╚═╝   ╚═╝   ╚═╝  ╚═╝╚═╝  ╚═╝ ╚═════╝   ╚═╝
#
# Copyright (c) 2024 Franklin Marek / SetiAstro
#
# Empirically calibrated dual-band narrowband channel extraction.
#
# Philosophy
# ----------
# Rather than relying on published sensor QE curves (which are often promotional
# approximations), we use stars with known Pickles spectral templates to fit the
# mixing matrix A empirically from the actual image data.  The filter bandwidths
# tell us WHERE to integrate on the SED; the stars tell us HOW MUCH each channel
# responds.  QE uncertainty cancels out because we're fitting ratios against the
# same instrument that took the image.
#
# For a dual-band Ha+OIII filter the system is:
#
#   R_meas = a·Ha_signal  +  b·OIII_signal  +  noise
#   G_meas = c·Ha_signal  +  d·OIII_signal  +  noise
#   B_meas = e·Ha_signal  +  f·OIII_signal  +  noise
#
# With 3 equations and 2 unknowns this is a well-conditioned overdetermined
# system solved per-pixel via non-negative least squares.
#
# Supported filter presets
# ------------------------
#   Ha / OIII   — most common dual-band (L-eXtreme, Antlia ALP-T, ...)
#   SII / OIII  — tri-band variant where SII replaces Ha in the red window
#   SII / Hβ    — less common, but correctly handled
#
# Triband (Ha + OIII + SII in one filter) is explicitly NOT supported for
# 3-line extraction; you still only get 2 reliably separated channels.  The
# tool warns the user accordingly.
#
# Imports shared with sfcc.py
# ---------------------------
# fetch_stars infrastructure, Pickles SED loading, SEP photometry helpers,
# Gaia XP fallback, and the WCS / SIMBAD plumbing all come straight from
# sfcc.py via explicit imports below.  Nothing is duplicated.


from __future__ import annotations

import os
import math
import time
from html import escape
from typing import Optional, Dict, Tuple, List

import numpy as np
from scipy.optimize import nnls

try:
    _trapz = np.trapezoid
except AttributeError:
    _trapz = np.trapz

from astropy.io import fits
from PyQt6.QtCore import Qt, QSettings, QStandardPaths, QCoreApplication, QT_TRANSLATE_NOOP
from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QFormLayout, QGridLayout,
    QLabel, QComboBox, QDoubleSpinBox, QPushButton, QToolButton,
    QCheckBox, QMessageBox, QApplication, QGroupBox, QProgressBar,
    QSizePolicy, QWidget, QLineEdit, QSpinBox,
)
from PyQt6.QtGui import QIcon

from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas

# ── shared helpers from sfcc ──────────────────────────────────────────────────
# Imported at module level; if a circular import occurs at startup, move this
# import inside open_nbextract() or NBExtractDialog.__init__().
from setiastro.saspro.sfcc import (
    pickles_match_for_simbad,
    measure_star_rgb_photometry,
    _ensure_angstrom,
    _sfcc_status,
    _sfcc_busy,
    _force_mpl_no_tex,
    _RunButtonState,
    _primary_button_sheet,
    _relayout_on_draw,
    _grow_to_fit,
    SFCCDialog,
)
from setiastro.saspro.help_support import make_help_button
from setiastro.saspro.nb_filter_names import dual_preset_for_document
from setiastro.saspro.widgets.factory_reset import (
    make_reset_button, snapshot_controls, restore_controls)


def _tr(text: str) -> str:
    return QCoreApplication.translate("NbExtract", text)

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

#: Emission line rest wavelengths in nm (air)
LINE_CENTERS_NM: Dict[str, float] = {
    "Ha":   656.28,
    "OIII": 500.70,
    "SII":  671.64,
    "Hb":   486.13,   # Hβ
}

#: Dual-band filter presets  →  (line1_key, line2_key)
#: "Custom" uses user-supplied line names and centers.
FILTER_PRESETS: Dict[str, Tuple[str, str]] = {
    "Ha / OIII":  ("Ha",  "OIII"),
    "SII / OIII": ("SII", "OIII"),
    "SII / Hβ":   ("SII", "Hb"),
    "Custom":     ("Line1", "Line2"),   # user-defined centers and labels
}

#: Preset name → whether line centers/labels are user-editable
FILTER_PRESET_CUSTOM = "Custom"

#: Default bandwidths (FWHM, nm) for each line — user can override
DEFAULT_BW_NM: Dict[str, float] = {
    "Ha":   7.0,
    "OIII": 6.5,
    "SII":  7.0,
    "Hb":   6.5,
}

#: Settings keys
_SK_PRESET  = "NBExtract/FilterPreset"
_SK_BW1     = "NBExtract/BW_Line1"
_SK_BW2     = "NBExtract/BW_Line2"
_SK_CENTER1 = "NBExtract/Center_Line1"
_SK_CENTER2 = "NBExtract/Center_Line2"
_SK_MAX_CAL = "NBExtract/MaxCalStars"

#: Per-filter bandpass memory. Every entry in the dropdown keeps its own
#: centers, bandwidths and (for Custom) line names, so editing the bandwidth
#: for one filter and switching away no longer discards it. The flat
#: _SK_BW*/_SK_CENTER* keys above are kept for backward compatibility and
#: are still written, but these are what _on_preset_changed reads.
_SK_FILTERS = "NBExtract/Filters"


def _preset_slug(name: str) -> str:
    """
    Turn a preset name into something safe to use as a QSettings key.

    This is not cosmetic: QSettings treats "/" as a GROUP separator, and
    three of the four preset names contain one. "Ha / OIII" used verbatim
    would silently create a nested group "Ha " holding a subgroup " OIII",
    and the values would land somewhere nobody would think to look -- on
    Windows, a pair of stray registry keys.

    Non-ASCII is folded out for the same reason: "SII / Hβ" would otherwise
    carry a beta into a key that has to survive a Windows registry export,
    a macOS plist and a Linux INI file. The four preset names stay distinct
    without it ("SII_H"), and a slug only has to be unique, not readable.
    """
    s = "".join(ch if (ch.isascii() and ch.isalnum()) else "_"
                for ch in str(name or ""))
    while "__" in s:
        s = s.replace("__", "_")
    return s.strip("_") or "preset"


class NBExtractError(RuntimeError):
    """Raised by the headless NBExtract entry point instead of popping a modal
    dialog.  run_command('nbextract', ...) surfaces this as a CommandError so
    user scripts can catch and report it cleanly."""

# ─────────────────────────────────────────────────────────────────────────────
# Core maths
# ─────────────────────────────────────────────────────────────────────────────

def integrate_sed_over_window(
    sed_wl_nm: np.ndarray,
    sed_fl: np.ndarray,
    center_nm: float,
    bw_nm: float,
) -> float:
    """
    Integrate a Pickles SED over a top-hat passband window.

    Parameters
    ----------
    sed_wl_nm : wavelength array in nm
    sed_fl    : flux array (arbitrary units; only ratios matter)
    center_nm : line center in nm
    bw_nm     : FWHM bandwidth in nm

    Returns
    -------
    Integrated flux (same units as sed_fl × nm).  Returns 0.0 if the
    window falls entirely outside the SED coverage.
    """
    lo = center_nm - bw_nm * 0.5
    hi = center_nm + bw_nm * 0.5

    wl = np.asarray(sed_wl_nm, dtype=np.float64)
    fl = np.asarray(sed_fl,    dtype=np.float64)

    mask = (wl >= lo) & (wl <= hi)
    if not np.any(mask):
        return float(np.interp(center_nm, wl, fl, left=0.0, right=0.0) * bw_nm)

    wl_w = wl[mask].copy()
    fl_w = fl[mask].copy()

    if wl_w[0] > lo:
        fl_lo = float(np.interp(lo, wl, fl))
        wl_w = np.concatenate([[lo], wl_w])
        fl_w = np.concatenate([[fl_lo], fl_w])
    if wl_w[-1] < hi:
        fl_hi = float(np.interp(hi, wl, fl))
        wl_w = np.concatenate([wl_w, [hi]])
        fl_w = np.concatenate([fl_w, [fl_hi]])

    return float(_trapz(fl_w, x=wl_w))


def auto_q_from_condition_number(k: float) -> float:
    """
    Global Q from condition number — used as a baseline / fallback.
    Formula: Q = clip(1 / (1 + 0.1 * k), 0.2, 0.9)
    """
    return float(np.clip(1.0 / (1.0 + 0.1 * k), 0.2, 0.9))


def dominant_channels_from_matrix(A: np.ndarray) -> Tuple[int, int]:
    """
    Determine which RGB channel (0=R, 1=G, 2=B) is the dominant receiver
    for line1 and line2 by reading the column maxima of A.

    Used to select the correct raw channel as the Q-blend prior for each
    line — generalises beyond the Ha→R / OIII→G assumption so custom
    filter types (NII, HeI, Hβ, etc.) work correctly.

    Returns
    -------
    (ch1, ch2) : channel indices 0-2 for line1 and line2 respectively

    Note: the returned indices are used as slice indices into img_float.
    When the top two channels for a line are within 5 percentage points of
    each other the caller should average those two channels rather than
    picking one arbitrarily — see raw_prior_from_matrix().
    """
    ch1 = int(np.argmax(A[:, 0]))   # channel most sensitive to line1
    ch2 = int(np.argmax(A[:, 1]))   # channel most sensitive to line2
    return ch1, ch2


def raw_prior_from_matrix(img_rgb: np.ndarray, A: np.ndarray, line_col: int) -> np.ndarray:
    """
    Build the raw channel prior for one emission line.

    If the top two channels are within 5 percentage points of each other
    in the A matrix column, average them — they are genuinely tied and
    neither is a clearly better prior.  Otherwise use the single dominant
    channel.

    Parameters
    ----------
    img_rgb  : (H, W, 3) float32 image
    A        : (3, 2) mixing matrix
    line_col : 0 for line1, 1 for line2

    Returns
    -------
    (H, W) float32 raw prior array
    """
    col = A[:, line_col]
    total = col.sum()
    if total <= 0:
        # Degenerate column — fall back to argmax channel
        return img_rgb[..., int(np.argmax(col))].copy()

    pct = 100.0 * col / total   # percentage sensitivity per channel

    # Sort channels by sensitivity descending
    order = np.argsort(pct)[::-1]
    best, second = int(order[0]), int(order[1])

    ch_names = {0: "R", 1: "G", 2: "B"}
    if (pct[best] - pct[second]) <= 5.0:
        # Near-tie: average the two highest channels
        prior = 0.5 * (img_rgb[..., best].astype(np.float32) +
                       img_rgb[..., second].astype(np.float32))
        print(
            f"[NBExtract] line{line_col+1} prior: averaging "
            f"{ch_names[best]}({pct[best]:.1f}%) + {ch_names[second]}({pct[second]:.1f}%)"
        )
    else:
        prior = img_rgb[..., best].copy().astype(np.float32)
        print(
            f"[NBExtract] line{line_col+1} prior: {ch_names[best]} "
            f"({pct[best]:.1f}% vs {pct[second]:.1f}% next)"
        )

    return prior


def auto_q_per_channel(A: np.ndarray) -> Tuple[float, float]:
    """
    Derive independent Q values for line1 and line2 by examining how
    well each line direction is resolved in the mixing matrix.

    The dominant channel per line is read from the A matrix itself via
    dominant_channels_from_matrix() — works for any custom filter, not
    just Ha/OIII.

    Returns
    -------
    (q1, q2) : floats in [0.2, 0.9]
    """
    try:
        ch1, ch2 = dominant_channels_from_matrix(A)

        # ── Global condition number → baseline Q ─────────────────────────
        k = float(np.linalg.cond(A))
        q_global = float(np.clip(1.0 / (1.0 + 0.1 * k), 0.2, 0.9))

        # ── SVD: how independently are the two lines resolved? ────────────
        _, sv, _ = np.linalg.svd(A, full_matrices=False)
        sv1, sv2 = float(sv[0]), float(sv[1])
        sv_ratio = sv2 / sv1 if sv1 > 0 else 0.0

        # Q₁ (line1): mainly depends on global conditioning
        q1 = float(np.clip(q_global, 0.2, 0.9))

        # Q₂ (line2): penalised by weak second singular value
        q2_svd = float(np.clip(q_global * sv_ratio, 0.2, 0.9))

        # ── Non-dominant row degeneracy check for line2 ───────────────────
        # Find the two rows that are NOT the dominant channel for line2.
        # If they carry nearly identical line2 sensitivity the inversion
        # is extrapolating noise rather than measuring signal.
        all_rows = {0, 1, 2}
        non_dom_rows = sorted(all_rows - {ch2})
        val_a = float(A[non_dom_rows[0], 1])
        val_b = float(A[non_dom_rows[1], 1])

        row_sum = abs(val_a) + abs(val_b)
        if row_sum > 1e-10:
            similarity = 1.0 - abs(val_a - val_b) / row_sum
        else:
            similarity = 1.0   # both zero — completely degenerate

        # Squared penalty mirrors noise amplification physics (gain ∝ cond²)
        # similarity=0.0 → no penalty,   q2 = q2_svd
        # similarity=0.7 → factor 0.608, q2 = 0.608 * q2_svd
        # similarity=0.9 → factor 0.352, q2 = 0.352 * q2_svd
        # similarity=1.0 → floor 0.2
        q2 = float(np.clip(q2_svd * (1.0 - similarity**2 * 0.8), 0.2, 0.9))

        ch_names = {0: "R", 1: "G", 2: "B"}
        print(
            f"[NBExtract] Auto-Q: k={k:.2f}  sv_ratio={sv_ratio:.3f}  "
            f"row_similarity={similarity:.3f}  "
            f"dominant=({ch_names[ch1]},{ch_names[ch2]})  "
            f"->  Q1={q1:.2f}  Q2={q2:.2f}"
        )

        return q1, q2

    except Exception as e:
        print(f"[NBExtract] auto_q_per_channel failed ({e}), using global fallback")
        k = float(np.linalg.cond(A)) if A is not None else 10.0
        q = auto_q_from_condition_number(k)
        return q, q


def fit_mixing_matrix(
    star_records: List[Dict],
    *,
    sigma_clip: float = 3.0,
    max_iter: int = 3,
    verbose: bool = True,
) -> Tuple[Optional[np.ndarray], int]:
    """
    Fit the 3x2 empirical mixing matrix A from stellar photometry,
    with iterative sigma clipping to reject outliers.

    S_line1 / S_line2 are each star's own XP flux in the two windows
    (brightness included), so R = a*S1 + b*S2 holds star by star. Each
    star's equations are divided by its S1 + S2 before the fit: a star
    then counts by its colour, not its brightness. Unweighted, the few
    brightest stars (the ones most likely saturated) set the matrix.

    Returns
    -------
    (A, n_used) where:
        A      : ndarray shape (3, 2) or None if fitting fails
        n_used : int, number of stars surviving sigma clipping
    """
    if not star_records:
        return None, 0

    S1 = np.array([s["S_line1"] for s in star_records], dtype=np.float64)
    S2 = np.array([s["S_line2"] for s in star_records], dtype=np.float64)
    Rm = np.array([s["R_meas"]  for s in star_records], dtype=np.float64)
    Gm = np.array([s["G_meas"]  for s in star_records], dtype=np.float64)
    Bm = np.array([s["B_meas"]  for s in star_records], dtype=np.float64)

    # Normalise design matrix columns so NNLS isn't fighting scale differences.
    s1_scale = float(np.median(S1)) if np.any(S1 > 0) else 1.0
    s2_scale = float(np.median(S2)) if np.any(S2 > 0) else 1.0
    if s1_scale <= 0: s1_scale = 1.0
    if s2_scale <= 0: s2_scale = 1.0

    S1_n = S1 / s1_scale
    S2_n = S2 / s2_scale

    r_scale = float(np.median(Rm)) if np.any(Rm > 0) else 1.0
    g_scale = float(np.median(Gm)) if np.any(Gm > 0) else 1.0
    b_scale = float(np.median(Bm)) if np.any(Bm > 0) else 1.0
    if r_scale <= 0: r_scale = 1.0
    if g_scale <= 0: g_scale = 1.0
    if b_scale <= 0: b_scale = 1.0

    Rm_n = Rm / r_scale
    Gm_n = Gm / g_scale
    Bm_n = Bm / b_scale

    X_full = np.column_stack([S1_n, S2_n])
    keep   = np.ones(len(star_records), dtype=bool)
    A_n    = np.zeros((3, 2), dtype=np.float64)

    # Per-star weight: 1 / (the star's window flux). Dividing a star's
    # equations by it leaves A unchanged and makes every star count by
    # its colour; the fractional residual below doesn't depend on it.
    wt = X_full.sum(axis=1)
    wt = np.where(np.isfinite(wt) & (wt > 0), 1.0 / np.where(wt > 0, wt, 1.0), 0.0)

    for iteration in range(max_iter):
        X        = X_full[keep] * wt[keep, None]
        channels = [Rm_n[keep] * wt[keep], Gm_n[keep] * wt[keep], Bm_n[keep] * wt[keep]]

        A_iter = np.zeros((3, 2), dtype=np.float64)
        ok = True
        for ch_idx, y in enumerate(channels):
            try:
                coeffs, _ = nnls(X, y)
                A_iter[ch_idx] = coeffs
            except Exception as e:
                if verbose:
                    print(f"[NBExtract] NNLS failed for channel {ch_idx} iter {iteration}: {e}")
                ok = False
                break
        if not ok:
            break

        A_n = A_iter

        predicted = X_full @ A_n.T
        measured  = np.column_stack([Rm_n, Gm_n, Bm_n])
        with np.errstate(divide="ignore", invalid="ignore"):
            frac_res = np.where(predicted > 0,
                                np.abs(measured - predicted) / predicted,
                                0.0)
        star_res = np.mean(frac_res, axis=1)

        med = np.median(star_res[keep])
        mad = np.median(np.abs(star_res[keep] - med)) * 1.4826
        if mad <= 0:
            break

        new_keep  = keep & (star_res < med + sigma_clip * mad)
        n_clipped = int(np.sum(keep) - np.sum(new_keep))

        if n_clipped == 0:
            break

        if verbose:
            print(f"[NBExtract] Sigma clip iter {iteration+1}: "
                  f"clipped {n_clipped} stars, {int(np.sum(new_keep))} remaining")

        if np.sum(new_keep) < 6:
            if verbose:
                print("[NBExtract] Too few stars after clipping; keeping previous mask.")
            break

        keep = new_keep

    n_used = int(np.sum(keep))

    flux_scales = [r_scale, g_scale, b_scale]
    A = np.zeros((3, 2), dtype=np.float64)
    for ch in range(3):
        A[ch, 0] = A_n[ch, 0] * flux_scales[ch] / s1_scale
        A[ch, 1] = A_n[ch, 1] * flux_scales[ch] / s2_scale

    if np.any(~np.isfinite(A)):
        if verbose:
            print("[NBExtract] Mixing matrix contains non-finite values.")
        return None, 0

    try:
        k = float(np.linalg.cond(A))
        if k > 1e8:
            if verbose:
                print(
                    f"[NBExtract] Mixing matrix is numerically singular (cond={k:.2e}).\n"
                    f"  Likely cause: G and B channels are identical (e.g. a synthetic HOO image\n"
                    f"  where G=B=OIII). NBExtract requires a real dual-band OSC image where\n"
                    f"  the green and blue Bayer pixels have genuinely different responses."
                )
            return None, 0
    except Exception:
        pass

    return A, n_used


# A fit is settled when another draw of the same number of stars would move
# no cross-talk entry by more than this (in units of the line's main channel).
STABLE_CROSSTALK_SD = 0.02


def fit_stability(star_records: List[Dict], *, n_boot: int = 60, seed: int = 0) -> float:
    """
    How far the fitted mixing would move with another draw of as many
    stars: the bootstrap standard deviation of each cross-talk entry
    (each column of A divided by its strongest channel), the largest of
    them. 0.01 means a line's leak into another channel is known to about
    1 % of the line's main channel. inf when the fit fails.

    An unsettled leak is what over- or under-subtracts one line from the
    other: a leak of Ha into G that is too large leaves dark Ha shapes in
    the OIII. The seed is fixed so a calibration repeats exactly.
    """
    A0, _ = fit_mixing_matrix(star_records, verbose=False)
    n = len(star_records)
    if A0 is None or n < 6:
        return float("inf")
    dom = [int(np.argmax(A0[:, j])) for j in range(2)]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(int(n_boot)):
        pick = rng.integers(0, n, n)
        A, _ = fit_mixing_matrix([star_records[k] for k in pick], verbose=False)
        if A is None:
            continue
        row = []
        for j in range(2):
            d = float(A[dom[j], j])
            if d <= 0:
                break
            row.extend(float(A[r, j]) / d for r in range(3) if r != dom[j])
        else:
            vals.append(row)
    if len(vals) < max(10, int(n_boot) // 2):
        return float("inf")
    return float(np.max(np.std(np.asarray(vals, dtype=np.float64), axis=0)))


def extract_channels_nnls(
    img_rgb: np.ndarray,
    A: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Solve the per-pixel 3x2 system for line1 and line2 channel images.

    Uses the Moore-Penrose pseudo-inverse of A followed by non-negativity
    clipping.  Returns raw linear pseudo-flux arrays — no normalisation or
    scaling is applied here.  The caller is responsible for any stretch.
    """
    from setiastro.saspro.widgets.image_utils import run_row_blocks

    H, W = img_rgb.shape[:2]
    n = H * W

    # NaN-safety: any pixel non-finite in ANY channel is 'no data' -> NaN in both
    # outputs, so the downstream integrator's NaN handling still works. A finite-0
    # warp border stays 0 (pinv @ [0,0,0] = [0,0]); only NaN/Inf become NaN.
    #
    # The per-pixel steps run in row blocks on threads, each the same numpy
    # expression the whole-frame code applied, so every pixel comes out the
    # same; the solve stays ONE matmul over the frame, as before (a BLAS
    # kernel can take another path on a smaller call). 99 Mpx: 5.1 s -> 1.9 s.
    filled = np.empty((n, 3), dtype=np.float64)
    invalid = np.empty(n, dtype=bool)

    def _prep(r0, r1):
        pixels = img_rgb[r0:r1].reshape(-1, 3).astype(np.float64)
        fin = np.isfinite(pixels)
        invalid[r0 * W:r1 * W] = ~np.all(fin, axis=1)
        filled[r0 * W:r1 * W] = np.where(fin, pixels, 0.0)
    run_row_blocks(H, _prep)

    A_pinv = np.linalg.pinv(A)
    out = (A_pinv @ filled.T).T
    filled = None                       # free 24 bytes a pixel before the next pass

    line1 = np.empty((H, W), dtype=np.float32)
    line2 = np.empty((H, W), dtype=np.float32)

    def _finish(r0, r1):
        o = np.clip(out[r0 * W:r1 * W], 0.0, None)
        o[invalid[r0 * W:r1 * W], :] = np.nan
        line1[r0:r1] = o[:, 0].reshape(r1 - r0, W)
        line2[r0:r1] = o[:, 1].reshape(r1 - r0, W)
    run_row_blocks(H, _finish)

    return line1, line2


def split_weights(
    A: np.ndarray,
    q1: Optional[float] = None,
    q2: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, Tuple[float, float]]:
    """The Stacking Suite's per-frame line split as fixed RGB weights.

    Returns (W, Wraw, (q1, q2)), both (2, 3): line j of a frame is
    W[j] . (rgb - bg) + Wraw[j] . bg, with bg the frame's sky background, and

      W[j] = q_j * P[j] + (1 - q_j) * Wraw[j]
      P    = pinv(A with each column divided by its dominant channel's entry):
             a pixel of pure line j unmixes to the level line j puts into its
             dominant channel, which is the raw prior's scale
      Wraw = the raw prior raw_prior_from_matrix() takes (the dominant channel,
             or the average of two within 5 points), read off by applying it to
             the three unit pixels
      q    = auto_q_per_channel(A) unless given: the dialog's Q.

    A's overall scale and each column's scale drop out of W, so W is the same
    whatever units the matrix was fitted in.
    """
    A = np.asarray(A, dtype=np.float64)
    aq1, aq2 = auto_q_per_channel(A)
    q = np.clip(np.array([aq1 if q1 is None else q1, aq2 if q2 is None else q2],
                         dtype=np.float64), 0.0, 1.0)
    ch1, ch2 = dominant_channels_from_matrix(A)
    top = np.array([A[ch1, 0], A[ch2, 1]], dtype=np.float64)
    if not np.all(np.isfinite(top) & (top > 0)):
        raise ValueError(f"mixing matrix has a line with no positive response: {A.tolist()}")
    P = np.linalg.pinv(A / top[None, :])
    unit = np.eye(3, dtype=np.float32)[None, :, :]      # pixels (1,0,0), (0,1,0), (0,0,1)
    Wraw = np.stack([np.asarray(raw_prior_from_matrix(unit, A, j), dtype=np.float64)[0]
                     for j in (0, 1)])
    W = q[:, None] * P + (1.0 - q[:, None]) * Wraw
    return W, Wraw, (float(q[0]), float(q[1]))


def extract_channels_regularized(
    img_rgb: np.ndarray,
    A: np.ndarray,
    q1: Optional[float] = None,
    q2: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """The Stacking Suite's per-frame split of a dual-band frame into its two
    line images, kept LINEAR for normalise / reject / integrate.

    Each line is q * unmix + (1 - q) * raw prior with the weights from
    split_weights(): the dialog's Q and raw prior, the unmix on the raw
    prior's scale. Both act on the signal above each channel's sky background
    (the median of the frame's valid pixels, the stacker's own background
    measure), and the raw prior's background is added back. So a line image
    sits on the background the raw R/G split gives, and the sky pedestal,
    which normalization sets channel by channel and not in A's proportions,
    never goes through the signed unmix.

    Not clipped at 0: clipping each frame lifts a faint line in the stack
    (the mean of max(x, 0) over noisy frames is above 0), and the stacker
    takes negative values as data. Being linear, the stack of the split
    frames is the split of the stack.

    Until 2026-12-07 the unmix ran on A as fitted, whose entries are in star
    flux units (27 to 900 on real masters), and was clipped at 0 per frame.
    Its term came out 1/30 to 1/900 of the raw term, so this split was in
    effect the raw R/G split.

    No-data: a pixel non-finite in any channel is NaN in both lines; 0.0 in
    any channel (warp border, clipped trail) is 0.0 in both.
    """
    from setiastro.saspro.widgets.image_utils import run_row_blocks

    W, Wraw, _ = split_weights(A, q1, q2)
    H, Wd = img_rgb.shape[:2]

    s = np.asarray(img_rgb[::4, ::4, :3], dtype=np.float32).reshape(-1, 3)
    ok = np.all(np.isfinite(s) & (s != 0.0), axis=1)
    bg = np.median(s[ok], axis=0).astype(np.float64) if ok.any() else np.zeros(3)
    s = None
    # line j = W[j] . rgb + c[j]  ==  W[j] . (rgb - bg) + Wraw[j] . bg
    c = (Wraw @ bg - W @ bg).astype(np.float32)
    w = W.astype(np.float32)

    line1 = np.empty((H, Wd), dtype=np.float32)
    line2 = np.empty((H, Wd), dtype=np.float32)

    def _rows(r0, r1):
        blk = np.asarray(img_rgb[r0:r1, :, :3], dtype=np.float32)
        r, g, b = blk[..., 0], blk[..., 1], blk[..., 2]
        nan = ~(np.isfinite(r) & np.isfinite(g) & np.isfinite(b))
        zero = ~nan & ((r == 0.0) | (g == 0.0) | (b == 0.0))
        with np.errstate(invalid="ignore", over="ignore"):     # inf pixels; NaN'd below
            for out, j in ((line1, 0), (line2, 1)):
                o = r * w[j, 0] + g * w[j, 1] + b * w[j, 2] + c[j]
                o[zero] = 0.0
                o[nan] = np.nan
                out[r0:r1] = o
    run_row_blocks(H, _rows)
    return line1, line2


def extract_lines_for_display(
    img: np.ndarray,
    A: np.ndarray,
    q1: float,
    q2: float,
    *,
    match_median: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """The dialog's Extract: the two line images it opens as documents.

    Floor out, NNLS per pixel, Q-blend with the raw prior (each brought to
    the source channel's median first when `match_median`), floor back in,
    scaled down to 1.0 only if it overshoots. Every full-frame pass runs in
    row blocks on threads with the expression the serial code used, and the
    six medians (independent of each other) run side by side, so the pixels
    are the same as before: 18 s -> 8 s on a 99 Mpx master.
    """
    from concurrent.futures import ThreadPoolExecutor
    from setiastro.saspro.widgets.image_utils import run_row_blocks

    H, W = img.shape[:2]
    scale = 255.0 if img.dtype == np.uint8 else 1.0

    # Per-channel floor = camera offset + sky pedestal.  Not line emission, so it
    # must not go through pinv(A): the pedestal largely cancels (pseudo-inverse
    # rows are signed) and the negative remainder clips at 0, which is what was
    # zeroing the black point.  Subtract here, add back at the very end.
    # (np.nanmin is np.fmin.reduce; the minimum of the block minima is the same.)
    block_mins = []

    def _mins(r0, r1):
        blk = img[r0:r1, :, :3].astype(np.float32) / scale
        block_mins.append(np.fmin.reduce(blk.reshape(-1, 3), axis=0))
    run_row_blocks(H, _mins)
    ch_min = np.fmin.reduce(np.asarray(block_mins, dtype=np.float32), axis=0).astype(np.float32)
    print(f"[NBExtract] per-channel floor subtracted: "
          f"R={ch_min[0]:.5f}  G={ch_min[1]:.5f}  B={ch_min[2]:.5f}")

    sub = np.empty((H, W, 3), dtype=np.float32)

    def _floor(r0, r1):
        sub[r0:r1] = img[r0:r1, :, :3].astype(np.float32) / scale - ch_min[None, None, :]
    run_row_blocks(H, _floor)

    line1_nnls, line2_nnls = extract_channels_nnls(sub, A)

    # Build raw priors from A matrix — handles near-tied channels by averaging
    raw1 = raw_prior_from_matrix(sub, A, 0)
    raw2 = raw_prior_from_matrix(sub, A, 1)
    ch1, ch2 = dominant_channels_from_matrix(A)

    # Bring NNLS outputs and raw priors to the same intensity level
    # BEFORE blending so Q operates in a consistent scale.
    if match_median:
        try:
            with ThreadPoolExecutor(max_workers=4) as ex:
                f1 = ex.submit(np.nanmedian, sub[..., ch1])
                f2 = ex.submit(np.nanmedian, sub[..., ch2]) if ch2 != ch1 else f1
                median_1 = float(f1.result())
                median_2 = float(f2.result())

                # Gain-only. See match_median_linear() -- the MTF this used to
                # call blew the faint line up into a noise field, because the
                # NNLS pseudo-flux is not on the source's [0,1] scale.
                # The four matches are independent; their results land in the
                # order the serial code applied them, stopping at a failure.
                jobs = []
                if median_1 > 1e-6:
                    jobs += [("line1_nnls", line1_nnls, median_1, "line1 NNLS"),
                             ("raw1", raw1, median_1, "line1 raw prior")]
                if median_2 > 1e-6:
                    jobs += [("line2_nnls", line2_nnls, median_2, "line2 NNLS"),
                             ("raw2", raw2, median_2, "line2 raw prior")]
                futs = [(name, ex.submit(match_median_linear, a, t, where=w))
                        for name, a, t, w in jobs]
            matched = {}
            for name, fut in futs:
                matched[name] = fut.result()     # raises where the serial code stopped
                if name == "line1_nnls": line1_nnls = matched[name]
                elif name == "raw1":     raw1 = matched[name]
                elif name == "line2_nnls": line2_nnls = matched[name]
                else:                    raw2 = matched[name]
        except Exception as e:
            print(f"[NBExtract] Median match failed (continuing): {e}")

    def _blend_to_unity(nnls, raw, q, floor):
        # (q*NNLS + (1-q)*raw) + floor, negatives to 0, divided by the max if
        # that is above 1.0. The floor goes back in BEFORE the scale: adding it
        # after would push a max-1.0 source to ~1.06 with the guard already past.
        out = np.empty((H, W), dtype=np.float32)
        maxes = []

        def _rows(r0, r1):
            ch = (q * nnls[r0:r1] + (1.0 - q) * raw[r0:r1]).astype(np.float32) + floor
            ch = np.maximum(np.asarray(ch, dtype=np.float32), 0.0)
            out[r0:r1] = ch
            maxes.append(ch.max())
        run_row_blocks(H, _rows)
        mx = float(np.max(np.asarray(maxes, dtype=np.float32)))   # NaN if any pixel is
        if mx > 1.0:
            def _scale(r0, r1):
                out[r0:r1] = out[r0:r1] / mx
            run_row_blocks(H, _scale)
        return out

    line1_img = _blend_to_unity(line1_nnls, raw1, q1, float(ch_min[ch1]))
    line2_img = _blend_to_unity(line2_nnls, raw2, q2, float(ch_min[ch2]))
    return line1_img, line2_img


def condition_number_warning(A: np.ndarray) -> Tuple[Optional[str], str]:
    """
    Return (warning_text, severity) where severity is one of:
        "ok"      — k < 25,  clean separation
        "caution" — 25 <= k < 100, moderate overlap, auto-Q will compensate
        "severe"  — k >= 100, noise amplification too large for reliable extraction

    warning_text is None when severity is "ok".
    """
    try:
        k = float(np.linalg.cond(A))
        if k >= 100:
            return (
                _tr("Condition number is {0:.1f} — channel separation is too poor for\n"
                    "reliable NNLS extraction (noise amplified ~{1:.0f}×).\n"
                    "The stellar flux color mixing fallback will give better results.").format(k, k**2),
                "severe"
            )
        if k >= 25:
            return (
                _tr("Condition number is {0:.1f} — moderate channel overlap.\n"
                    "Auto-Q has been set conservatively. Check the extracted channels\n"
                    "for dark halos and reduce Q further if needed.").format(k),
                "caution"
            )
    except Exception:
        pass
    return None, "ok"


def _same_pixels(a, b) -> bool:
    """True when `a` and `b` view the same memory the same way.

    A Preview-tab document returns a fresh slice of its parent on every
    access, so `is` alone would call it a different image each time. `b`
    keeps its memory alive, so a new image can never sit at its address."""
    if a is None or b is None:
        return False
    if a is b:
        return True
    try:
        return (a.shape == b.shape and a.strides == b.strides and a.dtype == b.dtype
                and a.__array_interface__["data"][0] == b.__array_interface__["data"][0])
    except Exception:
        return False


def star_aperture_photometry(img: np.ndarray, xs, ys, rs):
    """Calibration photometry for many stars, each on a small window.

    Returns (sums, invalid, peaks, flat):
      sums    (N, 3) float64 -- each star's own R, G, B flux: SEP sum_circle
              (subpix=5) of radius r over clip(img [/255 for uint8], 0, 1),
              minus pi r^2 times the median of the annulus rin..rout around
              it (SFCC's radii: rin = clip(3r, 6, 40), rout = clip(5r, rin+2,
              60)). NaN where SEP flagged a channel or fewer than 20 annulus
              pixels hold data.
      invalid (N,) bool -- the star's box (ceil(r)+1 around int(x), int(y))
              touches no-data: a pixel non-finite in any channel, or 0.0 in
              all three (registration/warp borders).
      peaks   (N, 3) float64 -- the highest pixel in the aperture, per channel.
      flat    (N,) bool -- a flat-topped core in some channel: 4 or more
              aperture pixels within 0.3 % of that channel's peak. A peaked
              (unsaturated) PSF can't do that at any usual FWHM; a core clipped
              below the frame's top (dark-subtracted, flat-divided) does.

    The annulus takes out what the star sits on: without it a star on
    nebulosity brings the nebula's colour into the fit, and the sky adds the
    same amount to every star, a large share of a faint one's sum. The median
    keeps neighbouring stars in the annulus out of the background.

    Each star is measured on a window that holds its annulus, not on a copy
    of the frame (300 stars of a 99 Mpx master would move about 350 GB
    through memory): SEP measures each aperture on its own, and moving the
    origin by whole pixels is exact.
    """
    import sep
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    rs = np.broadcast_to(np.asarray(rs, dtype=np.float64), xs.shape)
    n = int(xs.size)
    H, W = img.shape[:2]
    scale = 255.0 if img.dtype == np.uint8 else 1.0
    sums = np.full((n, 3), np.nan, dtype=np.float64)
    peaks = np.full((n, 3), np.nan, dtype=np.float64)
    invalid = np.zeros(n, dtype=bool)
    flat = np.zeros(n, dtype=bool)
    for i in range(n):
        x, y, r = float(xs[i]), float(ys[i]), float(rs[i])

        # No-data test: the box the per-star code checked against its mask.
        rr = int(np.ceil(r)) + 1
        bx0 = max(0, int(x) - rr); bx1 = min(W, int(x) + rr + 1)
        by0 = max(0, int(y) - rr); by1 = min(H, int(y) + rr + 1)
        if bx1 <= bx0 or by1 <= by0:
            invalid[i] = True
            continue
        box = img[by0:by1, bx0:bx1, :3].astype(np.float32) / scale
        if (not np.isfinite(box).all()) or bool(np.all(box == 0.0, axis=2).any()):
            invalid[i] = True
            continue

        # Window: the annulus plus margin, cut at the frame edge only where
        # the frame itself ends (so SEP's truncation flag still fires there).
        rin = float(np.clip(3.0 * r, 6.0, 40.0))
        rout = float(np.clip(5.0 * r, rin + 2.0, 60.0))
        m = int(np.ceil(rout)) + 2
        x0 = max(0, int(x) - m); x1 = min(W, int(x) + m + 1)
        y0 = max(0, int(y) - m); y1 = min(H, int(y) + m + 1)
        raw = img[y0:y1, x0:x1, :3].astype(np.float32) / scale
        win = np.clip(raw, 0.0, 1.0)
        gy, gx = np.mgrid[y0:y1, x0:x1]
        d = np.hypot(gx - x, gy - y)
        has_data = np.isfinite(raw).all(axis=2) & ~np.all(raw == 0.0, axis=2)
        ann = (d >= rin) & (d <= rout) & has_data
        if int(np.count_nonzero(ann)) < 20:
            continue
        bg = np.median(win[ann], axis=0)
        core = win[d <= r]
        if core.size:
            peaks[i] = core.max(axis=0)
            for c in range(3):
                top = float(peaks[i, c])
                if top > 0 and int(np.count_nonzero(core[:, c] >= top * (1.0 - 0.003))) >= 4:
                    flat[i] = True
        xa = np.array([x - x0], dtype=np.float64)
        ya = np.array([y - y0], dtype=np.float64)
        area = np.pi * r * r
        for c in range(3):
            out = sep.sum_circle(np.ascontiguousarray(win[..., c], dtype=np.float32),
                                 xa, ya, r, subpix=5)
            if int(out[-1][0]) != 0:
                sums[i, :] = np.nan
                break
            sums[i, c] = float(out[0][0]) - float(bg[c]) * area
    return sums, invalid, peaks, flat


def match_median_linear(ch: np.ndarray, target_median: float,
                        *, where: str = "channel") -> np.ndarray:
    """
    Scale `ch` by a single gain so its median lands on `target_median`.

    Gain-only, on purpose. "Match output median to source" used to call
    stretch_mono_image(), which is a midtone transfer function -- a NONLINEAR
    stretch whose entire shape is set by the ratio target_median/median(ch).
    That ratio is meaningful for a [0,1] image but NOT here: the NNLS output
    is a pseudo-flux living on whatever scale pinv(A) happens to produce,
    which has nothing to do with the source image's range. So the MTF was
    handed an arbitrary ratio, and it fails at both ends:

      * median(ch) << target -- the midtone collapses toward 0 and the MTF
        degenerates into a step function. Measured at med=1e-4, target=0.05:
        an input of 0.001 maps to 0.35 and 0.01 maps to 0.84. Everything
        above the noise floor is driven to ~1 and the shadow noise is
        expanded across the full range -- the washed-out, pepper-speckled
        OIII frame. At med=0 exactly (the NNLS non-negativity clip can put
        more than half the background on the floor) it is literally binary:
        0 where the pixel is exactly 0, 1.0 everywhere else.

      * median(ch) >> target -- the MTF has a pole at
        r = med*(1-t)/(med-t), and every pixel past it comes out NEGATIVE
        and clips to 0, so the BRIGHTEST pixels in the frame render black.

    A gain is scale-invariant, so neither can happen, and it keeps the output
    linear -- which is what the checkbox promises and what these narrowband
    channels need downstream. Overshoot above 1.0 is left to the caller's
    _linear_scale_to_unity(), which is also linear; in the well-behaved case
    the NNLS output carries roughly the source dynamic range, so the gained
    max lands near 1.0 and that guard is a no-op.
    """
    a = np.asarray(ch, dtype=np.float32)
    t = float(target_median)
    if not np.isfinite(t) or t <= 0.0:
        return a

    # Gate on "is anything finite" rather than wrapping nanmedian in
    # errstate: an all-NaN frame raises a RuntimeWarning, which errstate
    # does not cover.
    has_finite = bool(a.size) and bool(np.any(np.isfinite(a)))
    med = float(np.nanmedian(a)) if has_finite else 0.0
    if not np.isfinite(med) or med <= 0.0:
        # The non-negativity clip in extract_channels_nnls() can leave more
        # than half the frame at exactly 0 -- precisely the case the MTF
        # turned into a binary mask. The mean of the positive pixels still
        # tracks the overall level without dividing by zero.
        pos = a[np.isfinite(a) & (a > 0.0)]
        med = float(pos.mean()) if pos.size else 0.0
        if med <= 0.0:
            print(f"[NBExtract] {where}: no positive signal; "
                  f"median match skipped.")
            return a

    g = t / med
    if not np.isfinite(g) or g <= 0.0:
        return a
    print(f"[NBExtract] {where}: median match gain {g:.4g} "
          f"(median {med:.6g} -> {t:.6g})")
    return (a * np.float32(g)).astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Dialog
# ─────────────────────────────────────────────────────────────────────────────

class _NBRunState(_RunButtonState):
    """Calibrate's "Calibrated ✓" state, which ignores switching to a view
    that isn't RGB: NBExtract can't calibrate one, and its own Extract opens
    two mono views that become active as it does."""

    def _on_active_changed(self, doc):
        img = getattr(doc, "image", None)
        if img is None or img.ndim != 3 or img.shape[2] != 3:
            return
        super()._on_active_changed(doc)


class NBExtractDialog(SFCCDialog):
    """
    Narrowband Channel Extractor dialog.

    Subclasses SFCCDialog to inherit:
        fetch_stars()                   — star detection + Gaia XP matching
        _make_working_base_for_sep()    — SEP-ready image preparation
        _ensure_plate_solution()        — the offer to plate-solve
        Pickles FITS loading machinery
        WCS initialisation

    One window, like SFCC and SSSC: the settings on the left, then
        Calibrate — find the stars, fit the empirical mixing matrix (auto-Q
                    from its structure) and show every chart
        Extract   — per-pixel NNLS extraction of the calibrated image with
                    Q-blended regularisation into two new documents (line1,
                    line2). The window stays open: change Q and Extract
                    again to compare.
    """
    _PLATE_CHECK_TOOL = "NBExtract"     # in SFCC's plate-solution check
    # Calibration uses the Gaia XP stars alone: fetch_stars skips SIMBAD,
    # Pickles templates and synthetic B/V/R (see SFCCDialog._FETCH_SPECTRAL_TYPES).
    _FETCH_SPECTRAL_TYPES = False

    def __init__(self, doc_manager, sasp_data_path: str, parent=None):
        super().__init__(doc_manager, sasp_data_path, parent)

        _force_mpl_no_tex()
        self.setWindowTitle(self.tr("Narrowband Channel Extractor (NBExtract)"))

        # Internal state
        self._A_matrix: Optional[np.ndarray] = None
        self._nb_star_records: List[Dict] = []
        self._nb_plot_spectra: List[Tuple[np.ndarray, np.ndarray]] = []
        self._nb_cal_stats: Dict = {}
        self._cal_doc = None              # the image Calibrate ran on; Extract's target
        self._fallback_mode: bool = False

        # Headless-run state (set by run_headless / run_nbextract_via_preset)
        self._headless: bool = False
        self._allow_fallback: bool = False
        self._last_output_docs: List = []

        self._wire_nb_ui()
        self._load_nb_settings()
        self._nb_follow_active()

    # ── UI ────────────────────────────────────────────────────────────────────

    def _build_ui(self):
        """One click, like SFCC and SSSC: the filter and options on the left
        with Calibrate and Extract under them, and the results (hidden until
        the first calibration) on the right.

        Runs inside SFCCDialog.__init__, before this class's own state exists:
        the signals that need that state are connected in _wire_nb_ui.
        """
        outer = QHBoxLayout(self)

        # ── Settings column ────────────────────────────────────────────
        self.settings_panel = QWidget()
        col = QVBoxLayout(self.settings_panel)
        col.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(self.settings_panel, 0)

        grp = QGroupBox(self.tr("Narrowband Filter"))
        grid = QGridLayout(grp)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(2, 1)

        ftype_lbl = QLabel(self.tr("Filter type:"))
        grid.addWidget(ftype_lbl, 0, 0)
        self.nb_preset_combo = QComboBox()
        for name in FILTER_PRESETS:
            self.nb_preset_combo.addItem(name)
        self.nb_preset_combo.setToolTip(self.tr(
            "The dual-band filter the image was taken through.\n"
            "Pick Custom for any other pair of lines."))
        ftype_lbl.setToolTip(self.nb_preset_combo.toolTip())
        grid.addWidget(self.nb_preset_combo, 0, 1, 1, 2)

        hdr_center = QLabel(self.tr("Center"))
        hdr_bw = QLabel(self.tr("Bandwidth (FWHM)"))
        for h in (hdr_center, hdr_bw):
            h.setEnabled(False)             # the theme's quieter text colour
        grid.addWidget(hdr_center, 1, 1)
        grid.addWidget(hdr_bw, 1, 2)

        def _center_spin():
            sp = QDoubleSpinBox()
            sp.setRange(400.0, 800.0)
            sp.setDecimals(2)
            sp.setSingleStep(0.1)
            sp.setSuffix(" nm")
            sp.setToolTip(self.tr("The emission line's wavelength."))
            return sp

        def _bw_spin():
            sp = QDoubleSpinBox()
            sp.setRange(1.0, 30.0)
            sp.setDecimals(1)
            sp.setSingleStep(0.5)
            sp.setSuffix(" nm")
            sp.setToolTip(self.tr(
                "The filter's bandwidth (FWHM) for this line.\n"
                "Use the number on the filter's spec sheet."))
            return sp

        self.nb_line1_label = QLabel("Ha")
        self.nb_center1_spin = _center_spin()
        self.nb_bw1_spin = _bw_spin()
        grid.addWidget(self.nb_line1_label, 2, 0)
        grid.addWidget(self.nb_center1_spin, 2, 1)
        grid.addWidget(self.nb_bw1_spin, 2, 2)

        self.nb_line2_label = QLabel("OIII")
        self.nb_center2_spin = _center_spin()
        self.nb_bw2_spin = _bw_spin()
        grid.addWidget(self.nb_line2_label, 3, 0)
        grid.addWidget(self.nb_center2_spin, 3, 1)
        grid.addWidget(self.nb_bw2_spin, 3, 2)

        # Custom line names — only visible for the Custom preset
        row_names = QHBoxLayout()
        row_names.setContentsMargins(0, 0, 0, 0)
        row_names.addWidget(QLabel(self.tr("Line 1 name:")))
        self.nb_line1_name = QLineEdit("Line1")
        self.nb_line1_name.setMaximumWidth(80)
        self.nb_line1_name.setPlaceholderText(self.tr("e.g. NII"))
        self.nb_line1_name.setToolTip(self.tr("Short label for line 1 (used in output document names)"))
        row_names.addWidget(self.nb_line1_name)
        row_names.addSpacing(12)
        row_names.addWidget(QLabel(self.tr("Line 2 name:")))
        self.nb_line2_name = QLineEdit("Line2")
        self.nb_line2_name.setMaximumWidth(80)
        self.nb_line2_name.setPlaceholderText(self.tr("e.g. HeI"))
        self.nb_line2_name.setToolTip(self.tr("Short label for line 2 (used in output document names)"))
        row_names.addWidget(self.nb_line2_name)
        row_names.addStretch()
        self.nb_custom_names_row = QWidget()
        self.nb_custom_names_row.setLayout(row_names)
        self.nb_custom_names_row.setVisible(False)   # hidden until Custom selected
        grid.addWidget(self.nb_custom_names_row, 4, 0, 1, 3)

        # Where Filter type came from when it was read off the image
        # (_detect_filter_preset); hidden otherwise.
        self.nb_filter_hint = QLabel("")
        self.nb_filter_hint.setWordWrap(True)
        self.nb_filter_hint.setEnabled(False)      # the theme's quieter text colour
        self.nb_filter_hint.setVisible(False)
        grid.addWidget(self.nb_filter_hint, 5, 0, 1, 3)
        col.addWidget(grp)

        # ── Options, with the Q overrides folded away ──────────────────
        opts = QGroupBox(self.tr("Options"))
        ol = QVBoxLayout(opts)
        self.nb_stretch_chk = QCheckBox(self.tr("Match output median to source"))
        self.nb_stretch_chk.setChecked(True)
        self.nb_stretch_chk.setToolTip(self.tr(
            "Scales each extracted channel by a single gain so its median\n"
            "matches the corresponding source channel median.\n"
            "Gain-only, so the output stays linear and sits at the same\n"
            "intensity level as the input image."
        ))
        ol.addWidget(self.nb_stretch_chk)

        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        self.nb_max_cal_spin = QSpinBox()
        self.nb_max_cal_spin.setRange(6, 2000)
        self.nb_max_cal_spin.setValue(300)
        self.nb_max_cal_spin.setSingleStep(50)
        self.nb_max_cal_spin.setToolTip(self.tr(
            "How many Gaia XP stars, brightest first, Calibrate starts with to fit how the two "
            "lines mix into R, G and B. If the fit isn't settled with that many, it adds the next "
            "brightest until it is."
        ))
        form.addRow(self.tr("Max cal stars:"), self.nb_max_cal_spin)
        max_cal_lbl = form.labelForField(self.nb_max_cal_spin)
        if max_cal_lbl is not None:
            max_cal_lbl.setToolTip(self.nb_max_cal_spin.toolTip())

        # Star detection is SFCC's (fetch_stars, its σ waterfall and settings)
        sig_row = QHBoxLayout()
        self.sep_thr_spin = QSpinBox()
        self.sep_thr_spin.setRange(2, 100)
        self.sep_thr_spin.setValue(5)             # = load_settings' default, what users get
        self.sep_thr_spin.setToolTip(self.tr(
            "Star detection threshold, in multiples of the background noise, used when Auto is "
            "off. Higher finds fewer, brighter stars; lower finds fainter ones. Default 5."))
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
        form.addRow(self.tr("Star detect σ:"), sig_row)
        sig_lbl = form.labelForField(sig_row)
        if sig_lbl is not None:
            sig_lbl.setToolTip(self.sep_thr_spin.toolTip())
        ol.addLayout(form)

        adv_hdr = QHBoxLayout()
        self.nb_adv_toggle = QToolButton()
        self.nb_adv_toggle.setText(self.tr("Advanced"))
        self.nb_adv_toggle.setToolTip(self.tr(
            "Show or hide each line's mixing strength Q. Calibrate sets them; change them only "
            "to tune the extraction."))
        self.nb_adv_toggle.setCheckable(True)
        self.nb_adv_toggle.setChecked(False)
        self.nb_adv_toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.nb_adv_toggle.setArrowType(Qt.ArrowType.RightArrow)
        self.nb_adv_toggle.setAutoRaise(True)
        adv_hdr.addWidget(self.nb_adv_toggle)
        adv_hdr.addStretch(1)
        from setiastro.saspro.widgets.theme_colors import soft_text
        self.nb_adv_summary = QLabel(self.tr("Q auto"))
        soft_text(self.nb_adv_summary, "font-size:10px;")
        adv_hdr.addWidget(self.nb_adv_summary)
        ol.addLayout(adv_hdr)

        self.nb_adv_panel = QWidget()
        adv_l = QVBoxLayout(self.nb_adv_panel)
        adv_l.setContentsMargins(16, 0, 0, 0)
        adv_l.setSpacing(6)

        # Auto-Q explanation label
        self.nb_q_auto_label = QLabel(self.tr(
            "Calibrate sets Q for each line from how cleanly the two lines separate. "
            "Lower Q unmixes less and keeps more of the raw color channel. "
            "Change them only if a line image shows dark halos or holes."
        ))
        soft_text(self.nb_q_auto_label, "font-size:10px;")
        self.nb_q_auto_label.setWordWrap(True)
        adv_l.addWidget(self.nb_q_auto_label)

        q_form = QFormLayout()
        q_form.setContentsMargins(0, 0, 0, 0)
        self.nb_q1_label = QLabel(self.tr("Line 1 ({0}) mixing strength Q:").format("Ha"))
        self.nb_q1_spin = QDoubleSpinBox()
        self.nb_q1_spin.setRange(0.0, 1.0)
        self.nb_q1_spin.setDecimals(2)
        self.nb_q1_spin.setSingleStep(0.05)
        self.nb_q1_spin.setValue(1.0)
        q_tip = self.tr(
            "How much of the unmixed result this line image uses: 0 = the raw color channel that "
            "sees the line most, 1 = fully unmixed. Calibrate sets it; lower it toward 0.5-0.7 if "
            "the line shows dark halos or holes.")
        self.nb_q1_spin.setToolTip(q_tip)
        self.nb_q1_label.setToolTip(q_tip)
        q_form.addRow(self.nb_q1_label, self.nb_q1_spin)

        self.nb_q2_label = QLabel(self.tr("Line 2 ({0}) mixing strength Q:").format("OIII"))
        self.nb_q2_spin = QDoubleSpinBox()
        self.nb_q2_spin.setRange(0.0, 1.0)
        self.nb_q2_spin.setDecimals(2)
        self.nb_q2_spin.setSingleStep(0.05)
        self.nb_q2_spin.setValue(1.0)
        self.nb_q2_spin.setToolTip(q_tip)
        self.nb_q2_label.setToolTip(q_tip)
        q_form.addRow(self.nb_q2_label, self.nb_q2_spin)
        adv_l.addLayout(q_form)

        self.nb_adv_panel.setVisible(False)
        ol.addWidget(self.nb_adv_panel)
        col.addWidget(opts)
        col.addStretch(1)

        # ── Status, Calibrate, Extract ─────────────────────────────────
        self.count_label = QLabel(self.tr(
            "Splits a dual-band image into its two emission lines, calibrated on "
            "the Gaia XP spectra of the stars in it. It needs a plate solution and "
            "offers to make one."))
        self.count_label.setWordWrap(True)
        self.count_label.setMinimumWidth(320)
        col.addWidget(self.count_label)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 0)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setMaximumHeight(6)
        self.progress_bar.setVisible(False)
        col.addWidget(self.progress_bar)

        actions = QHBoxLayout()
        self.nb_reset_btn = make_reset_button(self)
        self.nb_reset_btn.clicked.connect(self._reset_to_factory)
        actions.addWidget(self.nb_reset_btn)
        actions.addStretch(1)
        self.close_btn = QPushButton(self.tr("Close"))
        self.close_btn.clicked.connect(self.reject)
        actions.addWidget(self.close_btn)
        self.run_btn = QPushButton(self.tr("Calibrate"))
        self.run_btn.setDefault(True)
        self.run_btn.setAutoDefault(True)
        run_tip = self.tr(
            "Find the stars, look up their Gaia XP spectra, measure them and fit how\n"
            "the two lines mix into R, G and B, all in one go. The charts appear when\n"
            "it finishes.")
        self.run_btn.setToolTip(run_tip)
        self.run_btn.setStyleSheet(_primary_button_sheet())
        self.run_btn.clicked.connect(self.calibrate)
        actions.addWidget(self.run_btn)
        self.nb_extract_btn = QPushButton(self.tr("Extract"))
        self.nb_extract_btn.setEnabled(False)
        self.nb_extract_btn.clicked.connect(self._on_extract_clicked)
        actions.addWidget(self.nb_extract_btn)
        self._set_extract_done(False)        # text, tooltip, primary style (muted while disabled)
        col.addLayout(actions)
        # After a run: a quiet "Calibrated ✓", and Extract is the one to press.
        self._run_state = _NBRunState(
            self, self.run_btn, self.tr("Calibrate"), self.tr("Calibrated ✓"), run_tip,
            self.tr("Calibrated on this image. It turns back into Calibrate when you change\n"
                    "a filter setting, switch to another image or undo."))
        self._run_state.watch(self.nb_preset_combo, self.nb_center1_spin, self.nb_center2_spin,
                              self.nb_bw1_spin, self.nb_bw2_spin, self.nb_max_cal_spin,
                              self.sep_thr_spin, self.auto_sigma_chk)
        self.finished.connect(self._run_state.shutdown)

        # Grip + help: their own row, last in the controls column.
        from setiastro.saspro.shortcuts import ShortcutGrip
        self.btn_help = make_help_button("nbextract", self)
        grip_row = QHBoxLayout()
        grip_row.setContentsMargins(0, 0, 0, 0)
        grip_row.addWidget(ShortcutGrip("nbextract", self))
        grip_row.addWidget(self.btn_help, 0, Qt.AlignmentFlag.AlignRight)
        col.addLayout(grip_row)

        # ── Results: summary + every chart, after a calibration ────────
        self.results_panel = QWidget()
        rl = QVBoxLayout(self.results_panel)
        rl.setContentsMargins(0, 0, 0, 0)
        self.summary_label = QLabel("")
        self.summary_label.setWordWrap(True)
        self.summary_label.setTextFormat(Qt.TextFormat.RichText)
        self.summary_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        rl.addWidget(self.summary_label)
        self.figure = Figure(figsize=(9, 7))
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setMinimumSize(720, 560)
        rl.addWidget(self.canvas, 1)
        self.results_panel.setVisible(False)
        outer.addWidget(self.results_panel, 1)

        # ── SPCC's optical chain, never shown ──────────────────────────
        # SFCCDialog.__init__, load_settings and the curve-library refresh
        # drive these combos and save them to SPCC's own settings. NBExtract
        # has no optical chain, so they stay hidden, but filled the way SPCC
        # fills them: an empty combo would write "(None)" over SPCC's saved
        # filters on the next curve-library change.
        self._sfcc_chain = QWidget(self)
        self._sfcc_chain.hide()
        self.star_combo = QComboBox(self._sfcc_chain)
        self.star_combo.addItem(self.tr("Vega (A0V)"), userData="A0V")
        for sed in getattr(self, "sed_list", []):
            if sed.upper() == "A0V":
                continue
            self.star_combo.addItem(sed, userData=sed)
        idx_g2v = self.star_combo.findData("G2V")
        if idx_g2v >= 0:
            self.star_combo.setCurrentIndex(idx_g2v)

        def _chain_combo(items):
            cb = QComboBox(self._sfcc_chain)
            cb.addItem("(None)")
            cb.addItems(items)
            return cb

        self.sens_combo       = _chain_combo(self.sensor_list)
        _rgb_all = getattr(self, "filter_list_all", self.filter_list)    # OSC camera curves too
        self.r_filter_combo   = _chain_combo(_rgb_all)
        self.g_filter_combo   = _chain_combo(_rgb_all)
        self.b_filter_combo   = _chain_combo(_rgb_all)
        self.lp_filter_combo  = _chain_combo(self.filter_list)
        self.lp_filter_combo2 = _chain_combo(self.filter_list)

        # Factory defaults, before any remembered value lands (SFCC's settings
        # load straight after this, NBExtract's in __init__). The bandpass
        # spinners follow the filter (see _reset_to_factory); the Custom line
        # names are the user's own labels.
        self._nb_factory = snapshot_controls(self.settings_panel, exclude=(
            self.nb_center1_spin, self.nb_center2_spin,
            self.nb_bw1_spin, self.nb_bw2_spin, self.nb_custom_names_row))
        self.setMinimumSize(0, 0)       # compact until the first calibration's results

    def _wire_nb_ui(self):
        """The signals that need NBExtract's own state, which _build_ui runs before."""
        self.nb_preset_combo.currentIndexChanged.connect(self._on_preset_changed)

        # Persist on edit, not only after a successful calibration. The old
        # code saved from _calibrate() alone, so a user who set a bandwidth
        # and closed the tool lost it.
        for _sp in (self.nb_center1_spin, self.nb_center2_spin,
                    self.nb_bw1_spin, self.nb_bw2_spin):
            _sp.valueChanged.connect(self._save_current_filter_bandpass)
        self.nb_line1_name.textChanged.connect(self._save_current_filter_bandpass)
        self.nb_line2_name.textChanged.connect(self._save_current_filter_bandpass)
        # Custom names relabel the rows live; they don't change the calibration.
        self.nb_line1_name.textChanged.connect(self._refresh_line_labels)
        self.nb_line2_name.textChanged.connect(self._refresh_line_labels)
        # Remember which filter was last selected, and the star cap.
        self.nb_preset_combo.currentIndexChanged.connect(self._save_nb_settings)
        self.nb_preset_combo.currentIndexChanged.connect(self._sync_filter_hint)
        self.nb_max_cal_spin.valueChanged.connect(self._save_nb_settings)

        # A calibration belongs to its filter windows and the stars it used:
        # change either and Extract waits for the next Calibrate. Q and the
        # median match only shape the extraction, so they leave it be.
        for w in (self.nb_center1_spin, self.nb_center2_spin, self.nb_bw1_spin,
                  self.nb_bw2_spin, self.nb_max_cal_spin, self.sep_thr_spin):
            w.valueChanged.connect(self._invalidate_calibration)
        self.auto_sigma_chk.toggled.connect(self._invalidate_calibration)

        self.nb_q1_spin.valueChanged.connect(self._update_nb_adv_summary)
        self.nb_q2_spin.valueChanged.connect(self._update_nb_adv_summary)
        self.nb_adv_toggle.toggled.connect(self._toggle_nb_advanced)

        # "Extracted ✓" turns back into Extract when what shapes the
        # extraction changes, so a second Extract compares Q settings.
        self.nb_q1_spin.valueChanged.connect(self._rearm_extract)
        self.nb_q2_spin.valueChanged.connect(self._rearm_extract)
        self.nb_stretch_chk.toggled.connect(self._rearm_extract)

        self._on_preset_changed()

    def changeEvent(self, ev):
        super().changeEvent(ev)
        from setiastro.saspro.widgets.theme_colors import PALETTE_EVENTS, restyle
        if (ev.type() in PALETTE_EVENTS and getattr(self, "nb_extract_btn", None) is not None
                and not getattr(self, "_extract_done", False)):
            restyle(self.nb_extract_btn, _primary_button_sheet())

    def _set_extract_done(self, done: bool):
        """Extract after a run: a quiet "Extracted ✓" (still clickable) until
        Q, the median match or the calibration changes."""
        self._extract_done = bool(done)
        btn = self.nb_extract_btn
        if done:
            btn.setText(self.tr("Extracted ✓"))
            btn.setToolTip(self.tr(
                "The two line images are open. Change Q under Advanced and this turns\n"
                "back into Extract, to make another pair to compare. Close NBExtract\n"
                "when you're done."))
            btn.setStyleSheet("")
        else:
            btn.setText(self.tr("Extract"))
            btn.setToolTip(self.tr(
                "Split the calibrated image into two new images, one per emission line, with the "
                "Q values under Advanced. Available after Calibrate."))
            btn.setStyleSheet(_primary_button_sheet())

    def _rearm_extract(self, *_):
        if getattr(self, "_extract_done", False):
            self._set_extract_done(False)

    def _set_running(self, on: bool):
        # SFCC's covers Calibrate, Close, the settings column and the progress bar.
        super()._set_running(on)
        self.nb_reset_btn.setEnabled(not on)
        self.nb_extract_btn.setEnabled(not on and getattr(self, "_A_matrix", None) is not None)

    def _invalidate_calibration(self, *_, quiet: bool = False):
        """Drop the mixing matrix: a filter window or the star selection changed."""
        had = getattr(self, "_A_matrix", None) is not None
        self._A_matrix = None
        self._cal_doc = None
        btn = getattr(self, "nb_extract_btn", None)
        if btn is not None:
            btn.setEnabled(False)
            self._set_extract_done(False)
        if had and not quiet and not getattr(self, "_headless", False):
            self.count_label.setText(self.tr(
                "The settings changed since the calibration: Calibrate again to extract."))

    def _nb_step(self, fn):
        """Run a step with Reset disabled: the steps pump events while they
        work. Reset comes back as it was, so a step inside Calibrate leaves it
        off for the rest of the run."""
        was = self.nb_reset_btn.isEnabled()
        self.nb_reset_btn.setEnabled(False)
        try:
            return fn()
        finally:
            self.nb_reset_btn.setEnabled(was)

    def _reset_to_factory(self):
        """Every NBExtract setting back to its factory default.

        Overrides SFCCDialog's: SPCC's filter / sensor / white-reference
        choices are hidden here and are not NBExtract's to reset (they are
        shared with SPCC through its settings).

        Filter type, match-median, max stars, star detection and Q from the
        snapshot; the bandpass is the factory filter's own (not its remembered
        one) and is remembered as such, as a user edit is. Other filters'
        remembered bandpasses and the Custom line names are kept.
        """
        if not self.nb_reset_btn.isEnabled() or getattr(self, "_running", False):
            return
        restore_controls(self._nb_factory)
        lines = FILTER_PRESETS.get(self.nb_preset_combo.currentText())
        if lines and self.nb_preset_combo.currentText() != FILTER_PRESET_CUSTOM:
            l1, l2 = lines
            for spin, val in ((self.nb_center1_spin, LINE_CENTERS_NM[l1]),
                              (self.nb_center2_spin, LINE_CENTERS_NM[l2]),
                              (self.nb_bw1_spin, DEFAULT_BW_NM[l1]),
                              (self.nb_bw2_spin, DEFAULT_BW_NM[l2])):
                spin.setValue(val)
        # Q is derived from the mixing matrix: with a calibration in hand its
        # default is that auto value, before one it is 1.0 (the snapshot's).
        if self._A_matrix is not None:
            self._set_auto_q(self._A_matrix)

    # ── Preset / settings ─────────────────────────────────────────────────────

    def _on_preset_changed(self, _=None, *, restore_saved: bool = True):
        """
        Bring the widgets in line with the selected filter.

        `restore_saved` overlays this filter's remembered bandpass on top of
        the preset defaults. It is on for anything the user drives, and off
        for _apply_preset, so a headless run stays reproducible instead of
        inheriting whatever the GUI user last typed.
        """
        preset_name = self.nb_preset_combo.currentText()
        if preset_name not in FILTER_PRESETS:
            return

        is_custom = (preset_name == FILTER_PRESET_CUSTOM)
        l1_key, l2_key = FILTER_PRESETS[preset_name]

        # Show/hide custom name editors
        if hasattr(self, "nb_custom_names_row"):
            self.nb_custom_names_row.setVisible(is_custom)

        # For Custom preset the center/BW spinners are always editable;
        # for named presets they snap to the known values.
        if not is_custom:
            for sp in (self.nb_center1_spin, self.nb_center2_spin,
                       self.nb_bw1_spin, self.nb_bw2_spin):
                sp.blockSignals(True)
            self.nb_center1_spin.setValue(LINE_CENTERS_NM[l1_key])
            self.nb_center2_spin.setValue(LINE_CENTERS_NM[l2_key])
            self.nb_bw1_spin.setValue(DEFAULT_BW_NM[l1_key])
            self.nb_bw2_spin.setValue(DEFAULT_BW_NM[l2_key])
            for sp in (self.nb_center1_spin, self.nb_center2_spin,
                       self.nb_bw1_spin, self.nb_bw2_spin):
                sp.blockSignals(False)
        # Custom: leave spinners at whatever the user last set

        # Defaults first, then this filter's remembered values on top. In that
        # order a half-written entry (say bw1 saved but bw2 missing) still
        # leaves a coherent pair rather than a stale number from whichever
        # filter happened to be selected before.
        if restore_saved:
            self._restore_filter_bandpass(preset_name)

        self._refresh_line_labels()
        self._invalidate_calibration()

    def _line_names(self) -> Tuple[str, str]:
        """The two lines' labels: the preset's, or the Custom names typed in."""
        preset_name = self.nb_preset_combo.currentText()
        if preset_name == FILTER_PRESET_CUSTOM:
            return (self.nb_line1_name.text().strip() or "Line1",
                    self.nb_line2_name.text().strip() or "Line2")
        return FILTER_PRESETS.get(preset_name, ("Ha", "OIII"))

    def _refresh_line_labels(self, *_):
        n1, n2 = self._line_names()
        self.nb_line1_label.setText(n1)
        self.nb_line2_label.setText(n2)
        self.nb_q1_label.setText(self.tr("Line 1 ({0}) mixing strength Q:").format(n1))
        self.nb_q2_label.setText(self.tr("Line 2 ({0}) mixing strength Q:").format(n2))

    def _toggle_nb_advanced(self, on: bool):
        self.nb_adv_panel.setVisible(bool(on))
        self.nb_adv_toggle.setArrowType(Qt.ArrowType.DownArrow if on else Qt.ArrowType.RightArrow)
        self.nb_adv_summary.setVisible(not on)

    def _update_nb_adv_summary(self):
        q1 = float(self.nb_q1_spin.value())
        q2 = float(self.nb_q2_spin.value())
        self.nb_adv_summary.setText(f"Q\u2081 {q1:.2f}   Q\u2082 {q2:.2f}")

    def _set_auto_q(self, A: np.ndarray):
        """
        Set Q spinners from the mixing matrix using per-channel SVD analysis.
        Q₁ (line1/Ha) depends on global conditioning.
        Q₂ (line2/OIII) is additionally penalised by G/B row degeneracy —
        the most common cause of OIII over-subtraction.
        """
        k = float(np.linalg.cond(A))
        q1, q2 = auto_q_per_channel(A)

        self.nb_q1_spin.blockSignals(True)
        self.nb_q2_spin.blockSignals(True)
        self.nb_q1_spin.setValue(q1)
        self.nb_q2_spin.setValue(q2)
        self.nb_q1_spin.blockSignals(False)
        self.nb_q2_spin.blockSignals(False)

        self._update_nb_adv_summary()

        if k < 5:
            quality = self.tr("well-conditioned — channels separate cleanly")
        elif k < 15:
            quality = self.tr("moderate — some channel overlap")
        elif k < 50:
            quality = self.tr("poorly conditioned — significant channel overlap")
        else:
            quality = self.tr("very poorly conditioned — channels barely separable")
        self._nb_quality = quality          # for the results summary

        self.nb_q_auto_label.setText(self.tr(
            "Q auto-derived from matrix structure (condition number {0:.2f}, {1}).\n"
            "Q₁ = {2:.2f} ({3:.0f}% NNLS + {4:.0f}% raw R).\n"
            "Q₂ = {5:.2f} ({6:.0f}% NNLS + {7:.0f}% raw G) — "
            "penalised by G/B channel similarity in OIII column.\n"
            "Override below if needed."
        ).format(k, quality, q1, q1*100, (1-q1)*100, q2, q2*100, (1-q2)*100))

    # ── fetch_stars override ──────────────────────────────────────────────────
    def fetch_stars(self):
        self._nb_step(super().fetch_stars)
        if not getattr(self, "star_list", None):
            return

        n_gaia_xp = sum(1 for s in self.star_list if s.get("gaia_source_id") is not None)
        n_no_xp   = len(self.star_list) - n_gaia_xp

        if getattr(self, "count_label", None) is not None:
            self.count_label.setText(self.tr(
                "{0:,} stars detected  ·  {1:,} with a Gaia XP spectrum  ·  {2:,} without"
            ).format(len(self.star_list), n_gaia_xp, n_no_xp))

    def _draw_gmag_histogram(self, ax):
        """The Gaia XP stars in the field by G magnitude, and where the
        stars the calibration measured end (Max cal stars, or more when the
        fit needed them)."""
        gmags = [s["gaia_gmag"] for s in (getattr(self, "star_list", None) or [])
                 if s.get("gaia_source_id") is not None
                 and s.get("gaia_gmag") is not None]
        ax.set_xlabel("Gaia G magnitude")
        ax.set_ylabel("Count")
        if not gmags:
            ax.set_title("Gaia XP stars in the field (no G magnitudes)")
            return

        max_cal = int(getattr(self, "_nb_cal_n", 0) or self.nb_max_cal_spin.value())
        gmags_sorted = sorted(gmags)
        if len(gmags_sorted) >= max_cal:
            limiting_mag = gmags_sorted[max_cal - 1]
            mag_line = f"brightest {max_cal} stars reach G = {limiting_mag:.1f}"
        else:
            limiting_mag = gmags_sorted[-1]
            mag_line = f"all {len(gmags_sorted)} stars used — faintest G = {limiting_mag:.1f}"

        ax.hist(gmags, bins=30, color="#44cc88", edgecolor="none", alpha=0.85)
        ax.axvline(limiting_mag, color="#ffaa44", lw=1.4,
                   linestyle="--", alpha=0.85, label=f"G = {limiting_mag:.1f} cut")
        ax.legend(fontsize=8)
        ax.set_title(f"Gaia XP stars in the field (n={len(gmags):,})\n{mag_line}")
        ax.grid(axis="y", linestyle="--", alpha=0.3)

    def _draw_spectral_windows(self, ax, l1_key: str, l2_key: str):
        """The calibration stars' Gaia XP spectra under the two windows they
        are integrated over: what the center and bandwidth settings select."""
        grid = np.linspace(336.0, 1020.0, 685)          # Gaia XP's sampled range
        rows = []
        for wl, fl in (getattr(self, "_nb_plot_spectra", None) or []):
            y = np.interp(grid, wl, fl)
            peak = float(np.max(y))
            if np.isfinite(peak) and peak > 0:
                rows.append(y / peak)
        for y in rows:
            ax.plot(grid, y, color="0.55", lw=0.5, alpha=0.25)
        if rows:
            ax.plot(grid, np.median(np.vstack(rows), axis=0), color="#44cc88", lw=1.6,
                    label="median star")
        for center, bw, key, color in (
                (float(self.nb_center1_spin.value()), float(self.nb_bw1_spin.value()),
                 l1_key, "tomato"),
                (float(self.nb_center2_spin.value()), float(self.nb_bw2_spin.value()),
                 l2_key, "cornflowerblue")):
            ax.axvspan(center - bw / 2, center + bw / 2, color=color, alpha=0.35,
                       label=f"{key} {center:.1f} ± {bw / 2:.1f} nm")
            ax.axvline(center, color=color, lw=0.8)
        ax.set_xlim(grid[0], grid[-1])
        ax.set_ylim(0.0, 1.05)
        ax.set_xlabel("Wavelength (nm)")
        ax.set_ylabel("Relative flux (each star's peak = 1)")
        ax.set_title(f"Spectra of the {len(rows)} brightest calibration stars\n"
                     f"and the two filter windows")
        ax.legend(fontsize=7, loc="best")
        ax.grid(axis="x", linestyle="--", alpha=0.3)

    # ── Settings ──────────────────────────────────────────────────────────────

    def _nb_filter_key(self, preset_name: str, field: str) -> str:
        return f"{_SK_FILTERS}/{_preset_slug(preset_name)}/{field}"

    def _set_spin_quietly(self, spin, value) -> None:
        """setValue without re-triggering the save handlers."""
        try:
            spin.blockSignals(True)
            spin.setValue(float(value))
        except (TypeError, ValueError):
            pass
        finally:
            spin.blockSignals(False)

    def _save_current_filter_bandpass(self, *_args) -> None:
        """
        Remember the bandpass for the filter currently selected.

        Wired to every spinner and name edit, so a value the user types is
        kept even if they never run a calibration -- which is when the old
        code was the only thing that saved.
        """
        if getattr(self, "_nb_loading_settings", False):
            return
        name = self.nb_preset_combo.currentText()
        if not name:
            return
        try:
            s = QSettings()
            for field, spin in (("center1", self.nb_center1_spin),
                                ("center2", self.nb_center2_spin),
                                ("bw1",     self.nb_bw1_spin),
                                ("bw2",     self.nb_bw2_spin)):
                s.setValue(self._nb_filter_key(name, field),
                           float(spin.value()))
            if name == FILTER_PRESET_CUSTOM:
                s.setValue(self._nb_filter_key(name, "name1"),
                           self.nb_line1_name.text())
                s.setValue(self._nb_filter_key(name, "name2"),
                           self.nb_line2_name.text())
        except Exception as e:
            print(f"[NBExtract] could not save the bandpass for {name!r}: {e}")

    def _restore_filter_bandpass(self, preset_name: str) -> bool:
        """
        Put a filter's remembered bandpass back. True if anything was found.

        Values are collected before any are applied, so a settings store with
        one unreadable entry cannot leave the spinners half-updated.
        """
        try:
            s = QSettings()
        except Exception:
            return False

        found = []
        for field, spin in (("center1", self.nb_center1_spin),
                            ("center2", self.nb_center2_spin),
                            ("bw1",     self.nb_bw1_spin),
                            ("bw2",     self.nb_bw2_spin)):
            raw = s.value(self._nb_filter_key(preset_name, field), None)
            if raw is None:
                continue
            try:
                found.append((spin, float(raw)))
            except (TypeError, ValueError):
                pass
        if not found:
            return False
        for spin, val in found:
            self._set_spin_quietly(spin, val)

        if preset_name == FILTER_PRESET_CUSTOM:
            for field, edit in (("name1", self.nb_line1_name),
                                ("name2", self.nb_line2_name)):
                raw = s.value(self._nb_filter_key(preset_name, field), None)
                if not raw:
                    continue
                try:
                    edit.blockSignals(True)
                    edit.setText(str(raw))
                finally:
                    edit.blockSignals(False)
        return True

    def _load_nb_settings(self):
        s = QSettings()
        # Guards the save handlers: setCurrentIndex and setValue below both
        # emit, and without this the act of loading would write the values
        # straight back out -- harmless for the current filter, but it would
        # stamp the migrated numbers onto whatever got selected on the way.
        self._nb_loading_settings = True
        try:
            preset = s.value(_SK_PRESET, "Ha / OIII")
            idx = self.nb_preset_combo.findText(preset)
            if idx >= 0:
                self.nb_preset_combo.setCurrentIndex(idx)

            # setCurrentIndex only emits when the index actually CHANGES, and
            # the saved preset is usually the one already showing, so the
            # restore inside _on_preset_changed cannot be relied on here.
            name = self.nb_preset_combo.currentText()
            if not self._restore_filter_bandpass(name):
                # MIGRATION: no per-filter entry yet. Older builds kept one
                # flat set of numbers for whichever filter was last used, so
                # adopt them for this preset; from here on they are its own.
                for key, spin in (
                    (_SK_BW1,     self.nb_bw1_spin),
                    (_SK_BW2,     self.nb_bw2_spin),
                    (_SK_CENTER1, self.nb_center1_spin),
                    (_SK_CENTER2, self.nb_center2_spin),
                ):
                    val = s.value(key, None)
                    if val is not None:
                        self._set_spin_quietly(spin, val)

            max_cal = s.value(_SK_MAX_CAL, 300)
            if hasattr(self, "nb_max_cal_spin"):
                try:
                    self.nb_max_cal_spin.setValue(int(max_cal))
                except Exception:
                    pass
        finally:
            self._nb_loading_settings = False

        # Seed this filter's entry so the migrated (or default) numbers are
        # already there next session even if nothing is touched.
        self._save_current_filter_bandpass()

    def _save_nb_settings(self, *_args):
        # *_args because this is connected to nb_max_cal_spin.valueChanged,
        # which emits an int. Without it every edit of "max calibration
        # stars" raised TypeError inside the signal handler -- PyQt prints
        # the traceback and carries on, so the only visible symptom was the
        # value quietly not persisting.
        if getattr(self, "_nb_loading_settings", False):
            return
        s = QSettings()
        s.setValue(_SK_PRESET,  self.nb_preset_combo.currentText())
        s.setValue(_SK_BW1,     self.nb_bw1_spin.value())
        s.setValue(_SK_BW2,     self.nb_bw2_spin.value())
        s.setValue(_SK_CENTER1, self.nb_center1_spin.value())
        s.setValue(_SK_CENTER2, self.nb_center2_spin.value())
        s.setValue(_SK_MAX_CAL, self.nb_max_cal_spin.value()
                   if hasattr(self, "nb_max_cal_spin") else 300)
        self._save_current_filter_bandpass()

    # ── Filter type from the image ────────────────────────────────────────────

    def _nb_follow_active(self):
        """Follow the active view: each RGB image switched to sets Filter type
        from its own filter name (_detect_filter_preset). Disconnected when
        the dialog finishes or closes."""
        self._nb_detect_doc = None        # the last image read (one read per image)
        self._nb_auto_preset = None       # the preset that image named, if any
        self._nb_auto_from = ("", "")     # (text it was read from, "keyword" | "file name")
        self._nb_follow_conn = None
        mw = getattr(self, "main_win", None)
        if mw is not None and hasattr(mw, "currentDocumentChanged"):
            try:
                mw.currentDocumentChanged.connect(self._on_nb_active_changed)
                self._nb_follow_conn = True
            except Exception:
                self._nb_follow_conn = None
        self.finished.connect(self._nb_unfollow)

    def _nb_unfollow(self, *_):
        if getattr(self, "_nb_follow_conn", None):
            try:
                self.main_win.currentDocumentChanged.disconnect(self._on_nb_active_changed)
            except Exception:
                pass
        self._nb_follow_conn = None
        self._nb_detect_doc = None

    def showEvent(self, ev):
        super().showEvent(ev)
        # Headless runs never show the dialog, so their Filter type stays
        # what the preset dict (or the remembered setting) says.
        try:
            self._detect_filter_preset(self.doc_manager.get_active_document())
        except Exception:
            pass

    def _on_nb_active_changed(self, doc):
        if self.isVisible():
            self._detect_filter_preset(doc)

    def _detect_filter_preset(self, doc):
        """
        Set Filter type to the dual-band filter the image names, read the way
        the Stacking Suite's dual-band split reads a frame: the FILTER keyword,
        or the file name when the header has none (nb_filter_names).

        Once per image, so switching back to an image already read keeps a
        choice the user made for it. Views that aren't RGB are passed over
        (Extract's two line images become active as they open), and a name
        that doesn't say which filter it is leaves the dropdown as it is.
        A filter set this way isn't saved as the last one used: that stays
        the user's own pick, for the next unlabelled image.
        """
        if (getattr(self, "_headless", False) or getattr(self, "_running", False)
                or not hasattr(self, "_nb_auto_preset")):
            return
        img = getattr(doc, "image", None)
        if img is None or getattr(img, "ndim", 0) != 3 or img.shape[2] != 3:
            return
        # The same image arrives as its view's _DocProxy (view activation,
        # get_active_document) or as the ImageDocument itself (plate solve,
        # Copy Astrometry re-emit currentDocumentChanged): compare the base.
        try:
            key = object.__getattribute__(doc, "_base_doc")
        except AttributeError:
            key = doc
        if key is self._nb_detect_doc:
            return
        self._nb_detect_doc = key
        hit = dual_preset_for_document(doc)
        idx = self.nb_preset_combo.findText(hit[0]) if hit else -1
        if idx < 0:
            self._nb_auto_preset = None
            self._sync_filter_hint()
            return
        self._nb_auto_preset = hit[0]
        self._nb_auto_from = (hit[1], hit[2])
        if idx != self.nb_preset_combo.currentIndex():
            was = getattr(self, "_nb_loading_settings", False)
            self._nb_loading_settings = True      # not the user's pick: don't save it
            try:
                self.nb_preset_combo.setCurrentIndex(idx)
            finally:
                self._nb_loading_settings = was
        self._sync_filter_hint()

    def _sync_filter_hint(self, *_):
        """Say where Filter type came from while it shows what the image named."""
        lab = getattr(self, "nb_filter_hint", None)
        if lab is None:
            return
        auto = getattr(self, "_nb_auto_preset", None)
        if not auto or self.nb_preset_combo.currentText() != auto:
            lab.setVisible(False)
            return
        text, source = self._nb_auto_from
        if source == "keyword":
            shown = text if len(text) <= 32 else text[:31] + "…"
            lab.setText(self.tr("Set from the image's FILTER keyword: {0}").format(shown))
        else:
            lab.setText(self.tr("Set from the image's file name."))
        lab.setToolTip(text)
        lab.setVisible(True)

    # ── SED loading ───────────────────────────────────────────────────────────

    def _load_sed_nm(self, extname: str) -> Tuple[np.ndarray, np.ndarray]:
        for path in (self.user_custom_path, self.sasp_data_path):
            try:
                with fits.open(path, memmap=False) as hd:
                    if extname in hd:
                        d      = hd[extname].data
                        wl_raw = d["WAVELENGTH"].astype(np.float64)
                        fl     = d["FLUX"].astype(np.float64)
                        wl_ang = _ensure_angstrom(wl_raw)
                        wl_nm  = wl_ang / 10.0
                        return wl_nm, fl
            except Exception:
                continue
        raise KeyError(f"SED extension '{extname}' not found in FITS data files.")

    def _nb_redetect(self, img: np.ndarray):
        """Detect stars afresh, for an image that changed since fetch_stars.

        Background and detection skip no-data pixels (registration/warp
        borders at 0.0, non-finite pixels). Returns the radius-filtered SEP
        sources, or None after reporting why there are none."""
        import sep
        from setiastro.saspro.sfcc import _seed_sep_rng

        img_float = img.astype(np.float32) / (255.0 if img.dtype == np.uint8 else 1.0)
        base = self._make_working_base_for_sep(img_float)
        _inv = np.ascontiguousarray(
            (~np.all(np.isfinite(img_float), axis=2)) | np.all(img_float == 0.0, axis=2))
        del img_float
        gray = np.mean(np.where(np.isfinite(base), base, 0.0), axis=2).astype(np.float32)
        del base
        gray[_inv] = 0.0
        gray = np.ascontiguousarray(gray)
        bkg      = sep.Background(gray, mask=_inv)
        data_sub = gray - bkg.back()
        err      = float(bkg.globalrms)

        # With Auto on (the spin box greyed out) use the σ Auto resolved in the
        # star search (fetch_stars' waterfall, kept as _det_sigma) rather than
        # the unused spin value; without Auto, the spin value.
        auto_sigma = getattr(self, "_det_sigma", None) if self._auto_sigma_enabled() else None
        if auto_sigma is not None:
            sep_sigma = float(auto_sigma)
        else:
            sep_sigma = float(self.sep_thr_spin.value()) if hasattr(self, "sep_thr_spin") else 5.0
        _sfcc_status(self, f"NBExtract XP: image changed since the star search — "
                           f"detecting stars again (SEP {'auto ' if auto_sigma is not None else ''}"
                           f"σ={sep_sigma:.1f})…")
        QApplication.processEvents()

        _seed_sep_rng()                 # same stars every run
        sources = sep.extract(data_sub, sep_sigma, err=err, mask=_inv)
        if sources.size == 0:
            # No Auto ladder runs here: the fixes set the σ spin value.
            from setiastro.saspro.sfcc import _sigma_fix_actions
            fixes = ([] if self._headless
                     else _sigma_fix_actions(self, sep_sigma, auto_applies=False))
            if self._nb_offer(QT_TRANSLATE_NOOP("NbExtract", "No Stars Found"),
                              QT_TRANSLATE_NOOP("NbExtract", "No stars were detected in this "
                                                "image at the Star detect σ."), fixes):
                if auto_sigma is not None:
                    # the fix set the spin box: Auto off, so the retry uses it
                    self.auto_sigma_chk.setChecked(False)
                del gray, data_sub
                return self._nb_redetect(img)            # σ lowered: detect again
            return None

        r_fluxrad, _ = sep.flux_radius(
            gray, sources["x"], sources["y"],
            2.0 * sources["a"], 0.5,
            normflux=sources["flux"], subpix=5,
        )
        sources = sources[(r_fluxrad > 0.2) & (r_fluxrad <= 10)]
        if sources.size == 0:
            self._nb_abort(QT_TRANSLATE_NOOP("NbExtract", "No Stars Found"),
                           QT_TRANSLATE_NOOP("NbExtract", "None of the detected stars has a size that "
                                             "can be measured. Stars that are out of focus, trailed or "
                                             "upscaled far past their sampling are too large."))
            return None
        return sources

    # ── Calibrate mixing matrix ──────────────────────────────────────────────
    def _calibrate_mixing_matrix(self):
        if not getattr(self, "star_list", None):
            self._nb_abort(
                QT_TRANSLATE_NOOP("NbExtract", "No Stars"),
                QT_TRANSLATE_NOOP("NbExtract", "No stars to calibrate on.\n"
                "The image must be plate-solved."),
                level="warning",
            )
            return

        doc = self.doc_manager.get_active_document()
        if doc is None or doc.image is None:
            self._nb_abort(QT_TRANSLATE_NOOP("NbExtract", "Error"), QT_TRANSLATE_NOOP("NbExtract", "No active document."))
            return

        img = doc.image
        if img.ndim != 3 or img.shape[2] != 3:
            self._nb_abort(QT_TRANSLATE_NOOP("NbExtract", "Error"), QT_TRANSLATE_NOOP("NbExtract", "Active document must be RGB (3 channels)."))
            return

        center1_nm  = float(self.nb_center1_spin.value())
        center2_nm  = float(self.nb_center2_spin.value())
        bw1_nm      = float(self.nb_bw1_spin.value())
        bw2_nm      = float(self.nb_bw2_spin.value())
        preset_name = self.nb_preset_combo.currentText()
        l1_key, l2_key = FILTER_PRESETS.get(preset_name, ("Ha", "OIII"))
        if preset_name == FILTER_PRESET_CUSTOM:
            l1_key = self.nb_line1_name.text().strip() or "Line1"
            l2_key = self.nb_line2_name.text().strip() or "Line2"

        def _img_float():
            # Full-frame float copy: only the stellar-flux fallback needs one.
            return img.astype(np.float32) / (255.0 if img.dtype == np.uint8 else 1.0)

        # ── Stars: the ones Step 1 found in this image ────────────────────
        # Step 2 used to detect them all over again, at the σ spin value on
        # a no-data-masked background: on a 99 Mpx IC 1805 master that pass
        # took 33 minutes at σ=5 (SEP deblending the nebula), against 15 s
        # for Step 1's own. Only an image that changed since Step 1 is
        # detected again, exactly as before.
        det = getattr(self, "_det_sources", None)
        reuse = (det is not None and len(det) == len(self.star_list)
                 and _same_pixels(img, getattr(self, "_det_image", None)))
        if reuse:
            sources = det
            _sfcc_status(self,
                f"NBExtract XP: measuring the stars found "
                f"({sources.size:,})…")
        else:
            sources = self._nb_redetect(img)
            if sources is None:
                return
            _sfcc_status(self,
                f"NBExtract XP: {sources.size:,} sources detected — "
                f"matching to Gaia XP catalog…")
        QApplication.processEvents()

        # ── Load Gaia bulk library ─────────────────────────────────────────
        lib = None
        try:
            from setiastro.saspro.gaia_database import get_library
            lib = get_library()
            if not lib.installed_bands():
                lib = None
        except Exception:
            lib = None

        if lib is None:
            from setiastro.saspro.sfcc import _gaia_library_action
            act = None if self._headless else _gaia_library_action(self)
            self._nb_offer(QT_TRANSLATE_NOOP("NbExtract", "No Gaia Library"),
                QT_TRANSLATE_NOOP("NbExtract", "NBExtract calibrates on Gaia XP spectra, and no "
                                  "Gaia XP library is installed. The Ultra-Bright or Bright "
                                  "group is enough to start."),
                [act] if act is not None else [])
            return

        # ── Match star_list XP stars to SEP detections ────────────────────
        # Only keep stars with a gaia_source_id that are re-detected by SEP.
        # Sorted by SEP flux below: the brightest are measured first.
        candidates = []
        for i_star, star in enumerate(self.star_list):
            sid = star.get("gaia_source_id")
            if sid is None:
                continue

            if reuse:
                j = i_star                    # star i is Step 1's source i
            else:
                dx = sources["x"] - star["x"]
                dy = sources["y"] - star["y"]
                j  = int(np.argmin(dx * dx + dy * dy))
                if (dx[j] ** 2 + dy[j] ** 2) >= 9.0:
                    continue   # not re-detected at this SEP threshold — skip

            candidates.append({
                "star":      star,
                "src_flux":  float(sources["flux"][j]),
                "src_index": j,
                "a":         float(sources["a"][j]),
                "x":         float(sources["x"][j]),
                "y":         float(sources["y"][j]),
            })

        n_matched = len(candidates)
        _sfcc_status(self,
            f"NBExtract XP: {n_matched:,} Gaia XP stars re-detected by SEP — "
            f"measuring the brightest for calibration…")
        QApplication.processEvents()

        if n_matched == 0:
            fixes = [] if self._headless else self._nb_more_stars_actions(best_role="recommended")
            choice = self._nb_offer(QT_TRANSLATE_NOOP("NbExtract", "No XP Stars Detected"),
                QT_TRANSLATE_NOOP("NbExtract", "None of the stars detected in this image has a "
                                  "Gaia XP spectrum in the installed Gaia library."),
                fixes, level="warning")
            if choice in ("sigma_auto", "sigma_set"):
                return self._nb_retry_calibration()      # σ changed: find the stars again
            return

        # Brightest first: the cleanest photometry and the best XP spectra.
        candidates.sort(key=lambda c: c["src_flux"], reverse=True)
        MAX_CAL_STARS = int(self.nb_max_cal_spin.value()) \
                        if hasattr(self, "nb_max_cal_spin") else 300

        # ── Aperture photometry + spectrum integration ─────────────────────
        # Max cal stars is where the calibration starts. When the fit isn't
        # settled with that many (fit_stability: another draw of as many
        # stars would move a cross-talk entry by more than
        # STABLE_CROSSTALK_SD), the next brightest are measured too, doubling
        # the count, until it is or the field runs out. An unsettled leak is
        # what over-subtracts one line from the other: dark Ha shapes in the
        # OIII.
        star_records  = []
        n_no_spectrum = 0
        n_xp_used     = 0
        n_saturated   = 0
        plot_spectra  = []      # the brightest few, for the spectra chart
        peak_ref      = None    # per channel: the brightest cores, the saturation level
        ap_r          = None    # one aperture radius for every star

        def _measure(batch):
            nonlocal n_no_spectrum, n_xp_used, n_saturated, peak_ref, ap_r
            if not batch:
                return
            if ap_r is None:
                # One radius for all: the PSF is the same for a faint star as
                # for a bright one, so every star then loses the same share
                # of its light outside the aperture in each channel, and the
                # matrix rows absorb it. A radius from each star's own SEP
                # size (measured above the detection threshold, so smaller
                # for fainter stars) loses a share that changes with
                # brightness and with colour: with all the stars of a field
                # in, it tilted the fit.
                a_med = float(np.median([c["a"] for c in batch]))
                ap_r = float(np.clip(2.5 * a_med, 3.0, 12.0))
            radii = [ap_r] * len(batch)
            sums, invalid, peaks, flat = star_aperture_photometry(
                img, [c["x"] for c in batch], [c["y"] for c in batch], radii)
            if peak_ref is None:
                # The first batch holds the brightest stars: their highest
                # cores stand for the level the frame saturates at.
                ok_pk = (~invalid) & np.all(np.isfinite(peaks), axis=1)
                if np.any(ok_pk):
                    peak_ref = peaks[ok_pk].max(axis=0)

            for k, cand in enumerate(batch):
                star = cand["star"]
                sid  = star.get("gaia_source_id")

                # Skip stars whose aperture box touches no-data (warp border / NaN).
                if invalid[k]:
                    continue

                # Saturated, or nearly: a core at the brightest cores' level in
                # any channel, or a flat-topped one. Its sums fall short of the
                # star's flux by a different share in each channel, and a few
                # such stars were enough to tilt the matrix.
                if flat[k] or (peak_ref is not None and np.all(np.isfinite(peaks[k]))
                               and bool(np.any(peaks[k] >= 0.95 * peak_ref))):
                    n_saturated += 1
                    continue

                Rm, Gm, Bm = (float(v) for v in sums[k])
                if not (np.isfinite(Rm) and np.isfinite(Gm) and np.isfinite(Bm)):
                    continue
                if Rm <= 0 or Gm <= 0 or Bm <= 0:
                    continue

                # The XP spectrum as it is: calibrated flux, the star's
                # brightness included, as in the measured R, G, B. (Scaled to
                # unit total flux, only the measured side carried the
                # brightness, and the fit wandered with the star count: 300
                # and 500 stars gave G 34 % and 10 % Ha on one image.)
                try:
                    spec = lib.get_spectrum(int(sid))
                    if spec is None:
                        n_no_spectrum += 1
                        continue
                    wl_nm = np.asarray(spec.wavelengths, dtype=np.float64)
                    fl    = np.asarray(spec.flux,        dtype=np.float64)
                    total = float(_trapz(fl, wl_nm))
                    if not total > 0:
                        n_no_spectrum += 1
                        continue
                except Exception as e:
                    print(f"[NBExtract XP] spectrum load failed for {sid}: {e}")
                    n_no_spectrum += 1
                    continue

                S1 = integrate_sed_over_window(wl_nm, fl, center1_nm, bw1_nm)
                S2 = integrate_sed_over_window(wl_nm, fl, center2_nm, bw2_nm)
                if not (S1 > 0.0 and S2 > 0.0):
                    n_no_spectrum += 1
                    continue

                n_xp_used += 1
                if len(plot_spectra) < 80:
                    plot_spectra.append((wl_nm, fl))
                star_records.append({
                    "template": f"GaiaXP_{sid}",
                    "x":       cand["x"],
                    "y":       cand["y"],
                    "R_meas":  Rm,
                    "G_meas":  Gm,
                    "B_meas":  Bm,
                    "S_line1": S1,
                    "S_line2": S2,
                    "xp_total": total,
                })

        A = None
        n_clipped_used = 0
        spread = float("inf")
        n_measured = 0
        n_target = min(MAX_CAL_STARS, n_matched)
        while True:
            _sfcc_status(self,
                f"NBExtract XP: integrating spectra for the {n_target:,} brightest stars "
                f"over {l1_key} ({center1_nm:.2f} nm ± {bw1_nm/2:.1f}) "
                f"and {l2_key} ({center2_nm:.2f} nm ± {bw2_nm/2:.1f})…")
            QApplication.processEvents()
            _measure(candidates[n_measured:n_target])
            n_measured = n_target
            if len(star_records) >= 6:
                _sfcc_status(self,
                    f"NBExtract XP: fitting {l1_key}/{l2_key} mixing matrix "
                    f"from {len(star_records)} Gaia XP stars…")
                QApplication.processEvents()
                A, n_clipped_used = fit_mixing_matrix(star_records)
                spread = fit_stability(star_records) if A is not None else float("inf")
                if spread <= STABLE_CROSSTALK_SD:
                    break
            if n_measured >= n_matched:
                break
            n_target = min(n_matched, 2 * n_measured)
            if A is None:
                print(f"[NBExtract] No fit from {len(star_records)} usable stars; "
                      f"measuring the {n_target:,} brightest")
            else:
                print(f"[NBExtract] Fit not settled with {len(star_records)} stars "
                      f"(cross-talk ±{100 * spread:.1f} %); measuring the {n_target:,} brightest")
        self._nb_cal_n = n_measured
        self._nb_cal_spread = spread

        # Window fluxes in units of the median calibration star's whole XP
        # flux: the median star gets the S it had when each spectrum was
        # scaled to unit total, so A keeps the numbers it always had (the
        # Stacking Suite's per-frame Q-blend mixes NNLS and raw on that
        # scale). One constant for every star, so the fit is unchanged:
        # R = A S = (A C)(S / C).
        if A is not None and star_records:
            C = float(np.median([r["xp_total"] for r in star_records]))
            if np.isfinite(C) and C > 0:
                for r in star_records:
                    r["S_line1"] = r["S_line1"] / C
                    r["S_line2"] = r["S_line2"] / C
                A = A * C

        n_used = len(star_records)
        _sfcc_status(self,
            f"NBExtract XP: {n_used} calibration stars ready  ·  "
            f"{n_xp_used} XP spectra integrated  ·  "
            f"{n_no_spectrum} spectra missing from library  ·  "
            f"{n_saturated} saturated skipped")
        QApplication.processEvents()

        if n_used < 6:
            choice = self._nb_confirm_fallback(
                self.tr("Too Few Stars — Use Fallback?"),
                self.tr("Only {0} Gaia XP calibration stars found (need ≥ 6 for NNLS).\n\n"
                "  {1:,} XP stars re-detected by SEP\n"
                "  {2} XP spectra successfully integrated\n"
                "  {3} spectra missing from local library").format(
                    n_used, n_matched, n_xp_used, n_no_spectrum),
                extra=[] if self._headless else self._nb_more_stars_actions(best_role="advanced"),
            )
            if choice in ("sigma_auto", "sigma_set"):
                return self._nb_retry_calibration()      # σ changed: find the stars again
            if choice != "fallback":
                return                                   # cancelled, or the Gaia Library opened
            self._run_wb_fallback(doc, _img_float(), l1_key, l2_key)
            return

        # ── Mixing matrix (fitted above) ──────────────────────────────────
        if A is None:
            if self._nb_confirm_fallback(
                self.tr("Matrix Fit Failed — Use Fallback?"),
                self.tr("Could not fit the NNLS mixing matrix.\n\n"
                "Common causes:\n"
                "  • Image is a synthetic palette (e.g. HOO where G=B=OIII exactly)\n"
                "  • Too few spectrally diverse stars survived sigma clipping."),
            ) != "fallback":
                return
            self._run_wb_fallback(doc, _img_float(), l1_key, l2_key)
            return

        self._A_matrix        = A
        self._fallback_mode   = False
        self._nb_star_records = star_records
        if not self._headless:
            # The window remembers what it calibrated with. A headless run (a
            # script, bundle step, the Stacking Suite's per-sub calibration or
            # the command line) must not change what the window opens with.
            self._save_nb_settings()

        k = float(np.linalg.cond(A))

        if spread <= STABLE_CROSSTALK_SD:
            settled = f"cross-talk settled to ±{100 * spread:.1f} %"
        elif np.isfinite(spread):     # every matched XP star is in and it still moves
            settled = f"cross-talk ±{100 * spread:.1f} % (not settled: no more XP stars)"
        else:
            settled = "cross-talk not measured"
        _sfcc_status(self,
            f"NBExtract XP: matrix fitted — condition number {k:.2f}  ·  "
            f"{n_clipped_used}/{n_used} stars used  ·  {settled}  ·  auto-deriving Q values…")
        QApplication.processEvents()

        self._set_auto_q(A)
        self._nb_plot_spectra = plot_spectra
        if not self._headless:
            self._plot_calibration_diagnostics(star_records, A, l1_key, l2_key)

        warn_text, warn_severity = condition_number_warning(A)

        q1_val = float(self.nb_q1_spin.value())
        q2_val = float(self.nb_q2_spin.value())

        # For the results summary Calibrate shows beside the charts
        self._nb_cal_stats = {
            "A": A, "l1": l1_key, "l2": l2_key, "k": k,
            "n_used": n_clipped_used, "n_matched": n_matched,
            "n_clipped": n_used - n_clipped_used,
            "q1": q1_val, "q2": q2_val,
            "warn": warn_text, "severity": warn_severity,
        }

        if warn_severity == "severe":
            from setiastro.saspro.widgets.action_prompt import Action
            if self._nb_confirm_fallback(
                self.tr("Poor Channel Separation — Use Fallback?"),
                self.tr("Condition number is {0:.1f} — noise would be amplified "
                "~{1:.0f}× by the NNLS inversion.\n\n"
                "At this level the extracted channels will be dominated by amplified "
                "noise rather than real emission signal.").format(k, k**2),
                keep=Action("keep", self.tr("Keep the Gaia XP Matrix"), "risky",
                            self.tr("Extracts with this matrix anyway: the channels will be "
                                    "mostly amplified noise.")),
            ) == "fallback":
                self.nb_extract_btn.setEnabled(False)
                self._run_wb_fallback(doc, _img_float(), l1_key, l2_key)
                return
            self.nb_extract_btn.setEnabled(True)
        else:
            self.nb_extract_btn.setEnabled(True)

        _sfcc_status(self,
            f"NBExtract XP calibration complete — {n_clipped_used} stars  ·  "
            f"condition number {k:.2f}  ·  Q₁={q1_val:.2f}  Q₂={q2_val:.2f}  ·  "
            f"ready to extract")

    def _plot_calibration_diagnostics(
        self,
        star_records: List[Dict],
        A: np.ndarray,
        l1_key: str,
        l2_key: str,
    ):
        """
        The four calibration charts, shown beside the settings by Calibrate:

        Top left — Channel sensitivity bar chart.
            Shows what percentage of each channel's response comes from
            line1 vs line2.  Directly answers "what did my filter actually do."

        Top right — Fractional residual histogram.
            Distribution of (measured - predicted) / predicted across all
            stars and channels.  Tight peak near zero = good calibration.
            Wide or offset distribution = suspect stars or gradient issues.

        Bottom left — the Gaia XP stars in the field by G magnitude, and
            where the Max cal stars cap cuts in.

        Bottom right — the brightest calibration stars' spectra under the
            two filter windows they are integrated over.
        """
        _force_mpl_no_tex()
        self.figure.clf()

        # ── Top left: normalized channel sensitivity ────────────────────────
        # Each line is normalized to its own maximum so the plot shows
        # *relative* sensitivity — which channel dominates each line and
        # how much bleeds into the others.  Absolute cross-talk percentages
        # are shown in the summary above; this graph shows the shape.
        ax_bar = self.figure.add_subplot(2, 2, 1)

        # Raw absolute sensitivity per channel per line
        def _abs_sensitivity(col):
            """Absolute sensitivity of each RGB channel for line `col`."""
            vals = np.array([float(A[r, col]) for r in range(3)])
            total = vals.sum()
            return (100.0 * vals / total) if total > 0 else vals

        abs1 = _abs_sensitivity(0)   # line1 (Ha/SII) per-channel %
        abs2 = _abs_sensitivity(1)   # line2 (OIII/Hβ) per-channel %

        # Normalize each line to its own maximum channel
        max1 = float(abs1.max()) if abs1.max() > 0 else 1.0
        max2 = float(abs2.max()) if abs2.max() > 0 else 1.0
        norm1 = abs1 / max1   # peaks at 1.0
        norm2 = abs2 / max2   # peaks at 1.0

        ch_labels = ("R", "G", "B")
        x = np.arange(3)
        width = 0.35

        bars1 = ax_bar.bar(x - width / 2, norm1, width,
                           label=l1_key, color="tomato", edgecolor="none")
        bars2 = ax_bar.bar(x + width / 2, norm2, width,
                           label=l2_key, color="cornflowerblue", edgecolor="none")

        # Annotate each bar with the absolute percentage so the exact number
        # is still readable without needing to read the matrix label
        for bar, abs_val in zip(list(bars1), abs1):
            h = bar.get_height()
            if h > 0.02:
                ax_bar.text(
                    bar.get_x() + bar.get_width() / 2, h + 0.02,
                    f"{abs_val:.0f}%", ha="center", va="bottom", fontsize=7,
                )
        for bar, abs_val in zip(list(bars2), abs2):
            h = bar.get_height()
            if h > 0.02:
                ax_bar.text(
                    bar.get_x() + bar.get_width() / 2, h + 0.02,
                    f"{abs_val:.0f}%", ha="center", va="bottom", fontsize=7,
                )

        ax_bar.set_xticks(x)
        ax_bar.set_xticklabels(ch_labels)
        ax_bar.set_ylabel("Relative sensitivity (normalized to peak)")
        ax_bar.set_title("Filter channel sensitivity")
        ax_bar.set_ylim(0, 1.22)
        ax_bar.axhline(1.0, color="white", lw=0.6, linestyle="--", alpha=0.4)
        ax_bar.legend(fontsize=8)
        ax_bar.grid(axis="y", linestyle="--", alpha=0.3)

        # ── Top right: fractional residual histogram ──────────────────────
        ax_res = self.figure.add_subplot(2, 2, 2)

        S1   = np.array([s["S_line1"] for s in star_records])
        S2   = np.array([s["S_line2"] for s in star_records])
        X    = np.column_stack([S1, S2])
        pred = X @ A.T   # (N, 3)

        meas = np.column_stack([
            [s["R_meas"] for s in star_records],
            [s["G_meas"] for s in star_records],
            [s["B_meas"] for s in star_records],
        ])

        with np.errstate(divide="ignore", invalid="ignore"):
            frac_res = np.where(pred > 0, (meas - pred) / pred, np.nan)

        residuals = frac_res[np.isfinite(frac_res)].ravel()

        if len(residuals) > 0:
            median_res = float(np.median(residuals))
            std_res    = float(np.std(residuals))

            # Set display range to ±3σ around the median, uncapped —
            # outliers show as a natural tail rather than piling at a boundary
            lo = median_res - 3.0 * std_res
            hi = median_res + 3.0 * std_res
            n_outliers = int(np.sum((residuals < lo) | (residuals > hi)))

            ax_res.hist(residuals, bins=40, range=(lo, hi),
                        color="steelblue", edgecolor="none", alpha=0.8)
            ax_res.axvline(0, color="white", lw=1.2, linestyle="--", alpha=0.7)
            ax_res.axvline(median_res, color="tomato", lw=1.0,
                           linestyle="--", alpha=0.8, label=f"median {median_res:+.2f}")
            ax_res.legend(fontsize=7)

            title = f"Fit residuals  (σ={std_res:.2f}"
            if n_outliers > 0:
                title += f",  {n_outliers} beyond ±3σ"
            title += ")"
            ax_res.set_title(title, fontsize=9)
        else:
            ax_res.set_title("Fit residuals (no data)")

        ax_res.set_xlabel("(measured − predicted) / predicted")
        ax_res.set_ylabel("Star count")
        ax_res.grid(axis="y", linestyle="--", alpha=0.3)

        # ── Bottom: the stars available, and their spectra ────────────────
        self._draw_gmag_histogram(self.figure.add_subplot(2, 2, 3))
        self._draw_spectral_windows(self.figure.add_subplot(2, 2, 4), l1_key, l2_key)

        self.figure.suptitle(
            f"NBExtract calibration  —  {l1_key} / {l2_key}  "
            f"({len(star_records)} stars)",
            fontsize=10,
        )
        # The results panel may still be hidden or about to grow: lay the
        # charts out again on every draw (_show_results draws them).
        _relayout_on_draw(self.figure, rect=(0, 0, 1, 0.96))

    # ── WB fallback ───────────────────────────────────────────────────────────

    def _run_wb_fallback(self, doc, img_float: np.ndarray, l1_key: str, l2_key: str):
        from setiastro.saspro.imageops.starbasedwhitebalance import (
            apply_star_based_white_balance,
        )

        _sfcc_status(self, "NBExtract fallback: applying stellar flux color mixing…")
        QApplication.processEvents()

        # Auto on: the σ Auto resolved in the star search, as _nb_redetect does
        auto_sigma = getattr(self, "_det_sigma", None) if self._auto_sigma_enabled() else None
        if auto_sigma is not None:
            sep_sigma = float(auto_sigma)
        else:
            sep_sigma = float(self.sep_thr_spin.value()) if hasattr(self, "sep_thr_spin") else 5.0

        try:
            balanced, star_count, _overlay = apply_star_based_white_balance(
                img_float,
                threshold=sep_sigma,
                autostretch=False,
                with_overlay=False,      # the overlay is discarded here
                reuse_cached_sources=False,
                return_star_colors=False,
                use_color_matrix=True,
            )
        except Exception as e:
            print(f"[NBExtract] WB fallback failed ({e}), using raw channel split.")
            balanced = img_float
            star_count = 0

        # Pick channels by wavelength: <520nm→blue, >600nm→red, else green
        def _wl_to_channel(center_nm: float) -> int:
            if center_nm < 520.0: return 2
            elif center_nm > 600.0: return 0
            else: return 1
        fb_ch1 = _wl_to_channel(float(self.nb_center1_spin.value()))
        fb_ch2 = _wl_to_channel(float(self.nb_center2_spin.value()))
        line1_img = balanced[..., fb_ch1].copy()
        line2_img = balanced[..., fb_ch2].copy()

        if self.nb_stretch_chk.isChecked():
            try:
                median_1 = float(np.nanmedian(img_float[..., fb_ch1]))
                median_2 = float(np.nanmedian(img_float[..., fb_ch2]))
                # Same gain-only match as the NNLS path, so one checkbox means
                # one thing. Here the colour-corrected channel is already near
                # the source scale, so the gain comes out close to 1.
                if median_1 > 1e-6:
                    line1_img = match_median_linear(
                        line1_img, median_1, where="fallback line1")
                if median_2 > 1e-6:
                    line2_img = match_median_linear(
                        line2_img, median_2, where="fallback line2")
            except Exception as e:
                print(f"[NBExtract] WB fallback median match failed: {e}")

        def _linear_scale_to_unity(ch: np.ndarray) -> np.ndarray:
            ch = np.maximum(np.asarray(ch, dtype=np.float32), 0.0)
            mx = float(ch.max())
            return ch / mx if mx > 1.0 else ch

        line1_img = _linear_scale_to_unity(line1_img)
        line2_img = _linear_scale_to_unity(line2_img)

        preset_name = self.nb_preset_combo.currentText()
        l1_key = self.nb_line1_name.text().strip() or "Line1" if preset_name == FILTER_PRESET_CUSTOM else l1_key
        l2_key = self.nb_line2_name.text().strip() or "Line2" if preset_name == FILTER_PRESET_CUSTOM else l2_key
        meta_base   = dict(doc.metadata or {})

        meta1 = {**meta_base, "NBExtract_line": l1_key, "NBExtract_preset": preset_name,
                 "NBExtract_center_nm": float(self.nb_center1_spin.value()),
                 "NBExtract_bw_nm": float(self.nb_bw1_spin.value()),
                 "NBExtract_method": "wb_fallback", "NBExtract_wb_stars": int(star_count)}
        meta2 = {**meta_base, "NBExtract_line": l2_key, "NBExtract_preset": preset_name,
                 "NBExtract_center_nm": float(self.nb_center2_spin.value()),
                 "NBExtract_bw_nm": float(self.nb_bw2_spin.value()),
                 "NBExtract_method": "wb_fallback", "NBExtract_wb_stars": int(star_count)}

        d1 = self._push_new_document(line1_img, meta1, f"{l1_key} (NBExtract)")
        d2 = self._push_new_document(line2_img, meta2, f"{l2_key} (NBExtract)")
        self._last_output_docs = [d for d in (d1, d2) if d is not None]
        self.nb_extract_btn.setEnabled(False)

        # No completion box: the user chose the fallback in the prompt before
        # this, and Calibrate says what it made in the status line.
        _sfcc_status(self,
            f"NBExtract color mixing fallback complete — '{l1_key}' and '{l2_key}' "
            f"created from {star_count} stars.")
        return list(self._last_output_docs)

    # ── Headless entry / preset plumbing ──────────────────────────

    def _nb_abort(self, title: str, text: str, level: str = "critical"):
        """Headless → raise NBExtractError; interactive → show a message box."""
        # title/text arrive as untranslated English (QT_TRANSLATE_NOOP at the
        # call site) so the headless NBExtractError stays English; only the
        # message box is translated.
        if self._headless:
            raise NBExtractError(text)
        title = _tr(title)
        text = _tr(text)
        if level == "warning":
            QMessageBox.warning(self, title, text)
        else:
            QMessageBox.critical(self, title, text)

    def _nb_confirm_fallback(self, title: str, text: str, *, extra=(), keep=None):
        """Whether to run the stellar-flux WB fallback: "fallback", or the key
        of what was picked instead (one of `extra`, or `keep`), or None.

        Interactive: the choices as buttons (widgets/action_prompt.py), the
        fallback first and the default, as the old Yes was. `extra` are other
        fixes (Actions); `keep` is the button for what the old No did, when No
        went on with something. Headless: no prompt — obey self._allow_fallback.
        """
        if self._headless:
            return "fallback" if self._allow_fallback else None
        from setiastro.saspro.widgets.action_prompt import Action, ask_action
        actions = [Action("fallback", self.tr("Use the Fallback"), "recommended",
                          self.tr("White-balances on the stars, then takes each line from "
                                  "the color channel its wavelength falls in. Less exact than "
                                  "a Gaia XP calibration; makes the two images now."))]
        actions += list(extra)
        if keep is not None:
            actions.append(keep)
        return ask_action(self, title, text, actions, icon="question")

    def _nb_offer(self, title: str, text: str, actions, level: str = "critical"):
        """_nb_abort, with the fixes in `actions` as buttons
        (widgets/action_prompt.py): the picked one's key, or None. Headless
        runs, and no actions, report through _nb_abort as before."""
        if self._headless or not actions:
            self._nb_abort(title, text, level=level)
            return None
        from setiastro.saspro.widgets.action_prompt import ask_action
        return ask_action(self, _tr(title), _tr(text), actions)

    def _nb_more_stars_actions(self, best_role: str = "recommended") -> list:
        """Ways to more Gaia XP calibration stars, as buttons: a looser star
        detection when Auto σ is off, and more Gaia XP library groups."""
        from setiastro.saspro.sfcc import _gaia_library_action, _sigma_fix_actions
        sigma = float(self.sep_thr_spin.value()) if hasattr(self, "sep_thr_spin") else 5.0
        out = _sigma_fix_actions(self, sigma, best_role=best_role)
        lib = _gaia_library_action(self, role="advanced" if out else best_role)
        if lib is not None:
            out.append(lib)
        return out

    def _nb_retry_calibration(self):
        """Calibrate's steps again, after a prompt inside them changed the
        star detection σ: find the stars, then fit the matrix."""
        self.star_list = []
        self.fetch_stars()
        if self.star_list:
            self._calibrate_mixing_matrix()

    def _apply_preset(self, preset: dict):
        """Push a preset dict onto the dialog widgets (used by headless runs).

        Nothing here is saved as the window's own setting: a script, bundle
        step or command-line run must not change what the window opens with
        next time (SPCC and SSSC keep the same rule). Each control saves itself
        on change, so the save hooks are held off while the preset goes on.
        """
        was_loading = getattr(self, "_nb_loading_settings", False)
        self._nb_loading_settings = True
        sig = getattr(self, "sep_thr_spin", None)
        sig_blocked = sig.blockSignals(True) if sig is not None else None
        try:
            self._apply_preset_values(preset)
        finally:
            self._nb_loading_settings = was_loading
            if sig is not None:
                sig.blockSignals(sig_blocked)

    def _apply_preset_values(self, preset: dict):
        name = preset.get("preset", preset.get("filter"))
        if name:
            idx = self.nb_preset_combo.findText(str(name))
            if idx < 0:
                raise NBExtractError(
                    f"Unknown filter preset {name!r}. "
                    f"Options: {list(FILTER_PRESETS.keys())}"
                )
            self.nb_preset_combo.setCurrentIndex(idx)
        # Force a consistent widget state for the (possibly unchanged)
        # selection. restore_saved=False on purpose: a scripted run asking for
        # "Ha / OIII" should get the documented preset, not whatever bandwidth
        # the GUI user last typed into that dropdown entry. Anything the
        # preset dict specifies is applied below and still wins.
        self._on_preset_changed(restore_saved=False)

        if self.nb_preset_combo.currentText() == FILTER_PRESET_CUSTOM:
            if preset.get("line1_name"):
                self.nb_line1_name.setText(str(preset["line1_name"]))
            if preset.get("line2_name"):
                self.nb_line2_name.setText(str(preset["line2_name"]))
        # Centres and bandwidths win for every filter, not only Custom: a 3 nm
        # Ha / OIII filter is still "Ha / OIII", and the window keeps a
        # bandpass per filter for the same reason. (Custom-only before, so a
        # bw1_nm given with a named filter was silently dropped.)
        for key, spin in (
            ("center1_nm", self.nb_center1_spin),
            ("center2_nm", self.nb_center2_spin),
            ("bw1_nm",     self.nb_bw1_spin),
            ("bw2_nm",     self.nb_bw2_spin),
        ):
            if preset.get(key) is not None:
                spin.setValue(float(preset[key]))

        if preset.get("max_cal_stars") is not None and hasattr(self, "nb_max_cal_spin"):
            self.nb_max_cal_spin.setValue(int(preset["max_cal_stars"]))
        if preset.get("sep_sigma") is not None and hasattr(self, "sep_thr_spin"):
            # A QSpinBox: PyQt6 refuses a float, and the command table's
            # default (5.0) made every ctx.run_command('nbextract') raise here.
            self.sep_thr_spin.setValue(int(round(float(preset["sep_sigma"]))))
        if preset.get("stretch") is not None and hasattr(self, "nb_stretch_chk"):
            self.nb_stretch_chk.setChecked(bool(preset["stretch"]))

    def calibrate_only(self, *, doc=None, preset: Optional[dict] = None):
        """
        Headless Fetch -> Calibrate ONLY (no channel extraction, no new documents).

        Returns (A, star_records, cond):
            A            : (3, 2) mixing matrix
            star_records : raw per-star photometry dicts (R/G/B_meas + S_line1/2),
                           ready to be pooled across subs by the caller
            cond         : float(cond(A))

        The resolved target (doc, else doc_manager.get_active_document()) MUST be a
        plate-solved RGB image. Batch callers typically wrap doc_manager in a shim
        whose get_active_document() returns `doc`.

        Raises NBExtractError on any condition that would normally pop a modal.
        """
        preset = dict(preset or {})
        self._headless = True
        self._allow_fallback = False
        try:
            dm = self.doc_manager
            target = doc if doc is not None else (
                dm.get_active_document() if dm is not None else None
            )
            if target is None or getattr(target, "image", None) is None:
                raise NBExtractError("No document to calibrate NBExtract on.")
            img = target.image
            if img.ndim != 3 or img.shape[2] != 3:
                raise NBExtractError(
                    "NBExtract calibration requires an RGB (3-channel) image."
                )

            self._apply_preset(preset)

            # Always refetch so the star_list matches THIS document, even if the
            # dialog instance is reused across several subs.
            self.star_list = []
            self.fetch_stars()
            if not getattr(self, "star_list", None):
                raise NBExtractError(
                    "Star fetch returned no stars. The image must be plate-solved "
                    "(valid WCS) and lie within Gaia/SIMBAD catalog coverage."
                )

            self._calibrate_mixing_matrix()
            if self._A_matrix is None:
                raise NBExtractError(
                    "Calibration produced no mixing matrix (too few Gaia XP stars, "
                    "or the NNLS fit failed)."
                )
            A = np.asarray(self._A_matrix, dtype=np.float64).copy()
            recs = [dict(r) for r in (self._nb_star_records or [])]
            return A, recs, float(np.linalg.cond(A))
        finally:
            self._headless = False

    def run_headless(self, *, doc=None, preset: Optional[dict] = None):
        """
        Run the full NBExtract pipeline (Fetch → Calibrate → Extract) with no
        user interaction, on the active document.  Returns the list of newly
        created ImageDocuments (line1, line2).

        Raises NBExtractError on any condition that would normally pop a modal
        dialog (no stars, too few calibration stars, ill-conditioned matrix,
        wrong image type, …).

        Recognised preset keys:
            preset / filter   : "Ha / OIII" | "SII / OIII" | "SII / Hβ" | "Custom"
            line1_name/line2_name, center1_nm/center2_nm, bw1_nm/bw2_nm  (Custom)
            max_cal_stars     : int   (default 300)
            sep_sigma         : float (SEP detection threshold, default 5.0)
            stretch           : bool  (match output median to source, default True)
            q1 / q2           : float in [0,1] — override the auto-derived Q blend
            allow_fallback    : bool  — permit the stellar-flux WB fallback when
                                the XP calibration cannot be fitted (default False)
        """
        preset = dict(preset or {})
        self._headless = True
        self._allow_fallback = bool(preset.get("allow_fallback", False))
        self._last_output_docs = []
        try:
            dm = self.doc_manager
            active = dm.get_active_document() if dm is not None else None
            if doc is not None and active is not None and doc is not active:
                same_img = getattr(doc, "image", None) is getattr(active, "image", None)
                if not same_img:
                    raise NBExtractError(
                        "NBExtract (headless) operates on the active document, but a "
                        "different target document was supplied. Focus the intended "
                        "RGB document first, then run."
                    )
            target = doc if doc is not None else active
            if target is None or getattr(target, "image", None) is None:
                raise NBExtractError("No active document to run NBExtract on.")
            img = target.image
            if img.ndim != 3 or img.shape[2] != 3:
                raise NBExtractError("NBExtract requires an RGB (3-channel) image.")

            self._apply_preset(preset)

            # Step 1 — fetch stars (image must be plate-solved).
            if not getattr(self, "star_list", None):
                self.fetch_stars()
            if not getattr(self, "star_list", None):
                raise NBExtractError(
                    "Star fetch returned no stars. The image must be plate-solved "
                    "(valid WCS) and lie within Gaia/SIMBAD catalog coverage."
                )

            # Step 2 — calibrate mixing matrix (may run WB fallback if allowed).
            self._calibrate_mixing_matrix()

            # Fallback path already produced the two output documents.
            if self._last_output_docs:
                return list(self._last_output_docs)

            if self._A_matrix is None:
                raise NBExtractError(
                    "Calibration produced no mixing matrix: too few Gaia XP "
                    "calibration stars, or the NNLS fit failed. Install more Gaia "
                    "XP library groups, lower 'sep_sigma', or pass allow_fallback=True."
                )

            # Optional Q overrides — applied AFTER calibration, because the
            # calibration step auto-derives Q from the condition number.
            if preset.get("q1") is not None:
                self.nb_q1_spin.setValue(float(preset["q1"]))
            if preset.get("q2") is not None:
                self.nb_q2_spin.setValue(float(preset["q2"]))

            # Step 3 — extract.
            self._extract_channels()
            return list(self._last_output_docs)
        finally:
            self._headless = False

    # ── Calibrate / Extract buttons ───────────────────────────────────────────

    def calibrate(self):
        """Calibrate: find the stars, measure the Gaia XP ones, fit the mixing
        matrix and show every chart. Was Step 1 + Step 2."""
        if getattr(self, "_running", False):
            return
        doc = self.doc_manager.get_active_document()
        img = getattr(doc, "image", None) if doc is not None else None
        if img is not None and (img.ndim != 3 or img.shape[2] != 3):
            QMessageBox.critical(self, self.tr("Error"), self.tr(
                "NBExtract splits a color (RGB) image shot through a dual-band filter, and the "
                "active image is mono. Click the color image's window so it is the active image, "
                "then Calibrate again."))
            return
        if not self._ensure_plate_solution():
            return
        doc = self.doc_manager.get_active_document()    # the image the stars come from
        t0 = time.perf_counter()
        self._invalidate_calibration(quiet=True)
        self._last_output_docs = []
        self._set_running(True)
        try:
            self.star_list = []
            self.fetch_stars()
            if self.star_list:
                self._calibrate_mixing_matrix()
        finally:
            self._set_running(False)
        if self._A_matrix is not None:
            self._cal_doc = doc
            self._show_results(time.perf_counter() - t0)
            self._run_state.mark_done(doc)
        if self._last_output_docs:
            # The user took the colour-mixing fallback, which made the two
            # documents itself.
            n1, n2 = self._line_names()
            self.count_label.setText(self.tr(
                "The colour-mixing fallback created {0} and {1} (NBExtract).").format(n1, n2))

    def _doc_name(self, doc) -> str:
        try:
            name = doc.display_name()
        except Exception:
            name = None
        if not name:
            meta = getattr(doc, "metadata", None) or {}
            name = os.path.basename(str(meta.get("file_path") or ""))
        return name or self.tr("the active image")

    def _doc_still_open(self, doc) -> bool:
        """The calibrated image is still in the workspace (closed documents
        keep their pixels, so `doc.image` alone can't tell)."""
        if doc is None or getattr(doc, "image", None) is None:
            return False
        all_docs = getattr(self.doc_manager, "all_documents", None)
        if not callable(all_docs):
            return True                 # a headless shim: nothing to check against
        # get_active_document() hands out a view's _DocProxy (mdi_widgets.py;
        # the real document is its _base_doc) or a Preview tab's ROI document
        # (_parent_doc); the manager lists only the real ImageDocuments.
        base = doc
        for attr in ("_base_doc", "_parent_doc"):
            inner = getattr(base, attr, None)
            if inner is not None:
                base = inner
        try:
            return any(d is base for d in all_docs())
        except Exception:
            return True

    def _show_results(self, seconds: float):
        st = self._nb_cal_stats or {}
        A = st.get("A")
        if A is None:
            return
        l1, l2 = escape(str(st.get("l1", ""))), escape(str(st.get("l2", "")))

        def _pct(row, col):
            total = float(A[row, 0] + A[row, 1])
            return 100.0 * float(A[row, col]) / total if total > 0 else 0.0

        rows = "".join(
            f"<tr><td>{ch}&nbsp;&nbsp;</td>"
            f"<td align='right'>{_pct(r, 0):.1f}% {l1}</td>"
            f"<td align='right'>&nbsp;&nbsp;{_pct(r, 1):.1f}% {l2}</td></tr>"
            for r, ch in enumerate(("R", "G", "B")))
        text = self.tr(
            "<b>Calibrated</b> {8} from {0} Gaia XP stars ({1:,} matched · {2} outliers "
            "clipped) in {3:.1f} s.<br>Condition number {4:.2f}: {5}. "
            "Auto Q₁ {6:.2f} · Q₂ {7:.2f}."
        ).format(st.get("n_used", 0), st.get("n_matched", 0), st.get("n_clipped", 0),
                 seconds, st.get("k", float("nan")), getattr(self, "_nb_quality", ""),
                 st.get("q1", float("nan")), st.get("q2", float("nan")),
                 escape(self._doc_name(self._cal_doc)))
        text += f"<table cellspacing='0' cellpadding='0'>{rows}</table>"
        if st.get("warn"):
            glyph = "🛑" if st.get("severity") == "severe" else "⚠"
            text += f'<span style="color:#e0a030;">{glyph} {escape(st["warn"])}</span>'
        self.summary_label.setText(text)
        self.count_label.setText(self.tr(
            "Check the charts, change Q under Advanced if you need to, then Extract."))

        first = not self.results_panel.isVisible()
        self.results_panel.setVisible(True)
        if first:
            _grow_to_fit(self, results_w=900, min_h=780)
        _force_mpl_no_tex()
        self.canvas.draw_idle()

    def _on_extract_clicked(self):
        """Extract the calibrated image into two new documents. NBExtract stays
        open, so another Q can be extracted and compared."""
        if getattr(self, "_running", False) or self._A_matrix is None:
            return
        # The calibrated image, not the active view: after the first Extract
        # the active view is one of the mono line images it opened.
        doc = self._cal_doc
        if not self._doc_still_open(doc):
            self._invalidate_calibration(quiet=True)
            from setiastro.saspro.widgets.guide_hint import point_at
            point_at(self.run_btn, self.tr(
                "The image you calibrated was closed. Click the window of the image to split so it "
                "is the active image, then click Calibrate."))
            return
        self._last_output_docs = []
        self._set_running(True)
        try:
            self._nb_step(lambda: self._extract_channels(doc=doc))
        finally:
            self._set_running(False)
        if self._last_output_docs:
            self._set_extract_done(True)
            n1, n2 = self._line_names()
            self.count_label.setText(self.tr(
                "Created {0} and {1} (NBExtract). To compare another Q, change it under "
                "Advanced and Extract again. Close NBExtract when you're done.").format(n1, n2))

    # ── Extract channels ──────────────────────────────────────────────────────

    def _extract_channels(self, doc=None):
        """`doc`: the image to extract. The window passes the calibrated one;
        None means the active document, which the headless runs rely on."""
        if self._A_matrix is None:
            self._nb_abort(QT_TRANSLATE_NOOP("NbExtract", "Not Calibrated"),
                           QT_TRANSLATE_NOOP("NbExtract", "Press Calibrate first."),
                           level="warning")
            return

        if doc is None:
            doc = self.doc_manager.get_active_document()
        if doc is None or doc.image is None:
            self._nb_abort(QT_TRANSLATE_NOOP("NbExtract", "Error"), QT_TRANSLATE_NOOP("NbExtract", "No active document."))
            return

        img = doc.image
        if img.ndim != 3 or img.shape[2] != 3:
            self._nb_abort(QT_TRANSLATE_NOOP("NbExtract", "Error"), QT_TRANSLATE_NOOP("NbExtract", "Active document must be RGB (3 channels)."))
            return

        preset_name = self.nb_preset_combo.currentText()
        l1_key, l2_key = FILTER_PRESETS.get(preset_name, ("Ha", "OIII"))
        if preset_name == FILTER_PRESET_CUSTOM:
            l1_key = self.nb_line1_name.text().strip() or "Line1"
            l2_key = self.nb_line2_name.text().strip() or "Line2"

        _sfcc_status(self, "NBExtract: solving per-pixel mixing system…")
        QApplication.processEvents()

        # Q was auto-set from condition number at calibration time;
        # user may have overridden in Advanced panel.
        q1 = float(self.nb_q1_spin.value()) if hasattr(self, "nb_q1_spin") else 1.0
        q2 = float(self.nb_q2_spin.value()) if hasattr(self, "nb_q2_spin") else 1.0

        line1_img, line2_img = extract_lines_for_display(
            img, self._A_matrix, q1, q2,
            match_median=self.nb_stretch_chk.isChecked())

        meta_base = dict(doc.metadata or {})
        A_list    = self._A_matrix.tolist()
        n_cal     = len(self._nb_star_records)

        meta1 = {**meta_base, "NBExtract_line": l1_key, "NBExtract_preset": preset_name,
                 "NBExtract_center_nm": float(self.nb_center1_spin.value()),
                 "NBExtract_bw_nm": float(self.nb_bw1_spin.value()),
                 "NBExtract_n_cal_stars": n_cal, "NBExtract_A_matrix": A_list,
                 "NBExtract_Q1": q1}
        meta2 = {**meta_base, "NBExtract_line": l2_key, "NBExtract_preset": preset_name,
                 "NBExtract_center_nm": float(self.nb_center2_spin.value()),
                 "NBExtract_bw_nm": float(self.nb_bw2_spin.value()),
                 "NBExtract_n_cal_stars": n_cal, "NBExtract_A_matrix": A_list,
                 "NBExtract_Q2": q2}

        d1 = self._push_new_document(line1_img, meta1, f"{l1_key} (NBExtract)")
        d2 = self._push_new_document(line2_img, meta2, f"{l2_key} (NBExtract)")
        self._last_output_docs = [d for d in (d1, d2) if d is not None]

        # No completion box: the two new documents are the result, and the
        # Extract button turns into "Extracted ✓" with a status line.
        _sfcc_status(self,
            f"NBExtract complete — '{l1_key}' and '{l2_key}' channels created "
            f"from {n_cal} stars  (Q₁={q1:.2f}  Q₂={q2:.2f}).")
        return list(self._last_output_docs)

    # ── Document / window helpers ─────────────────────────────────────────────

    def closeEvent(self, ev):
        if getattr(self, "_running", False):
            ev.ignore()          # a run is still pumping events in this dialog
            return
        self._A_matrix = None
        self._cal_doc = None
        self._nb_star_records = []
        self._fallback_mode = False
        self._nb_unfollow()   # a hidden dialog closes without finished
        self._cleanup()   # call directly instead of relying on super chain
        ev.accept()
        super().closeEvent(ev)

    def _main_window(self):
        p = self.parent()
        while p is not None:
            if hasattr(p, "mdi"):
                return p
            p = p.parent()
        from PyQt6.QtWidgets import QApplication
        for w in QApplication.topLevelWidgets():
            if hasattr(w, "mdi"):
                return w
        return None

    def _push_new_document(self, img_mono: np.ndarray, metadata: dict, title: str):
        dm = self.doc_manager
        mw = self._main_window()

        if dm is None or mw is None or not hasattr(mw, "_spawn_subwindow_for"):
            self._nb_abort("NBExtract",
                f"Cannot create document '{title}':\nDocManager or MainWindow not available.")
            return None

        meta = {**metadata, "display_name": title, "file_path": title,
                "bit_depth": "32-bit floating point", "is_mono": True}
        try:
            doc = dm.create_document(img_mono, metadata=meta, name=title)
            mw._spawn_subwindow_for(doc)
            return doc
        except Exception as e:
            if self._headless:
                raise NBExtractError(f"Failed to create document '{title}': {e}")
            QMessageBox.critical(self, "NBExtract", self.tr("Failed to create document '{0}':\n{1}").format(title, e))
            return None


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def calibrate_matrix_headless(doc_manager, sasp_data_path, *, doc,
                              preset: Optional[dict] = None, parent=None):
    """
    Build a hidden NBExtractDialog and run Fetch -> Calibrate ONLY on `doc`.

    Returns (A, star_records, cond). Raises NBExtractError on failure.

    doc_manager.get_active_document() MUST return `doc` (batch callers pass a shim
    to guarantee this). The dialog is disposed before returning.
    """
    dlg = NBExtractDialog(doc_manager, sasp_data_path, parent=parent)
    try:
        return dlg.calibrate_only(doc=doc, preset=preset)
    finally:
        try:
            dlg.close()
            dlg.deleteLater()
        except Exception:
            pass


def open_nbextract(doc_manager, sasp_data_path: str, parent=None) -> NBExtractDialog:
    """
    Instantiate and show the Narrowband Channel Extractor dialog.

        from setiastro.saspro.nbextract import open_nbextract
        self._nb_dlg = open_nbextract(
            self.doc_manager, self._sasp_data_path, parent=self
        )

    For a non-interactive run from a user script, prefer the command
    registry: ctx.run_command('nbextract', {...}), which dispatches to
    run_nbextract_via_preset() below.
    """
    dlg = NBExtractDialog(
        doc_manager=doc_manager,
        sasp_data_path=sasp_data_path,
        parent=parent,
    )
    dlg.show()
    return dlg


def run_nbextract_via_preset(app=None, doc=None, preset: Optional[dict] = None):
    """
    Headless NBExtract entry point used by the command registry
    (ctx.run_command('nbextract', preset)).

    Builds a hidden NBExtractDialog — so the SFCC star-fetch / photometry /
    WCS machinery is reused verbatim, nothing is duplicated — runs the
    Fetch → Calibrate → Extract pipeline via NBExtractDialog.run_headless(),
    then disposes of the dialog.  Returns the list of created ImageDocuments
    (line1, line2).  Raises NBExtractError (surfaced as CommandError by the
    runner) on any failure that would otherwise be a modal dialog.
    """
    if app is None:
        raise NBExtractError("run_nbextract_via_preset: no application window provided.")

    dm = getattr(app, "doc_manager", None)
    if dm is None:
        raise NBExtractError("run_nbextract_via_preset: app has no doc_manager.")

    data_path = (getattr(app, "_sasp_data_path", None)
                 or getattr(app, "sasp_data_path", None))

    dlg = NBExtractDialog(dm, data_path, parent=app)
    try:
        return dlg.run_headless(doc=doc, preset=preset)
    finally:
        try:
            dlg.close()
            dlg.deleteLater()
        except Exception:
            pass